"""Run the pinned public simulators. Only observations leave this process."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel as wire
from channel import SPEC, require

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(
    SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1"
)
import numpy as np
import cv2, torch, yaml

torch.set_num_threads(1)
cv2.setNumThreads(1)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def load(args):
    k = args.environment
    root = args.hjepa.resolve()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    require(
        git("rev-parse", "HEAD") == SPEC["upstream"]
        and not git("status", "--porcelain"),
        "use a clean checkout of the pinned H-JEPA revision",
    )
    require(sha(root / "stable_worldmodel/world.py") == SPEC["world"], "world.py")
    require(
        sha(root / "h_jepa/planning_eval.py") == SPEC["evaluator"], "evaluation source"
    )
    cfg = root / "h_jepa/config/eval" / (SPEC["modes"][k] + ".yaml")
    require(sha(cfg) == SPEC["rules"][k]["hash"], "evaluation settings")
    cfg = yaml.safe_load(cfg.read_bytes())
    ev = cfg["eval"]
    n = ev["eval_budget"]
    require(
        ev["num_eval"] == 50
        and ev["img_size"] == wire.SIZES[k]
        and n == SPEC["rules"][k]["steps"],
        "budget",
    )
    src = args.data / SPEC["paths"][k]
    require(
        cfg["load_eval_trajs_path"].endswith("/" + SPEC["paths"][k])
        and sha(src) == SPEC["inputs"][k],
        "task data",
    )
    sys.path.insert(0, str(root))
    import stable_worldmodel as swm

    require(
        Path(swm.__file__).resolve().parent == root / "stable_worldmodel",
        "simulator import",
    )
    allowed = [np.dtypes.StrDType]
    if k == "ant":
        from sklearn.preprocessing import StandardScaler

        allowed.extend(
            [
                StandardScaler,
                np._core.multiarray._reconstruct,
                np._core.multiarray.scalar,
                np.ndarray,
                np.dtype,
                *[
                    type(np.dtype(t))
                    for t in (np.int32, np.int64, np.float32, np.float64, np.bool_)
                ],
            ]
        )
    with torch.serialization.safe_globals(allowed):
        tasks = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    require(len(tasks["data"]) == 50, "tasks")
    settings = cfg["world"] | dict(
        max_episode_steps=2 * n,
        num_envs=1,
        image_shape=(ev["img_size"],) * 2,
        verbose=0,
    )
    return swm, ev, tasks, settings


class Policy:
    def __init__(self, conn, k, prefix):
        self.conn, self.k, self.prefix = conn, k, prefix
        self.actions = []
        self.ms = []
        self.digests = []
        self.i = 0

    def set_env(self, env):
        self.shape = env.action_space.shape
        require(self.shape == (1, wire.WIDTH[self.k]), "action shape")

    def reset(self):
        require(self.i == 0, "unexpected reset")

    def observe(self, info, final):
        arrays = [info["pixels"][0, -1]]
        if not final:
            arrays.append(info["goal"][0, -1])
        edge = wire.SIZES[self.k]
        require(
            all(a.dtype == np.uint8 and a.shape == (edge, edge, 3) for a in arrays),
            "RGB frame",
        )
        raw = b"".join(a.tobytes() for a in arrays)
        if self.k == "ant":
            vector = np.asarray(info["proprio"][0, -1]).reshape(-1)[-27:]
            require(
                vector.size == 27 and np.isfinite(vector).all(), "sensor projection"
            )
            raw += vector.astype("<f8").tobytes()
        require(len(raw) == wire.size(self.k, final), "wire shape")
        self.digests.append(hashlib.sha256(raw).hexdigest())
        self.conn.sendall(wire.pack(raw))

    def get_action(self, infos):
        self.i += 1
        if self.i <= len(self.prefix):
            return np.asarray(self.prefix[self.i - 1], dtype=np.float32).reshape(
                self.shape
            )
        start = time.perf_counter_ns()
        self.observe(infos, False)
        action = np.frombuffer(
            wire.read(self.conn, 8 * wire.WIDTH[self.k]), dtype="<f8"
        )
        require(
            np.isfinite(action).all() and (np.abs(action) <= 1).all(), "invalid action"
        )
        self.ms.append((time.perf_counter_ns() - start) / 1e6)
        self.actions.append(action.tolist())
        return action.astype(np.float32).reshape(self.shape)


def score(events, truncations, n, official, actions):
    require(
        len(events) == len(truncations) == len(actions) == n and not any(truncations),
        "episode length or truncation",
    )
    first = next((i + 1 for i, value in enumerate(events) if value), None)
    actual = official["steps_to_success"][0]
    require(
        (np.isnan(actual) if first is None else first == actual)
        and bool(official["episode_successes"][0]) == bool(first)
        and official["success_rate"] == 100 * bool(first),
        "inconsistent simulator result",
    )
    return first


def generators(world, restore=None):
    """Capture or restore Gym generator states before the simulator's first reset."""
    layer = world.envs.unwrapped.envs[0]
    captured = {}
    for depth in range(40):
        for key in ("_task_rng", "np_random", "action_space"):
            name = f"{depth}/{key}"
            if restore is not None and name not in restore:
                continue
            if key == "_task_rng":
                rng = vars(layer).get(key)
            elif key == "action_space":
                rng = layer.action_space.np_random
            else:
                rng = layer.np_random
            if rng is not None:
                if restore is not None:
                    rng.bit_generator.state = restore[name]
                captured[name] = rng.bit_generator.state
        if "env" not in vars(layer):
            break
        layer = layer.env
    require(
        captured and depth < 39 and (restore is None or restore == captured),
        "generator layout",
    )
    return captured


def close_world(world, kind):
    """Release offscreen renderers while their OpenGL bindings are still live."""
    field = {"cube": "_renderer", "ant": "custom_renderer"}.get(kind)
    bases = [e.unwrapped for e in world.envs.unwrapped.envs] if field else []
    try:
        world.close()
    finally:
        for base in bases:
            renderer = getattr(base, field, None)
            if renderer is not None:
                renderer.close()
                setattr(base, field, None)


@contextmanager
def managed_world(world, kind):
    try:
        yield world
    finally:
        close_world(world, kind)


def evaluate(conn, k, mode, seed, index, loaded, restore=None):
    swm, ev, data, settings = loaded
    n = ev["eval_budget"]
    idx = data.get("episodes_idx")
    task = {
        **data,
        "data": [dict(data["data"][index])],
        "episodes_idx": [idx[index] if idx is not None and len(idx) else index],
    }
    gc.collect()
    np.random.seed(seed + index)
    with managed_world(swm.World(**settings), k) as world:
        saved = None
        if k == "pusht" and restore is not None:
            restore = dict(restore)
            saved = restore.pop("variation_resets", None)
        initial = generators(world, restore)
        if k == "pusht" and (restore is None or saved is not None):
            from reset_trace import observe_resets

            initial["variation_resets"] = observe_resets(world, saved)
        elif k == "pusht":
            # Historical series only. Those records predate the reset trace.
            space = world.envs.unwrapped.envs[0].unwrapped.variation_space
            default_seed = space.seed

            def seed_variations(seed=None):
                return default_seed(42 if seed is None else seed)

            space.seed = seed_variations
        # A separate, unranked probe. Its perturbations never enter a benchmark series.
        prefix = secrets.SystemRandom()
        prefix = (
            [[prefix.uniform(-1, 1) for _ in range(2)] for _ in range(3)]
            if mode == "challenge"
            else []
        )
        policy = Policy(conn, k, prefix)
        world.set_policy(policy)
        events, truncated, frames = [], [], []
        original = world.step

        def step():
            r = original()
            events.append(bool(world.terminateds[0]))
            truncated.append(bool(world.truncateds[0]))
            frames.append(
                hashlib.sha256(
                    np.ascontiguousarray(world.infos["pixels"][0, -1])
                ).hexdigest()
            )
            return r

        world.step = step
        results = world.evaluate_from_dataset(
            None,
            episodes_idx=None,
            start_steps=None,
            goal_offset_steps=ev["goal_offset_steps"],
            eval_budget=n + len(prefix),
            callables=ev["callables"],
            load_eval_trajs_path=task,
            process={},
            start_state_mode=ev.get("start_state_mode", "dataset_full"),
            goal_state_mode=ev.get("goal_state_mode", "dataset_full"),
        )
        require(
            not any(events[: len(prefix)]) and not any(truncated),
            "invalid perturbation or truncation",
        )
        hit = score(
            events, truncated, n + len(prefix), results, prefix + policy.actions
        )
        require(len(policy.actions) == n, "controller budget")
        if k == "fourroom":
            env = world.envs.unwrapped.envs[0].unwrapped
            require(
                env._closed_door_idx()
                == int(task["data"][0]["closed_door_idx"][0].item()),
                "door mismatch",
            )
        if k == "pusht" and (restore is None or saved is not None):
            entries = initial["variation_resets"]
            require(
                bool(entries) and (saved is None or saved == entries),
                "incomplete variation trace",
            )
        policy.observe(world.infos, True)
        require(wire.read(conn, 1) == b"K", "episode receipt")
        return dict(
            seed=seed,
            task=index,
            first=hit - len(prefix) if hit else None,
            prefix=prefix,
            initial_rng=initial,
            frames_sha256=hashlib.sha256("".join(frames).encode()).hexdigest(),
            actions=policy.actions,
            observation_sha256=policy.digests,
            termination=events[len(prefix) :],
            roundtrip_ms=policy.ms,
        )


def check_versions(*, live=False):
    versions = {name: importlib.metadata.version(name) for name in SPEC["versions"]}
    expected = dict(SPEC["versions"])
    if live:
        expected["scikit-learn"] = "1.7.2"
    require(
        all(
            v == expected[k]
            or (k == "torchvision" and v == expected[k] + "+cpu")
            for k, v in versions.items()
        ),
        "install pinned versions",
    )
    return versions


def run(args):
    k = args.environment
    episodes = wire.roster(k, args.mode)
    addr = wire.local_address(args.bind)
    versions = check_versions()
    loaded = load(args)
    require(
        not any(name.startswith("sensa_") for name in sys.modules),
        "controller in judge process",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    nonce = secrets.token_bytes(32)
    config = dict(
        environment=k,
        mode=args.mode,
        started=utc(),
        challenge=nonce.hex(),
        protocol=wire.header(k, args.mode).hex(),
        source=sha(__file__),
        channel=sha(wire.__file__),
        versions=versions,
        roster=episodes,
    )
    (args.out / "request.json").write_text(json.dumps(config, indent=2))
    hits = 0
    times = []
    trace = args.out / "episodes.jsonl"
    with socket.socket() as listener:
        listener.bind((addr, args.port))
        listener.listen(1)
        listener.settimeout(360)
        print("Judge ready", listener.getsockname()[1], flush=True)
        sock, _ = listener.accept()
    with sock, wire.secure(sock, True) as conn, trace.open("x") as out:
        conn.sendall(wire.header(k, args.mode) + nonce)
        identity = wire.read(conn, 64)
        require(
            identity == bytes.fromhex(SPEC["controller_commitment"]) + nonce,
            "controller declaration or session mismatch",
        )
        for s, i in episodes:
            row = evaluate(conn, k, args.mode, s, i, loaded)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            hits += int(row["first"] is not None)
            times.extend(row["roundtrip_ms"])
        require(wire.read(conn, 1) == b"Z", "session incomplete")
    result = dict(
        **config,
        finished=utc(),
        episodes=len(episodes),
        successes=hits,
        series_rate_pct=100 * hits / 150 if args.mode == "series" else None,
        declared_controller=identity[:32].hex(),
        trace_sha256=sha(trace),
        roundtrip_ms_p50_p95_p99=np.percentile(times, [50, 95, 99]).tolist(),
    )
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        k,
        args.mode,
        hits,
        "/",
        len(episodes),
        "episodes,",
        len(times),
        "actions",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("environment", choices=list(wire.WIDTH))
    p.add_argument("--mode", choices=wire.MODES, default="sample")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=41878)
    for name in ("hjepa", "data", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    run(p.parse_args())

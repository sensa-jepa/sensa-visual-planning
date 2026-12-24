"""A bounded H-JEPA policy for automatic GitHub research sessions."""

import hashlib
import json
from pathlib import Path
import secrets
import struct
import sys
import time
from contextlib import contextmanager

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel as wire
from channel import require
from evidence import Transcript, magic


def plan(kind, tasks, repetitions):
    require(
        kind in wire.WIDTH and type(tasks) is int and type(repetitions) is int,
        "unknown environment or invalid count",
    )
    require(1 <= tasks <= 50 and 1 <= repetitions <= 3, "1–50 tasks, 1–3 repetitions")
    rng = secrets.SystemRandom()
    indices = sorted(rng.sample(range(50), tasks))
    seeds = sorted(rng.sample([42, 43, 44], repetitions))
    return [(s, i) for s in seeds for i in indices]


def checked(pairs):
    require(
        1 <= len(pairs) <= 150 and len(set(pairs)) == len(pairs),
        "unique panel required",
    )
    require(
        all(
            type(s) is int and type(i) is int and 42 <= s <= 44 and 0 <= i < 50
            for s, i in pairs
        ),
        "panel range",
    )
    return pairs


def header(kind):
    return hashlib.sha256(
        wire.PROTOCOL.replace(b"\r\n", b"\n") + b"/interactive/1/" + kind.encode()
    ).digest()


class Policy:
    """One action per observation, with fixed task, step and dimension limits."""

    def __init__(self, conn, kind, pairs, directory, independent=False, restore=None):
        self.socket, self.kind, self.pairs, self.directory = (
            conn,
            kind,
            checked(pairs),
            directory,
        )
        self.n = wire.SPEC["rules"][kind]["steps"]
        self.progress = 0
        self.used = 0
        nonce = secrets.token_bytes(32)
        if restore is not None:
            old = json.loads((restore / "panel.json").read_bytes())
            independent = old["independent_seeds"]
            lookup = dict(zip(map(tuple, old["pairs"]), old["planner_seeds"], strict=True))
            seeds = [lookup[pair] for pair in pairs]
        else:
            seeds = [secrets.randbits(64) if independent else s + i for s, i in pairs]
        request = magic(kind) + nonce + bytes([len(pairs)]) + struct.pack(f"!{len(pairs)}Q", *seeds)
        conn.sendall(request)
        response = wire.read(conn, 64)
        require(
            response == bytes.fromhex(wire.SPEC["controller_commitment"]) + nonce,
            "identity declaration",
        )
        self.socket = Transcript(conn, request)
        self.save(
            "panel",
            dict(
                independent_seeds=independent,
                planner_seeds=seeds,
                environment=kind,
                pairs=pairs,
                nonce=nonce.hex(),
                declared_controller=response[:32].hex(),
                steps=self.n,
            ),
        )

    def save(self, name, record):
        with (self.directory / (name + ".json")).open("x", encoding="utf-8") as file:
            json.dump(record, file, allow_nan=False, indent=2)

    def set_env(self, env):
        require(
            env.action_space.shape == (1, wire.WIDTH[self.kind]),
            "use a single simulator",
        )

    def reset(self):
        require(self.used == 0, "episode not finished")

    def get_action(self, infos):
        sensors = (
            infos["proprio"][0, -1].reshape(-1)[-27:] if self.kind == "ant" else None
        )
        return self.act(infos["pixels"][0, -1], infos["goal"][0, -1], sensors).reshape(
            1, -1
        )

    def encode(self, image, goal, sensors):
        import numpy as np

        edge = wire.SIZES[self.kind]
        images = [image] if goal is None else [image, goal]
        require(
            all(a.shape == (edge, edge, 3) and a.dtype == np.uint8 for a in images),
            "RGB input",
        )
        raw = b"".join(a.tobytes() for a in images)
        if self.kind == "ant":
            vector = np.asarray(sensors, dtype="<f8")
            require(
                vector.shape == (27,)
                and np.isfinite(vector).all()
                and (abs(vector) < 1e6).all(),
                "27 sensors",
            )
            raw += vector.tobytes()
        return wire.pack(raw)

    def act(self, image, goal, sensors=None):
        import numpy as np

        require(
            goal is not None and self.used < self.n and self.progress < len(self.pairs),
            "budget",
        )
        packet = self.encode(image, goal, sensors)
        self.sendall(packet)
        result = bytearray(8 * wire.WIDTH[self.kind])
        self.recv_into(result)
        action = np.frombuffer(result, dtype="<f8")
        require(
            np.isfinite(action).all() and (abs(action) <= 1).all(), "invalid action"
        )
        return action.astype(np.float32)

    def finish(self, image, sensors=None, first=None):
        self.first = first
        require(self.used == self.n, "full budget required")
        self.sendall(self.encode(image, None, sensors))
        self.recv_into(bytearray(1))

    def sendall(self, packet):
        require(self.progress < len(self.pairs), "panel exhausted")
        if self.used == 0:
            from visuals import Frames

            self.frames = Frames(self.kind, self.n)
            self.times = []
            self.actions = []
            self.rgb = hashlib.sha256()
        if self.used:
            import zlib

            n = wire.SIZES[self.kind] ** 2 * 3
            self.rgb.update(
                hashlib.sha256(zlib.decompress(packet[4:])[:n]).hexdigest().encode()
            )
        self.frames.observe(packet)
        self.started = time.monotonic_ns()
        self.socket.sendall(packet)

    def recv_into(self, buffer):
        if self.used < self.n:
            require(len(buffer) == 8 * wire.WIDTH[self.kind], "action length")
            buffer[:] = wire.read(self.socket, len(buffer))
            self.actions.append(
                struct.unpack("<" + "d" * wire.WIDTH[self.kind], buffer)
            )
            (ns,) = struct.unpack("!Q", wire.read(self.socket, 8))
            self.times.append([ns / 1e6, (time.monotonic_ns() - self.started) / 1e6])
            self.used += 1
        else:
            require(
                len(buffer) == 1 and wire.read(self.socket, 1) == b"K", "episode end"
            )
            buffer[:] = b"K"
            s, i = self.pairs[self.progress]
            name = f"{self.kind}-{s}-{i}"
            self.save(
                name,
                dict(
                    seed=s,
                    task=i,
                    columns=["operator_action_ms", "client_roundtrip_ms"],
                    samples=self.times,
                    actions=self.actions,
                    post_action_rgb_sha256=self.rgb.hexdigest(),
                ),
            )
            self.frames.render(
                getattr(self, "first", None),
                self.rgb.hexdigest(),
                self.directory / (name + ".webp"),
                s,
                i,
                True,
            )
            self.progress += 1
            self.used = 0
        return len(buffer)


@contextmanager
def session(
    kind,
    *,
    tasks=1,
    repetitions=1,
    directory="sensa-session",
    timeout=3600,
    automatic=True,
    pairs=None,
    independent=False,
    restore=None,
):
    """Get a single-use connection for a researcher-controlled panel."""
    if kind not in wire.WIDTH:
        raise ValueError("unknown environment")
    if pairs is None:
        pairs = plan(kind, tasks, repetitions)
    else:
        require((tasks, repetitions) == (1, 1), "select counts or exact pairs")
        pairs = sorted(checked([tuple(p) for p in pairs]))
    from access import connection

    require(automatic is True, "Use automatic session admission.")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    with connection(kind, timeout) as conn:
        agent = Policy(conn, kind, pairs, out, independent, restore)
        yield agent
        require(agent.progress == len(pairs), "incomplete panel")
        agent.socket.complete(wire.read, out)


def evaluate(kind, *, hjepa, data, **options):
    """Use the researcher's pinned simulator and score the actions locally."""
    from argparse import Namespace
    import judge

    judge.check_versions(live=True)
    loaded = judge.load(Namespace(environment=kind, hjepa=Path(hjepa), data=Path(data)))
    with session(kind, **options) as agent:
        results = []
        for seed, task in agent.pairs:
            row = judge.evaluate(agent, kind, "series", seed, task, loaded)
            rec = {
                k: row[k]
                for k in (
                    "seed",
                    "task",
                    "first",
                    "termination",
                    "frames_sha256",
                    "roundtrip_ms",
                )
            }
            results.append(rec)
            agent.save(f"simulator-{seed}-{task}", rec)
    agent.save(
        "results",
        dict(
            episodes=len(results),
            successes=sum(r["first"] is not None for r in results),
            results=results,
        ),
    )
    return results

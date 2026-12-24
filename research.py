"""Create and run an editable copy of H-JEPA's planning evaluator on the researcher's computer."""

import argparse
from datetime import datetime, timezone
import difflib
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verification.channel import SPEC, require  # noqa: E402


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(root, work):
    original = root / "h_jepa/planning_eval.py"
    source = original.read_text("utf8")
    require(
        SPEC["evaluator"]
        in {
            hashlib.sha256(source.replace("\n", sep).encode()).hexdigest()
            for sep in ("\n", "\r\n")
        },
        "expected the pinned upstream evaluator",
    )
    patched = source

    def change(a, b):
        nonlocal patched
        require(patched.count(a) == 1, "unexpected upstream code")
        patched = patched.replace(a, b)

    change(
        "from utils import resolve_model_checkpoint_path",
        """# SenSa uses a remote policy. Only the original training path needs Lightning.
def resolve_model_checkpoint_path(*args, **kwargs):
    from utils import resolve_model_checkpoint_path as resolve
    return resolve(*args, **kwargs)""",
    )
    change(
        '    chunk_dir = results_dir / "chunks"',
        '''    # Keep upstream task identities when using a subset.
    selected = [task for seed, task in model.pairs if seed == cfg.seed]
    if len(selected) != n or chunk_size != 1:
        raise ValueError("Unexpected panel size or simulator count")
    payload = {**payload, "data": [payload["data"][i] for i in selected]}
    ep_idx = [ep_idx[i] for i in selected]
    chunk_dir = results_dir / "chunks"''',
    )
    change(
        "            policy = _build_policy(cfg, process, transform, model=model)",
        "            policy = model  # SenSa implements set_env, reset and get_action.",
    )
    change(
        '        world = swm.World(**{**world_cfg, "num_envs": end - start}, image_shape=image_shape)',
        """        np.random.seed(int(cfg.seed) + selected[start])
        world = swm.World(**{**world_cfg, "num_envs": end - start}, image_shape=image_shape)
        from verification.judge import close_world""",
    )
    change(
        "            world.set_policy(policy)",
        """            from verification.reproduction import initialize
            variations = initialize(world, model, cfg.seed, selected[start])
            world.set_policy(policy)
            flags = []
            original_step = world.step
            def count_goal(*args, **kwargs):
                result = original_step(*args, **kwargs)
                flags.append(int(bool(world.terminateds[0])))
                return result
            world.step = count_goal""",
    )
    change(
        '            metrics["evaluation_time"] = time.time() - t0',
        """            metrics["evaluation_time"] = time.time() - t0
            t = float(metrics["steps_to_success"][0])
            first = int(t) if np.isfinite(t) else None
            counted = next((i for i, flag in enumerate(flags, 1) if flag), None)
            if len(flags) != cfg.eval.eval_budget or counted != first:
                raise ValueError("Simulator flags and evaluator disagree")
            policy.save(f"goals-{cfg.seed}-{selected[start]}", dict(flags=flags, first=counted))
            if policy.kind == "pusht":
                policy.save(f"variations-{cfg.seed}-{selected[start]}", variations)
            sensors = world.infos["proprio"][0, -1].reshape(-1)[-27:] if policy.kind == "ant" else None
            policy.finish(world.infos["pixels"][0, -1], sensors, first=first)""",
    )
    change(
        "        finally:\n            world.close()",
        """        finally:
            close_world(world, model.kind)""",
    )
    work.mkdir(parents=True, exist_ok=False)
    (work / "planning_eval.py").write_bytes(patched.encode())
    (work / "upstream.diff").write_text(
        "".join(
            difflib.unified_diff(
                source.splitlines(True),
                patched.splitlines(True),
                "H-JEPA/h_jepa/planning_eval.py",
                "planning_eval.py",
            )
        ),
        encoding="utf8",
    )
    print("Edit", work / "planning_eval.py")


def run(args):
    from verification.preflight import check
    check(args.game)
    import sensa
    from verification.report import export
    import ssl
    import imageio_ffmpeg
    from PIL import features

    require(features.check("webp"), "Pillow WebP support required")
    require(ssl.HAS_PSK, "TLS PSK support required")
    imageio_ffmpeg.get_ffmpeg_exe()
    import shutil
    import websockets
    import cryptography

    require(
        shutil.which("gh") is not None,
        "Install GitHub CLI and sign in with gh auth login",
    )
    require(
        int(websockets.__version__.split(".")[0]) >= 16 and cryptography.__version__,
        "See CLIENT.md for dependencies",
    )
    source = args.work / "planning_eval.py"
    root = args.hjepa.resolve()
    name = args.game
    panel = (args.data / SPEC["paths"][name]).resolve()
    require(file_hash(panel) == SPEC["inputs"][name], "expected published task file")
    cfg_file = root / "h_jepa/config/eval" / (SPEC["modes"][name] + ".yaml")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("HJEPA_HOME", str(args.data.resolve()))
    sys.path[:0] = [str(root / "h_jepa"), str(root)]
    spec = importlib.util.spec_from_file_location("user_planning_eval", source)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    cfg = engine.load_eval_config(config_path=str(cfg_file))
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = engine.OmegaConf.to_container(cfg.world, resolve=True)
    require(cfg.eval.eval_budget == SPEC["rules"][name]["steps"], "action budget")
    meta = dict(
        evaluator_sha256=file_hash(source),
        interface_sha256=file_hash(HERE / "sensa.py"),
        settings_sha256=file_hash(cfg_file),
        runner_sha256=file_hash(Path(__file__)),
        tasks_sha256=file_hash(panel),
        started=datetime.now(timezone.utc).isoformat(),
        upstream=SPEC["upstream"],
        environment=name,
    )
    from verification.reproduction import prior_panel, seal, compare
    helper_dir = Path(__file__).resolve().parent / "verification"
    meta["helpers_sha256"] = {
        file.name: file_hash(file) for file in sorted(helper_dir.glob("*.py"))
    }
    out = args.out.resolve()
    if args.restore is not None:
        if "from verification.reproduction import initialize" not in source.read_text("utf8"):
            raise ValueError("Prepare a fresh working copy with research.py prepare --work NAME")
        if args.blind:
            raise ValueError("Restoration already includes the original planning seeds")
        if (args.tasks, args.repetitions) != (1, 1):
            raise ValueError("Restore the recorded panel or select exact pairs")
        args.pair = prior_panel(args.restore, meta, args.pair)
    with sensa.session(
        name,
        tasks=args.tasks,
        repetitions=args.repetitions,
        directory=out,
        automatic=True,
        pairs=args.pair,
        independent=args.blind,
        restore=args.restore,
    ) as policy:
        policy.restore_from = args.restore
        policy.save("experiment", meta)
        for seed in sorted(set(s for s, _ in policy.pairs)):
            cfg.seed = seed
            cfg.eval.num_eval = sum(s == seed for s, _ in policy.pairs)
            folder = out / f"seed-{seed}"
            engine._run_chunked_eval(
                cfg,
                1,
                world,
                (int(cfg.eval.img_size),) * 2,
                str(panel),
                {},
                {},
                policy,
                folder,
            )
    require(
        meta["evaluator_sha256"] == file_hash(source), "evaluator changed during run"
    )
    export(out)
    if args.restore is not None:
        compare(args.restore, out)
    seal(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["prepare", "run"])
    parser.add_argument("--hjepa", type=Path, default=Path("H-JEPA"))
    parser.add_argument("--work", type=Path, default=Path("research"))
    parser.add_argument("--data", type=Path, default=Path("eval_trajs"))
    parser.add_argument("--game", choices=list(SPEC["rules"]), default="pusht")
    parser.add_argument(
        "--tasks", type=int, choices=range(1, 51), metavar="1..50", default=1
    )
    parser.add_argument("--repetitions", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--out", type=Path, default=Path("trial-001"))
    parser.add_argument(
        "--pair",
        nargs=2,
        type=int,
        action="append",
        metavar=("SEED", "TASK"),
        help="select an exact seed and task index, repeat for more pairs",
    )
    parser.add_argument("--automatic", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--blind", action="store_true",
                        help="Draw independent planning seeds unrelated to task indices")
    parser.add_argument("--restore", type=Path, help="Reuse local simulator initialization from a recorded run")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.hjepa, args.work)
    else:
        run(args)

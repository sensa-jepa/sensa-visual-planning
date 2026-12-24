"""Independent simulator replay of a precommitted command sequence."""

import argparse, base64, hashlib, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel as wire
from channel import require


class Recorded:
    def __init__(self, k, actions):
        import numpy as np

        n = wire.SPEC["rules"][k]["steps"]
        require(len(actions) == 4 * n * wire.WIDTH[k], "unexpected length")
        a = np.frombuffer(actions, "<f4").reshape(n, wire.WIDTH[k])
        require(np.isfinite(a).all() and (np.abs(a) <= 1).all(), "invalid command")
        self.rows = iter(a)
        self.frames = None
        self.sent = 0
        self.n = n

    def sendall(self, packet):
        if self.frames is not None:
            self.frames.observe(packet)
        self.sent += 1

    def recv_into(self, buffer):
        out = (
            b"K" if self.sent == self.n + 1 else next(self.rows).astype("<f8").tobytes()
        )
        require(len(buffer) == len(out), "command width")
        buffer[:] = out
        return len(out)


def run(args):
    k = args.environment
    expected = json.loads((wire.HERE / "published.json").read_bytes())[k]
    encoded = os.environ.pop("ACTION_WITNESS", "")
    commands = base64.b64decode(encoded, validate=True)
    require(
        hashlib.sha256(commands).hexdigest() == expected["digest"],
        "command commitment mismatch",
    )
    import judge

    judge.check_versions()
    loaded = judge.load(args)
    recorded = Recorded(k, commands)
    if os.getenv("SHOW_REPLAY") == "1":
        from visuals import Frames

        recorded.frames = Frames(k, recorded.n)
    row = judge.evaluate(recorded, k, "sample", 42, 0, loaded, expected["initial_rng"])
    result = dict(
        experiment="published series, recorded action replay",
        environment=k,
        seed=42,
        task=0,
        steps=len(row["actions"]),
        commands_sha256=expected["digest"],
        rgb_frames_match=row["frames_sha256"] == expected["frames"],
        original_first=expected["first"],
        replay_first=row["first"],
        first_step_matches=expected["first"] == row["first"],
        success=row["first"] is not None,
    )
    if recorded.frames is not None:
        result["webp_sha256"] = recorded.frames.render(
            row["first"], row["frames_sha256"], Path("previews") / (k + ".webp")
        )
    print(json.dumps(result, indent=2))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            print(f"### {k} · recorded commands · task 0 · seed 42\n", file=f)
            print("| Measurement | Value |\n|---|---|", file=f)
            for name, value in result.items():
                print(f"| {name.replace('_', ' ')} | {value} |", file=f)
            print(
                "\nThe GitHub runner executed the simulator with the committed actions. The original controller ran separately. This check covers one episode.",
                file=f,
            )
    require(result["first_step_matches"], "first success differs from the original")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("environment", choices=list(wire.WIDTH))
    for name in ("hjepa", "data"):
        p.add_argument("--" + name, required=True, type=Path)
    run(p.parse_args())

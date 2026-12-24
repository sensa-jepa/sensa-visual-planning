"""Re-score a signed live session locally with the pinned simulator, without SenSa."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge
from channel import require, WIDTH
from reproduction import read, verify


class Recorded:
    def __init__(self, replies, width):
        self.replies = memoryview(replies)
        self.width = width
        self.inputs = hashlib.sha256()

    def sendall(self, packet):
        self.inputs.update(packet)

    def recv_into(self, buffer):
        n = len(buffer)
        require(n in (1, self.width * 8), "Unexpected command width")
        buffer[:] = self.replies[:n]
        self.replies = self.replies[n if n == 1 else n + 8:]
        return n


def run(args):
    folder = args.folder
    verify(folder)
    panel = read(folder / "panel.json")
    kind = args.environment = panel["environment"]
    judge.check_versions(live=True)
    loaded = judge.load(args)
    stream = Recorded((folder / "responses.bin").read_bytes(), WIDTH[kind])
    with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    goals = 0
    for (seed, task), row in zip(panel["pairs"], rows, strict=True):
        key = f"{seed}-{task}"
        rng = read(folder / f"initial-rng-{key}.json")
        if kind == "pusht":
            rng["variation_resets"] = read(folder / f"variations-{key}.json")
        result = judge.evaluate(stream, kind, "series", seed, task, loaded, rng)
        flags = read(folder / f"goals-{key}.json")
        first = result["first"]
        require(flags["flags"] == result["termination"] and flags["first"] == first,
                f"Native goal trace differs at {key}")
        require(row["first"] == ("" if first is None else str(first))
                and int(row["success"]) == int(first is not None), f"Outcome differs at {key}")
        goals += int(first is not None)
        print(f"Seed {seed}, task {task}, first successful action {first}")
    require(not stream.replies, "Unused responses")
    require(goals == read(folder / "summary.json")["goals"], "Goal total differs")
    print(f"Re-scored {goals}/{len(rows)} goals. All native goal traces match.")
    require(stream.inputs.hexdigest() == read(folder / "service.json")["input_sha256"],
            "Signed observation stream differs. Check renderer, simulator and compression versions.")
    print("Every byte of the reconstructed observation stream matches the signed digest.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hjepa", type=Path, default=Path("H-JEPA"))
    parser.add_argument("--data", type=Path, default=Path("eval_trajs"))
    run(parser.parse_args())

"""Recount the public simulator results. Optional input: the GitHub Actions log."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
HOSTED_SHA256 = "9824d265a8368baabb41ceaa4934b1c697bb13f44783be50cb11bb4ef3ec30c4"
GAMES = {"ant": 350, "pusht": 90, "fourroom": 210, "cube": 30}
COLUMNS = (
    "test", "seed", "task", "budget", "published", "local_replay",
    "github_replay", "same_step", "same_as_local", "same_rgb", "replay_ms",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def data(path):
    # A Git checkout on Windows may have converted the original LF line endings.
    return path.read_bytes().replace(b"\r\n", b"\n")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def records(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def step(value, budget):
    if value == "":
        return None
    n = int(value)
    require(1 <= n <= budget and str(n) == value, "invalid step")
    return n


def recount(reference, hosted, expected=HOSTED_SHA256):
    manifest = json.loads((HERE / "series.json").read_bytes())
    require(digest(reference) == manifest["csv_sha256"], "reference digest")
    require(digest(hosted) == expected, "hosted digest")
    refs = records(reference)
    index = {(r["test"], r["seed"], r["task"]): r for r in refs}
    rows = records(hosted)
    keys = [(k, str(s), str(t)) for k in GAMES for s in (42, 43, 44) for t in range(50)]
    require(len(rows) == len(index) == len(refs) == 600, "episode count")
    require(set(index) == set(keys), "reference roster")
    # Episodes, goals, matching first step, matching local replay, RGB, actions, ms.
    totals = {k: [0] * 7 for k in GAMES}
    for key, row in zip(keys, rows, strict=True):
        require(tuple(row) == COLUMNS, "unexpected fields")
        require((row["test"], row["seed"], row["task"]) == key, "hosted roster")
        env = key[0]
        n = GAMES[env]
        ref = index[key]
        events = ref["termination"]
        require(len(events) == n and str(n) == row["budget"], "step budget")
        require(set(events) <= {"0", "1"}, "invalid termination")
        first = events.find("1") + 1 or None
        local = step(ref["replay"], n)
        actual = step(row["github_replay"], n)
        require(first == step(ref["first"], n) == step(row["published"], n), "first step")
        require(local == step(row["local_replay"], n), "local replay")
        require(row["same_step"] == str(first == actual), "first-step comparison")
        require(row["same_as_local"] == str(local == actual), "local comparison")
        require(row["same_rgb"] in ("True", "False"), "RGB flag")
        ms = float(row["replay_ms"])
        require(math.isfinite(ms) and ms > 0, "time")
        terms = [1, actual is not None, actual == first, actual == local,
                 row["same_rgb"] == "True", n, ms]
        totals[env] = [a + b for a, b in zip(totals[env], terms, strict=True)]
    totals["total"] = list(map(sum, zip(*totals.values(), strict=True)))
    return {k: v[:-1] + [round(v[-1] / 1000, 3)] for k, v in totals.items()}


def extract(log):
    """Recover the CSV from the runner's 600 machine-readable output lines."""
    text = log.decode("utf-16" if log.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for line in text.splitlines():
        if "SIM_OUTCOME {" in line:
            writer.writerow(json.loads(line.split("SIM_OUTCOME ", 1)[1]))
    end = re.findall(r"SIM_COMPLETE ([0-9a-f]{64}) (\[[^\r\n]*\])", text)
    require(len(end) == 1, "expected one final workflow summary")
    raw = out.getvalue().encode("utf-8")
    require(digest(raw) == end[0][0], "workflow summary digest")
    return raw, json.loads(end[0][1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="output of gh run view --log")
    args = parser.parse_args()
    hosted = data(HERE / "hosted.csv")
    totals = recount(data(HERE.parent / "episodes.csv"), hosted)
    if args.log:
        recovered, summary = extract(args.log.read_bytes())
        require(recovered == hosted and totals["total"] == summary, "log mismatch")
        print("All 600 log entries and the workflow summary agree with the CSV.")
    print("environment episodes goals same_step same_local same_rgb actions seconds")
    for game, row in totals.items():
        print(game, *row)
    print("SHA-256", digest(hosted))

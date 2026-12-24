"""Frozen full replay. Only recorded outcomes, comparisons and timing leave the runner."""

import argparse
import base64
import csv
import hashlib
import io
import json
import lzma
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel
from channel import HERE, require

GAMES = ("ant", "pusht", "fourroom", "cube")
SEEDS = (42, 43, 44)
BATCHES = [f"{game}_{seed}" for game in GAMES for seed in SEEDS]
FIELDS = (
    "test",
    "seed",
    "task",
    "budget",
    "published",
    "local_replay",
    "github_replay",
    "same_step",
    "same_as_local",
    "same_rgb",
    "replay_ms",
)
INDEX = json.loads((HERE / "series.json").read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference(path):
    raw = path.read_bytes()
    require(digest(raw) == INDEX["csv_sha256"], "published CSV changed")
    require(digest(channel.PROTOCOL) == INDEX["protocol_sha256"], "protocol changed")
    require(sorted(INDEX["groups"]) == sorted(BATCHES), "group list changed")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    out = {(r["test"], int(r["seed"]), int(r["task"])): r for r in rows}
    keys = {(k, s, i) for k in GAMES for s, i in channel.roster(k, "series")}
    require(len(rows) == len(out) == 600 and set(out) == keys, "published roster")
    for (k, s, i), r in out.items():
        flags = r["termination"]
        require(
            len(flags) == channel.SPEC["rules"][k]["steps"]
            and set(flags) <= {"0", "1"},
            "termination data",
        )
        require((flags.find("1") + 1 or None) == number(r["first"]), "published step")
    return out


def number(value):
    return int(value) if value else None


def decode(name, data):
    require(digest(data) == INDEX["groups"][name]["sha256"], "archive commitment")
    entries = json.loads(lzma.decompress(data, memlimit=64 << 20))
    require(len(entries) == 50, "incomplete group")
    game, seed = name.split("_")
    for i, rec in enumerate(entries):
        require(len(rec) == 6 and rec[:3] == [game, int(seed), i], "order")
        require(
            isinstance(rec[4], dict)
            and len(rec[4]) > 0
            and len(bytes.fromhex(rec[5])) == 32,
            "missing initialization",
        )
        rec[3] = base64.b64decode(rec[3], validate=True)
        require(
            len(rec[3])
            == 4 * channel.WIDTH[game] * channel.SPEC["rules"][game]["steps"],
            "action length",
        )
    return entries


def validate(data, refs, keys):
    require(len(data) == len(keys), "coverage")
    for row, key in zip(data, keys, strict=True):
        require((row["test"], row["seed"], row["task"]) == key, "sequence")
        ref = refs[key]
        require(
            row["published"] == number(ref["first"])
            and row["local_replay"] == number(ref["replay"]),
            "reference",
        )
        first = row["github_replay"]
        n = channel.SPEC["rules"][key[0]]["steps"]
        require(
            row["budget"] == n
            and (first is None or (type(first) == int and 1 <= first <= n)),
            "budget",
        )
        require(
            row["same_step"] is (first == row["published"])
            and row["same_as_local"] is (first == row["local_replay"]),
            "agreement",
        )
        require(
            type(row["same_rgb"]) == bool
            and math.isfinite(row["replay_ms"])
            and row["replay_ms"] > 0,
            "measurements",
        )


def run(name, refs, out):
    k, seed = name.split("_")
    seed = int(seed)
    blob = base64.b64decode(
        "".join(os.environ.pop(p) for p in INDEX["groups"][name]["parts"]),
        validate=True,
    )
    records = decode(name, blob)
    import judge
    from replay import Recorded

    versions = judge.check_versions()
    args = argparse.Namespace(
        environment=k, hjepa=Path("H-JEPA"), data=Path("eval_trajs")
    )
    loaded = judge.load(args)
    require(
        not any(m.startswith("sensa_") for m in sys.modules),
        "controller in judge process",
    )
    print(
        "SIM_SETUP",
        name,
        INDEX["groups"][name]["sha256"],
        json.dumps(versions, sort_keys=True),
        flush=True,
    )
    results = []
    for _, s, i, commands, rng, frames in records:
        agent = Recorded(k, commands)
        start = time.monotonic_ns()
        row = judge.evaluate(agent, k, "series", s, i, loaded, rng)
        elapsed = (time.monotonic_ns() - start) / 1e6
        ref = refs[k, s, i]
        first = row["first"]
        pub, local = number(ref["first"]), number(ref["replay"])
        result = dict(
            test=k,
            seed=s,
            task=i,
            budget=len(row["actions"]),
            published=pub,
            local_replay=local,
            github_replay=first,
            same_step=first == pub,
            same_as_local=first == local,
            same_rgb=row["frames_sha256"] == frames,
            replay_ms=round(elapsed, 3),
        )
        results.append(result)
        print(
            "SIM_OUTCOME",
            json.dumps(result, allow_nan=False, separators=(",", ":")),
            flush=True,
        )
    validate(results, refs, [(k, seed, i) for i in range(50)])
    out.mkdir(exist_ok=True)
    with (out / (name + ".json")).open("x") as f:
        json.dump(results, f, allow_nan=False)
    print("SIM_GROUP", name, counts(results), flush=True)


def counts(rows):
    return [
        len(rows),
        sum(x["github_replay"] is not None for x in rows),
        sum(x["same_step"] for x in rows),
        sum(x["same_as_local"] for x in rows),
        sum(x["same_rgb"] for x in rows),
        sum(x["budget"] for x in rows),
        round(sum(x["replay_ms"] for x in rows) / 1000, 3),
    ]


def csv_bytes(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def finish(refs, out):
    rows = [
        r for name in BATCHES for r in json.loads((out / (name + ".json")).read_bytes())
    ]
    validate(
        rows, refs, [(k, s, i) for k in GAMES for s, i in channel.roster(k, "series")]
    )
    table = [
        "## Full simulator replay",
        "",
        "The hosted simulator applies archived commands. The first successful step comes from the simulator. The operator ran the controller separately.",
        "",
        "| Environment | Episodes | Goals reached | Same first step as controller | Same outcome and step as local replay | Identical RGB sequence | Actions | Replay time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in (*GAMES, "Total"):
        subset = [r for r in rows if k == "Total" or r["test"] == k]
        table.append("| " + " | ".join(map(str, [k, *counts(subset)])) + " |")
    raw = csv_bytes(rows)
    (out / "hosted.csv").write_bytes(raw)
    table.extend(
        [
            "",
            f"Outcome CSV SHA-256 \u0060{digest(raw)}\u0060",
            "",
            "Replay time includes simulator setup, reset, actions and observation checks. Package installation and task downloads are excluded. Differences count toward the totals. A completed workflow means that all checks ran.",
        ]
    )
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as f:
        print("\n".join(table), file=f)
    print("SIM_COMPLETE", digest(raw), json.dumps(counts(rows)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=BATCHES + ["summarize"])
    args = p.parse_args()
    refs = reference(Path("episodes.csv"))
    directory = Path("simulator-results")
    if args.group == "summarize":
        finish(refs, directory)
    else:
        run(args.group, refs, directory)

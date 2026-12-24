"""Reproduce the Push-T follow-up from the recorded Gym reset draws and actions."""

import argparse
import base64
import csv
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from channel import SPEC, require

FIELDS = (
    "seed",
    "task",
    "budget",
    "live",
    "replayed",
    "same_first",
    "same_termination",
    "same_rgb",
    "reset_count",
)
PAIRS = [(s, i) for s in (42, 43, 44) for i in range(50)]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def table(rows):
    require(len(rows) == 150, "episode count")
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    counts = [0] * 5
    for (s, i), r in zip(PAIRS, rows, strict=True):
        a, b, n, x, y, same, term, rgb, resets = r
        require(
            (s, i, n) == (a, b, 90) and type(resets) is int and resets > 0,
            "panel order or reset count",
        )
        require(
            all(z is None or (type(z) is int and 1 <= z <= n) for z in [x, y]),
            "step bounds",
        )
        require(
            same is (x == y)
            and type(term) is bool
            and type(rgb) is bool
            and (not term or same),
            "comparison",
        )
        for j, k in enumerate([x is not None, y is not None, same, term, rgb]):
            counts[j] += k
        writer.writerow(r)
    return stream.getvalue().encode(), counts


def recount(manifest, log):
    raw = (HERE / "pusht_replay.csv").read_bytes().replace(b"\r\n", b"\n")
    reader = csv.reader(io.StringIO(raw.decode()))
    require(next(reader) == list(FIELDS), "schema")

    def flag(v):
        require(v in ("True", "False"), "boolean")
        return v == "True"

    rows = [
        [
            int(a),
            int(b),
            int(n),
            int(x) if x else None,
            int(y) if y else None,
            flag(same),
            flag(term),
            flag(rgb),
            int(resets),
        ]
        for a, b, n, x, y, same, term, rgb, resets in reader
    ]
    rebuilt, counts = table(rows)
    require(
        rebuilt == raw and digest(raw) == manifest["local_csv_sha256"],
        "local reference digest",
    )
    if log:
        lines = log.read_text("utf8").splitlines()
        hosted = [
            json.loads(line.split("PUSH_OUTCOME ", 1)[1])
            for line in lines
            if "PUSH_OUTCOME [" in line
        ]
        totals = [
            json.loads(line.split("PUSH_TOTAL ", 1)[1])
            for line in lines
            if "PUSH_TOTAL {" in line
        ]
        require(
            hosted == rows and totals == [dict(sha256=digest(raw), counts=counts)],
            "hosted log mismatch",
        )
        print("All 150 episode rows agree with the hosted log.")
    print(
        "live, replay, same first outcome, same termination vector, same RGB sequence:",
        *counts,
    )
    print("CSV SHA-256", digest(raw))


def replay(args, manifest):
    # Read and authenticate the fixed inputs before importing any simulator code.
    if args.inputs:
        blob = args.inputs.read_bytes()
    else:
        blob = base64.b64decode(
            "".join(os.environ.pop(p) for p in manifest["parts"]), validate=True
        )
    require(digest(blob) == manifest["input_sha256"], "input digest")
    entries = json.loads(lzma.decompress(blob, memlimit=64 << 20))
    require(len(entries) == len(PAIRS), "input count")
    import judge
    from replay import Recorded

    args.environment = "pusht"
    judge.check_versions()
    loaded = judge.load(args)
    rows = []
    for (s, i), entry in zip(PAIRS, entries, strict=True):
        seed, task, encoded, rng, first, bits, frames = entry
        require(
            (seed, task) == (s, i) and len(bits) == 90 and set(bits) <= {"0", "1"},
            "input format",
        )
        require(
            (bits.index("1") + 1 if "1" in bits else None) == first, "live termination"
        )
        require(
            len(bytes.fromhex(frames)) == 32 and rng["variation_resets"],
            "incomplete record",
        )
        actions = base64.b64decode(encoded, validate=True)
        policy = Recorded("pusht", actions)
        result = judge.evaluate(policy, "pusht", "series", s, i, loaded, rng)
        require(
            len(result["actions"]) == 90 and result["initial_rng"] == rng,
            "incomplete execution",
        )
        require(
            b"".join(struct.pack("<ff", *z) for z in result["actions"]) == actions,
            "changed action",
        )
        step = result["first"]
        flags = "".join("1" if v else "0" for v in result["termination"])
        row = [
            s,
            i,
            90,
            first,
            step,
            first == step,
            flags == bits,
            result["frames_sha256"] == frames,
            len(rng["variation_resets"]),
        ]
        rows.append(row)
        print("PUSH_OUTCOME", json.dumps(row, separators=(",", ":")), flush=True)
    raw, counts = table(rows)
    print("PUSH_TOTAL", json.dumps(dict(sha256=digest(raw), counts=counts)), flush=True)
    if args.output:
        with args.output.open("xb") as f:
            f.write(raw)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as f:
            print(
                "## Push-T follow-up · 150 new episodes\n\n| Comparison | Episodes |\n|---|---:|",
                file=f,
            )
            for title, count in zip(
                [
                    "Live goals",
                    "Replay goals",
                    "Matching first outcome",
                    "Matching termination sequence",
                    "Matching RGB sequence",
                ],
                counts,
            ):
                print(f"| {title} | {count}/150 |", file=f)
            print("\nCSV SHA-256", digest(raw), file=f)
    if not args.inputs:
        require(
            digest(raw) == manifest["local_csv_sha256"],
            "hosted and local outcomes differ",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--log", type=Path)
    p.add_argument("--hjepa", type=Path, default=Path("H-JEPA"))
    p.add_argument("--data", type=Path, default=Path("eval_trajs"))
    args = p.parse_args()
    manifest = json.loads((HERE / "pusht_manifest.json").read_bytes())
    require(
        manifest["commitment"] == SPEC["controller_commitment"]
        and manifest["upstream"] == SPEC["upstream"],
        "manifest",
    )
    if args.simulate:
        replay(args, manifest)
    else:
        recount(manifest, args.log)

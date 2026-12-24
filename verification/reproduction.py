"""Local run receipts and simulator initialization. No simulation data goes to the broker."""
import csv
import hashlib
import json
from pathlib import Path

if __package__:
    from .evidence import verify_service
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evidence import verify_service


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    if path.is_symlink() or path.stat().st_size > 4_000_000:
        raise ValueError(f"Invalid record {path.name}")
    return json.loads(path.read_bytes())


def files(folder):
    result = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError("Symlinks are not supported in experiment folders")
        if p.is_file() and p != folder / "receipt.json":
            result[p.relative_to(folder).as_posix()] = digest(p)
    return result


def seal(folder):
    verify_service(folder)
    required = ("experiment.json", "actions.csv", "episodes.csv", "index.html",
                "latency.svg", "success.svg", "summary.json")
    hashes = files(folder)
    if not all(name in hashes for name in required):
        raise ValueError("Incomplete recording")
    with (folder / "receipt.json").open("x", encoding="utf-8") as fh:
        json.dump({"format": 1, "sha256": hashes}, fh, sort_keys=True, indent=2)


def verify(folder):
    r = read(folder / "receipt.json")
    if r.get("format") != 1 or r["sha256"] != files(folder):
        raise ValueError("Recording files changed, missing or added")
    verify_service(folder)


def prior_panel(folder, meta, pairs):
    from verification.session import checked
    verify(folder)
    recorded = read(folder / "experiment.json")
    for key in ("evaluator_sha256", "settings_sha256", "runner_sha256", "tasks_sha256",
                "helpers_sha256", "interface_sha256", "upstream", "environment"):
        if recorded.get(key) != meta[key]:
            raise ValueError(f"Changed experiment input: {key}")
    panel = read(folder / "panel.json")
    if panel["environment"] != meta["environment"]:
        raise ValueError("Mismatched environment")
    panel_pairs = checked([tuple(x) for x in panel["pairs"]])
    selected = panel_pairs if pairs is None else checked([tuple(x) for x in pairs])
    if not set(selected).issubset(panel_pairs):
        raise ValueError("Requested seed and task are absent from this recording")
    for seed, task in selected:
        read(folder / f"initial-rng-{seed}-{task}.json")
        if meta["environment"] == "pusht":
            read(folder / f"variations-{seed}-{task}.json")
    return selected


def initialize(world, policy, seed, task):
    from verification.judge import generators
    from verification.reset_trace import observe_resets
    key = f"{seed}-{task}"
    source = policy.restore_from
    saved = None if source is None else read(source / f"initial-rng-{key}.json")
    if saved is not None:
        current = generators(world)
        if set(current) != set(saved):
            raise ValueError("Simulator generator layout changed")
    policy.save(f"initial-rng-{key}", generators(world, saved))
    if policy.kind == "pusht":
        prior = None if source is None else read(source / f"variations-{key}.json")
        return observe_resets(world, prior)


def compare(before, after):
    """Distinguish a changed trajectory, first success and encoded output."""
    def rows(root, name):
        with (root / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def outcomes(root):
        return {(r["seed"], r["task"]): (r["success"], r["first"], r["budget"])
                for r in rows(root, "episodes.csv")}

    def commands(root):
        return {(r["seed"], r["task"], r["step"]):
                tuple(float(v) for k, v in r.items() if k.startswith("action_"))
                for r in rows(root, "actions.csv")}

    old, new = outcomes(before), outcomes(after)
    actions, replay = commands(before), commands(after)
    if not new or not new.keys() <= old.keys() or len(replay) != sum(int(e[2]) for e in new.values()):
        raise ValueError("Incomplete comparison")
    result = {
        "episodes": len(new),
        "matching_first_success": sum(old[k] == v for k, v in new.items()),
        "action_vectors": len(replay),
        "matching_actions": sum(actions.get(k) == v for k, v in replay.items()),
        "matching_mp4": sum(digest(p) == digest(before / p.name) for p in after.glob("*.mp4")),
        "input_receipt_sha256": digest(before / "receipt.json"),
    }
    with (after / "comparison.json").open("x", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Verify a local SenSa recording")
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
    print("Service signature, action log, controller timings and local file hashes verified.")

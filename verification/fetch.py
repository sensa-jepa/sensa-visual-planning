"""Fetch only the requested upstream tasks, then check their public digest."""

import hashlib, sys, shutil, urllib.request, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from channel import SPEC, WIDTH, require


def fetch(root, k):
    path = SPEC["paths"][k]
    url = (
        "https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/"
        + SPEC["data_commit"]
        + "/eval_trajs/"
        + path
    )
    dst = root / path
    dst.parent.mkdir(exist_ok=True, parents=True)
    tmp = dst.with_suffix(".part")
    if not dst.exists():
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
    with (dst if dst.exists() else tmp).open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == SPEC["inputs"][k],
            "task archive mismatch",
        )
    if not dst.exists():
        tmp.replace(dst)
    print("Verified", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("environment", choices=list(WIDTH))
    p.add_argument("--data", required=True, type=Path)
    args = p.parse_args()
    fetch(args.data, args.environment)

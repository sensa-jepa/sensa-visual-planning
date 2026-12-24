#!/usr/bin/env bash
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.12.1+cpu torchvision==0.27.1+cpu
python -m pip install -r verification/requirements.txt
# Only MJCF and the packaged OGBench environments are required. The optional
# DeepMind Lab maze generator has no role in these four fixed simulators.
python -m pip install --no-deps ogbench==1.2.1 dm-control==1.0.36
git init -q H-JEPA
git -C H-JEPA config core.autocrlf true
git -C H-JEPA fetch --quiet --depth 1 https://github.com/kevinghst/H-JEPA.git 3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7
git -C H-JEPA checkout --quiet --detach FETCH_HEAD
python -I -B verification/fetch.py "$1" --data eval_trajs

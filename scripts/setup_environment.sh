#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base_python=${1:-/data/vision/beery/scratch/justin/micromamba/envs/movebench2/bin/python}
movebench_source=${2:-../movebench}
"$base_python" -m venv --copies .venv
.venv/bin/python -m pip install -r environment/requirements.lock
mkdir -p .cache/movebench-source
git -C "$movebench_source" archive 16b634e1c1e02eaef0b0e690f676e0cfbf14fcb9 | tar -x -C .cache/movebench-source
.venv/bin/python -m pip install --no-deps .cache/movebench-source
.venv/bin/python -m pip freeze > environment/resolved.txt

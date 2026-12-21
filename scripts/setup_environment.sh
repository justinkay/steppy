#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base_python=${1:-python3}
"$base_python" -m venv --copies .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e '.[dev,visualization]'

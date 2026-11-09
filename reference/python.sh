#!/usr/bin/env bash
set -euo pipefail
comparison_env=/data/vision/beery/scratch/justin/micromamba/envs/movebench2
export LD_LIBRARY_PATH="$comparison_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$comparison_env/lib/libjpeg.so.8${LD_PRELOAD:+:$LD_PRELOAD}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$comparison_env/bin/python" "$@"

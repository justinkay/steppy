#!/usr/bin/env bash
#SBATCH --partition=vision-beery
#SBATCH --qos=vision-beery-main
#SBATCH --account=vision-beery
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --job-name=steppy-migration-smoke
#SBATCH --output=runs/launches/migration-smoke-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.gpu_smoke --run-dir "runs/gpu-smoke-${SLURM_JOB_ID}"
bash reference/python.sh reference/export_fixture.py --source ../steppy2-sandbox/runs/experiments/raw-gaussian-fourier-all-context-20260921-c512/source --checkpoint ../steppy2-sandbox/runs/slurm/raw-gaussian-fourier-all-context-20260921-c512-s4/full_evaluation/launch-step_180000/best.pt --train-dataset ../steppy2-sandbox/data/compiled/movebench-all-train-20min-20260908 --evaluation-dataset ../steppy2-sandbox/data/compiled/movebench-evaluation-20260913-all-studies --validation-manifest ../steppy2-sandbox/manifests/fixed_validation_v5.json --output artifacts/reference-fixture-cuda.pt --device cuda
.venv/bin/python -m scripts.compare_reference --fixture artifacts/reference-fixture-cuda.pt --device cuda --report reference_results/cuda-equivalence.json

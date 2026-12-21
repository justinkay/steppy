#!/usr/bin/env bash
#SBATCH --partition=vision-beery-a100
#SBATCH --qos=vision-beery-main
#SBATCH --account=vision-beery
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --job-name=steppy-gpu-smoke
#SBATCH --output=runs/launches/gpu-smoke-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.gpu_smoke --run-dir "runs/gpu-smoke-${SLURM_JOB_ID}"

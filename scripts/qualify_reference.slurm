#!/usr/bin/env bash
#SBATCH --partition=vision-beery
#SBATCH --qos=vision-beery-main
#SBATCH --account=vision-beery
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --nodelist=beery-a100-[1-2]
#SBATCH --time=08:00:00
#SBATCH --job-name=steppy-reference-v5
#SBATCH --output=runs/launches/reference-v5-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec .venv/bin/python -m scripts.qualify_reference

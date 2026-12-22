#!/bin/bash
# bimp-sbatch: cpu  (submit: bash config/sbatch.sh scripts/atlas/run_brain_scaling.sh)
#SBATCH --job-name=brain_scaling
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/brain_scaling/%j.log
# scripts/atlas/brain_scaling.py -> results/reframe/brain_scaling. With a
# directory argument it writes there instead (reproducibility checks).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUTARG=()
[ $# -ge 1 ] && OUTARG=(--out "$1")
PYTHONPATH=src:scripts .venv/bin/python scripts/atlas/brain_scaling.py "${OUTARG[@]}"

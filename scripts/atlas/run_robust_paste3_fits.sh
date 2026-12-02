#!/bin/bash
# bimp-sbatch: cpu_day  (submit: bash config/sbatch.sh scripts/atlas/run_robust_paste3_fits.sh [fit args])
# Seed-ensemble PASTE3 fits, one array task per adjacent pair: tasks 0-28 are
# the queen's 29 pairs, 29-62 the worker's 34. Extra arguments go to
# robust_paste3_fit.py (default seeds 0-19,100-119, uniform init). To run a
# subset, pass --array on the command line, e.g.
#   BIMP_SBATCH_EXTRA="--array=0,2,4,30" bash config/sbatch.sh <this> --init proximity --seeds 0-9
#SBATCH --job-name=robust_paste3
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-62%32
#SBATCH --output=logs/robust_paste3/fit_%A_%a.log
set -euo pipefail
BIMP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "$BIMP_ROOT/scripts/atlas/robust_paste3_fit.py" ] || BIMP_ROOT=${SLURM_SUBMIT_DIR:-$PWD}
BIMP_PY=${BIMP_PY:-"$BIMP_ROOT/.venv/bin/python"}
cd "$BIMP_ROOT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1

T=${SLURM_ARRAY_TASK_ID:?run as an array job}
if [ "$T" -lt 29 ]; then BRAIN=queen; PAIR=$T; else BRAIN=worker; PAIR=$((T - 29)); fi
PYTHONPATH="$BIMP_ROOT/src:$BIMP_ROOT/scripts:$BIMP_ROOT/submodules/paste3/src" \
    "$BIMP_PY" scripts/atlas/robust_paste3_fit.py --brain "$BRAIN" --pair "$PAIR" "$@"

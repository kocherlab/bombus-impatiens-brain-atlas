#!/bin/bash
# bimp-sbatch: cpu_short  (submit after the array: see run_loocv_sharded.sh)
# Merge the shards of the sharded LOO-CV into combined_clustered_loocv_scores.csv,
# combined_clustered_loocv_run.json and tangram_loocv.png (the unsharded run's
# files). Refuses a missing shard, shards that drew different subsamples or gene
# lists, and a directory that already holds the merged files.
#SBATCH --job-name=loocv_aggregate
#SBATCH --output=logs/loocv_aggregate_%j.out
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2

set -euo pipefail

REPO="${REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
VENV="${VENV:-$REPO/.venv}"
OUT_DIR="${1:-$REPO/results/tangram/loocv_canon2_sq}"
N_SHARDS="${N_SHARDS:-10}"
export PYTHONPATH="$REPO/src"
export MPLBACKEND=Agg

cd "$REPO/pipelines/combined_atlas"
"$VENV/bin/python" tangram_mapping.py cross-validate-aggregate \
    --input-file combined_clustered --n-shards "$N_SHARDS" --out-dir "$OUT_DIR"

#!/bin/bash
# bimp-sbatch: gpu_h100  (submit: bash config/sbatch.sh scripts/identity/run_loocv_sharded.sh [OUT_DIR])
# Leave-one-out gene-imputation cross-validation of the canonical configuration, as
# a SLURM array: task k fits the k-th contiguous tenth of the 100 sorted genes.
# One process needs 3.5 to 6 h on an H100; ten shards need about 20 to 35 min each.
#
# Same protocol as the unsharded run: cells mode, 100,000 spatial cells, 15,000
# reference nuclei with an equal quota per cell type, 500 epochs per fold, seed 42,
# on the canonical Tangram input (sqrt of the depth-normalized counts, both sides)
# with the uniform density prior. Every shard draws the same subsamples (same seed
# and inputs) and records their md5; each fold is seeded alone, so a gene's score
# does not depend on its shard.
#
# H100 only: a 100,000 x 14,564 mapping does not fit a 40 GB A100.
#
# Then merge the shards (a CPU job, after the whole array):
#   jid=$(BIMP_SBATCH_EXTRA=--parsable bash config/sbatch.sh scripts/identity/run_loocv_sharded.sh)
#   BIMP_SBATCH_EXTRA="--dependency=afterok:$jid" bash config/sbatch.sh scripts/identity/run_loocv_aggregate.sh
# and the random-gene-pair null on the merged scores:
#   PYTHONPATH=src:scripts .venv/bin/python scripts/identity/loocv_null.py \
#       --loocv-csv results/tangram/loocv_canon2_sq/combined_clustered_loocv_scores.csv \
#       --out results/reframe/loocv_null_canon2_sq
#
# Input: the combined object the canonical fits read (DATA_DIR, default
# results/spatial_combined/canon2 = bimp_st.paths.REBUILT_COMBINED_DIR), passed
# as --data-dir; without it cross-validate would read the legacy object in
# pipelines/combined_atlas/data and refuse it. The run writes the cells it drew
# (*_loocv_spatial_cells.csv.gz, md5 in the run record) for loocv_null.py.
#
# Resubmitting one failed task re-runs only that shard (the script refuses a shard
# whose files exist; delete them first). N_SHARDS must match --array below.
#SBATCH --job-name=loocv_shard
#SBATCH --output=logs/loocv_shard_%A_%a.out
#SBATCH --array=0-9
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8

set -euo pipefail

REPO="${REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
VENV="${VENV:-$REPO/.venv}"
OUT_DIR="${1:-$REPO/results/tangram/loocv_canon2_sq}"
DATA_DIR="${DATA_DIR:-$REPO/results/spatial_combined/canon2}"
[ -f "$DATA_DIR/combined_clustered.h5ad" ] || {
    echo "missing $DATA_DIR/combined_clustered.h5ad" >&2
    exit 2
}
N_SHARDS="${N_SHARDS:-10}"
SHARD="${SLURM_ARRAY_TASK_ID:?run as a SLURM array task (sbatch --array=0-$((N_SHARDS - 1)))}"
export BIMP_SNRNA_REF="${BIMP_SNRNA_REF:-$REPO/data/sn/BIMP_atlas_qw_combined.h5ad}"
export PYTHONPATH="$REPO/src"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONHASHSEED=0

cd "$REPO/pipelines/combined_atlas"
echo "=== LOO-CV shard $SHARD/$N_SHARDS | data=$DATA_DIR | ref=$(basename "$BIMP_SNRNA_REF") | out=$OUT_DIR | host=$(hostname) | $(date -Is) ==="
echo "repo HEAD $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$VENV/bin/python" tangram_mapping.py cross-validate \
    --input-file combined_clustered --data-dir "$DATA_DIR" \
    --max-cells 100000 --max-ref-cells 15000 \
    --num-epochs 500 --tangram-input sqrt --density-prior uniform --seed 42 \
    --device cuda \
    --shard "$SHARD" --n-shards "$N_SHARDS" \
    --out-dir "$OUT_DIR"

echo "=== done shard $SHARD | $(date -Is) ==="

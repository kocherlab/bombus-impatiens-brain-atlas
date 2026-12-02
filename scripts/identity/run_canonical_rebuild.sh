#!/bin/bash
# bimp-sbatch: cpu_day  (submit: bash config/sbatch.sh scripts/identity/run_canonical_rebuild.sh [stage])
# Single-pass rebuild of the combined atlas and its cell-type labels, on CPU:
#
#   1. combine   queen + worker aligned_clustered.h5ad on sorted common genes,
#                X rebuilt once from counts (combined_analysis.py combine)
#   2. cluster   scripts/atlas/cluster_spatial_atlas.py: PCA, kNN, Leiden swept
#                over resolutions, the one closest to 31 clusters kept, UMAP
#   3. Tangram   the configuration chosen by the Tangram configuration grid
#                (stage 2):
#                cluster mode on the full reference; input = sqrt of the
#                depth-normalized counts (median total, one pass) on the spatial
#                cells and the reference nuclei alike; density_prior uniform,
#                reference-side cluster_density_within, lambda_d 1, 500 epochs.
#                Ten fits, seeds 42-51 (seed 42 also imputes gene expression;
#                the others stop after the cell-type posterior, --labels-only)
#   4. ensemble  tangram_seed_ensemble.py: mean of the per-cell cluster
#                probabilities over the ten seeds (rows matched by cluster name,
#                same per-cell normalization as tangram_ct_pred), argmax labels
#   5. vote      hierarchical_vote (canonical-17) on the ensemble -> label tables
#
# Every output is new (tags canon2*); no existing object is read for labels or
# overwritten. A step that exits 0 writes a stamp ($DATA/.<step>.ok); a
# resubmission skips stamped steps. A step whose output exists without its
# stamp (an interrupted write, or a Tangram run whose column-identity gate
# failed after writing its outputs) stops the job: inspect, remove the output
# and resubmit. Nothing is deleted automatically.
#
# Stages (first argument; default all):
#   prep      combine + cluster
#   fit       the Tangram fits. Under a Slurm array task, only seed 42 + task id
#             (BIMP_SBATCH_EXTRA="--array=0-9"); otherwise all ten in turn
#   ensemble  ensemble + vote (needs all ten fits)
#   all       prep, fit, ensemble, vote in one job; resubmit to resume (ten
#             sequential CPU fits do not fit one day: prefer the stages)
#
#   bash config/sbatch.sh scripts/identity/run_canonical_rebuild.sh prep
#   BIMP_SBATCH_EXTRA="--array=0-9" \
#       bash config/sbatch.sh scripts/identity/run_canonical_rebuild.sh fit
#   bash config/sbatch.sh scripts/identity/run_canonical_rebuild.sh ensemble
#
#   BIMP_REPO=<checkout>  run another checkout's code (default: the submit dir's)
#   BIMP_VENV=<venv>      interpreter (default: $REPO/.venv)
#SBATCH --job-name=canon2_rebuild
#SBATCH --output=logs/canon2_rebuild_%j.out
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
set -euo pipefail

STAGE="${1:-all}"
case "$STAGE" in
    prep | fit | ensemble | all) ;;
    *) echo "usage: run_canonical_rebuild.sh [prep|fit|ensemble|all]" >&2; exit 2 ;;
esac

REPO="${BIMP_REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)}"
VENV="${BIMP_VENV:-$REPO/.venv}"
cd "$REPO"
mkdir -p logs

TAG=canon2
SEED0=42
N_SEEDS=10
SEEDS=$(seq "$SEED0" $((SEED0 + N_SEEDS - 1)))
FIT_TAG_PREFIX=canon2_sq_s
ENSEMBLE_TAG=canon2_sq_ens10
# Prep outputs (combined.h5ad, combined_clustered.h5ad, stamps) go to the shared
# results/ so every checkout reads the object the fits used
# (bimp_st.paths.REBUILT_COMBINED = results/spatial_combined/canon2/...).
DATA="$REPO/results/spatial_combined/$TAG"
TANGRAM_DIR="$REPO/results/tangram"
FIT_PATTERN="$TANGRAM_DIR/combined_clustered_${FIT_TAG_PREFIX}{seed}_tangram.h5ad"
ENSEMBLE_OUT="$TANGRAM_DIR/combined_clustered_${ENSEMBLE_TAG}_tangram.h5ad"
LABELS="$REPO/results/labels/$ENSEMBLE_TAG"
REF="$REPO/data/sn/BIMP_atlas_qw_combined.h5ad"

NCPU="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONPATH="$REPO/src:$REPO/scripts"
export OMP_NUM_THREADS="$NCPU" OPENBLAS_NUM_THREADS="$NCPU" MKL_NUM_THREADS="$NCPU"
export NUMBA_NUM_THREADS="$NCPU" HDF5_USE_FILE_LOCKING=FALSE
export PYTHONHASHSEED=0
# Pin numpy, OpenBLAS and XLA to the kernels of the AMD main partition, as
# scripts/paper/generate_all_figures.sh does.
NPY_AVX2_ONLY="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES-$NPY_AVX2_ONLY}"
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ZEN}"
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_max_isa=AVX2}"

echo "=== canonical rebuild stage=$STAGE tag=$TAG | repo HEAD $(git -C "$REPO" rev-parse --short HEAD) | host=$(hostname) | $(date -Is) ==="
mkdir -p "$DATA"

# run_step <name> <output> <command...>: skip if stamped, refuse a stampless
# output, run, stamp on success (set -e stops the job on failure).
run_step() {
    local name=$1 out=$2
    shift 2
    local stamp="$DATA/.$name.ok"
    if [ -f "$stamp" ]; then
        echo "--- $name: done earlier ($stamp)"
        return 0
    fi
    if [ -e "$out" ]; then
        echo "--- $name: $out exists without $stamp (interrupted or failed run);" \
            "inspect it, remove it and resubmit" >&2
        exit 1
    fi
    echo "--- $name | $(date -Is)"
    "$@"
    touch "$stamp"
}

combine() {
    cd pipelines/combined_atlas
    "$VENV/bin/python" combined_analysis.py combine --data-dir "$DATA" --output-file combined
}

cluster() {
    "$VENV/bin/python" scripts/atlas/cluster_spatial_atlas.py \
        --in "$DATA/combined.h5ad" --out "$DATA/combined_clustered.h5ad" \
        --rebuild-tag "$ENSEMBLE_TAG"
}

# tangram <seed>: the grid's chosen configuration; seeds after the first stop
# at the posterior (--labels-only), as only their cluster probabilities are used.
tangram() {
    local seed=$1 extra=()
    [ "$seed" != "$SEED0" ] && extra=(--labels-only)
    cd pipelines/combined_atlas
    BIMP_SNRNA_REF="$REF" "$VENV/bin/python" tangram_mapping.py train \
        --reference "$REF" \
        --data-dir "$DATA" \
        --input-file combined_clustered \
        --out-tag "${FIT_TAG_PREFIX}${seed}" \
        --mode clusters --cluster-label cell_type \
        --num-epochs 500 --max-cells 1400000 --data-scale linear \
        --max-ref-cells 0 --markers-per-cluster 200 \
        --tangram-input sqrt \
        --density-prior uniform --lambda-d 1 \
        --source-density cluster_density_within \
        --seed "$seed" --device cpu "${extra[@]+"${extra[@]}"}"
}

ensemble() {
    "$VENV/bin/python" scripts/identity/tangram_seed_ensemble.py \
        --pattern "$FIT_PATTERN" \
        --seeds "$SEED0-$((SEED0 + N_SEEDS - 1))" \
        --out "$ENSEMBLE_OUT" --rebuild-tag "$ENSEMBLE_TAG"
}

vote() {
    "$VENV/bin/python" scripts/identity/canonical_vote_tables.py \
        --tangram "$ENSEMBLE_OUT" --out "$LABELS"
}

# Subshells, so a step's cd does not leak into the next.
combine_sub() { (combine); }
cluster_sub() { (cluster); }
tangram_sub() { (tangram "$1"); }
ensemble_sub() { (ensemble); }
vote_sub() { (vote); }

do_prep() {
    run_step combine "$DATA/combined.h5ad" combine_sub
    run_step cluster "$DATA/combined_clustered.h5ad" cluster_sub
}

do_fit_seed() {
    local seed=$1
    local out="$TANGRAM_DIR/combined_clustered_${FIT_TAG_PREFIX}${seed}_tangram.h5ad"
    run_step "tangram_s$seed" "$out" tangram_sub "$seed"
}

need_prep() {
    for s in combine cluster; do
        [ -f "$DATA/.$s.ok" ] || {
            echo "stage prep has not finished ($DATA/.$s.ok missing)" >&2
            exit 2
        }
    done
}

do_fit() {
    need_prep
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
        do_fit_seed $((SEED0 + SLURM_ARRAY_TASK_ID))
    else
        for seed in $SEEDS; do do_fit_seed "$seed"; done
    fi
}

do_ensemble() {
    need_prep
    for seed in $SEEDS; do
        [ -f "$DATA/.tangram_s$seed.ok" ] || {
            echo "fit for seed $seed has not finished" >&2
            exit 2
        }
    done
    run_step "ensemble_$ENSEMBLE_TAG" "$ENSEMBLE_OUT" ensemble_sub
    run_step "vote_$ENSEMBLE_TAG" "$LABELS" vote_sub
}

case "$STAGE" in
    prep) do_prep ;;
    fit) do_fit ;;
    ensemble) do_ensemble ;;
    all) do_prep; do_fit; do_ensemble ;;
esac

echo "=== done stage=$STAGE | $(date -Is) ==="

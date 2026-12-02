#!/bin/bash
# bimp-sbatch: cpu_day  (submit: BIMP_DEPOSIT_STAGING=<new root> bash config/sbatch.sh scripts/deposit/run_deposit_exports.sh)
#SBATCH --job-name=deposit-exports
#SBATCH --output=logs/deposit_exports_%j.log
#SBATCH --time=06:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4

# Build a public-deposit staging tree from the canonical objects, in a NEW root
# (the exporters and the builder refuse to overwrite an older tree):
#
#   0. every site key set and every linked source present (fails before exporting)
#   1. export_snrna_reference.py  geo/snrna/processed/atlas/ (snRNA objects + labels)
#   2. export_public_objects.py    zenodo/Z1_atlas/public/ (atlas, per-brain
#                                  objects with X rebuilt once from counts, labels)
#   3. build_staging.py --md5      links, copies, manifests, GEO sheet
#   4. check_staging.py            manifest / labels / single-pass X / Supp. Data
#
# Reads results/ and the off-repo inputs; writes only under the staging root.
# The root is the site key deposit_staging, overridden by $BIMP_DEPOSIT_STAGING.
# Set BIMP_MANUSCRIPT to the clone of the LaTeX sources the Supplementary Data
# are compared with when the submodule is empty (a worktree).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
PY="${BIMP_PY:-$PWD/.venv/bin/python}"
export PYTHONPATH=src:scripts PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
# Same CPU pins as scripts/paper/generate_all_figures.sh (AMD main results).
NPY_AVX2_ONLY="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES-$NPY_AVX2_ONLY}"
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ZEN}"

# Every site key the build reads, checked before any export (the GEO sheet's two
# metadata keys are read last, after hours of export): report all missing at once.
missing=()
for key in deposit_staging snrna_source genomes_dir maldi_raw \
           snrna_individuals_per_sample snrna_instrument; do
  "$PY" -m bimp_st.site "$key" > /dev/null 2>&1 || missing+=("$key")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "site keys not set: ${missing[*]} (template: config/site.example.toml); nothing exported" >&2
  exit 2
fi

ROOT=$("$PY" -m bimp_st.site deposit_staging)
echo "staging root: $ROOT"
if [ -e "$ROOT/MANIFEST.tsv" ]; then
  echo "$ROOT already holds a staging tree; set BIMP_DEPOSIT_STAGING to a new directory" >&2
  exit 2
fi
# every linked or copied source present (exporter outputs come next)
"$PY" scripts/deposit/build_staging.py --root "$ROOT" --check-sources
mkdir -p "$ROOT"

"$PY" scripts/deposit/export_snrna_reference.py --run --staging "$ROOT"
"$PY" scripts/deposit/export_public_objects.py --run --staging "$ROOT"
"$PY" scripts/deposit/build_staging.py --root "$ROOT" --md5
"$PY" scripts/deposit/check_staging.py --root "$ROOT"

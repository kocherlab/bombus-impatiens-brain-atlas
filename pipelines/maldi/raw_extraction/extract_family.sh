#!/bin/bash
# bimp-sbatch: cpu  (submit: bash config/sbatch.sh pipelines/maldi/raw_extraction/extract_family.sh 80642)
#SBATCH --job-name=fam_extract
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=pipelines/maldi/raw_extraction/ion_out/family_slurm_%j.log
# Family extraction for the MALDI anatomy SI figure (README "Family extraction").
# Stages the raw .ibd (site key maldi_raw) to node-local disk once, runs
# extract_family.py twice into ion_out/family and ion_out/family_rerun, and
# fails unless the two outputs are byte-identical.
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)

set -euo pipefail
cd "$REPO/pipelines/maldi/raw_extraction"
SAMPLE=${1:?usage: extract_family.sh <80524|80642>}
WORKERS=${SLURM_CPUS_PER_TASK:-32}
STAGE="/tmp/${SLURM_JOB_ID:-$$}_fam"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Fixed numerics: the published files come from the AMD partition; on an Intel node
# pin the same instruction set.
export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES-AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR}"
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ZEN}"
PY="$REPO/.venv/bin/python"
export PYTHONPATH="$REPO/src:$REPO/scripts"

mkdir -p ion_out/family ion_out/family_rerun
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} cpus=$WORKERS sample=$SAMPLE"
"$PY" extract_family.py "$SAMPLE" --out ion_out/family --workers "$WORKERS" --stage "$STAGE"
"$PY" extract_family.py "$SAMPLE" --out ion_out/family_rerun --workers "$WORKERS" --stage "$STAGE"
rm -rf "$STAGE" || true

for ext in parquet json; do
  a=$(md5sum "ion_out/family/family_${SAMPLE}.${ext}" | cut -d' ' -f1)
  b=$(md5sum "ion_out/family_rerun/family_${SAMPLE}.${ext}" | cut -d' ' -f1)
  echo "family_${SAMPLE}.${ext} run1=$a run2=$b"
  [ "$a" = "$b" ] || { echo "NOT REPRODUCIBLE: family_${SAMPLE}.${ext}"; exit 1; }
done
echo "reproducible; pin with: md5sum ion_out/family/family_${SAMPLE}.* >> family_out.md5"

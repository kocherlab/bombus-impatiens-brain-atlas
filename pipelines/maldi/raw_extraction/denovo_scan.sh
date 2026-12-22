#!/bin/bash
# bimp-sbatch: cpu  (submit: bash config/sbatch.sh pipelines/maldi/raw_extraction/denovo_scan.sh 80642)
#SBATCH --job-name=fam_denovo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=pipelines/maldi/raw_extraction/ion_out/denovo_slurm_%j.log
# Untargeted foci-vs-rest scan (denovo_scan.py). Needs ion_out/family/ from
# extract_family.sh. Runs twice (ion_out/family and ion_out/family_rerun) and
# fails unless the tables are byte-identical.
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)

set -euo pipefail
cd "$REPO/pipelines/maldi/raw_extraction"
SAMPLE=${1:?usage: denovo_scan.sh <80524|80642>}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES-AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR}"
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ZEN}"
PY="$REPO/.venv/bin/python"
export PYTHONPATH="$REPO/src:$REPO/scripts"

cp "ion_out/family/family_${SAMPLE}.parquet" "ion_out/family/family_${SAMPLE}.json" ion_out/family_rerun/ 2>/dev/null || true
"$PY" denovo_scan.py "$SAMPLE" --out ion_out/family
"$PY" denovo_scan.py "$SAMPLE" --out ion_out/family_rerun
for f in "denovo_${SAMPLE}.tsv" "denovo_targets_${SAMPLE}.tsv"; do
  a=$(md5sum "ion_out/family/$f" | cut -d' ' -f1)
  b=$(md5sum "ion_out/family_rerun/$f" | cut -d' ' -f1)
  echo "$f run1=$a run2=$b"
  [ "$a" = "$b" ] || { echo "NOT REPRODUCIBLE: $f"; exit 1; }
done
echo "reproducible; pin with: md5sum ion_out/family/denovo_*${SAMPLE}.tsv >> family_out.md5"

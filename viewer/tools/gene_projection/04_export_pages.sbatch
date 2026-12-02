#!/bin/bash
# bimp-sbatch: cpu_day  (submit: bash config/sbatch.sh viewer/tools/gene_projection/04_export_pages.sbatch)
#SBATCH --job-name=gp_export
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Step 4. Measured: 39 min, MaxRSS 53 GB -- too close to a 1-hour limit, so the day class.
# Submit from the repo root: bash config/sbatch.sh viewer/tools/gene_projection/04_export_pages.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=src:scripts
# Writes viewer/pages/data/ (base, measured + inferred gene files, manifest).
# Never touches pages/data/histo*. Optional $1: the imputed h5ad (default: export_data.py's,
# the canonical run's imputed_atlas_v2.h5ad via bimp_st.paths.tangram_run_file).
# --rebuild-inferred rewrites the inferred files (the list changes wholesale); the new set
# replaces the old one only after every file is written. --expect-genes is the checked-in
# gene list's length (it holds every measured gene). The export stops non-zero on a missing
# input, a mapping other than the canonical one, or a different gene count.
IMP_ARGS=()
if [ -n "${1:-}" ]; then IMP_ARGS=(--imputed-h5ad "$1"); fi
EXPECT="$(wc -l < viewer/tools/gene_projection/genes_atlas_v2.txt)"
.venv/bin/python viewer/export_data.py --pages --genes 100 --imputed-genes \
    ${IMP_ARGS[@]+"${IMP_ARGS[@]}"} --rebuild-inferred --expect-genes "$EXPECT" --inferred-mapping canonical

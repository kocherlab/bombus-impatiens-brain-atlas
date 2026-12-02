#!/bin/bash
# bimp-sbatch: cpu_day  (submit: bash config/sbatch.sh scripts/paper/run_single_pass_numbers.sh)
#SBATCH --job-name=single-pass-numbers
#SBATCH --output=logs/single_pass_numbers_%j.log
#SBATCH --time=04:00:00
#SBATCH --mem=150G
#SBATCH --cpus-per-task=4

# The expression-mean numbers that do not depend on the cell-type labels,
# recomputed from one normalize-total + log1p pass rebuilt from the counts
# (bimp_st.normalize) instead of the stored, repeatedly normalized X. Each
# producer writes to its own new directory; the shipped outputs are not touched.
#
#   regional caste benchmark   results/caste_de/B_caste_benchmark_single_pass/
#   offset/specificity         results/caste_de/B_caste_benchmark_offset_single_pass/
#   regional caste effects     results/regional_degs/caste_effects_single_pass/
#   Tk / sNPF amounts          results/handoff/tk_battery_nine_region_single_pass/
#   panel concordance          results/reframe/panel_concordance_from_counts/
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
PY="${BIMP_PY:-$PWD/.venv/bin/python}"
export PYTHONPATH=src:scripts PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
# Same CPU pins as scripts/paper/generate_all_figures.sh (AMD main results).
NPY_AVX2_ONLY="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES-$NPY_AVX2_ONLY}"
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ZEN}"

"$PY" scripts/caste_de/regional_caste_benchmark.py --single-pass
"$PY" scripts/caste_de/regional_caste_benchmark_offset.py --single-pass
"$PY" scripts/caste_de/si_regional_degs.py --only degs --single-pass
"$PY" scripts/neuropeptides/tk_shift_battery.py --single-pass
BIMP_CONCORDANCE_REPLOT=0 "$PY" scripts/atlas/si_panel_concordance.py --from-counts
"$PY" scripts/atlas/panel_concordance_heldout.py --from-counts

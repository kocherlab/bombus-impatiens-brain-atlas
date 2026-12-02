#!/bin/bash
# bimp-sbatch: cpu_day  (submit: bash config/sbatch.sh scripts/identity/run_explain_diagnostics.sh)
#SBATCH --job-name=explain_diag
#SBATCH --output=logs/explain_diagnostics_%j.out
#SBATCH --time=04:00:00
#SBATCH --mem=160G
#SBATCH --cpus-per-task=4

# The two diagnostics behind the explanatory main-text sentences (LPN position,
# lamina/lobula glia, Oamb against Class II); both write to
# results/handoff/explain_1121/.
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
WT=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
cd "$WT" || exit 1
for s in scripts/identity/lpn_optic_glia_diagnostic.py \
    scripts/kenyon/oamb_class2_control.py; do
    PYTHONPATH=src:scripts "$WT/.venv/bin/python" -u "$s" || exit 1
done

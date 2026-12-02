#!/bin/bash
# bimp-sbatch: cpu_day
# Re-run one reframe script into a NEW output root, leaving results/reframe
# untouched (the scripts read BIMP_REFRAME_OUT; the joint embedding reads
# BIMP_JOINT_OUT).
#
#   bash config/sbatch.sh scripts/identity/run_reframe_rerun.sh \
#       scripts/identity/optic_within_check.py results/reframe_rerun/<tag>
#
# harmonypy (snrna_xenium_joint_embedding.py only) is not in the shared .venv;
# set BIMP_EXTRA_PYTHONPATH to a directory that holds it
# (`uv pip install --target <dir> harmonypy==2.0.0`). The joint embedding reads
# the Xenium cell-type labels, so re-run it after any label rebuild.
#SBATCH --job-name=reframe_rerun
#SBATCH --output=logs/reframe_rerun_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=20:00:00
set -euo pipefail
SCRIPT=${1:?script path}
OUTROOT=${2:?output root}
REPO=${REPO:-$(pwd)}
PY=${PY:-$REPO/.venv/bin/python}
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES:-}"
export OPENBLAS_CORETYPE=ZEN
export BIMP_REFRAME_OUT="$OUTROOT"
export BIMP_JOINT_OUT="$OUTROOT/snuc_vs_xenium"
export PYTHONPATH="$REPO/src:$REPO/scripts${BIMP_EXTRA_PYTHONPATH:+:$BIMP_EXTRA_PYTHONPATH}"
mkdir -p "$OUTROOT"
cd "$REPO"
$PY -u "$SCRIPT"

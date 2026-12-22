#!/bin/bash
# bimp-sbatch: cpu_day  (submit: bash config/sbatch.sh viewer/tools/histology_slurm/05_tiles_native.sbatch)
# Step 5 (after step 1; optional): native-resolution tile pyramid of ONE stain (STAIN, default dapi;
# boundary | rna18s | smavim) -> pages/data/histo_tiles_native/ (dapi) or histo_tiles_native_<stain>/
#   {caste}/{ii}/{stain}/{level}/{tx}_{ty}.webp, tiles.json, tiles_check.json
# Each plane is rendered on its own, so a per-stain run gives the bytes a joint run would; the sets
# are merged and cut into Worker shards by viewer/tools/shard_stain_tiles.py.
# Native Xenium is 0.2125 um/px: --upscale 16 for the queen (0.22-0.23 um/px), 12 for the worker (0.22;
# 16 would oversample it to 0.17). One stain, 3 levels (native, 1/2, 1/4). One array task per
# SECTION (0-29 queen, 30-64 worker); export_tiles.py merges each into tiles.json under a file lock.
# The per-brain brightness stretch (6 sample sections) is computed once into $STRETCH, under a lock:
# the first task of a brain computes it (~1 h) and that brain's other tasks wait for it, so a
# prior test run that wrote $STRETCH saves the wait. Writes to its own folder; histo/ is only read.
# A single section: CASTE=queen SEC=14 BIMP_SBATCH_EXTRA=--array=0 bash config/sbatch.sh <this file>
#SBATCH --job-name=histo_tiles_native
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-64
#SBATCH --output=viewer/tools/histology_slurm/logs/%x_%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source viewer/tools/histology_slurm/env.sh

NQUEEN=30   # sections per brain, as in histo/manifest.json (queen 30, worker 35)
ID="${SLURM_ARRAY_TASK_ID:-0}"
if [ -z "${CASTE:-}" ]; then
    if [ "$ID" -lt "$NQUEEN" ]; then CASTE=queen SEC=$ID; else CASTE=worker SEC=$((ID - NQUEEN)); fi
fi
declare -A UPSCALE=([queen]=16 [worker]=12)
HISTO="${HISTO:-$DATA_OUT/histo}"
STAIN="${STAIN:-dapi}"
if [ "$STAIN" = dapi ]; then SUFFIX=""; else SUFFIX="_$STAIN"; fi
NATIVE_OUT="${NATIVE_OUT:-$DATA_OUT/histo_tiles_native$SUFFIX}"
STRETCH="${STRETCH:-$(dirname "$NATIVE_OUT")/histo_tiles_native${SUFFIX}_stretch.json}"
echo "stain $STAIN caste $CASTE section $SEC upscale ${UPSCALE[$CASTE]} -> $NATIVE_OUT (stretch $STRETCH)"

"$PY" "$TOOLS/export_tiles.py" \
    --repo "$DATA_REPO" --atlas "$ATLAS" \
    --histo "$HISTO" --out "$NATIVE_OUT" --url-dir histo_tiles_native \
    --upscale "${UPSCALE[$CASTE]}" --stains "$STAIN" --castes "$CASTE" --sections "$SEC" \
    --stretch-file "$STRETCH"

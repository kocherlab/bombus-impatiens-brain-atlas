#!/usr/bin/env python3
"""Per-section cells, tissue area, cell density and footprint, queen vs worker.

Cells are the atlas cells (``aligned_clustered.h5ad`` obs, ``bimp_st.paths``).
Positions are the raw per-crop slide microns (``obsm['spatial']`` of
``output-XETG00151__*.h5ad`` beside the atlas file; the atlas' own
``obsm['spatial']`` is the PASTE3 frame, not microns), restricted to the atlas
cells of that crop (``cell_id`` within ``slice_name``).

Definitions
  tissue area  filled outline of a section's cells: occupied cells of a 50 um
               grid, two binary closings, holes filled; mm^2.
  density      atlas cells / tissue area, pooled over a brain's sections
               (sum of cells / sum of areas).
  footprint    median over sections of each section's median ``cell_area`` (um^2).

Output (results/reframe/brain_scaling/)
  sections.csv   one row per section.
  summary.json   per brain: sections, cells, cells_per_section, area_mm2,
                 cells_per_mm2, cell_footprint_um2; plus the grid size.
Deterministic (no random steps).

    PYTHONPATH=src:scripts .venv/bin/python scripts/atlas/brain_scaling.py
"""

from __future__ import annotations

import argparse
import json

import anndata as ad
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from bimp_st.paths import ALIGNED_QUEEN, ALIGNED_WORKER, RESULTS

OUT = RESULTS / "reframe" / "brain_scaling"
BRAINS = {"queen": ALIGNED_QUEEN, "worker": ALIGNED_WORKER}
GRID_UM = 50.0
CLOSINGS = 2


def tissue_area_mm2(xy: np.ndarray) -> float:
    ij = np.floor((xy - xy.min(0)) / GRID_UM).astype(int)
    m = np.zeros(ij.max(0) + 3, bool)
    m[ij[:, 0] + 1, ij[:, 1] + 1] = True
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=CLOSINGS))
    return float(m.sum() * GRID_UM * GRID_UM / 1e6)


def section_rows(brain: str, aligned) -> list[dict]:
    a = ad.read_h5ad(aligned, backed="r")
    o = a.obs[["cell_id", "slice_name", "z_level", "cell_area"]].copy()
    a.file.close()
    o["cell_id"] = o.cell_id.astype(str)
    o["slice_name"] = o.slice_name.astype(str)
    rows = []
    for sn, g in o.groupby("slice_name", sort=False):
        r = ad.read_h5ad(aligned.parent / f"{sn}.h5ad", backed="r")
        rid = (
            r.obs["cell_id"].astype(str).values
            if "cell_id" in r.obs
            else np.asarray(r.obs_names, str)
        )
        xy = np.asarray(r.obsm["spatial"], float)
        r.file.close()
        keep = pd.Index(rid).isin(g.cell_id.values)
        rows.append(
            dict(
                brain=brain,
                slice_name=sn,
                z=float(g.z_level.iloc[0]),
                n_atlas=len(g),
                n_positioned=int(keep.sum()),
                area_mm2=tissue_area_mm2(xy[keep]),
                cell_area_median_um2=float(np.nanmedian(g.cell_area)),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    out = type(OUT)(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame([r for b, p in BRAINS.items() for r in section_rows(b, p)])
    d.to_csv(out / "sections.csv", index=False, float_format="%.6g")
    S = {"grid_um": GRID_UM, "closings": CLOSINGS}
    for b, g in d.groupby("brain", sort=True):
        S[b] = {
            "sections": int(len(g)),
            "cells": int(g.n_atlas.sum()),
            "cells_per_section": float(g.n_atlas.mean()),
            "area_mm2": float(g.area_mm2.mean()),
            "cells_per_mm2": float(g.n_positioned.sum() / g.area_mm2.sum()),
            "cell_footprint_um2": float(g.cell_area_median_um2.median()),
        }
    (out / "summary.json").write_text(json.dumps(S, indent=1, sort_keys=True))
    print(json.dumps(S, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

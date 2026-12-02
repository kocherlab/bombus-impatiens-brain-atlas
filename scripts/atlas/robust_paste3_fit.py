"""Seed-ensemble PASTE3 fits for one adjacent section pair (robust alignment).

The canonical `align` rule fits each adjacent pair once, on one random cell
subsample (seed 0), and keeps the rotation only if it lies within the allowed
range. This script refits one pair on many independent subsample seeds with
the same preprocessing and the same ``paste3.paste.pairwise_align`` defaults,
and records, for every seed, what the transport plan says about the rigid
transform:

* the weighted cross-covariance of the two centred point clouds under the
  plan, its singular values, and the sign of the determinant of the
  unconstrained Procrustes solution (det -1 = the plan is a mirror map);
* the best proper rotation (SO(2), determinant-corrected SVD) taking the
  target section onto the source section, both in their own raw crop frames,
  so the angle is a property of the pair alone and the chain is composed
  later by ``robust_paste3_stack.py``;
* the plan-weighted centroids of both sections (microns).

Stack order is ``analysis_workflow.get_slice_sort_key`` on the crop files,
the order the sections' ``z_level`` encodes. Pair ``p`` is (section p,
section p + 1) in that order.

``--init proximity`` starts the optimiser from a spatial-proximity plan
instead of the uniform plan (Sinkhorn-balanced Gaussian kernel on the centred
raw coordinates, bandwidth ``--prox-sigma-um``). It encodes only the prior
the rotation rule already assumes (the mount angle is near the correct one);
it reads no expression and no region labels.

Usage (one array task per pair; see run_robust_paste3_fits.sh):
    PYTHONPATH=src:scripts .venv/bin/python scripts/atlas/robust_paste3_fit.py \\
        --brain queen --pair 0 --seeds 0-19,100-119
"""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import scanpy as sc
import torch

from bimp_st.paths import REPO, RESULTS
from bimp_st.robust_align import PX_UM, align_settings, parse_seeds, procrustes

SUBSAMPLE = {b: align_settings(b)["subsample"] for b in ("queen", "worker")}
OUT_DIR = RESULTS / "registration_robust" / "fits"


def crop_dir(brain: str) -> Path:
    return REPO / "pipelines" / "wholebrain" / brain / "data"


def sort_key(path: Path) -> tuple:
    """Copy of analysis_workflow.get_slice_sort_key (that module imports the
    whole pipeline, typer app and plotting stack included)."""
    m = re.search(r"_(2_)?(\d)([A-D])(?:_clustered)?$", path.stem)
    if not m:
        raise ValueError(f"cannot parse crop suffix from {path.stem!r}")
    return (1 if m.group(1) else 0, int(m.group(2)), "ABCD".index(m.group(3)))


def section_files(brain: str) -> list[Path]:
    files = [
        f
        for f in crop_dir(brain).glob("output-*.h5ad")
        if "_clustered" not in f.name and "_aligned" not in f.name
    ]
    return sorted(files, key=sort_key)


def load_section(path: Path):
    """The align rule's preprocessing: um -> px minus crop origin, QC,
    CP10k, log1p. Returns the AnnData and the crop origin (px)."""
    a = sc.read_h5ad(path)
    crop_min = (
        np.array(a.uns["crop_coords"]["min"], dtype=float)
        if "crop_coords" in a.uns
        else np.zeros(2)
    )
    a.uns = {}
    a.obsm["spatial"] = np.asarray(a.obsm["spatial"], dtype=float) / PX_UM - crop_min
    sc.pp.filter_cells(a, min_genes=10)
    sc.pp.filter_genes(a, min_cells=3)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a, crop_min


def proximity_plan(xa, xb, sigma_px, n_iter=200):
    """Balanced Gaussian-kernel plan between two centred point clouds."""
    xa_t = torch.as_tensor(xa, dtype=torch.float64)
    xb_t = torch.as_tensor(xb, dtype=torch.float64)
    logk = -(torch.cdist(xa_t, xb_t) ** 2) / (2.0 * sigma_px**2)
    na, nb = len(xa), len(xb)
    loga, logb = -np.log(na), -np.log(nb)
    f = torch.zeros(na, dtype=torch.float64)
    g = torch.zeros(nb, dtype=torch.float64)
    for _ in range(n_iter):  # log-domain Sinkhorn
        f = loga - torch.logsumexp(logk + g[None, :], dim=1)
        g = logb - torch.logsumexp(logk + f[:, None], dim=0)
    return torch.exp(logk + f[:, None] + g[None, :]).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--brain", choices=sorted(SUBSAMPLE), required=True)
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--seeds", default="0-19,100-119")
    ap.add_argument("--init", choices=["uniform", "proximity"], default="uniform")
    ap.add_argument("--prox-sigma-um", type=float, default=100.0)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    from paste3.paste import pairwise_align

    files = section_files(args.brain)
    src_f, tgt_f = files[args.pair], files[args.pair + 1]
    n_sub = SUBSAMPLE[args.brain]
    A, cmin_a = load_section(src_f)
    B, cmin_b = load_section(tgt_f)
    print(args.brain, args.pair, src_f.stem, "->", tgt_f.stem, flush=True)
    # all-cell centroids (um): the noise-free limit of the subsample centroid
    full_c = [
        (PX_UM * (np.asarray(x.obsm["spatial"]).mean(0) + cm)).tolist()
        for x, cm in ((A, cmin_a), (B, cmin_b))
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.brain}_{args.pair:02d}_{args.init}"
    out_rows = args.out_dir / f"{tag}.jsonl"
    out_idx = args.out_dir / f"{tag}_subsample_cells.npz"
    idx = {}
    with open(out_rows, "w") as fh:
        for seed in parse_seeds(args.seeds):
            a, b = A.copy(), B.copy()
            sc.pp.subsample(a, n_obs=n_sub, random_state=seed)
            sc.pp.subsample(b, n_obs=n_sub, random_state=seed)
            idx[f"src_s{seed}"] = a.obs_names.to_numpy(dtype=str)
            idx[f"tgt_s{seed}"] = b.obs_names.to_numpy(dtype=str)
            xs = np.asarray(a.obsm["spatial"], dtype=float)
            xt = np.asarray(b.obsm["spatial"], dtype=float)
            kw = {}
            if args.init == "proximity":
                plan0 = proximity_plan(
                    xs - xs.mean(0), xt - xt.mean(0), args.prox_sigma_um / PX_UM
                )
                kw["pi_init"] = plan0
            t0 = time.time()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                pi, _ = pairwise_align(a, b, use_gpu=False, **kw)
            wall = time.time() - t0
            pi = pi.detach().cpu().double().numpy() if hasattr(pi, "detach") else pi
            pi = np.asarray(pi, dtype=float)
            q, det, s, cs, ct = procrustes(pi, xs, xt)
            phi = float(np.degrees(np.arctan2(q[1, 0], q[0, 0])))
            row = {
                "brain": args.brain,
                "pair": args.pair,
                "src": src_f.stem,
                "tgt": tgt_f.stem,
                "init": args.init,
                "n": n_sub,
                "seed": seed,
                "det_unconstrained": det,
                "proper": det > 0,
                "phi_proper_deg": phi,
                "sv": s.tolist(),
                "src_centroid_um": (PX_UM * (cs + cmin_a)).tolist(),
                "tgt_centroid_um": (PX_UM * (ct + cmin_b)).tolist(),
                "src_full_centroid_um": full_c[0],
                "tgt_full_centroid_um": full_c[1],
                "src_n_cells": int(A.n_obs),
                "tgt_n_cells": int(B.n_obs),
                "plan_mass": float(pi.sum()),
                "numItermax_warnings": sum("numItermax" in str(x.message) for x in w),
                "wall_s": wall,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(
                f"seed {seed:3d} det {det:+.0f} phi {phi:8.2f} ({wall:.0f}s)",
                flush=True,
            )
    np.savez_compressed(out_idx, **idx)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()

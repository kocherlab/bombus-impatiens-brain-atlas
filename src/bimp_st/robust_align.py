"""Seed-consensus rigid alignment of serial sections from PASTE3 transport plans.

PASTE3 is fitted on a random subsample of cells from each of two adjacent
sections, and the rigid transform that carries one section onto the other is
read off the transport plan. One fit depends on which cells the subsample
happened to contain, and the Gromov-Wasserstein term cannot tell a section from
its mirror image, so a single fit sometimes returns a reflection. The transform
used here is therefore a consensus over independent subsample seeds:

1. A plan whose unconstrained Procrustes solution has determinant -1 maps the
   section onto its mirror image. It carries no information about the mount
   angle and is rejected, not corrected.
2. For each adjacent pair the relative rotation is the circular median of the
   proper-rotation angles over the base seeds. If fewer than ``MIN_PROPER``
   base seeds are proper, extension seeds are added in order until there are
   ``MIN_PROPER`` or they run out. With fewer than ``MIN_PROPER`` in all, the
   pair gets no rotation (translation only) and is flagged ``no_consensus``.
3. Each section is centred on the centroid of all its cells, the noise-free
   limit of the plan-weighted subsample centroid, which is the only
   translation the plan sets.
4. Relative angles are composed along the stack (section 0 keeps its mount
   angle) and the rotation range rule (``|theta| <= max_rot``, or 70-110
   degrees where the brain allows a 90-degree mount) is applied to the
   absolute angle; outside it the section keeps its mount angle.

The transform is fitted on the subsample and applied to every cell:
``aligned = (raw - centroid) @ R(theta).T``.

Reproducibility is measured per section by repeating the whole procedure on a
disjoint seed set (``replicate_deviation``) and per pair by the spread of the
proper seeds' angles around the consensus.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PX_UM = 0.2125  # Xenium pixel size; fits are in pixel units
MIN_PROPER = 3
BASE_SEEDS = tuple(range(0, 10))
EXT_SEEDS = tuple(range(100, 110))
REPLICATE_SEEDS = tuple(range(10, 20))
REPLICATE_EXT_SEEDS = tuple(range(110, 120))


def align_settings(brain: str) -> dict:
    """Fit size and rotation rule of a brain, read from the ``align_args`` of
    ``pipelines/wholebrain/<brain>/config.yaml`` (the flags the ``align`` rule
    runs with), so the stand-alone fit and stack scripts cannot drift from it."""
    import shlex

    import yaml

    from bimp_st.paths import REPO

    cfg = yaml.safe_load(
        (REPO / "pipelines" / "wholebrain" / brain / "config.yaml").read_text()
    )
    argv = shlex.split(cfg["align_args"])

    def value(flag, default):
        return type(default)(argv[argv.index(flag) + 1]) if flag in argv else default

    return {
        "subsample": value("--subsample", 3000),
        "max_rotation": value("--max-rotation", 20.0),
        "allow_90": "--allow-90-rotation" in argv,
    }


def parse_seeds(spec: str) -> list[int]:
    """``"0-9,100-109"`` -> ``[0, ..., 9, 100, ..., 109]``."""
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def wrap(deg):
    """Wrap angles to [-180, 180)."""
    return (np.asarray(deg, dtype=float) + 180.0) % 360.0 - 180.0


def circ_median(deg) -> float:
    """Sample point minimising the summed absolute angular deviation."""
    a = np.asarray(deg, dtype=float)
    cost = np.abs(wrap(a[:, None] - a[None, :])).sum(1)
    return float(a[int(np.argmin(cost))])


def rule_ok(theta: float, max_rot: float, allow_90: bool) -> bool:
    """Rotation range rule applied to an absolute section angle."""
    t = abs(theta)
    return t <= max_rot or (allow_90 and 70.0 <= t <= 110.0)


def procrustes(pi, xs, xt):
    """Rigid fit of target ``xt`` onto source ``xs`` under plan ``pi``.

    ``pi`` has source cells in rows. Returns the proper rotation ``q``
    (``aligned_target = (xt - ct) @ q.T``), the determinant of the
    unconstrained solution (-1 = mirror map), the singular values and the two
    plan-weighted centroids.
    """
    ws, wt = pi.sum(1), pi.sum(0)
    cs, ct = ws @ xs, wt @ xt
    sigma = (xs - cs).T @ pi @ (xt - ct)  # sum_ij pi_ij x_i y_j^T
    u, s, vt = np.linalg.svd(sigma)
    det = float(np.linalg.det(u @ vt))
    q = u @ np.diag([1.0, np.sign(det)]) @ vt
    return q, det, s, cs, ct


def fit_pair(src, tgt, n_sub: int, seeds, *, use_gpu: bool = False) -> list[dict]:
    """PASTE3 fits of one adjacent pair, one per subsample seed.

    ``src`` and ``tgt`` are preprocessed AnnData (log-normalised, spatial in
    pixels). Each seed draws ``n_sub`` cells from each section
    (``sc.pp.subsample``, ``random_state=seed``) and fits ``pairwise_align``
    with its defaults. One row per seed: determinant of the unconstrained
    Procrustes solution, ``proper`` (det > 0) and the proper rotation angle in
    degrees of the target onto the source.
    """
    import scanpy as sc
    from paste3.paste import pairwise_align

    rows = []
    for seed in seeds:
        a = (
            sc.pp.subsample(src, n_obs=n_sub, random_state=seed, copy=True)
            if (src.n_obs > n_sub)
            else src
        )
        b = (
            sc.pp.subsample(tgt, n_obs=n_sub, random_state=seed, copy=True)
            if (tgt.n_obs > n_sub)
            else tgt
        )
        xs = np.asarray(a.obsm["spatial"], dtype=float)
        xt = np.asarray(b.obsm["spatial"], dtype=float)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pi, _ = pairwise_align(a, b, use_gpu=use_gpu)
        pi = pi.detach().cpu().double().numpy() if hasattr(pi, "detach") else pi
        q, det, s, _, _ = procrustes(np.asarray(pi, dtype=float), xs, xt)
        rows.append(
            {
                "seed": int(seed),
                "det_unconstrained": det,
                "proper": det > 0,
                "phi_proper_deg": float(np.degrees(np.arctan2(q[1, 0], q[0, 0]))),
                "sv": s.tolist(),
                "numItermax_warnings": sum("numItermax" in str(x.message) for x in w),
            }
        )
    return rows


def fit_pair_adaptive(
    src, tgt, n_sub: int, base, ext, *, min_proper: int = MIN_PROPER
) -> list[dict]:
    """Fits of the base seeds, plus extension seeds one at a time only while
    fewer than ``min_proper`` plans are proper (the seeds :func:`consensus`
    would use; later extension seeds are never read)."""
    rows = fit_pair(src, tgt, n_sub, base)
    n_proper = sum(r["proper"] for r in rows)
    for seed in ext:
        if n_proper >= min_proper:
            break
        row = fit_pair(src, tgt, n_sub, [seed])[0]
        rows.append(row)
        n_proper += row["proper"]
    return rows


def consensus(gp: pd.DataFrame, base, ext, min_proper: int = MIN_PROPER) -> dict:
    """Consensus relative angle of one pair from its per-seed rows ``gp``."""
    by_seed = gp.set_index("seed")
    missing = [s for s in base if s not in by_seed.index]
    if missing:
        raise ValueError(f"seeds {missing} not fitted")
    used = [s for s in base if by_seed.loc[s, "proper"]]
    n_base = len(used)
    for s in ext:
        if len(used) >= min_proper:
            break
        if s in by_seed.index and by_seed.loc[s, "proper"]:
            used.append(s)
    out: dict = {"n_proper_base": n_base, "n_base": len(base), "seeds_used": used}
    if len(used) < min_proper:
        out.update(phi_deg=np.nan, phi_mad_deg=np.nan, phi_maxdev_deg=np.nan)
        out["no_consensus"] = True
        return out
    phis = by_seed.loc[used, "phi_proper_deg"].to_numpy(float)
    med = circ_median(phis)
    dev = np.abs(wrap(phis - med))
    out.update(
        phi_deg=med,
        phi_mad_deg=float(np.median(dev)),
        phi_maxdev_deg=float(dev.max()),
        no_consensus=False,
    )
    return out


def chain(phis, max_rot: float, allow_90: bool):
    """Compose relative angles along the stack and apply the range rule.

    Returns ``(theta, kept)``: the absolute angle of every section (section 0
    is 0) and whether each pair's rotation was kept.
    """
    theta = [0.0]
    kept = []
    for phi in phis:
        cand = float(wrap(theta[-1] + phi)) if np.isfinite(phi) else np.nan
        ok = bool(np.isfinite(cand) and rule_ok(cand, max_rot, allow_90))
        kept.append(ok)
        theta.append(cand if ok else 0.0)
    return theta, kept


def stack_angles(
    fits: pd.DataFrame, n_pairs: int, base, ext, max_rot: float, allow_90: bool
):
    """Absolute section angles and the per-pair consensus rows of one stack.

    ``fits`` holds the per-seed rows of every pair (columns ``pair`` and those
    of :func:`fit_pair`).
    """
    cons = [consensus(fits[fits.pair == p], base, ext) for p in range(n_pairs)]
    theta, kept = chain([c["phi_deg"] for c in cons], max_rot, allow_90)
    for p, (c, k) in enumerate(zip(cons, kept, strict=True)):
        c["pair"] = p
        c["theta_tgt_deg"] = theta[p + 1]
        c["rotation_kept"] = k
    return theta, cons


def replicate_deviation(theta_a, theta_b) -> np.ndarray:
    """Per-section absolute angle difference (degrees) between two stacks."""
    return np.abs(wrap(np.asarray(theta_a, float) - np.asarray(theta_b, float)))


def apply_transform(raw_px: np.ndarray, centroid_px, theta_deg: float) -> np.ndarray:
    """``(raw - centroid) @ R(theta).T`` for one section (all cells)."""
    t = np.radians(theta_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (np.asarray(raw_px, float) - np.asarray(centroid_px, float)) @ rot.T


def aligned_frame_key(path) -> str:
    """Identity of an object's aligned frame: md5 of ``obsm['spatial_aligned']``
    plus its ``alignment_method`` attribute. Anything placed in that frame by
    hand (a figure's selection box) or cached from it records this key, so a
    promoted alignment invalidates it."""
    import hashlib

    import h5py

    with h5py.File(path, "r") as f:
        xy = np.ascontiguousarray(f["obsm"]["spatial_aligned"][:])
        method = str(f.attrs.get("alignment_method", ""))
    h = hashlib.md5(xy.tobytes())
    h.update(method.encode())
    return h.hexdigest()

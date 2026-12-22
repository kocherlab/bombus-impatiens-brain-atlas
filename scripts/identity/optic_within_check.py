#!/usr/bin/env python
"""Independent re-derivation: do optic subcluster markers separate the neuropils?

WHY THIS EXISTS. ``reframe_optic_noncircular.py`` showed that reference-defined
optic markers do NOT separate optic anatomy from Kenyon anatomy -- the contrast
is dominated by Kenyon somata being dense and high-count, so the AUROC runs
below 0.5. That leaves open the question this script answers: does the panel
carry optic identity information at all, when the comparison stays INSIDE the
optic lobe and no Kenyon tissue enters?

DESIGN. The snRNA optic atlas has no regional annotation, so "lamina markers"
cannot be defined from it. Instead markers are defined per optic SUBCLUSTER
(one-vs-rest inside the reference, no spatial data involved), and we ask whether
those subcluster scores separate the hand-drawn neuropils in tissue.

    markers      one-vs-rest AUROC within the OL reference, top N per subcluster
    score        mean expression of a subcluster's markers, per spatial cell
    contrast     medulla vs lobula
    null         1,000 abundance-matched random gene sets, same size
    reporting    per brain, and BH across all subclusters tested

NOT CIRCULAR: no Tangram column is read, and no marker is chosen using the
spatial data or the anatomy labels. The separate ORACLE ceiling -- markers
picked FOR their spatial discriminative ability -- is deliberately not
reproduced here; it is circular by construction and is a ceiling, not evidence.

    PYTHONPATH=src .venv/bin/python scripts/identity/optic_within_check.py
"""

from __future__ import annotations

import faulthandler
import os
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

faulthandler.enable()
warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from bimp_st import paths as _paths  # noqa: E402
from bimp_st.paths import CANONICAL_TANGRAM_TAG, SPATIAL_COMBINED  # noqa: E402

# The arrays cached by scripts/regions/region_prediction_foldwise_leiden.py from
# SPATIAL_COMBINED (X one normalize-total + log1p pass). The older
# reframe/foldwise_leiden/prepared.npz held the legacy combined X (three passes).
CACHE = (
    REPO
    / "results"
    / "reframe"
    / "foldwise_leiden_v2"
    / f"prepared_{CANONICAL_TANGRAM_TAG}.npz"
)
SN_OL = _paths.SN_OL
REFRAME = Path(os.environ.get("BIMP_REFRAME_OUT", REPO / "results" / "reframe"))
OUT = REFRAME / "optic_within_check"
OUT.mkdir(parents=True, exist_ok=True)

N_MARKERS = 10
N_NULL = 1000
MIN_REF_AUROC = 0.70


def main() -> None:
    if not CACHE.exists():
        raise SystemExit(
            f"missing {CACHE}; run regions/region_prediction_foldwise_leiden.py first"
        )
    z = np.load(CACHE, allow_pickle=True)
    # The cache holds every cell; `keep` marks the cells in exactly one fitted
    # region, the rows `y` labels.
    keep = z["keep"].astype(bool)
    X = z["Xexpr"][keep]                # cells in one region x 101, log-normalised
    y_reg = z["y"].astype(str)
    groups = z["groups"][keep].astype(str)
    if len(y_reg) != X.shape[0]:
        raise SystemExit(f"cache rows {X.shape[0]} != labelled cells {len(y_reg)}")
    print(f"spatial: {X.shape}, regions {sorted(set(y_reg))}", flush=True)

    # brain from the capture date embedded in slice_name (queen 2025-12, worker
    # 2026-01); verified against the known 30/35 section split below.
    brain = np.where(pd.Series(groups).str.contains("__202512").values,
                     "queen", "worker")
    nq = len(set(groups[brain == "queen"]))
    nw = len(set(groups[brain == "worker"]))
    print(f"sections: queen {nq}, worker {nw}", flush=True)
    if (nq, nw) != (30, 35):
        raise SystemExit(f"brain split {nq}/{nw} != expected 30/35; "
                         "the slice_name date heuristic is wrong")

    import h5py
    from anndata.io import read_elem
    H5 = SPATIAL_COMBINED
    with h5py.File(H5, "r") as h:
        spatial_genes = np.asarray(read_elem(h["var"]).index).astype(str)
    print(f"spatial genes: {len(spatial_genes)}", flush=True)

    print(f"loading {SN_OL.name} ...", flush=True)
    ref = ad.read_h5ad(SN_OL)
    sub_col = next((c for c in ("leiden", "subcluster", "cell_type",
                                "major_cell_type")
                    if c in ref.obs.columns), None)
    print("  reference obs cols:", list(ref.obs.columns)[:12], flush=True)
    print("  using subcluster column:", sub_col, flush=True)


    # The reference is in BIMP_v4.3 IDs and the panel in NP3.1, so markers must
    # be selected THROUGH the bridge and, critically, only from genes the panel
    # actually carries. Ranking over all 10,481 reference genes picks markers
    # that are not on the panel at all, which is why the first pass found none.
    bridge = pd.read_csv(_paths.PANEL_CROSSWALK)
    np31_of_v43 = dict(zip(bridge["v43_id"], bridge["np31_id"], strict=False))
    panel_np31 = {g.split("|")[0]: i for i, g in enumerate(spatial_genes)}
    ref_idx, spat_col = [], []
    for j, g in enumerate(map(str, ref.var_names)):
        n31 = np31_of_v43.get(g)
        if n31 is not None and n31 in panel_np31:
            ref_idx.append(j)
            spat_col.append(panel_np31[n31])
    ref_idx = np.array(ref_idx)
    spat_col = np.array(spat_col)
    print(f"  bridged reference<->panel genes: {len(ref_idx)}", flush=True)
    if len(ref_idx) < 20:
        raise SystemExit("gene bridge failed")

    labels = ref.obs[sub_col].astype(str).values
    keep = pd.Series(labels).value_counts()
    keep = [k for k, v in keep.items() if v >= 50]
    print(f"  {len(keep)} subclusters with >=50 nuclei", flush=True)

    E = ref.X
    E = np.asarray(E.todense() if hasattr(E, "todense") else E, dtype=np.float32)
    print(f"  reference matrix {E.shape}", flush=True)

    rows = []
    med = y_reg == "Medulla"
    lob = y_reg == "Lobula"
    mask = med | lob
    yy = med[mask].astype(int)
    print(f"\nmedulla vs lobula: {med.sum():,} vs {lob.sum():,} cells", flush=True)

    rng = np.random.default_rng(0)
    abundance = X.mean(0)

    for sc_name in keep:
        pos = labels == sc_name
        if pos.sum() < 50:
            continue
        with threadpool_limits(8):
            auc = np.array([roc_auc_score(pos.astype(int), E[:, j])
                            for j in ref_idx])
        order = np.argsort(-auc)[:N_MARKERS]
        if auc[order].max() < MIN_REF_AUROC:
            continue
        cols = list(dict.fromkeys(spat_col[order].tolist()))
        if len(cols) < 3:
            continue
        s = X[:, cols].mean(1)
        obs = roc_auc_score(yy, s[mask])
        tgt = abundance[cols].mean()
        pool = np.argsort(np.abs(abundance - tgt))[:max(30, 3 * len(cols))]
        nulls = np.empty(N_NULL)
        with threadpool_limits(8):
            for i in range(N_NULL):
                c = rng.choice(pool, size=len(cols), replace=False)
                nulls[i] = roc_auc_score(yy, X[:, c].mean(1)[mask])
        p = (np.sum(nulls >= obs) + 1) / (N_NULL + 1)
        aq = roc_auc_score(yy[brain[mask] == "queen"],
                           s[mask][brain[mask] == "queen"])
        aw = roc_auc_score(yy[brain[mask] == "worker"],
                           s[mask][brain[mask] == "worker"])
        rows.append(dict(subcluster=sc_name, n_markers=len(cols),
                         ref_auroc_max=float(auc[order].max()),
                         auroc=float(obs), null_mean=float(nulls.mean()),
                         increment=float(obs - nulls.mean()), p=float(p),
                         auroc_queen=float(aq), auroc_worker=float(aw),
                         concordant=bool((aq > 0.5) == (aw > 0.5))))
        print(f"  {sc_name:14} AUROC {obs:.3f} null {nulls.mean():.3f} "
              f"inc {obs-nulls.mean():+.3f} p={p:.4f} "
              f"q/w {aq:.3f}/{aw:.3f}", flush=True)

    df = pd.DataFrame(rows).sort_values("p")
    if len(df):
        m = len(df)
        df["bh_thr"] = (np.arange(1, m + 1) / m) * 0.05
        df["bh_pass"] = df["p"].values <= df["bh_thr"].values
    df.to_csv(OUT / "medulla_vs_lobula.csv", index=False)
    print(f"\n{int(df['bh_pass'].sum()) if len(df) else 0} of {len(df)} "
          f"subclusters survive BH q=0.05")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()


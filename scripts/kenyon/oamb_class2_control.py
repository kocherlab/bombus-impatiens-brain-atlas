"""Is the Oamb gradient of the Large-type compartment Class II proximity?

Uses ``kc_subtypes_data._subzone_data()`` (the cache the ``fig:kc_subtypes``
Oamb panels read) and
adds each Large-type (kc_nc) cell's distance to the nearest Class II (kc_oc only)
cell of the same section. Reports the Spearman correlation of the distance to the
core with the distance to Class II, the Oamb rank correlation with core distance
within strata of Class II distance, a logistic model of Oamb detection on both
(standardised log10) distances, and in how many sections the Oamb rank correlation
with core distance stays positive after excluding cells within 30 / 60 um of Class II.

    PYTHONPATH=src:scripts .venv/bin/python scripts/kenyon/oamb_class2_control.py

Writes oamb_summary.json and oamb_stratified.csv to results/handoff/explain_1121/.
Deterministic (lbfgs logistic fit under one BLAS thread).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from kenyon import kc_subtypes_data as K
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from bimp_st.paths import REPO

SEED = 42
OUT = REPO / "results/handoff/explain_1121"
OUT.mkdir(parents=True, exist_ok=True)
CLASS2_EXCLUDE_UM = 60  # the exclusion margin quoted in the text
MARGINS_UM = (30, CLASS2_EXCLUDE_UM)
d = K._subzone_data()
n = len(d["brain"])
oc_only = d["oc"] & ~d["ic"] & ~d["nc"]
have = np.isfinite(d["xy"][:, 0])
d_oc = np.full(n, np.nan)
for sl in np.unique(d["sl"]):
    m = d["sl"] == sl
    a_, n_ = m & oc_only & have, m & d["nc"] & have
    if a_.any() and n_.any():
        d_oc[n_] = cKDTree(d["xy"][a_]).query(d["xy"][n_])[0]
use = d["nc"] & np.isfinite(d["dist"]) & np.isfinite(d_oc)
oamb = d["det"]["Oamb"]
S = {"n_large": int(use.sum()), "class2_exclude_um": CLASS2_EXCLUDE_UM}
for b in ("queen", "worker"):
    u = use & (d["brain"] == b)
    S[f"rho_dcore_doc_{b}"] = float(spearmanr(d["dist"][u], d_oc[u]).statistic)
    S[f"rho_oamb_dcore_{b}"] = float(spearmanr(d["dist"][u], oamb[u]).statistic)
    S[f"rho_oamb_doc_{b}"] = float(spearmanr(d_oc[u], oamb[u]).statistic)
    X = np.column_stack(
        [np.log10(np.clip(d["dist"][u], 3, None)), np.log10(np.clip(d_oc[u], 3, None))]
    )
    Xz = (X - X.mean(0)) / X.std(0)
    with threadpool_limits(1):
        lr = LogisticRegression(C=1e6, max_iter=1000, random_state=SEED).fit(
            Xz, oamb[u]
        )
    S[f"logit_beta_dcore_{b}"] = float(lr.coef_[0][0])
    S[f"logit_beta_doc_{b}"] = float(lr.coef_[0][1])
    # rank correlation within Class II distance strata
    for lo, hi in ((0, 30), (30, 60), (60, 120), (120, np.inf)):
        s = u & (d_oc >= lo) & (d_oc < hi)
        if s.sum() > 200:
            S[f"rho_oamb_dcore_{b}_doc{lo}-{hi}"] = float(
                spearmanr(d["dist"][s], oamb[s]).statistic
            )
            S[f"n_{b}_doc{lo}-{hi}"] = int(s.sum())
# binned table: Oamb % by core-distance bin within Class II distance strata
cb = [0, 10, 20, 30, 60, 120, np.inf]
ob = [0, 30, 60, 120, np.inf]
rows = []
for b in ("queen", "worker"):
    u = use & (d["brain"] == b)
    for i in range(len(ob) - 1):
        for j in range(len(cb) - 1):
            s = (
                u
                & (d_oc >= ob[i])
                & (d_oc < ob[i + 1])
                & (d["dist"] >= cb[j])
                & (d["dist"] < cb[j + 1])
            )
            rows.append(
                dict(
                    brain=b,
                    doc_lo=ob[i],
                    doc_hi=ob[i + 1],
                    dcore_lo=cb[j],
                    dcore_hi=cb[j + 1],
                    n=int(s.sum()),
                    pct_oamb=100 * oamb[s].mean() if s.sum() else np.nan,
                )
            )
T = pd.DataFrame(rows)
T.to_csv(OUT / "oamb_stratified.csv", index=False)
print(
    T.pivot_table(index=["brain", "doc_lo"], columns="dcore_lo", values="pct_oamb")
    .round(1)
    .to_string()
)
print(
    T.pivot_table(index=["brain", "doc_lo"], columns="dcore_lo", values="n").to_string()
)
# per-section sign of rho(Oamb, d_core) after excluding cells < 60 um from Class II
for margin in MARGINS_UM:
    for b in ("queen", "worker"):
        sg = []
        for sl in np.unique(d["sl"][d["brain"] == b]):
            s = use & (d["sl"] == sl) & (d_oc >= margin)
            if s.sum() >= 150 and len(np.unique(oamb[s])) > 1:
                sg.append(spearmanr(d["dist"][s], oamb[s]).statistic)
        sg = np.array(sg)
        S[f"sections_pos_excl{margin}_{b}"] = f"{int((sg > 0).sum())}/{len(sg)}"
(OUT / "oamb_summary.json").write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))

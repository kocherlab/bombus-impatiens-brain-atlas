"""Optic-lobe library depth and prevalence tilt (fig:neuropeptide_landscape caption).

The caption argues that Tk's queen-up prevalence in the optic-lobe snRNA-seq
dissection runs against a technical gradient: the queen library is shallower,
the library-wide prevalence tilt leans worker-up, and Tk's queen-minus-worker
prevalence difference sits far in the queen tail of the per-gene distribution.
No pipeline output holds these numbers; this script computes them.

Definitions (all on data/sn/BIMP_atlas_qw_OpticLobe.h5ad, all nuclei of the
optic-lobe dissection, caste from obs['caste']):
  median_umi[caste]       median obs['total_counts']
  prevalence              % of a caste's nuclei with a raw count > 0
                          (raw counts from .raw.X if present, else .X)
  diff_pp                 queen prevalence - worker prevalence, per gene
  pct_genes_queen_higher  % of genes with diff_pp > 0, over every gene detected
                          in at least one nucleus (variants over all genes /
                          genes detected in both castes are also written)
  tk_*                    Tk = BIMP_v4.3_009257
  tk_percentile           % of detected genes with diff_pp below Tk's

Outputs: results/handoff/sweep_si_ol_prevalence/summary.json
         results/handoff/sweep_si_ol_prevalence/per_gene_prevalence.csv

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/neuropeptides/sweep_si_ol_prevalence.py
"""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

OL = "data/sn/BIMP_atlas_qw_OpticLobe.h5ad"
TK = "BIMP_v4.3_009257"
OUT = Path("results/handoff/sweep_si_ol_prevalence")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = ad.read_h5ad(OL, backed="r")
    caste = a.obs["caste"].astype(str).str.lower().values
    var = list(a.raw.var_names) if a.raw is not None else list(a.var_names)
    X = a.raw.X if a.raw is not None else a.X
    X = sp.csr_matrix(X[:] if not sp.issparse(X) else X)
    B = X > 0
    prev = {}
    for c in ("queen", "worker"):
        m = caste == c
        prev[c] = 100 * np.asarray(B[np.where(m)[0]].mean(axis=0)).ravel()
    d = pd.DataFrame(
        {"gene": var, "prev_queen": prev["queen"], "prev_worker": prev["worker"]}
    )
    d["diff_pp"] = d.prev_queen - d.prev_worker
    d.to_csv(OUT / "per_gene_prevalence.csv", index=False)
    tk = d.set_index("gene").loc[TK]
    det = d[(d.prev_queen + d.prev_worker) > 0]
    both = d[(d.prev_queen > 0) & (d.prev_worker > 0)]
    s = {
        "n_nuclei": {c: int((caste == c).sum()) for c in ("queen", "worker")},
        "median_umi": {c: float(np.median(a.obs["total_counts"].values[caste == c]))
                       for c in ("queen", "worker")},
        "n_genes_detected": int(len(det)),
        "pct_genes_queen_higher": 100 * float((det.diff_pp > 0).mean()),
        "pct_genes_queen_higher_allgenes": 100 * float((d.diff_pp > 0).mean()),
        "pct_genes_queen_higher_bothcastes": 100 * float((both.diff_pp > 0).mean()),
        "tk_pct": {"queen": float(tk.prev_queen), "worker": float(tk.prev_worker)},
        "tk_diff_pp": float(tk.diff_pp),
        "tk_percentile": 100 * float((det.diff_pp < tk.diff_pp).mean()),
        "tk_percentile_allgenes": 100 * float((d.diff_pp < tk.diff_pp).mean()),
        "tk_percentile_bothcastes": 100 * float((both.diff_pp < tk.diff_pp).mean()),
    }
    (OUT / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()


"""Cluster-vote label tables for one Tangram run (canonical-17 vocabulary).

    PYTHONPATH=src:scripts .venv/bin/python scripts/identity/canonical_vote_tables.py \
        --tangram <results/tangram/..._tangram.h5ad> --out <new dir>

Reads only ``obs`` of the Tangram output (``leiden`` and ``tangram_cell_type``
come from the run) and applies the expression-only
``cluster_labels.hierarchical_vote``: a fine label at purity >= 0.5 or with
a 1.5x lead over the runner-up, else the pooled group, else Mixed; Kenyon
subtypes are capped to the pooled name. Writes, into a directory that must not
exist yet:

- ``cell_labels.parquet``: one row per cell keyed by ``(slice_name, cell_id)``
  (never by position or ``obs_names``, which repeat across slices), with the
  cluster id, the per-cell Tangram label, its canonical-17 and pooled names,
  and the cluster vote and its pooled name;
- ``cluster_vote.csv``: the per-cluster decision table with the reason for
  each call;
- ``vote_shares.csv``: cells per vote label, overall and per brain;
- ``meta.json``: the input path and the vote parameters.

The Tangram path is an argument, never a hard-coded ``results/tangram`` path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bimp_st.cluster_labels import get_canonical, get_pooled, hierarchical_vote
from bimp_st.io import read_obs

KEY = ["slice_name", "cell_id"]
CLUSTER_COL = "leiden"
LABEL_COL = "tangram_cell_type"
MIN_PURITY = 0.5
LEAD_RATIO = 1.5


class _ObsOnly:
    """The two attributes ``hierarchical_vote`` reads from an AnnData."""

    def __init__(self, obs: pd.DataFrame):
        self.obs, self.n_obs = obs, len(obs)


def vote_tables(obs: pd.DataFrame):
    """(per-cell table, per-cluster table, shares) for one Tangram ``obs``."""
    missing = [c for c in KEY + [CLUSTER_COL, LABEL_COL] if c not in obs.columns]
    if missing:
        raise SystemExit(f"obs lacks {missing}")
    obs = obs.reset_index(drop=True)
    dup = obs.duplicated(KEY)
    if dup.any():
        raise SystemExit(f"{int(dup.sum())} duplicate (slice_name, cell_id) keys")

    shim = _ObsOnly(obs[[CLUSTER_COL, LABEL_COL]].copy())
    tab = hierarchical_vote(
        shim,
        cluster_col=CLUSTER_COL,
        label_col=LABEL_COL,
        min_purity=MIN_PURITY,
        lead_ratio=LEAD_RATIO,
        dst="cluster_vote",
    )
    vote = shim.obs["cluster_vote"].astype(object)
    per_cell = obs[KEY].copy()
    if "brain" in obs.columns:
        per_cell["brain"] = obs["brain"].astype(str).to_numpy()
    per_cell["leiden"] = obs[CLUSTER_COL].astype(str).to_numpy()
    lab = obs[LABEL_COL].astype(object)
    per_cell["tangram_cell_type"] = lab.to_numpy()
    canon = lab.map(lambda v: None if pd.isna(v) else get_canonical(v))
    per_cell["tangram_canonical17"] = canon.to_numpy()
    per_cell["tangram_pooled"] = canon.map(
        lambda v: None if v is None else get_pooled(v)
    ).to_numpy()
    per_cell["cluster_vote"] = vote.to_numpy()
    per_cell["cluster_vote_pooled"] = vote.map(
        lambda v: v if pd.isna(v) or v == "Mixed" else get_pooled(v)
    ).to_numpy()

    groups = [("all", per_cell)]
    if "brain" in per_cell.columns:
        groups += list(per_cell.groupby("brain", sort=True))
    rows = []
    for name, df in groups:
        vc = df["cluster_vote"].value_counts()
        for label, n in vc.items():
            rows.append(
                {
                    "brain": name,
                    "cluster_vote": label,
                    "n_cells": int(n),
                    "share": n / len(df),
                }
            )
    shares = pd.DataFrame(rows)
    return per_cell, tab.reset_index(), shares


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tangram", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f"{a.out} exists; label tables are never overwritten")
    obs = read_obs(a.tangram)
    per_cell, tab, shares = vote_tables(obs)
    a.out.mkdir(parents=True)
    per_cell.to_parquet(a.out / "cell_labels.parquet", index=False)
    tab.to_csv(a.out / "cluster_vote.csv", index=False)
    shares.to_csv(a.out / "vote_shares.csv", index=False)
    meta = {
        "tangram": str(a.tangram.resolve()),
        "cluster_col": CLUSTER_COL,
        "label_col": LABEL_COL,
        "vote": "hierarchical_vote",
        "min_purity": MIN_PURITY,
        "lead_ratio": LEAD_RATIO,
        "n_cells": int(len(per_cell)),
        "n_clusters": int(len(tab)),
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(shares[shares["brain"] == "all"].to_string(index=False))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

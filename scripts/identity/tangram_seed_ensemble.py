"""Seed ensemble of cluster-mode Tangram fits: mean cluster probabilities.

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/identity/tangram_seed_ensemble.py \
        --pattern 'results/tangram/combined_clustered_canon2_sq_s{seed}_tangram.h5ad' \
        --seeds 42-51 \
        --out results/tangram/combined_clustered_canon2_sq_ens10_tangram.h5ad

Each member is a ``tangram_mapping.py train`` output: its ``obsm['tangram_ct_pred']``
is the cells x clusters mapping probability, normalized per cell. The ensemble
averages those matrices over the seeds (columns matched by cluster name, rows by
cell; every member must hold the same cells and pass its column-identity gate),
takes each cell's argmax cluster, and recomputes the label-QC columns. The output
is the first seed's object with ``obsm['tangram_ct_pred']`` and the
``tangram_*`` obs columns replaced, so ``canonical_vote_tables.py`` and
``paths.load_tangram`` read it like a single run. Its ``X`` is the members' Tangram
input (``uns['tangram_spatial_input']``), not an expression matrix: readers take
expression from ``bimp_st.normalize.expression_matrix`` (CP10k of
``layers['counts']``). Its imputed expression is not ensembled: gene imputation
belongs to the first seed's own ``_imputed.h5ad``.

The output path must not exist; nothing is overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bimp_st.normalize import NORM_KEY
from bimp_st.tangram_ensemble import compute_label_qc, mean_probabilities

QC_COLS = (
    "tangram_cell_type",
    "tangram_confidence",
    "tangram_top2",
    "tangram_margin",
    "tangram_entropy",
    "tangram_label_qc",
)
KEY = ["slice_name", "cell_id"]


def rebuild_tag_of(out: Path) -> str:
    """``combined_clustered_<tag>_tangram.h5ad`` -> ``<tag>``."""
    name = Path(out).name
    pre, suf = "combined_clustered_", "_tangram.h5ad"
    if not (name.startswith(pre) and name.endswith(suf)):
        raise SystemExit(f"cannot read a run tag from {name}; pass --rebuild-tag")
    return name[len(pre) : -len(suf)]


def parse_seeds(spec: str) -> list[int]:
    """``'42-51'`` -> 42..51; ``'42,43,47'`` -> those seeds."""
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate seeds in {spec!r}")
    return out


def read_member(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(``tangram_ct_pred``, key columns, column-identity verdict) of one run.

    Reads only ``obsm['tangram_ct_pred']``, the ``obs`` key columns and
    ``uns['column_identity_check']``, not the expression matrix.
    """
    import h5py
    from anndata.io import read_elem

    with h5py.File(path, "r") as f:
        pred = read_elem(f["obsm"]["tangram_ct_pred"])
        obs = f["obs"]
        keys = pd.DataFrame({c: read_elem(obs[c]) for c in KEY + ["leiden"]})
        names = np.asarray(read_elem(obs[obs.attrs["_index"]]))
        check = {}
        if "column_identity_check" in f["uns"]:
            check = dict(read_elem(f["uns"]["column_identity_check"]))
    pred.index = pd.Index(names)
    return pred, keys, check


def ensemble(paths: dict[int, Path]):
    """Mean probabilities over the members, after checking they are comparable."""
    frames, ref_keys = [], None
    for seed, path in paths.items():
        pred, keys, check = read_member(path)
        if not check or not bool(check.get("passed", False)):
            raise SystemExit(f"seed {seed}: column-identity gate not passed ({path})")
        if ref_keys is None:
            ref_keys = keys
        elif not keys.astype(str).equals(ref_keys.astype(str)):
            raise SystemExit(f"seed {seed}: cells differ from the first member")
        frames.append(pred)
        print(f"read seed {seed}: {pred.shape}")
    return mean_probabilities(frames)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pattern", required=True, help="path with a {seed} field")
    ap.add_argument("--seeds", default="42-51", help="e.g. 42-51 or 42,43,47")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--rebuild-tag",
        default="",
        help="uns['bimp_rebuild_tag'] (default: the tag in --out's file name)",
    )
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f"{a.out} exists; the ensemble object is never overwritten")
    seeds = parse_seeds(a.seeds)
    paths = {s: Path(a.pattern.format(seed=s)) for s in seeds}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing members: {missing}")

    mean = ensemble(paths)

    import scanpy as sc

    base = sc.read_h5ad(paths[seeds[0]])
    if not mean.index.equals(base.obs_names):
        raise SystemExit("ensemble cells do not match the base object")
    base.obsm["tangram_ct_pred"] = mean
    for col, vals in compute_label_qc(mean, ct_labels=list(mean.columns)).items():
        base.obs[col] = vals
    # The members' X is their Tangram input (uns['tangram_spatial_input']); a
    # carried-over uns['bimp_norm'] describes the input object's log1p X instead.
    base.uns.pop(NORM_KEY, None)
    base.uns["bimp_rebuild_tag"] = a.rebuild_tag or rebuild_tag_of(a.out)
    base.uns["tangram_ensemble"] = {
        "seeds": seeds,
        # file names only: an absolute path would leak the build checkout into
        # every copy of the object (the public deposit included)
        "members": [Path(p).name for p in paths.values()],
        "method": "mean of per-cell normalized cluster probabilities; argmax",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    base.write_h5ad(a.out)
    share = base.obs["tangram_cell_type"].value_counts(normalize=True).head(5)
    print(json.dumps({"out": str(a.out), "cells": int(base.n_obs)}))
    print(share.to_string())


if __name__ == "__main__":
    main()

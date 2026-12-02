"""Seed ensemble of cluster-level Tangram mappings, and the label QC columns.

One Tangram fit in cluster mode assigns each spatial cell a probability over
the reference clusters (``obsm['tangram_ct_pred']``: the mapping matrix
normalized per cell). Single-seed argmax labels move between seeds, so the
canonical labels are taken from the mean of those per-cell probabilities over
seeds; :func:`mean_probabilities` is that mean. Seeds' columns are matched by
cluster NAME, never by position: a fit orders its clusters by reference
frequency, so the column order differs between runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Thresholds of the categorical confidence flag stored with ``tangram_cell_type``.
LABEL_QC_TOP1_MIN = 0.30
LABEL_QC_MARGIN_MIN = 0.10


def normalize_rows(p) -> np.ndarray:
    """Rows scaled to sum to 1 (all-zero rows stay zero), float64."""
    a = np.asarray(p, dtype=np.float64)
    s = a.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return a / s


def mean_probabilities(frames) -> pd.DataFrame:
    """Mean per-cell cluster probability over seeds.

    ``frames`` is a sequence of cells x clusters DataFrames (one per seed).
    They must hold the same cells in the same order and the same cluster
    names; columns are reindexed to the sorted names before averaging. Each
    frame's rows are normalized to sum to 1 first (the normalization of the
    production ``tangram_ct_pred``), so every seed weighs the same, and the
    mean of normalized rows is itself normalized.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("no seeds to average")
    names = sorted(str(c) for c in frames[0].columns)
    index = frames[0].index
    acc = np.zeros((len(index), len(names)), dtype=np.float64)
    for i, f in enumerate(frames):
        cols = [str(c) for c in f.columns]
        if sorted(cols) != names or len(set(cols)) != len(cols):
            raise ValueError(
                f"seed {i} has different cluster names than seed 0: "
                f"{sorted(set(cols) ^ set(names))}"
            )
        if len(f) != len(index) or not f.index.equals(index):
            raise ValueError(f"seed {i} does not hold the same cells as seed 0")
        f = f.copy()
        f.columns = cols
        acc += normalize_rows(f[names].to_numpy())
    return pd.DataFrame(acc / len(frames), index=index, columns=names)


def compute_label_qc(
    ct_pred, ct_labels=None, top1_min=LABEL_QC_TOP1_MIN, margin_min=LABEL_QC_MARGIN_MIN
):
    """Summarize per-cell label-transfer confidence.

    Returns top1 / top2 / margin / entropy plus a categorical qc flag.
    Margin = top1 - top2 is the key filter; entropy is reported for
    diagnostics (low entropy => sharp distribution).
    """
    arr = ct_pred.values if hasattr(ct_pred, "values") else ct_pred
    arr = normalize_rows(arr)

    sorted_desc = np.sort(arr, axis=1)[:, ::-1]
    top1 = sorted_desc[:, 0]
    top2 = sorted_desc[:, 1] if sorted_desc.shape[1] > 1 else np.zeros_like(top1)
    margin = top1 - top2

    safe = np.where(arr > 0, arr, 1.0)
    entropy = -(arr * np.log(safe)).sum(axis=1)

    if ct_labels is not None:
        argmax = arr.argmax(axis=1)
        top_label = np.asarray([ct_labels[i] for i in argmax])
    else:
        top_label = None

    qc_flag = np.where(
        (top1 >= top1_min) & (margin >= margin_min),
        "confident",
        "ambiguous",
    )
    return {
        "tangram_cell_type": top_label,
        "tangram_confidence": top1.astype(np.float32),
        "tangram_top2": top2.astype(np.float32),
        "tangram_margin": margin.astype(np.float32),
        "tangram_entropy": entropy.astype(np.float32),
        "tangram_label_qc": qc_flag,
    }


__all__ = [
    "LABEL_QC_MARGIN_MIN",
    "LABEL_QC_TOP1_MIN",
    "compute_label_qc",
    "mean_probabilities",
    "normalize_rows",
]

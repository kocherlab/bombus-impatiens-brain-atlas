"""The spatial side of the LOO-CV, shared by the run and its random-pair null.

``tangram_mapping.py cross-validate`` scores each held-out gene against the
observed spatial matrix of a subsample of cells: counts over the LOO-CV genes,
one depth normalization to the median total of that subsample, then the run's
transform (``sqrt`` by default). The random-gene-pair null
(``scripts/identity/loocv_null.py``) must compare genes on exactly that matrix,
so both build it with :func:`observed_input`, and the run writes the cells it
drew (:func:`write_spatial_cells`, keyed on ``(slice_name, cell_id)`` with an
md5 in the run record) for the null to read back instead of redrawing them.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from bimp_st.normalize import depth_normalize, transform_input

#: ``<cv_dir>/<input_file>`` + this: the cells a counts-based LOO-CV scored on.
SPATIAL_CELLS_SUFFIX = "_loocv_spatial_cells.csv.gz"
KEY = ("slice_name", "cell_id")


def cell_keys(obs: pd.DataFrame) -> np.ndarray:
    """``slice_name||cell_id`` per row (the only safe join between objects)."""
    return (
        obs["slice_name"].astype(str).to_numpy()
        + "||"
        + obs["cell_id"].astype(str).to_numpy()
    )


def keys_md5(keys) -> str:
    """md5 of the keys in order."""
    return hashlib.md5("\n".join(map(str, keys)).encode()).hexdigest()


def spatial_cells_path(cv_dir: Path | str, input_file: str) -> Path:
    return Path(cv_dir) / f"{input_file}{SPATIAL_CELLS_SUFFIX}"


def write_spatial_cells(cv_dir, input_file: str, obs: pd.DataFrame) -> str:
    """Write the (slice_name, cell_id) of the drawn cells, in order; return md5.

    Every shard of a sharded run draws the same cells, so the file may exist: it
    is then checked, not rewritten (a different draw raises ``ValueError``). The
    write goes through a temporary file and a rename.
    """
    keys = cell_keys(obs)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (slice_name, cell_id) among the drawn cells")
    md5 = keys_md5(keys)
    path = spatial_cells_path(cv_dir, input_file)
    if path.exists():
        have = keys_md5(cell_keys(pd.read_csv(path, dtype=str)))
        if have != md5:
            raise ValueError(f"{path} holds a different draw ({have} vs {md5})")
        return md5
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    obs.loc[:, list(KEY)].astype(str).to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)
    return md5


def read_spatial_cells(cv_dir, input_file: str, md5: str) -> np.ndarray:
    """The keys :func:`write_spatial_cells` wrote, checked against ``md5``."""
    path = spatial_cells_path(cv_dir, input_file)
    keys = cell_keys(pd.read_csv(path, dtype=str))
    if keys_md5(keys) != md5:
        raise ValueError(f"{path} is not the run's draw (md5 differs from the record)")
    return keys


#: Inputs that are depth-normalized before their transform (``"counts"`` is not).
DEPTH_NORMALIZED = ("sqrt", "cp10k", "log1p")


def observed_input(counts, kind: str):
    """(matrix, depth target or None): the LOO-CV's observed spatial matrix.

    ``counts`` holds the drawn cells x the LOO-CV genes. For a depth-normalized
    ``kind``, one depth normalization to the median nonzero row total of these
    cells, then ``kind`` once; dense float32.
    """
    c = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    x, target = np.asarray(c, dtype=np.float32), None
    if kind in DEPTH_NORMALIZED:
        x, _, target = depth_normalize(x)
    return np.asarray(transform_input(x, kind), dtype=np.float32), target


def positions(all_keys: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Row positions of ``wanted`` keys in ``all_keys`` (unique, all present)."""
    idx = pd.Index(all_keys)
    if not idx.is_unique:
        raise ValueError("duplicate (slice_name, cell_id) keys in the spatial object")
    pos = idx.get_indexer(wanted)
    if (pos < 0).any():
        raise ValueError(f"{int((pos < 0).sum())} drawn cells are not in the object")
    return pos


def legacy_observed(path, genes_v43: list[str], v43_to_np31: dict):
    """(matrix, genes, keys): the legacy LOO-CV's scoring matrix, ``expm1`` of the
    legacy combined object's stored log X over all cells (its cross-validate
    expm1'd that file). For the legacy run only; never the rebuilt object."""
    import anndata as ad
    import scipy.sparse as sp

    a = ad.read_h5ad(path, backed="r")
    var_by_np31 = {v.split("|")[0]: v for v in a.var_names}
    matched_var, matched = [], []
    for g in genes_v43:
        np31 = v43_to_np31.get(g)
        if np31 in var_by_np31:
            matched_var.append(var_by_np31[np31])
            matched.append(g)
    sub = a[:, matched_var].to_memory()
    x = sub.X.toarray() if sp.issparse(sub.X) else np.asarray(sub.X)
    keys = cell_keys(a.obs)
    a.file.close()
    return np.expm1(x.astype(np.float64)), matched, keys

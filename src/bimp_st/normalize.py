"""Log-normalization of the spatial expression matrix, applied once from counts.

The spatial objects are normalized per cell to ``TARGET_SUM`` and ``log1p``
transformed. That transform is not idempotent: applied to a matrix that already
holds log-normalized values it compresses every nonzero value towards a
constant, so the result no longer measures amount. ``anndata.concat`` drops
``uns['log1p']``, which is what scanpy writes to record the transform, so a
check on that key cannot tell a normalized matrix from counts.

The helpers here never transform ``X`` in place. :func:`lognorm_once` always
rebuilds ``X`` from integer counts, taken from ``layers['counts']`` or from
``.raw`` matched to ``var_names`` by name, and raises
:class:`NormalizationError` when no counts are available and ``X`` is not
integer-valued. Calling it twice gives the same matrix as calling it once.

The counts layer survives ``anndata.concat`` (``join='inner'`` keeps a layer
present in every input), so every later step can rebuild ``X`` the same way.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp

COUNTS_LAYER = "counts"
NORM_KEY = "bimp_norm"
TARGET_SUM = 1e4


class NormalizationError(RuntimeError):
    """The matrix cannot be normalized from counts."""


def _values(m):
    """Stored values of a dense or sparse matrix, as a flat array."""
    if sp.issparse(m):
        return np.asarray(m.data)
    return np.asarray(m).ravel()


def is_integer_valued(m, atol: float = 1e-6) -> bool:
    """True if every stored value is a non-negative integer (within ``atol``)."""
    v = _values(m)
    if v.size == 0:
        return True
    if np.issubdtype(v.dtype, np.integer):
        return bool((v >= 0).all())
    return bool((v >= -atol).all() and np.abs(v - np.round(v)).max() <= atol)


def looks_normalized(adata) -> bool:
    """True if ``X`` carries non-integer values, i.e. it is not raw counts.

    This is the property the old ``"log1p" not in adata.uns`` check tried to
    read; unlike ``uns``, it survives concatenation.
    """
    return not is_integer_valued(adata.X)


def _as_csr(m):
    return sp.csr_matrix(m) if not sp.issparse(m) else m.tocsr()


def counts_matrix(adata):
    """Integer counts aligned to ``adata.var_names``, as a CSR float32 matrix.

    Sources, in order: ``layers['counts']``, then ``.raw`` reindexed by gene
    name (its gene order can differ from ``var_names``), then ``X`` itself if it
    is integer-valued. Raises :class:`NormalizationError` if none applies, or if
    the source holds non-integer values.
    """
    if COUNTS_LAYER in adata.layers:
        m, src = adata.layers[COUNTS_LAYER], "layers['counts']"
    elif adata.raw is not None:
        raw_names = adata.raw.var_names.astype(str)
        if not raw_names.is_unique:
            raise NormalizationError(".raw has duplicate gene names")
        idx = raw_names.get_indexer(adata.var_names.astype(str))
        if (idx < 0).any():
            missing = list(adata.var_names[idx < 0][:5])
            raise NormalizationError(
                f"{int((idx < 0).sum())} genes of var_names are not in .raw "
                f"(e.g. {missing}); cannot recover their counts"
            )
        m, src = _as_csr(adata.raw.X)[:, idx], ".raw (matched by gene name)"
    elif is_integer_valued(adata.X):
        m, src = adata.X, "X (integer-valued)"
    else:
        raise NormalizationError(
            "X is not integer counts and the object has neither "
            "layers['counts'] nor .raw; refusing to normalize it again"
        )
    if not is_integer_valued(m):
        raise NormalizationError(f"counts from {src} are not integer-valued")
    return _as_csr(m).astype(np.float32)


def _cp10k64(counts, target_sum: float = TARGET_SUM):
    c = _as_csr(counts).astype(np.float64)
    tot = np.asarray(c.sum(axis=1)).ravel()
    scale = np.divide(target_sum, tot, out=np.zeros_like(tot), where=tot > 0)
    return sp.csr_matrix(sp.diags(scale) @ c)


def cp10k(counts, target_sum: float = TARGET_SUM):
    """``counts / rowsum * target_sum`` (linear) as CSR float32; rows of 0 stay 0."""
    return _cp10k64(counts, target_sum).astype(np.float32)


def lognorm(counts, target_sum: float = TARGET_SUM):
    """``log1p(counts / rowsum * target_sum)`` as CSR float32 (rows of 0 stay 0)."""
    x = _cp10k64(counts, target_sum)
    x.data = np.log1p(x.data)
    return x.astype(np.float32)


#: ``uns`` key a Tangram ``train`` output (and the seed ensemble) sets: its ``X``
#: is the Tangram input of that name (e.g. ``"sqrt"`` of depth-normalized
#: counts), not an expression matrix.
TANGRAM_INPUT_KEY = "tangram_spatial_input"


def x_is_tangram_input(uns) -> bool:
    """True when ``uns`` records that ``X`` is a counts-based Tangram input."""
    have = uns.get(TANGRAM_INPUT_KEY) if uns is not None else None
    if have is None:
        return False
    if isinstance(have, bytes):
        have = have.decode()
    return str(have) != "expm1_x"


def expression_matrix(adata):
    """The linear expression matrix readers take from a Tangram object's ``X``.

    The legacy canonical object stores ``expm1`` of its normalized matrix (rows
    sum to ``TARGET_SUM``), and readers took means and log10(1 + mean) of it as
    CP10k. A counts-based ``train`` output (``uns['tangram_spatial_input']``,
    e.g. ``"sqrt"``) stores the Tangram input instead, on another scale. For
    such an object this returns :func:`cp10k` of the counts (one pass, linear,
    rows sum to ``TARGET_SUM``); for any other object it returns ``X`` as
    stored, so a legacy reader's numbers do not move. CSR float32, columns in
    ``var_names`` order.
    """
    if x_is_tangram_input(adata.uns):
        return cp10k(counts_matrix(adata))
    return _as_csr(adata.X).astype(np.float32)


def read_expression_matrix(path):
    """(:func:`expression_matrix`, ``var_names``) of an ``.h5ad``, read with h5py.

    Reads only ``X`` or the counts (``layers['counts']``, else ``.raw`` matched
    by gene name), ``var`` and ``uns``, not the whole object.
    """
    import h5py
    import pandas as pd
    from anndata.io import read_elem

    with h5py.File(path, "r") as h:
        var = pd.Index(read_elem(h["var"]).index.astype(str))
        uns = {}
        if "uns" in h and TANGRAM_INPUT_KEY in h["uns"]:
            uns[TANGRAM_INPUT_KEY] = read_elem(h["uns"][TANGRAM_INPUT_KEY])
        if not x_is_tangram_input(uns):
            return _as_csr(read_elem(h["X"])).astype(np.float32), var
        if "layers" in h and COUNTS_LAYER in h["layers"]:
            counts = read_elem(h["layers"][COUNTS_LAYER])
        elif "raw" in h:
            raw_var = pd.Index(read_elem(h["raw"]["var"]).index.astype(str))
            idx = raw_var.get_indexer(var)
            if (idx < 0).any():
                raise NormalizationError(
                    f"{int((idx < 0).sum())} genes of var are not in .raw"
                )
            counts = _as_csr(read_elem(h["raw"]["X"]))[:, idx]
        else:
            raise NormalizationError(
                f"{path}: X is a Tangram input and there are no counts to rebuild "
                "an expression matrix from"
            )
    if not is_integer_valued(counts):
        raise NormalizationError(f"{path}: counts are not integer-valued")
    return cp10k(counts), var


def lognorm_once(adata, target_sum: float = TARGET_SUM):
    """Set ``X`` to one pass of normalize-total + log1p, built from counts.

    Also stores the counts in ``layers['counts']`` and records the transform in
    ``uns[NORM_KEY]``. Safe to call on an object that is already normalized
    (once or several times): ``X`` is always rebuilt from counts, never
    transformed in place. Returns ``adata``.
    """
    c = counts_matrix(adata)
    adata.layers[COUNTS_LAYER] = c
    adata.X = lognorm(c, target_sum)
    adata.uns[NORM_KEY] = {
        "source": COUNTS_LAYER,
        "passes": 1,
        "target_sum": float(target_sum),
        "transform": "log1p",
    }
    return adata


def max_deviation_from_once(adata, target_sum: float = TARGET_SUM) -> float:
    """``max |X - lognorm(counts)|``: 0 (to float32 rounding) for a 1-pass X."""
    want = lognorm(counts_matrix(adata), target_sum)
    have = _as_csr(adata.X).astype(np.float32)
    d = (have - want).tocsr()
    return float(np.abs(d.data).max()) if d.nnz else 0.0


def check_lognorm_once(adata, atol: float = 1e-4, target_sum: float = TARGET_SUM):
    """Raise :class:`NormalizationError` unless ``X`` is one pass from counts."""
    dev = max_deviation_from_once(adata, target_sum)
    if dev > atol:
        raise NormalizationError(
            f"X differs from one normalize-total + log1p pass of the counts "
            f"by up to {dev:.3g} (> {atol:g})"
        )
    return dev


def require_single_pass(
    adata,
    *,
    where: str = "",
    n_rows: int | None = 20000,
    atol: float = 1e-4,
    seed: int = 0,
    target_sum: float = TARGET_SUM,
) -> float:
    """Raise :class:`NormalizationError` unless ``X`` is one pass from counts.

    The reader-side guard for an object whose ``X`` is read as expression.
    Compares ``X`` with one normalize-total + log1p pass rebuilt from the counts
    (:func:`counts_matrix`) on a seeded sample of ``n_rows`` rows (all rows when
    ``n_rows`` is None or the object is smaller). ``uns[NORM_KEY]`` is never
    trusted, because a subset or copy can inherit it from another object. A
    matrix normalized two or three times differs by far more than ``atol``.
    Returns the largest deviation found.
    """
    n = adata.n_obs
    sub = adata
    if n_rows is not None and n > n_rows:
        rows = np.sort(np.random.default_rng(seed).choice(n, n_rows, replace=False))
        sub = adata[rows]
    want = lognorm(counts_matrix(sub), target_sum)
    have = _as_csr(sub.X).astype(np.float32)
    d = (have - want).tocsr()
    dev = float(np.abs(d.data).max()) if d.nnz else 0.0
    if dev > atol:
        label = f"{where}: " if where else ""
        raise NormalizationError(
            f"{label}X differs from one normalize-total + log1p pass of the "
            f"counts by up to {dev:.3g} (> {atol:g}); rebuild it with "
            "lognorm_once() before reading it as expression"
        )
    return dev


def common_genes(*adatas) -> list[str]:
    """Genes present in every object, sorted by name.

    Sorted rather than in set-iteration order: string hashing is salted per
    process (``PYTHONHASHSEED``), so ``list(set(a) & set(b))`` gives a
    different order in every run, and the gene order changes PCA and Leiden.
    """
    shared = set(adatas[0].var_names.astype(str))
    for a in adatas[1:]:
        shared &= set(a.var_names.astype(str))
    return sorted(shared)


def subset_genes(adata, genes):
    """Copy of ``adata`` restricted to ``genes``, with ``.raw`` restricted too.

    ``adata[:, genes]`` leaves ``.raw`` whole and in its own order, so a
    positional read of ``raw.X[:, j]`` against ``var_names[j]`` would mislabel
    genes. Here ``.raw`` (if any) is reindexed by name to the same genes in the
    same order. Raises :class:`NormalizationError` if ``.raw`` lacks a gene.
    """
    genes = [str(g) for g in genes]
    out = adata[:, genes].copy()
    if adata.raw is not None:
        raw = adata.raw.to_adata()
        names = raw.var_names.astype(str)
        idx = names.get_indexer(genes)
        if (idx < 0).any():
            raise NormalizationError(
                f"{int((idx < 0).sum())} genes are not in .raw; cannot subset it"
            )
        out.raw = raw[:, idx].copy()
    return out


def combine_single_pass(adatas, keys, label="brain_source"):
    """Concatenate per-brain objects on their shared genes, X built once.

    Genes are :func:`common_genes` (sorted); each object is subset with
    :func:`subset_genes` and its ``X`` rebuilt from counts by
    :func:`lognorm_once` before ``anndata.concat``, so the stored ``X`` (which
    may have been normalized more than once upstream) is never reused. The
    result carries ``layers['counts']``, a ``.raw`` in ``var_names`` order and
    ``uns[NORM_KEY]``.
    """
    genes = common_genes(*adatas)
    parts = [lognorm_once(subset_genes(a, genes)) for a in adatas]
    out = ad.concat(parts, join="inner", label=label, keys=list(keys))
    out.uns[NORM_KEY] = dict(parts[0].uns[NORM_KEY])
    return out


def depth_normalize(x, target: float | None = None):
    """Scale each row of a dense count matrix to a common total.

    One depth normalization with no log, as ``sc.pp.normalize_total`` does:
    ``target`` defaults to the median nonzero row total. Returns
    ``(scaled float32, raw row totals, target)``; empty rows stay zero.
    """
    x = np.asarray(x, dtype=np.float64)
    tot = x.sum(axis=1)
    pos = tot[tot > 0]
    if pos.size == 0:
        raise NormalizationError("every row is empty; nothing to normalize")
    target = float(np.median(pos)) if target is None else float(target)
    scale = np.divide(target, tot, out=np.zeros_like(tot), where=tot > 0)
    return (x * scale[:, None]).astype(np.float32), tot, target


#: Transforms a Tangram input may carry on top of the one depth normalization.
#: ``None``, ``"cp10k"`` and ``"counts"`` leave the values linear.
INPUT_TRANSFORMS = ("sqrt", "log1p")


def transform_input(x, kind):
    """The single transform of a depth-normalized matrix (dense or sparse).

    ``"sqrt"`` takes the square root and ``"log1p"`` ``log1p``; any other
    ``kind`` (``None``, ``"cp10k"``, ``"counts"``) returns ``x`` unchanged. Both
    transforms are applied to a matrix that is linear in the counts, never to
    an already transformed one, and map zeros to zeros, so a sparse matrix
    keeps its pattern. Negative values raise :class:`NormalizationError`.
    """
    if kind not in INPUT_TRANSFORMS:
        return x
    fn = np.sqrt if kind == "sqrt" else np.log1p
    if sp.issparse(x):
        y = x.copy()
        if y.data.size and y.data.min() < 0:
            raise NormalizationError(f"{kind} of negative values")
        y.data = fn(y.data)
        return y
    y = np.asarray(x)
    if y.size and y.min() < 0:
        raise NormalizationError(f"{kind} of negative values")
    return fn(y)


def count_density_prior(counts, columns=None):
    """Per-cell density prior from raw counts: row totals over ``columns``.

    ``counts`` is a cells x genes count matrix; ``columns`` (indices or a
    boolean mask; default all) picks the genes whose counts are summed, e.g.
    the training genes only, so a held-out gene never enters the prior. Returns
    the totals divided by their sum (a vector summing to 1).
    """
    c = counts if columns is None else counts[:, columns]
    tot = np.asarray(c.sum(axis=1), dtype=np.float64).ravel()
    s = float(tot.sum())
    if s <= 0:
        raise NormalizationError("counts sum to zero; no density prior")
    return tot / s


__all__ = [
    "COUNTS_LAYER",
    "NORM_KEY",
    "TARGET_SUM",
    "NormalizationError",
    "check_lognorm_once",
    "combine_single_pass",
    "common_genes",
    "count_density_prior",
    "counts_matrix",
    "cp10k",
    "expression_matrix",
    "read_expression_matrix",
    "TANGRAM_INPUT_KEY",
    "x_is_tangram_input",
    "INPUT_TRANSFORMS",
    "depth_normalize",
    "is_integer_valued",
    "lognorm",
    "lognorm_once",
    "looks_normalized",
    "max_deviation_from_once",
    "require_single_pass",
    "subset_genes",
    "transform_input",
]

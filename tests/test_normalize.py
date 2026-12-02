"""Single-pass log-normalization and its guard (bimp_st.normalize).

Needs only numpy/scipy/anndata: one scanpy pass (normalize_total + log1p) is
written out by hand, so the module runs in the CI environment.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import normalize as nz

SEED = 0


def counts_adata(n_cells=200, n_genes=12, seed=SEED):
    rng = np.random.default_rng(seed)
    x = rng.poisson(rng.gamma(1.0, 2.0, size=(n_cells, n_genes))).astype(np.float32)
    x[:, 0] += 1  # no empty cells
    a = ad.AnnData(
        X=sp.csr_matrix(x),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{j:02d}" for j in range(n_genes)]),
    )
    return a


def _pass(x):
    """One normalize_total(1e4) + log1p pass, as scanpy computes it."""
    x = np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float64)
    tot = x.sum(axis=1, keepdims=True)
    return np.log1p(np.divide(x * 1e4, tot, out=np.zeros_like(x), where=tot > 0))


def scanpy_once(a):
    return _pass(a.X)


def _renormalize_in_place(a):
    """The old repeated pass: normalize + log1p of whatever X holds."""
    a.X = sp.csr_matrix(_pass(a.X).astype(np.float32))
    a.uns["log1p"] = {"base": None}  # what scanpy records


def test_lognorm_once_matches_one_scanpy_pass():
    a = counts_adata()
    want = scanpy_once(a)
    nz.lognorm_once(a)
    np.testing.assert_allclose(a.X.toarray(), want, atol=1e-5)
    assert a.uns[nz.NORM_KEY]["passes"] == 1
    assert nz.is_integer_valued(a.layers[nz.COUNTS_LAYER])


def test_lognorm_once_is_idempotent():
    a = counts_adata()
    nz.lognorm_once(a)
    first = a.X.toarray().copy()
    nz.lognorm_once(a)
    nz.lognorm_once(a)
    np.testing.assert_array_equal(a.X.toarray(), first)


def test_guard_survives_concat_dropping_uns():
    """concat drops uns['log1p']; the layer still lets X be rebuilt, not re-logged."""
    q, w = counts_adata(seed=1), counts_adata(seed=2)
    want = np.vstack([scanpy_once(q), scanpy_once(w)])
    for a in (q, w):
        a.layers[nz.COUNTS_LAYER] = a.X.copy()
        _renormalize_in_place(a)  # records uns['log1p'], as scanpy does
        assert "log1p" in a.uns
    c = ad.concat([q, w], join="inner")
    assert "log1p" not in c.uns
    assert nz.looks_normalized(c)
    nz.lognorm_once(c)
    np.testing.assert_allclose(c.X.toarray(), want, atol=1e-5)
    assert nz.check_lognorm_once(c) < 1e-5


def test_raw_in_permuted_gene_order_is_matched_by_name():
    a = counts_adata()
    want = scanpy_once(a)
    perm = np.random.default_rng(SEED).permutation(a.n_vars)
    a.raw = a[:, perm].copy()  # raw gene order differs from var_names
    a.X = sp.csr_matrix(scanpy_once(a))  # X already log-normalized once
    nz.lognorm_once(a)
    np.testing.assert_allclose(a.X.toarray(), want, atol=1e-5)


def test_refuses_to_renormalize_without_counts():
    a = counts_adata()
    a.X = sp.csr_matrix(scanpy_once(a))  # normalized, and no layer, no .raw
    assert nz.looks_normalized(a)
    with pytest.raises(nz.NormalizationError, match="refusing to normalize"):
        nz.lognorm_once(a)


def test_raw_missing_genes_raises():
    a = counts_adata()
    a.raw = a[:, :-1].copy()
    a.X = sp.csr_matrix(scanpy_once(a))
    with pytest.raises(nz.NormalizationError, match="not in .raw"):
        nz.lognorm_once(a)


def test_non_integer_counts_layer_raises():
    a = counts_adata()
    a.layers[nz.COUNTS_LAYER] = a.X.toarray() * 0.5 + 0.25
    with pytest.raises(nz.NormalizationError, match="not integer-valued"):
        nz.counts_matrix(a)


def test_check_detects_a_second_pass():
    a = counts_adata()
    nz.lognorm_once(a)
    assert nz.check_lognorm_once(a) < 1e-5
    _renormalize_in_place(a)  # the old repeated pass
    assert nz.max_deviation_from_once(a) > 0.1
    with pytest.raises(nz.NormalizationError, match="differs from one"):
        nz.check_lognorm_once(a)


def test_integer_counts_in_x_need_no_layer():
    a = counts_adata()
    assert not nz.looks_normalized(a)
    nz.lognorm_once(a)
    assert nz.check_lognorm_once(a) < 1e-5


def test_lognorm_keeps_empty_rows_at_zero():
    c = sp.csr_matrix(np.array([[0, 0], [1, 3]], dtype=np.float32))
    x = nz.lognorm(c).toarray()
    assert (x[0] == 0).all()
    np.testing.assert_allclose(x[1], np.log1p([2500.0, 7500.0]), rtol=1e-6)

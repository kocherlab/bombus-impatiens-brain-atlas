"""The single-pass rebuild the --single-pass / --from-counts producers rely on.

The regional benchmark, the regional caste effects, the Tk battery and the
panel concordance rebuild their expression matrix from the counts in ``.raw``
with ``bimp_st.normalize``. These check the two properties that matter there:
the rebuild matches one normalize-total + log1p pass computed by hand, and it
reads ``.raw`` by gene name, not by position (the combined object's ``.raw``
gene order differs from ``var_names``). Needs only numpy/scipy/anndata.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import normalize as nz

SEED = 20261121


def _counts(n_cells=150, n_genes=9):
    rng = np.random.default_rng(SEED)
    x = rng.poisson(rng.gamma(1.0, 2.0, size=(n_cells, n_genes))).astype(np.float32)
    x[:, 0] += 1  # no empty cells
    return x


def _by_hand(x):
    return np.log1p(x / x.sum(1, keepdims=True) * nz.TARGET_SUM)


def _adata(x):
    return ad.AnnData(
        X=sp.csr_matrix(x),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(x.shape[0])]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(x.shape[1])]),
    )


def test_rebuild_from_raw_is_one_pass_whatever_x_holds():
    x = _counts()
    a = _adata(x)
    a.raw = a.copy()
    # X normalized three times, as in the stored combined object
    for _ in range(3):
        a.X = sp.csr_matrix(_by_hand(np.asarray(a.X.todense())))
    nz.lognorm_once(a)
    np.testing.assert_allclose(a.X.toarray(), _by_hand(x), atol=1e-5)
    assert nz.max_deviation_from_once(a) < 1e-5


def test_raw_is_matched_by_gene_name_not_position():
    x = _counts()
    a = _adata(x)
    perm = np.random.default_rng(SEED).permutation(x.shape[1])
    a.raw = a[:, perm].copy()  # raw gene order differs from var_names
    a.X = sp.csr_matrix(_by_hand(x))
    np.testing.assert_array_equal(nz.counts_matrix(a).toarray(), x)


def test_refuses_to_normalize_log_values_without_counts():
    a = _adata(_by_hand(_counts()))
    with pytest.raises(nz.NormalizationError):
        nz.lognorm_once(a)

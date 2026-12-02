"""bimp_st.checks: each guard fails on the defect it exists for."""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from bimp_st import normalize as nz
from bimp_st.checks import (
    GuardError,
    assert_density_prior_informative,
    assert_single_normalization,
    expm1_rowsum_cv,
)

SEED = 20261121


def _adata(sparse=False):
    rng = np.random.default_rng(SEED)
    c = rng.poisson(rng.gamma(0.8, 3.0, size=(200, 40))).astype(np.float32)
    c[:, 0] += 1
    # cells differ in depth, as real ones do
    c *= rng.integers(1, 6, size=(200, 1)).astype(np.float32)
    a = ad.AnnData(sp.csr_matrix(c) if sparse else c)
    a.var_names = [f"g{i}" for i in range(40)]
    return nz.lognorm_once(a)


def _dense(a):
    return a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)


@pytest.mark.parametrize("sparse", [False, True])
def test_one_pass_is_accepted(sparse):
    a = _adata(sparse)
    assert_single_normalization(a, target_sum=nz.TARGET_SUM)
    assert_single_normalization(a)


def test_no_counts_layer_fails():
    a = _adata()
    del a.layers["counts"]
    with pytest.raises(GuardError, match="counts"):
        assert_single_normalization(a)


def test_non_integer_counts_layer_fails():
    a = _adata()
    a.layers["counts"] = a.layers["counts"] * 0.5
    with pytest.raises(GuardError, match="non-integer"):
        assert_single_normalization(a)


def test_unlogged_matrix_fails():
    a = _adata()
    a.X = np.asarray(a.layers["counts"].todense()) * 10.0
    with pytest.raises(GuardError, match="not log-normalized"):
        assert_single_normalization(a)


def test_log1p_applied_again_is_flagged():
    a = _adata()
    x = _dense(a)
    for _ in range(3):  # three further passes collapse the values
        x = np.log1p(x)
    a.X = x
    with pytest.raises(GuardError):
        assert_single_normalization(a, target_sum=nz.TARGET_SUM)
    # and the near-binary test alone catches a matrix squashed to ~one value
    counts = np.asarray(a.layers["counts"].todense())
    a.X = np.where(counts > 0, 0.05, 0.0).astype(np.float32)
    with pytest.raises(GuardError, match="near-binary"):
        assert_single_normalization(a)


def test_second_normalization_moves_the_row_sums():
    a = _adata()
    a.X = np.log1p(_dense(a))  # one extra log1p on a one-pass matrix
    with pytest.raises(GuardError, match="row sums"):
        assert_single_normalization(a, target_sum=nz.TARGET_SUM)


def test_rowsum_cv_is_zero_for_one_pass_and_large_for_extra_log():
    a = _adata()
    assert expm1_rowsum_cv(a.X) < 1e-4
    assert expm1_rowsum_cv(np.log1p(_dense(a))) > 0.05


def test_flat_density_prior_fails():
    with pytest.raises(GuardError, match="flat"):
        assert_density_prior_informative(np.full(500, 0.002))
    with pytest.raises(GuardError, match="flat"):
        assert_density_prior_informative(np.full(500, 0.002) + 1e-9 * np.arange(500))


def test_informative_density_prior_passes():
    rng = np.random.default_rng(SEED)
    assert_density_prior_informative(rng.gamma(2.0, 1.0, 500))


@pytest.mark.parametrize("bad", [[], [np.nan, 1.0], [-1.0, 2.0], [0.0, 0.0]])
def test_degenerate_density_prior_fails(bad):
    with pytest.raises(GuardError):
        assert_density_prior_informative(bad)

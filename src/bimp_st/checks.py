"""Cheap guards for the matrix handed to Tangram, clustering or a figure.

Each is one function that raises :class:`GuardError` with the property that
failed. They look at the matrix and its provenance, not at the pipeline, so a
caller can run them on any AnnData: a matrix normalized twice, or a density
prior that is flat, otherwise reads as plausible numbers until a figure or a
quoted statistic goes wrong.

:func:`assert_single_normalization` complements ``bimp_st.normalize`` (which
rebuilds ``X`` from counts): it asks whether an *existing* ``X`` is plausibly
one pass of normalize-total + log1p from counts.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from bimp_st.normalize import (
    COUNTS_LAYER,
    TARGET_SUM,
    NormalizationError,
    is_integer_valued,
    require_single_pass,
)


class GuardError(AssertionError):
    """A matrix or prior fails a sanity check."""


def _nonzero_values(m) -> np.ndarray:
    if sp.issparse(m):
        v = np.asarray(m.tocsr().data, dtype=np.float64)
    else:
        v = np.asarray(m, dtype=np.float64).ravel()
    return v[v != 0]


def _expm1_rowsums(x) -> np.ndarray:
    if sp.issparse(x):
        e = sp.csr_matrix(x, dtype=np.float64)
        e.data = np.expm1(e.data)
        return np.asarray(e.sum(axis=1)).ravel()
    return np.expm1(np.asarray(x, dtype=np.float64)).sum(axis=1)


def expm1_rowsum_cv(x) -> float:
    """Coefficient of variation (std / mean) of the row sums of ``expm1(x)``.

    Zero for a matrix normalized to one ``target_sum`` and log1p'd once, and
    large for a matrix that was log1p'd again."""
    s = _expm1_rowsums(x)
    mean = float(s.mean())
    return float(s.std() / mean) if mean else float("inf")


def assert_single_normalization(
    adata,
    *,
    x_max: float = 15.0,
    near_binary_frac: float = 0.9,
    target_sum: float | None = None,
) -> None:
    """Raise unless ``adata.X`` looks like one normalize + log1p pass.

    1. an integer ``layers['counts']`` exists (so ``X`` can be rebuilt);
    2. ``X.max() < x_max`` (log1p of a 1e4-scaled count is below ~11; a
       matrix that was not log-transformed is far above);
    3. the nonzero values of ``expm1(X)`` are not near-binary: a matrix
       log1p'd again collapses towards one value, so more than
       ``near_binary_frac`` of them within 10% of their median means the
       amount was lost;
    4. with ``target_sum``, every nonempty cell's ``expm1`` row sum equals it
       to 1% (an extra bare log1p moves it). Without it the row sums are not
       tested: a single normalize-total pass makes them constant, so their
       spread cannot be asked to exceed a floor;
    5. ``X`` equals one pass rebuilt from ``layers['counts']``
       (:func:`bimp_st.normalize.require_single_pass`, at ``target_sum`` or
       ``TARGET_SUM``). Only this test catches a full second or third
       normalize-total + log1p pass.
    """
    if COUNTS_LAYER not in adata.layers:
        raise GuardError(f"no layers[{COUNTS_LAYER!r}]: X cannot be rebuilt")
    if not is_integer_valued(adata.layers[COUNTS_LAYER]):
        raise GuardError(f"layers[{COUNTS_LAYER!r}] holds non-integer values")
    nzv = _nonzero_values(adata.X)
    if nzv.size == 0:
        raise GuardError("X has no nonzero values")
    if float(nzv.max()) >= x_max:
        raise GuardError(
            f"X.max() = {nzv.max():.3g} >= {x_max}: X is not log-normalized"
        )
    if (nzv < 0).any():
        raise GuardError("X has negative values")
    back = np.expm1(nzv)
    med = float(np.median(back))
    if med > 0 and float((np.abs(back / med - 1) <= 0.10).mean()) > near_binary_frac:
        raise GuardError(
            "expm1(X) is near-binary (almost every nonzero value is the same): "
            "X looks log-transformed more than once"
        )
    if target_sum is not None:
        s = _expm1_rowsums(adata.X)
        s = s[s > 0]
        if s.size and np.abs(s / target_sum - 1).max() > 0.01:
            raise GuardError(
                f"expm1(X) row sums range {s.min():.4g}-{s.max():.4g}, not "
                f"{target_sum:g}: X is not one normalize-total pass"
            )
    # Tests 2-4 cannot see a matrix normalized two or three times: a second
    # normalize-total + log1p puts the expm1 row sums back on the target and
    # does not collapse the values enough to look near-binary. The exact test
    # rebuilds one pass from the counts and compares.
    try:
        require_single_pass(adata, target_sum=target_sum or TARGET_SUM)
    except NormalizationError as e:
        raise GuardError(str(e)) from e


def assert_density_prior_informative(prior, min_cv: float = 0.05) -> None:
    """Raise unless a density prior varies across cells (CV > ``min_cv``).

    A prior that is constant (or nearly) makes ``density_prior='rna_count_based'``
    a no-op, so a method description that says the prior is active would be
    false."""
    p = np.asarray(prior, dtype=np.float64).ravel()
    if p.size == 0:
        raise GuardError("density prior is empty")
    if not np.isfinite(p).all():
        raise GuardError("density prior has non-finite values")
    if (p < 0).any():
        raise GuardError("density prior has negative values")
    mean = float(p.mean())
    if mean <= 0:
        raise GuardError("density prior sums to zero")
    cv = float(p.std() / mean)
    if cv <= min_cv:
        raise GuardError(
            f"density prior is flat (CV {cv:.4f} <= {min_cv}): it does not weight cells"
        )

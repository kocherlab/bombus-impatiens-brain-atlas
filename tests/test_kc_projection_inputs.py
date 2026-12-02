"""Inputs of the restricted Kenyon projections (bimp_st.tangram_reference).

They must be the pipeline's: one depth normalization and one sqrt on the reference
nuclei and the spatial cells, a uniform spatial prior and the within-block
reference density. Synthetic data; the GPU scripts are checked as text.
"""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import normalize as nz
from bimp_st import tangram_reference as tr

REPO = Path(__file__).resolve().parents[1]
SEED = 20261121


def _read(rel):
    return (REPO / rel).read_text()


def _counts(n=40, g=6):
    rng = np.random.default_rng(SEED)
    x = rng.poisson(rng.gamma(1.0, 3.0, size=(n, g))).astype("float32")
    x[:, 0] += 1
    return x * rng.integers(1, 5, size=(n, 1)).astype("float32")


def _want(counts, kind="sqrt"):
    x, _, _ = nz.depth_normalize(counts)
    return nz.transform_input(x, kind)


def test_reference_input_is_the_pipeline_reference_side():
    c = _counts()
    a = ad.AnnData(np.log1p(c / c.sum(1, keepdims=True) * 1e4))
    a.layers["counts"] = sp.csr_matrix(c)
    tr.reference_input(a)
    assert np.allclose(a.X, _want(c), rtol=1e-5)
    # the log1p-only object (no counts layer) is reversed, as the pipeline does
    b = ad.AnnData(np.log1p(c / c.sum(1, keepdims=True) * 1e4))
    tr.reference_input(b)
    # reversed log1p(CP10k) is depth normalized to its own median total, 1e4
    assert np.allclose((b.X.astype("float64") ** 2).sum(1), 1e4, rtol=1e-4)
    assert np.allclose(
        b.X / np.linalg.norm(b.X, axis=1, keepdims=True),
        _want(c) / np.linalg.norm(_want(c), axis=1, keepdims=True),
        atol=2e-3,
    )
    # squaring recovers one depth normalization: every cell sums to the median total
    tot = (a.X.astype("float64") ** 2).sum(1)
    assert np.allclose(tot, np.median(c.sum(1)), rtol=1e-4)


def test_spatial_input_keeps_a_pipeline_object_and_rebuilds_from_counts():
    c = _counts()
    sq = _want(c)
    a = ad.AnnData(sq.copy())
    a.uns[tr.SPATIAL_INPUT_KEY] = "sqrt"
    tr.spatial_input(a)
    assert np.array_equal(a.X, sq)  # never transformed twice

    b = ad.AnnData(sp.csr_matrix(c))  # integer counts in X
    tr.spatial_input(b)
    assert np.allclose(b.X, sq, rtol=1e-5)

    cc = ad.AnnData(np.log1p(c), layers={"counts": sp.csr_matrix(c)})
    tr.spatial_input(cc)
    assert np.allclose(cc.X, sq, rtol=1e-5)


def test_spatial_input_refuses_a_matrix_of_unknown_scale():
    c = _counts()
    legacy = ad.AnnData(c / c.sum(1, keepdims=True) * 1e4)  # linear CP10k, no record
    with pytest.raises(ValueError, match="scale"):
        tr.spatial_input(legacy)
    other = ad.AnnData(np.log1p(c))
    other.uns[tr.SPATIAL_INPUT_KEY] = "log1p"
    with pytest.raises(ValueError, match="twice"):
        tr.spatial_input(other)
    with pytest.raises(ValueError, match="kind"):
        tr.spatial_input(other, "cp10k")


def test_within_block_source_density_matches_the_pipeline_rule():
    d = np.array([0.5, 0.3, 0.15, 0.05])
    one = tr.within_block_source_density(d)
    assert np.isclose(one.sum(), 1) and np.allclose(one, d)
    order = ["a", "b", "c", "d"]
    blocks = {"a": "CB", "b": "CB", "c": "OL", "d": "OL"}
    got = tr.within_block_source_density(d, order, blocks)
    # default block mass: n_clusters_in_block / n_clusters = 1/2 each
    assert np.isclose(got[:2].sum(), 0.5) and np.isclose(got[2:].sum(), 0.5)
    assert np.allclose(got[:2] / got[:2].sum(), d[:2] / d[:2].sum())
    mass = tr.within_block_source_density(d, order, blocks, {"CB": 3, "OL": 1})
    assert np.isclose(mass[:2].sum(), 0.75) and np.isclose(mass[2:].sum(), 0.25)
    with pytest.raises(ValueError, match="order"):
        tr.within_block_source_density(d, None, blocks)


def test_reference_blocks_read_the_dissection_column():
    obs = pd.DataFrame(
        {"cell_type": ["a", "a", "a", "b"], "region": ["CB", "CB", "OL", "OL"]}
    )
    assert tr.reference_blocks(obs, "cell_type") == {"a": "CB", "b": "OL"}
    assert tr.reference_blocks(obs[["cell_type"]], "cell_type") is None


KC_SCRIPTS = [
    "scripts/kenyon/project_kc_populations.py",
    "scripts/kenyon/project_kc_populations_with_optic.py",
    "scripts/kenyon/project_kc_populations_optic_control.py",
    "scripts/kenyon/project_kc_populations_class_gated.py",
    "scripts/kenyon/project_large_type_subclusters.py",
]


@pytest.mark.parametrize("rel", KC_SCRIPTS)
def test_kc_projections_use_the_pipeline_inputs(rel):
    s = _read(rel)
    code = "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("#"))
    for gone in ("expm1", "rna_count_based_density", "linear_cp10k"):
        assert gone not in code, gone
    for need in (
        "reference_input(",
        "spatial_input(",
        'obs["uniform_density"]',
        "source_density(",
    ):
        assert need in code, need
    # the spatial object is put on the pipeline scale before any restriction
    # (a boolean-mask subset of it: spatial[kc_mask], spatial[ol_mask], sp[q], ...)
    call = re.search(r"spatial_input\((spatial|sp)\)", code)
    assert call, "the whole spatial object is never put on the pipeline scale"
    subset = re.search(rf"\b{call.group(1)}\[[a-z_]*(mask|q)[a-z_]*\]", code)
    assert subset and call.start() < subset.start()
    compile(s, rel, "exec")

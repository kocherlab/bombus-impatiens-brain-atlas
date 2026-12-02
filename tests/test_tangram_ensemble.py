"""The sqrt Tangram input and the seed ensemble (small synthetic cases)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import normalize as nz
from bimp_st.tangram_ensemble import compute_label_qc, mean_probabilities

REPO = Path(__file__).resolve().parents[1]
CLUSTERS = ["Kenyon cells", "Astrocyte-like glia", "Medulla neurons"]


def _counts(n=60, g=8, seed=0):
    return np.random.default_rng(seed).poisson(2.0, size=(n, g)).astype(np.float64)


# ── sqrt input ──────────────────────────────────────────────────────────────


def test_sqrt_is_the_root_of_one_depth_normalization():
    x = _counts()
    cp, tot, target = nz.depth_normalize(x)
    got = nz.transform_input(cp, "sqrt")
    assert target == pytest.approx(np.median(tot[tot > 0]))
    assert np.allclose(got, np.sqrt(cp))
    # scaled once from counts: each row's linear total is the median target
    assert np.allclose((got.astype(np.float64) ** 2).sum(axis=1), target, rtol=1e-4)
    # no second pass: the root of the root is not what sqrt returns
    assert not np.allclose(got, np.sqrt(np.sqrt(cp)))


def test_linear_inputs_pass_through_and_log1p_is_a_single_transform():
    cp = nz.depth_normalize(_counts())[0]
    for kind in (None, "cp10k", "counts"):
        assert nz.transform_input(cp, kind) is cp
    assert np.allclose(nz.transform_input(cp, "log1p"), np.log1p(cp))


def test_sqrt_keeps_the_sparse_pattern_and_refuses_negatives():
    m = sp.random(30, 6, density=0.3, random_state=1, format="csr") * 5
    out = nz.transform_input(m, "sqrt")
    assert sp.issparse(out) and out.nnz == m.nnz
    assert np.allclose(out.toarray(), np.sqrt(m.toarray()))
    assert m.max() > 0 and not np.shares_memory(out.data, m.data)  # input untouched
    with pytest.raises(nz.NormalizationError, match="negative"):
        nz.transform_input(np.array([[1.0, -1.0]]), "sqrt")


def test_depth_normalize_accepts_an_explicit_target():
    x = _counts()
    out, _, target = nz.depth_normalize(x, target=1e4)
    assert target == 1e4 and np.allclose(out.sum(axis=1), 1e4, rtol=1e-4)


# ── ensemble averaging ──────────────────────────────────────────────────────


def _frame(rows, cols, index=None):
    return pd.DataFrame(np.asarray(rows, float), columns=cols, index=index)


def test_mean_matches_columns_by_name_not_position():
    idx = pd.Index(["a", "b"])
    s1 = _frame([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], CLUSTERS, idx)
    # the same fit with the clusters listed in another order (frequency order)
    s2 = s1[[CLUSTERS[2], CLUSTERS[0], CLUSTERS[1]]]
    mean = mean_probabilities([s1, s2])
    assert list(mean.columns) == sorted(CLUSTERS)
    assert np.allclose(mean.to_numpy(), s1[sorted(CLUSTERS)].to_numpy())
    # positional averaging would have mixed the clusters
    naive = (s1.to_numpy() + s2.to_numpy()) / 2
    assert not np.allclose(naive, s1.to_numpy())


def test_mean_of_normalized_rows_picks_the_consistent_second_choice():
    idx = pd.RangeIndex(1)
    # two seeds disagree on the argmax (Kenyon, Medulla) but agree Astrocyte-like
    # glia is a strong second; the ensemble takes it
    a = _frame([[0.5, 0.4, 0.1]], CLUSTERS, idx)
    b = _frame([[0.1, 0.4, 0.5]], CLUSTERS, idx)
    c = _frame([[0.3, 0.4, 0.3]], CLUSTERS, idx)
    # rows are scaled by different factors: each is normalized before averaging
    mean = mean_probabilities([a * 3.0, b, c * 0.5])
    assert np.allclose(mean.sum(axis=1), 1.0)
    want = (a.to_numpy() + b.to_numpy() + c.to_numpy()) / 3
    assert np.allclose(mean[CLUSTERS].to_numpy(), want)
    top = lambda f: f.columns[f.to_numpy().argmax(axis=1)[0]]  # noqa: E731
    assert [top(a), top(b)] == ["Kenyon cells", "Medulla neurons"]
    assert top(mean) == "Astrocyte-like glia"


def test_mean_refuses_mismatched_seeds():
    idx = pd.Index(["a", "b"])
    s1 = _frame([[1, 0, 0], [0, 1, 0]], CLUSTERS, idx)
    with pytest.raises(ValueError, match="cluster names"):
        mean_probabilities([s1, s1.rename(columns={CLUSTERS[0]: "Other"})])
    with pytest.raises(ValueError, match="same cells"):
        mean_probabilities([s1, s1.set_axis(["a", "z"], axis=0)])
    with pytest.raises(ValueError, match="same cells"):
        mean_probabilities([s1, s1.iloc[:1]])
    with pytest.raises(ValueError, match="no seeds"):
        mean_probabilities([])


def test_label_qc_flags_and_labels():
    p = _frame([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25]], CLUSTERS)
    qc = compute_label_qc(p, ct_labels=list(p.columns))
    assert list(qc["tangram_cell_type"]) == ["Kenyon cells", "Kenyon cells"]
    assert list(qc["tangram_label_qc"]) == ["confident", "ambiguous"]


# ── the script: members on disk ─────────────────────────────────────────────


@pytest.fixture(scope="module")
def script():
    pytest.importorskip("h5py")
    spec = importlib.util.spec_from_file_location(
        "_tse", REPO / "scripts/identity/tangram_seed_ensemble.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _member(path, probs, cols, passed=True):
    n = len(probs)
    a = ad.AnnData(
        X=np.zeros((n, 2), np.float32),
        obs=pd.DataFrame(
            {
                "slice_name": ["s1"] * n,
                "cell_id": np.arange(n),
                "leiden": ["0", "0", "1"][:n],
            },
            index=["c0", "c0", "c2"][:n],  # repeated obs_names, as in the atlas
        ),
    )
    a.obsm["tangram_ct_pred"] = pd.DataFrame(probs, columns=cols, index=a.obs_names)
    a.uns["column_identity_check"] = {"passed": passed, "trace_ratio": 0.99}
    a.write_h5ad(path)
    return path


def test_ensemble_reads_members_and_averages_by_name(script, tmp_path):
    p1 = [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.1, 0.8]]
    cols2 = [CLUSTERS[2], CLUSTERS[0], CLUSTERS[1]]  # same fit, other column order
    p2 = [[0.1, 0.5, 0.4], [0.1, 0.3, 0.6], [0.7, 0.2, 0.1]]
    paths = {
        42: _member(tmp_path / "s42.h5ad", p1, CLUSTERS),
        43: _member(tmp_path / "s43.h5ad", p2, cols2),
    }
    mean = script.ensemble(paths)
    want = (
        pd.DataFrame(p1, columns=CLUSTERS)[sorted(CLUSTERS)].to_numpy()
        + pd.DataFrame(p2, columns=cols2)[sorted(CLUSTERS)].to_numpy()
    ) / 2
    assert np.allclose(mean.to_numpy(), want)
    assert list(mean.index) == ["c0", "c0", "c2"]


def test_ensemble_refuses_a_failed_gate_and_different_cells(script, tmp_path):
    good = _member(tmp_path / "g.h5ad", [[1, 0, 0]] * 3, CLUSTERS)
    bad = _member(tmp_path / "b.h5ad", [[1, 0, 0]] * 3, CLUSTERS, passed=False)
    with pytest.raises(SystemExit, match="gate"):
        script.ensemble({42: good, 43: bad})
    short = _member(tmp_path / "s.h5ad", [[1, 0, 0]] * 2, CLUSTERS)
    with pytest.raises(SystemExit, match="cells differ"):
        script.ensemble({42: good, 43: short})


def test_parse_seeds(script):
    assert script.parse_seeds("42-51") == list(range(42, 52))
    assert script.parse_seeds("42,45,47") == [42, 45, 47]
    with pytest.raises(ValueError):
        script.parse_seeds("42,42")

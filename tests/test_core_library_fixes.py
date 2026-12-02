"""Regression tests for the minor core-library fixes (vote rules, paths, DE input)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bimp_st import cluster_labels as cl
from bimp_st import paths


class Obs:
    def __init__(self, obs: pd.DataFrame):
        self.obs = obs.copy()
        self.n_obs = len(obs)


def one_cluster(labels):
    return Obs(
        pd.DataFrame({"leiden": ["0"] * len(labels), "tangram_cell_type": labels})
    )


def hv(labels):
    a = one_cluster(labels)
    t = cl.hierarchical_vote(a, dst="v")
    return a.obs.v.iloc[0], t.iloc[0]


def test_exact_lead_ratio_passes_whatever_the_cluster_size():
    # 3 vs 2 of 10 is exactly 1.5x (0.3 / 0.2 is 1.4999999999999998 in floats)
    glia = ["Perineurial glia"] * 3 + ["Cortex glia"] * 2
    rest10 = ["Hemocytes"] * 2 + ["Photoreceptors"] * 2 + ["Other neurons"]
    lab10, row10 = hv(glia + rest10)
    assert lab10 == "Perineurial glia"
    assert "fine lead" in row10["why"]
    # 3 vs 2 of 7 always passed; same call
    lab7, _ = hv(glia + ["Hemocytes"] * 2)
    assert lab7 == "Perineurial glia"


def test_fine_lead_must_sit_in_the_pooled_majority():
    # OL 4/11 leads the top glial subtype (2/11) 2x, but glia hold 7/11
    labels = (
        ["OL_1"] * 3
        + ["OL_2"]
        + ["Astrocyte-like glia"] * 2
        + ["Perineurial glia"] * 2
        + ["Cortex glia"] * 2
        + ["Other glia"]
    )
    lab, row = hv(labels)
    assert lab == "Glia"
    assert row["pooled_top"] == "Glia"


def test_pooled_tie_is_undecided_not_alphabetical():
    # pooled Glia 4/8 vs Kenyon cells 4/8, no fine label near the floor
    labels = (
        ["Perineurial glia"] * 2
        + ["Cortex glia"] * 2
        + ["Large-type Kenyon cells"] * 2
        + ["Middle-type Kenyon cells"] * 2
    )
    for order in (labels, labels[::-1]):
        assert hv(order)[0] == "Mixed"
    a = one_cluster(["Perineurial glia"] * 3 + ["OL_1"] * 3)
    cl.cluster_vote(a, min_purity=0.4, dst="v")
    assert a.obs.v.iloc[0] == "Mixed"


def test_missing_cluster_ids_are_not_a_cluster_called_nan():
    obs = pd.DataFrame(
        {
            "leiden": ["0", "0", "0", np.nan, np.nan],
            "tangram_cell_type": ["Hemocytes"] * 3 + ["Photoreceptors"] * 2,
        }
    )
    for fn in (cl.hierarchical_vote, cl.cluster_vote):
        a = Obs(obs)
        with pytest.warns(UserWarning, match="missing"):
            tab = fn(a, dst="v")
        assert "nan" not in set(tab.index)
        assert a.obs.v.iloc[:3].tolist() == ["Hemocytes"] * 3
        assert a.obs.v.iloc[3:].isna().all()


CANONICAL_VOTE = Path(__file__).parent / "data" / "canonical_cluster_vote.tsv"
#: The rebuilt run's 30-cluster vote (also results/labels/<tag>/cluster_vote.csv).
REBUILT_VOTE = (
    Path(__file__).parent
    / "data"
    / f"canonical_cluster_vote_{paths.REBUILT_TANGRAM_TAG}.tsv"
)


@pytest.mark.parametrize(
    "obj,fixture",
    [(paths.LEGACY_TANGRAM, CANONICAL_VOTE), (paths.REBUILT_TANGRAM, REBUILT_VOTE)],
    ids=["legacy_32", "rebuilt_30"],
)
def test_canonical_cluster_labels_are_unchanged(obj, fixture):
    """The labels of each run's clusters (legacy 32, rebuilt 30) must not move."""
    if not obj.exists():
        pytest.skip(f"{obj.name} not available")
    pytest.importorskip("h5py")
    from bimp_st.io import read_obs

    obs = read_obs(obj)[["leiden", "tangram_cell_type"]].copy()
    want = pd.read_csv(fixture, sep="\t", dtype={"cluster": str}).set_index(
        "cluster"
    )
    tab = cl.hierarchical_vote(Obs(obs), dst="v")
    cvt = cl.cluster_vote(Obs(obs), dst="cv")
    assert tab["label"].reindex(want.index).tolist() == want["hier"].tolist()
    assert tab["n"].reindex(want.index).tolist() == want["n"].tolist()
    assert cvt["voted"].reindex(want.index).tolist() == want["cluster_vote"].tolist()


def test_keyed_obs_column_refuses_superseded_objects(tmp_path, monkeypatch):
    sup = tmp_path / "_superseded"
    sup.mkdir()
    (sup / "old.h5ad").write_bytes(b"")
    link = tmp_path / "looks_current.h5ad"
    link.symlink_to(sup / "old.h5ad")
    monkeypatch.setattr(paths, "SUPERSEDED_DIR", sup)
    target = pd.DataFrame({"slice_name": ["a"], "cell_id": [1]})
    for p in (sup / "old.h5ad", link):
        with pytest.raises(ValueError, match="superseded|_superseded"):
            paths.keyed_obs_column(target, path=p)


def test_gene_mapping_missing_csv_raises(tmp_path):
    from bimp_st.utils.gene_mapping import load_gene_mapping

    with pytest.raises(FileNotFoundError):
        load_gene_mapping(tmp_path / "nope.csv")


def test_caste_de_fit_refuses_non_integer_counts():
    from bimp_st import caste_de as cd

    samples = [f"BIMP_{c}_t{t}" for c in ("Queen", "Worker") for t in (1, 2, 3)]
    counts = pd.DataFrame(2.5, index=samples, columns=["g1", "g2"])
    with pytest.raises(ValueError, match="integer"):
        cd.fit(counts, nuclei=pd.Series(100, index=samples))

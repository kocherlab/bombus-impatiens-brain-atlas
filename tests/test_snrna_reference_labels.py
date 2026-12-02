"""The tracked snRNA-seq reference label table and the deposit export that reads it."""

from __future__ import annotations

import hashlib
import importlib
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import paths
from bimp_st.cluster_labels import (
    UNRESOLVED_TYPE_COLOR,
    UNRESOLVED_TYPE_KEY,
    UNRESOLVED_TYPE_NAME,
)

LABELS = paths.REPO / "data/annotations/snrna_reference/labels.csv.gz"
PROVENANCE = paths.REPO / "data/annotations/snrna_reference/provenance.json"
#: nuclei per sample in the combined reference (build_staging.geo_sheet)
SAMPLES = {
    "BIMP_Queen_t1": 6208,
    "BIMP_Queen_t2": 8971,
    "BIMP_Queen_t3": 8825,
    "BIMP_Worker_t1": 9681,
    "BIMP_Worker_t2": 8368,
    "BIMP_Worker_t3": 11177,
    "BIMP_Queen_OpticLobe": 12312,
    "BIMP_Worker_OpticLobe": 7921,
}


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(LABELS, dtype=str, keep_default_na=False)


@pytest.fixture
def exporter(monkeypatch, tmp_path):
    monkeypatch.setenv("BIMP_DEPOSIT_STAGING", str(tmp_path))
    return importlib.import_module("deposit.export_snrna_reference")


def test_table_holds_every_reference_nucleus(table):
    assert len(table) == 73_463
    assert not table.obs_name.duplicated().any()
    assert table.tissue.value_counts().to_dict() == {
        "CentralBrain": 53_230,
        "OpticLobe": 20_233,
    }
    assert table.groupby("sample").size().to_dict() == SAMPLES
    assert (table != "").all().all()


def test_exactly_one_cluster_is_relabeled(table):
    moved = table[table.cell_type != table.cell_type_source_label]
    assert len(moved) == 1_215
    assert moved.reference_cluster.unique().tolist() == ["CB_14"]
    assert (table.reference_cluster == "CB_14").sum() == 1_215
    assert set(moved.cell_type) == {UNRESOLVED_TYPE_NAME}
    assert set(moved.major_cell_type) == {UNRESOLVED_TYPE_NAME}
    assert set(moved.cell_type_source_label) == {"Other"}
    assert (table.cell_type == UNRESOLVED_TYPE_NAME).sum() == 1_215
    assert (table.major_cell_type == UNRESOLVED_TYPE_NAME).sum() == 1_215


def test_other_populations_and_labels_are_untouched(table):
    counts = table.cell_type.value_counts()
    for name, n in {
        "Other glia": 410,
        "Other neurons": 2_097,
        "Other Kenyon cells": 1_441,
        "Anterodorsal projection neurons": 3_481,
    }.items():
        assert counts[name] == n
    assert "Other" not in set(table.cell_type) | set(table.major_cell_type)
    for c in ("cell_type", "major_cell_type", "cell_type_source_label"):
        assert not table[c].str.contains(UNRESOLVED_TYPE_KEY, regex=False).any()
        assert not table[c].str.contains(r"\s{2,}|\n").any()


def test_provenance_matches_the_table(table):
    prov = json.loads(PROVENANCE.read_text())
    assert prov["table_md5"] == hashlib.md5(LABELS.read_bytes()).hexdigest()
    assert prov["n_rows"] == len(table)
    assert prov["checks"]["relabeled_nuclei"] == 1_215
    assert prov["checks"]["relabeled_cluster"] == "CB_14"
    for src in prov["sources"].values():
        assert src["site_key"] == "snrna_source"
        assert not src["path"].startswith(("/", "~"))
        assert len(src["md5"]) == 32
    assert "/" + "Genomics" not in PROVENANCE.read_text()


def _toy(n=12):
    names = [f"n{i}" for i in range(n)]
    ct = (
        ["Large-type Kenyon cells"] * 4 + [UNRESOLVED_TYPE_KEY] * 3 + ["Other glia"] * 5
    )
    major = ["Kenyon cells"] * 4 + ["Projection neurons"] * 3 + ["Glia"] * 5
    counts = sp.csr_matrix(np.arange(n * 5, dtype=np.float32).reshape(n, 5))
    a = ad.AnnData(
        counts.copy(),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(ct),
                "major_cell_type": pd.Categorical(major),
                "sample": "s",
            },
            index=names,
        ),
    )
    a.layers["counts"] = counts.copy()
    a.uns["cell_type_colors"] = ["#111111", "#222222", "#333333"]
    a.uns["major_cell_type_colors"] = ["#aaaaaa", "#bbbbbb", "#cccccc"]
    lab = pd.DataFrame(
        {
            "cell_type": [
                UNRESOLVED_TYPE_NAME if c == UNRESOLVED_TYPE_KEY else c for c in ct
            ],
            "major_cell_type": [
                UNRESOLVED_TYPE_NAME if c == UNRESOLVED_TYPE_KEY else m
                for c, m in zip(ct, major, strict=True)
            ],
            "cell_type_source_label": [
                "Other" if c == UNRESOLVED_TYPE_KEY else c for c in ct
            ],
        },
        index=pd.Index(names, name="obs_name"),
    ).iloc[::-1]  # the join is by obs_name, not position
    return a, counts, lab


def test_export_relabels_by_obs_name_and_keeps_counts(exporter):
    a, counts, lab = _toy()
    rep = exporter.apply_labels(a, lab)
    assert rep["relabeled"] == 3
    ct = a.obs["cell_type"].astype(str)
    assert (ct == UNRESOLVED_TYPE_NAME).sum() == 3
    assert UNRESOLVED_TYPE_KEY not in a.obs["cell_type"].cat.categories
    assert (
        (a.obs["major_cell_type"].astype(str)[ct == UNRESOLVED_TYPE_NAME])
        .eq(UNRESOLVED_TYPE_NAME)
        .all()
    )
    assert (
        (a.obs["cell_type_source_label"].astype(str)[ct == UNRESOLVED_TYPE_NAME])
        .eq("Other")
        .all()
    )
    # colours follow their category by name; the renamed one keeps its colour
    cols = dict(
        zip(a.obs["cell_type"].cat.categories, a.uns["cell_type_colors"], strict=True)
    )
    assert cols[UNRESOLVED_TYPE_NAME] == "#222222"
    assert cols["Other glia"] == "#333333"
    mcols = dict(
        zip(
            a.obs["major_cell_type"].cat.categories,
            a.uns["major_cell_type_colors"],
            strict=True,
        )
    )
    assert mcols == {
        "Kenyon cells": "#bbbbbb",
        "Glia": "#aaaaaa",
        UNRESOLVED_TYPE_NAME: UNRESOLVED_TYPE_COLOR,
    }
    assert (a.layers["counts"] != counts).nnz == 0
    assert (a.X != counts).nnz == 0


def test_export_refuses_any_other_label_change(exporter):
    a, _, lab = _toy()
    lab.loc["n0", "cell_type"] = "Small-type Kenyon cells"
    with pytest.raises(SystemExit, match="beyond the rename"):
        exporter.apply_labels(a, lab)
    a, _, lab = _toy()
    lab.loc["n11", "major_cell_type"] = "Other"
    with pytest.raises(SystemExit, match="off the cluster"):
        exporter.apply_labels(a, lab)
    a, _, lab = _toy()
    with pytest.raises(SystemExit, match="missing from the label table"):
        exporter.apply_labels(a, lab.drop(index="n3"))


def test_staging_lists_what_the_export_writes(exporter, monkeypatch, tmp_path):
    monkeypatch.setenv("BIMP_DEPOSIT_STAGING", str(tmp_path))
    bs = importlib.import_module("deposit.build_staging")
    assert set(bs.SNRNA_EXPORTS) == set(exporter.OUTPUTS)
    assert bs.SNRNA_OUT == exporter.OUT_REL
    src = (paths.REPO / "scripts/deposit/build_staging.py").read_text()
    assert '"data/sn"' not in src


def test_public_tangram_columns_print_display_names(monkeypatch, tmp_path):
    monkeypatch.setenv("BIMP_DEPOSIT_STAGING", str(tmp_path))
    ex = importlib.import_module("deposit.export_public_objects")
    a = ad.AnnData(np.zeros((2, 1), dtype=np.float32))
    a.obsm["tangram_ct_pred"] = pd.DataFrame(
        np.ones((2, 2)), columns=["Hemocytes", UNRESOLVED_TYPE_KEY], index=a.obs_names
    )
    assert ex.display_obsm_columns(a) == {UNRESOLVED_TYPE_KEY: UNRESOLVED_TYPE_NAME}
    assert list(a.obsm["tangram_ct_pred"].columns) == [
        "Hemocytes",
        UNRESOLVED_TYPE_NAME,
    ]

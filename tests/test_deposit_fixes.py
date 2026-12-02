"""Deposit export guards: counts through the crosswalk, never-empty region flags."""

from __future__ import annotations

import importlib

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import nine_region_common as nrc
from bimp_st import paths


@pytest.fixture
def exporter(monkeypatch, tmp_path):
    monkeypatch.setenv("BIMP_DEPOSIT_STAGING", str(tmp_path))
    return importlib.import_module("deposit.export_public_objects")


def _toy(n_cells=30):
    cw = pd.read_csv(paths.PANEL_CROSSWALK).head(4)
    rng = np.random.default_rng(0)
    counts = rng.poisson(3, size=(n_cells, 4)).astype(np.float32)
    raw = ad.AnnData(
        sp.csr_matrix(counts),
        var=pd.DataFrame(index=[f"{p}|MGEN_{i}" for i, p in enumerate(cw.np31_id)]),
    )
    # X keeps three genes, in a different order, under lower-cased v4.3 ids
    order = [2, 0, 3]
    a = ad.AnnData(
        np.ones((n_cells, 3), dtype=np.float32),
        var=pd.DataFrame(index=[cw.v43_id.iloc[i].lower() for i in order]),
    )
    a.raw = raw
    return a, counts, order


def test_counts_follow_gene_ids_not_positions(exporter):
    a, counts, order = _toy()
    mat, how = exporter.counts_through_crosswalk(a)
    assert np.array_equal(mat.toarray(), counts[:, order])
    assert "1 probe(s)" in how


def test_counts_refuse_a_gene_without_a_probe(exporter):
    a, _, _ = _toy()
    a.var_names = ["bimp_v4.3_nope", *a.var_names[1:]]
    with pytest.raises(SystemExit, match="without a probe"):
        exporter.counts_through_crosswalk(a)


def test_counts_refuse_non_integer_raw(exporter):
    a, _, _ = _toy()
    a.raw.X.data = a.raw.X.data + 0.5
    with pytest.raises(SystemExit, match="integer"):
        exporter.counts_through_crosswalk(a)


def test_export_asks_for_all_eight_regions(exporter):
    assert len(exporter.EXPORT_REGIONS) == 8
    assert "central_complex" in exporter.EXPORT_REGIONS


def test_region_flags_refuse_an_empty_vocabulary(monkeypatch):
    monkeypatch.setattr(nrc, "all_regions", lambda source="v2": [])
    with pytest.raises(SystemExit, match="vocabulary is empty"):
        nrc.attach_region_flags(ad.AnnData(np.zeros((1, 1))))


def test_region_flags_refuse_a_region_missing_from_the_table(monkeypatch):
    tab = pd.DataFrame({"slice_name": ["s"], "cell_id": ["c"], "in_kc_oc": [True]})
    monkeypatch.setattr(nrc, "flags_table", lambda: tab)
    a = ad.AnnData(np.zeros((1, 1)))
    a.obs["slice_name"], a.obs["cell_id"] = ["s"], ["c"]
    with pytest.raises(SystemExit, match="lamina"):
        nrc.attach_region_flags(a, regions=["kc_oc", "lamina"])
    assert nrc.attach_region_flags(a, regions=["kc_oc"]) == ["in_kc_oc"]


def test_staging_refuses_placeholder_sccoda_tables(monkeypatch, tmp_path):
    monkeypatch.setenv("BIMP_DEPOSIT_STAGING", str(tmp_path))
    bs = importlib.import_module("deposit.build_staging")
    rel = "figures/fig2/abundance_tangram_ct.csv"
    root = tmp_path / "fake_root"
    (root / "results/figures/fig2").mkdir(parents=True)
    monkeypatch.setattr(bs, "REPO", root)
    f = root / "results" / rel
    old = pd.DataFrame(
        {
            "cluster": ["a", "b"],
            "log2fc": [0.0, 0.0],
            "p_adj": [0.5, 0.5],
            "credible": [False, False],
            "method": "scCODA",
        }
    )
    old.to_csv(f, index=False)
    with pytest.raises(SystemExit, match="placeholder"):
        bs.check_source_table(rel)
    old.assign(log2fc=np.nan, p_adj=np.nan).to_csv(f, index=False)
    bs.check_source_table(rel)


def test_public_uns_refuses_absolute_paths(exporter):
    uns = {
        "tangram_ensemble": {"members": ["a_tangram.h5ad", "/opt/run/b.h5ad"]},
        "deposit_provenance": {"source": "combined_clustered_x_tangram.h5ad"},
        "nested": [{"p": "~/y"}],
    }
    assert exporter.absolute_paths(uns) == [
        "uns['tangram_ensemble']['members'][1]",
        "uns['nested'][0]['p']",
    ]
    assert exporter.absolute_paths({"ok": "relative/path", "n": 3}) == []
    ens = (paths.REPO / "scripts/identity/tangram_seed_ensemble.py").read_text()
    assert '"members": [Path(p).name for p in paths.values()]' in ens


def test_public_ids_use_the_crosswalk_spelling(exporter):
    a, _, order = _toy()
    a.uns["training_genes"] = np.array(list(a.var_names))
    n = exporter.restore_id_case(a)
    cw = pd.read_csv(paths.PANEL_CROSSWALK)
    assert n == 3
    assert list(a.var_names) == [cw.v43_id.iloc[i] for i in order]
    assert list(a.uns["training_genes"]) == list(a.var_names)

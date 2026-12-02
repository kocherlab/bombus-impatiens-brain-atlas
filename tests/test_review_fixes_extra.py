"""Aligned-frame cache key, the LOO-CV null's matrix choice, run tags in uns,
and the documents the code cites."""

import importlib
import re
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _obj(path, xy, method=None):
    a = ad.AnnData(X=np.zeros((len(xy), 1), np.float32))
    a.obsm["spatial_aligned"] = np.asarray(xy, float)
    a.write_h5ad(path)
    if method:
        with h5py.File(path, "r+") as f:
            f.attrs["alignment_method"] = method
    return path


def test_aligned_frame_key_follows_coordinates_and_method(tmp_path):
    from bimp_st.robust_align import aligned_frame_key

    xy = np.arange(20.0).reshape(10, 2)
    k0 = aligned_frame_key(_obj(tmp_path / "a.h5ad", xy))
    assert k0 == aligned_frame_key(_obj(tmp_path / "b.h5ad", xy))
    assert k0 != aligned_frame_key(_obj(tmp_path / "c.h5ad", xy + 1e-6))
    assert k0 != aligned_frame_key(_obj(tmp_path / "d.h5ad", xy, "robust_s0-9"))


def test_registration_cache_rebuilds_on_another_frame(tmp_path, monkeypatch):
    m = importlib.import_module("atlas.paste3_registration_accuracy")
    assert "canon2_sq_ens10" in m.CACHE.name or "{" not in m.CACHE.name
    cache = tmp_path / "_cache.npz"
    monkeypatch.setattr(m, "CACHE", cache)
    monkeypatch.setattr(m, "_newest_input_mtime", lambda: 0.0)
    built = []

    def fake_build():
        built.append(1)
        np.savez(
            cache,
            raw_um=np.zeros(1),
            aligned_um=np.zeros(1),
            in_al=np.zeros(1),
            al_traced=np.zeros(1),
            frame_key=np.array(m.frame_key()),
        )

    monkeypatch.setattr(m, "build_cache", fake_build)
    monkeypatch.setattr(m, "frame_key", lambda path=None: "frame-A")
    m.load_cache()
    m.load_cache()
    assert len(built) == 1  # same frame: reused
    monkeypatch.setattr(m, "frame_key", lambda path=None: "frame-B")
    m.load_cache()
    assert len(built) == 2  # promoted frame: rebuilt


def test_loocv_null_never_guesses_its_matrix():
    m = importlib.import_module("identity.loocv_null")
    assert m.null_a_matrix({"spatial_input": "sqrt"}, legacy=False) == "run"
    assert m.null_a_matrix({"spatial_input": "expm1_x"}, legacy=False) == "legacy"
    assert m.null_a_matrix(None, legacy=True) == "legacy"
    with pytest.raises(SystemExit, match="no LOO-CV run record"):
        m.null_a_matrix(None, legacy=False)
    with pytest.raises(SystemExit, match="cannot tell"):
        m.null_a_matrix({"spatial_input": "weird"}, legacy=False)


def test_rebuild_writes_its_run_tag():
    ens = importlib.import_module("identity.tangram_seed_ensemble")
    assert (
        ens.rebuild_tag_of(
            Path("results/tangram/combined_clustered_canon2_sq_ens10_tangram.h5ad")
        )
        == "canon2_sq_ens10"
    )
    with pytest.raises(SystemExit):
        ens.rebuild_tag_of(Path("other.h5ad"))
    launcher = (REPO / "scripts/identity/run_canonical_rebuild.sh").read_text()
    assert launcher.count('--rebuild-tag "$ENSEMBLE_TAG"') == 2
    src = (REPO / "scripts/identity/tangram_seed_ensemble.py").read_text()
    assert 'base.uns["bimp_rebuild_tag"]' in src


DOC = re.compile(r"docs/[\w./-]+\.md")


def test_every_cited_doc_exists():
    missing = set()
    for root in ("src", "scripts", "pipelines"):
        for f in (REPO / root).rglob("*"):
            if f.suffix not in (".py", ".sh", ".smk") and f.name != "Snakefile":
                continue
            for d in DOC.findall(f.read_text(errors="replace")):
                if not (REPO / d).exists():
                    missing.add(f"{f.relative_to(REPO)} -> {d}")
    assert not missing, sorted(missing)


def test_vote_tables_fixture_matches_label_dir_if_present():
    from bimp_st import paths

    t = paths.REBUILT_LABELS / "cluster_vote.csv"
    if not t.exists():
        pytest.skip("no rebuilt label tables")
    fx = pd.read_csv(
        REPO / "tests/data/canonical_cluster_vote_canon2_sq_ens10.tsv",
        sep="\t",
        dtype={"cluster": str},
    ).set_index("cluster")
    lab = pd.read_csv(t, dtype={"cl": str}).set_index("cl")
    assert (lab["label"].reindex(fx.index) == fx["hier"]).all()

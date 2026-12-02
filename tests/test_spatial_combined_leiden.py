"""SPATIAL_COMBINED carries the clustering of CANONICAL_TANGRAM; X readers get
expression, not the Tangram input; the LOO-CV null uses the LOO-CV's own matrix.

The first test reads the real objects (obs only, via h5py) and is skipped only
where they are not on disk. The others are synthetic.
"""

import json
import re
import types
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import paths
from bimp_st.loocv_input import (
    cell_keys,
    keys_md5,
    observed_input,
    read_spatial_cells,
    spatial_cells_path,
    write_spatial_cells,
)
from bimp_st.normalize import (
    cp10k,
    depth_normalize,
    expression_matrix,
    read_expression_matrix,
    transform_input,
)
from bimp_st.tangram_reference import check_input_scale, spatial_input

REPO = Path(__file__).resolve().parents[1]
SEED = 20261121


def _paths_with(source):
    text = (REPO / "src/bimp_st/paths.py").read_text()
    old = 'CANONICAL_TANGRAM_SOURCE = "rebuilt"'
    assert text.count(old) == 1
    mod = types.ModuleType("_paths_" + source)
    mod.__file__ = str(REPO / "src/bimp_st/paths.py")
    exec(
        compile(
            text.replace(old, f'CANONICAL_TANGRAM_SOURCE = "{source}"'),
            mod.__file__,
            "exec",
        ),
        mod.__dict__,
    )
    return mod


def _keys_and_leiden(path):
    import h5py
    from anndata.io import read_elem

    with h5py.File(path, "r") as h:
        o = h["obs"]
        df = pd.DataFrame(
            {
                k: np.asarray(read_elem(o[k])).astype(str)
                for k in ("slice_name", "cell_id", "leiden")
            }
        )
    return cell_keys(df), df["leiden"].to_numpy()


# ── A: one clustering ───────────────────────────────────────────────────────


def test_spatial_combined_switches_with_the_canonical_run():
    assert paths.SPATIAL_COMBINED == paths.REBUILT_COMBINED
    assert paths.REBUILT_COMBINED == (
        paths.RESULTS / "spatial_combined" / "canon2" / "combined_clustered.h5ad"
    )
    old = _paths_with("legacy")
    assert old.SPATIAL_COMBINED == old.LEGACY_COMBINED
    assert old.SPATIAL_COMBINED == (
        REPO / "pipelines/combined_atlas/data/combined_clustered.h5ad"
    )
    assert old.V43_LOOKUP == paths.V43_LOOKUP  # not tied to the switched object
    assert paths.V43_LOOKUP.parent == paths.COMBINED_DATA_DIR


@pytest.mark.parametrize("source", ["rebuilt", "legacy"])
def test_spatial_combined_and_canonical_tangram_share_leiden(source):
    """Same cells in the same order, keyed on (slice_name, cell_id), and the same
    Leiden code for every cell: every vote that takes labels from one and leiden
    from the other is then consistent (and so is a positional label copy)."""
    pytest.importorskip("h5py")
    p = paths if source == "rebuilt" else _paths_with("legacy")
    for f in (p.SPATIAL_COMBINED, p.CANONICAL_TANGRAM):
        if not f.exists():
            pytest.skip(f"{f} not on disk")
    k_sp, l_sp = _keys_and_leiden(p.SPATIAL_COMBINED)
    k_tg, l_tg = _keys_and_leiden(p.CANONICAL_TANGRAM)
    assert len(set(k_sp)) == len(k_sp) and len(set(k_tg)) == len(k_tg)
    assert set(k_sp) == set(k_tg)
    assert (k_sp == k_tg).all(), "row order differs: positional label copies break"
    pos = pd.Index(k_sp).get_indexer(k_tg)
    assert (l_sp[pos] == l_tg).all()


def test_mixing_the_legacy_clustering_with_the_rebuilt_labels_is_caught():
    """The check above fails on the pairing the review found (legacy combined
    object, rebuilt Tangram object)."""
    pytest.importorskip("h5py")
    for f in (paths.LEGACY_COMBINED, paths.REBUILT_TANGRAM):
        if not f.exists():
            pytest.skip(f"{f} not on disk")
    k_sp, l_sp = _keys_and_leiden(paths.LEGACY_COMBINED)
    k_tg, l_tg = _keys_and_leiden(paths.REBUILT_TANGRAM)
    pos = pd.Index(k_sp).get_indexer(k_tg)
    assert (pos >= 0).all()
    assert not (l_sp[pos] == l_tg).all()


LITERAL = re.compile(r"combined_clustered\.h5ad[\"']")
#: Producers that write the combined object, and the legacy LOO-CV reader.
PRODUCERS = {
    "scripts/atlas/cluster_spatial_atlas.py",
    "src/bimp_st/paths.py",
}


def test_no_reader_hardcodes_the_legacy_combined_object():
    bad = []
    for f in list((REPO / "scripts").rglob("*.py")) + list(
        (REPO / "src").rglob("*.py")
    ):
        rel = str(f.relative_to(REPO))
        if rel in PRODUCERS:
            continue
        lines = f.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.lstrip().startswith("#") or not LITERAL.search(line):
                continue
            if "combined_atlas" in line or (i and "combined_atlas" in lines[i - 1]):
                bad.append(f"{rel}:{i + 1}")
    assert not bad, f"read paths.SPATIAL_COMBINED instead: {bad}"


def test_rebuild_and_loocv_launchers_use_the_rebuilt_combined_dir():
    rebuild = (REPO / "scripts/identity/run_canonical_rebuild.sh").read_text()
    loocv = (REPO / "scripts/identity/run_loocv_sharded.sh").read_text()
    rel = paths.REBUILT_COMBINED_DIR.relative_to(paths.REPO)
    assert f'DATA="$REPO/{rel.parent}/$TAG"' in rebuild
    assert f"TAG={paths.REBUILT_COMBINED_TAG}\n" in rebuild
    assert f'DATA_DIR="${{DATA_DIR:-$REPO/{rel}}}"' in loocv
    assert '--data-dir "$DATA_DIR"' in loocv


# ── B: expression, not the Tangram input ─────────────────────────────────────


def _tangram_like(n=200, g=12, input_kind="sqrt"):
    rng = np.random.default_rng(SEED)
    counts = rng.poisson(rng.gamma(1.0, 2.0, size=(n, g))).astype(np.float32)
    counts[:, 0] += 1  # no empty rows
    x, _, _ = depth_normalize(counts)
    a = ad.AnnData(X=np.asarray(transform_input(x, input_kind), dtype=np.float32))
    a.var_names = [f"g{i}" for i in range(g)]
    a.layers["counts"] = sp.csr_matrix(counts)
    a.uns["tangram_spatial_input"] = input_kind
    a.uns["bimp_norm"] = {"transform": "log1p", "passes": 1}  # stale, inherited
    return a, counts


def test_expression_matrix_is_cp10k_of_counts_for_a_tangram_input_object():
    a, counts = _tangram_like()
    e = expression_matrix(a).toarray()
    np.testing.assert_allclose(e.sum(1), 1e4, rtol=1e-5)
    np.testing.assert_allclose(e, cp10k(counts).toarray(), rtol=1e-6)
    assert not np.allclose(e, np.asarray(a.X))
    # a legacy object (no input key) keeps X as stored
    b = ad.AnnData(X=np.asarray(e))
    b.var_names = a.var_names
    np.testing.assert_array_equal(expression_matrix(b).toarray(), e)


def test_read_expression_matrix_matches_and_load_tangram_drops_stale_norm(tmp_path):
    a, counts = _tangram_like()
    f = tmp_path / "combined_clustered_x_tangram.h5ad"
    a.write_h5ad(f)
    e, var = read_expression_matrix(f)
    assert list(var) == list(a.var_names)
    np.testing.assert_allclose(e.toarray(), cp10k(counts).toarray(), rtol=1e-6)
    loaded = paths.load_tangram(f)
    assert "bimp_norm" not in loaded.uns
    assert loaded.uns["tangram_spatial_input"] == "sqrt"


def test_spatial_input_checks_the_labelled_scale():
    a, _ = _tangram_like()
    spatial_input(a, "sqrt")  # consistent: kept
    check_input_scale(a.X, "sqrt")
    b, _ = _tangram_like()
    b.X = expression_matrix(b).toarray()  # a stale label on another matrix
    with pytest.raises(ValueError, match="not that input"):
        spatial_input(b, "sqrt")


def test_train_and_ensemble_drop_the_inherited_norm_record():
    tm = (REPO / "pipelines/combined_atlas/tangram_mapping.py").read_text()
    ens = (REPO / "scripts/identity/tangram_seed_ensemble.py").read_text()
    assert "adata_sp_sub.uns.pop(NORM_KEY, None)" in tm
    assert "base.uns.pop(NORM_KEY, None)" in ens


X_READERS = (
    "scripts/identity/loocv_null.py",
    "scripts/identity/si_tangram_validation.py",
    "scripts/kenyon/kc_subtypes_data.py",
    "viewer/export_data.py",
    "scripts/identity/prior_distortion_diagnostic.py",
)


def test_x_readers_of_the_canonical_object_read_expression():
    for rel in X_READERS:
        s = (REPO / rel).read_text()
        assert "expression_matrix" in s, rel


def test_deposit_writes_its_own_single_pass_x():
    s = (REPO / "scripts/deposit/export_public_objects.py").read_text()
    assert 'a.X = lognorm(a.layers["counts"])' in s
    assert 'a.layers["tangram_input"]' in s
    assert "expm1 of a" not in s.split("EXPRESSION_NOTE = (")[1].split(")")[0]


# ── C: the LOO-CV null on the LOO-CV's matrix ───────────────────────────────


def test_spatial_cells_round_trip_and_refuse_another_draw(tmp_path):
    obs = pd.DataFrame({"slice_name": ["s1", "s1", "s2"], "cell_id": ["a", "b", "a"]})
    md5 = write_spatial_cells(tmp_path, "combined_clustered", obs)
    assert md5 == keys_md5(cell_keys(obs))
    # a second shard with the same draw: accepted, not rewritten
    assert write_spatial_cells(tmp_path, "combined_clustered", obs) == md5
    keys = read_spatial_cells(tmp_path, "combined_clustered", md5)
    assert list(keys) == ["s1||a", "s1||b", "s2||a"]
    with pytest.raises(ValueError, match="different draw"):
        write_spatial_cells(tmp_path, "combined_clustered", obs.iloc[::-1])
    with pytest.raises(ValueError, match="not the run's draw"):
        read_spatial_cells(tmp_path, "combined_clustered", "0" * 32)
    assert spatial_cells_path(tmp_path, "combined_clustered").exists()


def test_observed_input_is_one_depth_normalization_and_one_transform():
    rng = np.random.default_rng(SEED)
    c = rng.poisson(3.0, size=(50, 8)).astype(np.float32)
    c[:, 0] += 1
    x, target = observed_input(c, "sqrt")
    np.testing.assert_allclose(np.square(x).sum(1), target, rtol=1e-5)
    assert target == float(np.median(c.sum(1)))
    raw, t2 = observed_input(c, "counts")
    assert t2 is None and np.array_equal(raw, c)


def test_cross_validate_and_the_null_share_the_observed_matrix():
    tm = (REPO / "pipelines/combined_atlas/tangram_mapping.py").read_text()
    null = (REPO / "scripts/identity/loocv_null.py").read_text()
    assert "observed_input(sp_counts, spatial_input)" in tm
    assert "write_spatial_cells(cv_dir, input_file" in tm
    for key in ('"depth_target"', '"spatial_cells_md5"'):
        assert key in tm
    assert "observed_input(counts, kind)" in null
    assert "read_spatial_cells(" in null
    assert "np.expm1" not in null.split("def run_observed")[1].split("\ndef ")[0]


def test_loocv_null_rebuilds_the_run_matrix_from_its_record(tmp_path, monkeypatch):
    """End to end on a toy object: null A equals the cosine of the matrix
    cross_validate would score on (same cells, depth target, sqrt)."""
    import importlib.util

    rng = np.random.default_rng(SEED)
    n, genes_np31 = (
        60,
        [
            "BIMP_vNP3.1_00001|MGEN_x",
            "BIMP_vNP3.1_00002|MGEN_y",
            "BIMP_vNP3.1_00003|MGEN_z",
        ],
    )
    counts = rng.poisson(4.0, size=(n, 3)).astype(np.float32) + 1
    obj = ad.AnnData(X=sp.csr_matrix(np.log1p(counts)))
    obj.var_names = genes_np31
    obj.layers["counts"] = sp.csr_matrix(counts)
    obj.obs = pd.DataFrame(
        {"slice_name": ["s"] * n, "cell_id": [f"c{i}" for i in range(n)]},
        index=[f"r{i}" for i in range(n)],
    )
    obj_path = tmp_path / "combined_clustered.h5ad"
    obj.write_h5ad(obj_path)
    drawn = obj.obs.iloc[rng.choice(n, 40, replace=False)]
    cv = tmp_path / "cv"
    cv.mkdir()
    md5 = write_spatial_cells(cv, "combined_clustered", drawn)
    genes = ["v1", "v2", "v3"]
    sel = obj.obs_names.get_indexer(drawn.index)
    want, target = observed_input(counts[np.sort(sel)], "sqrt")
    run = {
        "input_file": "combined_clustered",
        "spatial": str(obj_path),
        "spatial_input": "sqrt",
        "n_genes": 3,
        "spatial_cells_md5": md5,
        "depth_target": target,
    }
    (cv / "combined_clustered_loocv_run.json").write_text(json.dumps(run))
    spec = importlib.util.spec_from_file_location(
        "loocv_null", REPO / "scripts/identity/loocv_null.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mapping = {g.split("|")[0]: v for g, v in zip(genes_np31, genes, strict=True)}
    monkeypatch.setattr(mod, "load_gene_mapping", lambda: mapping)
    got, got_genes, _keys = mod.run_observed(
        cv / "combined_clustered_loocv_scores.csv", run, genes
    )
    assert got_genes == genes
    np.testing.assert_allclose(got, want, rtol=1e-6)
    bad = {**run, "depth_target": target * 1.01}
    with pytest.raises(SystemExit, match="depth target"):
        mod.run_observed(cv / "combined_clustered_loocv_scores.csv", bad, genes)


#: Ways a SPATIAL_COMBINED reader gets canonical labels (the rebuilt combined
#: object has no tangram_* columns; the legacy one carries pre-correction ones).
LABEL_SOURCES = (
    "keyed_obs_column",
    "percell_tangram",
    "canonical_vote",
    "CANONICAL_TANGRAM",
    "load_tangram",
    "tangram_labels_path",
    "TANGRAM_LABELS",
    "tangram_run_file",
)


def test_spatial_combined_readers_take_labels_from_a_tangram_object():
    bad = []
    for f in list((REPO / "scripts").rglob("*.py")) + [REPO / "viewer/export_data.py"]:
        s = f.read_text()
        code = "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("#"))
        if not re.search(r"SPATIAL_COMBINED|SPATIAL_H5AD", code):
            continue
        if re.search(r"[\"']tangram_cell_type[\"']", code) and not any(
            k in code for k in LABEL_SOURCES
        ):
            bad.append(str(f.relative_to(REPO)))
    assert not bad, f"labels read from the combined object itself: {bad}"


def test_no_anatomy_guided_vote_in_the_kc_box_helper():
    s = (REPO / "scripts/atlas/atlas_overview_callout_box.py").read_text()
    assert "anatomy_guided_vote(" not in s
    assert "keyed_obs_column(c, " in s


def test_train_and_loocv_default_to_the_canonical_combined_dir():
    # tangram_mapping imports these at module level; the slim CI env lacks them.
    for mod in ("matplotlib", "scanpy", "typer"):
        pytest.importorskip(mod)
    import importlib.util
    import sys

    sys.path.insert(0, str(REPO / "pipelines/combined_atlas"))
    spec = importlib.util.spec_from_file_location(
        "tm_dd", REPO / "pipelines/combined_atlas/tangram_mapping.py"
    )
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    assert tm._data_dir("", "sqrt") == paths.SPATIAL_COMBINED.parent
    assert tm._data_dir("", tm.LEGACY_INPUT) == tm.DATA_DIR
    assert tm._data_dir("/x", "sqrt") == Path("/x")
    snake = (REPO / "pipelines/combined_atlas/Snakefile").read_text()
    assert snake.count('--data-dir " + DATA_DIR') == 2

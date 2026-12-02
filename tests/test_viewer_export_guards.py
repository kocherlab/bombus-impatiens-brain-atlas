"""viewer/export_data.py inferred-gene guards, on small synthetic h5 files: a
missing input, a non-canonical mapping claimed as canonical, a wrong gene count
and a cache without (or with a different) identity each stop the export; new
files replace the old ones only after all are written."""

from __future__ import annotations

import gzip
import importlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ex():
    mp = pytest.MonkeyPatch()
    mp.setenv("BIMP_DATA_REPO", str(REPO))  # module constants resolve without site.toml
    mp.syspath_prepend(str(REPO / "viewer"))
    mp.syspath_prepend(str(REPO / "src"))
    sys.modules.pop("export_data", None)
    mod = importlib.import_module("export_data")
    yield mod
    mp.undo()


def _imputed(path: Path, ids, mapping: str | None, n_cells: int = 6) -> Path:
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f["X"] = rng.random((n_cells, len(ids)), dtype=np.float32)
        f["var/_index"] = np.array(ids, dtype="S")
        if mapping is not None:
            f["uns/provenance"] = json.dumps({"mapping": f"results/tangram/{mapping}"})
    return path


MEASURED = ["g_a", "g_b"]
IDS = ["g_a", "g_b", "g_c", "g_d", "g_e"]


@pytest.fixture
def out(tmp_path):
    d = tmp_path / "data"
    (d / "genes").mkdir(parents=True)
    return d


def test_default_input_is_the_canonical_v2_projection(ex):
    from bimp_st.paths import tangram_run_file

    assert ex.IMPUTED_H5AD.name == tangram_run_file("imputed_atlas_v2.h5ad").name
    assert ex.CANONICAL_MAPPING == tangram_run_file("tangram.h5ad").name
    assert "combined_clustered_imputed.h5ad" not in str(ex.IMPUTED_H5AD)


def test_missing_input_stops(ex, out, tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        ex.plan_imputed(out, MEASURED, tmp_path / "absent.h5ad")


def test_non_canonical_mapping_claimed_canonical_stops(ex, out, tmp_path):
    f = _imputed(tmp_path / "imp.h5ad", IDS, "combined_clustered_old_tangram.h5ad")
    with pytest.raises(SystemExit, match="records mapping"):
        ex.plan_imputed(out, MEASURED, f, claim_canonical=True)
    f = _imputed(tmp_path / "imp2.h5ad", IDS, None)
    with pytest.raises(SystemExit, match="records mapping None"):
        ex.plan_imputed(out, MEASURED, f, claim_canonical=True)


def test_gene_count_must_match(ex, out, tmp_path):
    f = _imputed(tmp_path / "imp.h5ad", IDS, ex.CANONICAL_MAPPING)
    with pytest.raises(SystemExit, match="!= expected 6"):
        ex.plan_imputed(out, MEASURED, f, expect_genes=6)
    plan = ex.plan_imputed(out, MEASURED, f, expect_genes=5, claim_canonical=True)
    assert [plan["ids"][i] for i in plan["new_gi"]] == ["g_c", "g_d", "g_e"]


def _measured_meta():
    return [{"id": g, "kind": "measured"} for g in MEASURED]


def test_write_swaps_in_and_records_identity(ex, out, tmp_path):
    for i in range(7):  # a previous, longer inferred set
        (out / "genes" / f"i{i:04d}.b4").write_bytes(b"old")
    f = _imputed(tmp_path / "imp.h5ad", IDS, ex.CANONICAL_MAPPING)
    plan = ex.plan_imputed(out, MEASURED, f, rebuild=True)
    genes = ex.write_imputed_genes(out, _measured_meta(), {}, plan)
    assert len(genes) == 5
    files = sorted(p.name for p in (out / "genes").glob("i*.b4"))
    assert files == ["i0002.b4", "i0003.b4", "i0004.b4"]
    assert gzip.decompress((out / "genes/i0002.b4").read_bytes())
    assert not (out / "genes.inferred-tmp").exists()
    side = json.loads((out / "inferred_meta.json").read_text())
    assert side["identity"] == ex.imputed_identity(f)
    assert side["identity"]["mapping"] == ex.CANONICAL_MAPPING
    # same input, same mapping: the cache is reused
    again = ex.plan_imputed(out, MEASURED, f)
    assert again["reuse"] == side["genes"]


def test_cache_without_identity_is_refused(ex, out, tmp_path):
    f = _imputed(tmp_path / "imp.h5ad", IDS, ex.CANONICAL_MAPPING)
    legacy = [{"id": g, "file": f"genes/i{i:04d}.b4"} for i, g in enumerate(IDS[2:], 2)]
    (out / "inferred_meta.json").write_text(json.dumps(legacy))
    for g in legacy:
        (out / g["file"]).write_bytes(b"x")
    with pytest.raises(SystemExit, match="records no mapping identity"):
        ex.plan_imputed(out, MEASURED, f)
    # --rebuild-inferred ignores the cache
    assert ex.plan_imputed(out, MEASURED, f, rebuild=True)["reuse"] is None


def test_cache_from_another_mapping_is_refused(ex, out, tmp_path):
    old = _imputed(tmp_path / "old.h5ad", IDS, "combined_clustered_old_tangram.h5ad")
    ex.write_imputed_genes(
        out, _measured_meta(), {}, ex.plan_imputed(out, MEASURED, old, rebuild=True)
    )
    # identical gene list, different source object: not reusable
    new = _imputed(tmp_path / "new.h5ad", IDS, ex.CANONICAL_MAPPING)
    with pytest.raises(SystemExit, match="was built from"):
        ex.plan_imputed(out, MEASURED, new)
    # and the old object's own cache is not reused either: its mapping is not canonical
    with pytest.raises(SystemExit, match="was built from"):
        ex.plan_imputed(out, MEASURED, old)

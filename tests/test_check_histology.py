"""viewer/tools/check_histology.py: the gate fails each planted defect and
passes a clean layer. The fixture rows are copied from a real stains_check.json
(one registered queen section, one misregistered, one worker section)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests/data/histology_1201"


@pytest.fixture(scope="module")
def ch():
    spec = importlib.util.spec_from_file_location(
        "check_histology", REPO / "viewer/tools/check_histology.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    shutil.copytree(FIXTURE, d)
    return d


def _stains(d: Path) -> dict:
    return json.loads((d / "histo_stains/stains_check.json").read_text())


def _write_stains(d: Path, s: dict) -> None:
    (d / "histo_stains/stains_check.json").write_text(json.dumps(s))


def test_misregistered_section_fails(ch, data, capsys):
    rep = ch.run(data, no_bounds=True)
    assert not rep["ok"]
    got = {(f["caste"], f["i"], f["check"]) for f in rep["failures"]}
    assert got == {("queen", 13, "dapi_r"), ("queen", 13, "shift")}
    assert ch.main(["--data", str(data), "--no-bounds", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["bounds"] == "skipped (--no-bounds)"


def test_registered_layer_passes(ch, data):
    s = _stains(data)
    s["queen"][1].update(dapi_r=0.8, dapi_shift_um=0.0)
    _write_stains(data, s)
    assert ch.run(data, no_bounds=True)["ok"]
    assert ch.main(["--data", str(data), "--no-bounds"]) == 0


@pytest.mark.parametrize(
    "field,value,check",
    [
        ("dapi_r", 0.49, "dapi_r"),
        ("dapi_r", None, "dapi_r"),
        ("dapi_r", float("nan"), "dapi_r"),
        ("dapi_shift_um", 10.1, "shift"),
        ("dapi_shift_um", -10.1, "shift"),
    ],
)
def test_each_threshold_fires(ch, data, field, value, check):
    s = _stains(data)
    s["queen"][1].update(dapi_r=0.8, dapi_shift_um=0.0)
    s["worker"][0][field] = value
    _write_stains(data, s)
    rep = ch.run(data, no_bounds=True)
    assert [(f["caste"], f["check"]) for f in rep["failures"]] == [("worker", check)]


def test_threshold_constants(ch):
    assert ch.MIN_DAPI_R == 0.5
    assert ch.MAX_DAPI_SHIFT_UM == 10.0


def test_unchecked_section_fails(ch, data):
    s = _stains(data)
    s["worker"] = []
    _write_stains(data, s)
    rep = ch.run(data, no_bounds=True)
    assert ("worker", 0, "coverage") in {
        (f["caste"], f["i"], f["check"]) for f in rep["failures"]
    }


def test_missing_stains_check_fails(ch, data):
    (data / "histo_stains/stains_check.json").unlink()
    rep = ch.run(data, no_bounds=True)
    assert not rep["ok"] and any("stains_check.json" in e for e in rep["errors"])


def test_no_histology_layer_passes(ch, tmp_path):
    rep = ch.run(tmp_path, no_bounds=False)
    assert rep["ok"] and rep["histology"] is False


def test_unreadable_atlas_fails_unless_skipped(ch, data, tmp_path):
    _passing(data)
    rep = ch.run(data, atlas=tmp_path / "absent.h5ad")
    assert not rep["ok"] and rep["bounds"] == "not checked"
    assert ch.run(data, no_bounds=True)["ok"]


def _cells(n: int, n_out: int, z: float) -> tuple:
    """n cells inside the [-1, 1] viewer square (scale 100 um), n_out outside."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-90, 90, n)
    x[:n_out] = 150.0
    return x, rng.uniform(-90, 90, n), np.full(n, z)


def _section_cells(n_out: dict, n: int = 10_000) -> dict:
    """Cells for the fixture's sections; ``n_out[(caste, i)]`` of n outside."""
    # viewer z -0.1 / 0.1 / 0.0 -> z levels 90 / 110 / 100 um (scale 100, mid 100)
    lo = _cells(n, n_out[("queen", 0)], 90.0)
    hi = _cells(n, n_out[("queen", 13)], 110.0)
    q = tuple(np.concatenate(a) for a in zip(lo, hi, strict=True))
    return {"queen": q, "worker": _cells(n, n_out[("worker", 0)], 100.0)}


def test_bounds_fractions(ch):
    m = json.loads((FIXTURE / "histo/manifest.json").read_text())
    cells = _section_cells({("queen", 0): 40, ("queen", 13): 60, ("worker", 0): 0})
    assert ch.out_of_bounds_fractions(m, cells) == {
        ("queen", 0): 0.004,
        ("queen", 13): 0.006,
        ("worker", 0): 0.0,
    }


def test_edge_clipping_of_good_builds_only_warns(ch):
    """Fractions measured on two correctly registered builds (tissue clipped by
    the overview canvas at one edge): warnings, not failures."""
    m = json.loads((FIXTURE / "histo/manifest.json").read_text())
    for n_out in (
        {("queen", 0): 157, ("queen", 13): 103, ("worker", 0): 81},
        {("queen", 0): 179, ("queen", 13): 0, ("worker", 0): 0},
    ):
        fails, warns = ch.bounds_checks(m, _section_cells(n_out))
        assert fails == []
        assert {(w["caste"], w["i"]) for w in warns} == {
            k for k, v in n_out.items() if v > 50
        }


def test_large_out_of_bounds_fraction_fails(ch):
    m = json.loads((FIXTURE / "histo/manifest.json").read_text())
    n_out = {("queen", 0): 500, ("queen", 13): 499, ("worker", 0): 40}
    fails, warns = ch.bounds_checks(m, _section_cells(n_out))
    assert [(f["caste"], f["i"], f["limit"]) for f in fails] == [
        ("queen", 0, ch.FAIL_OUT_OF_BOUNDS)
    ]
    assert [(w["caste"], w["i"]) for w in warns] == [("queen", 13)]


def test_bounds_constants(ch):
    assert ch.WARN_OUT_OF_BOUNDS == 0.005
    assert ch.FAIL_OUT_OF_BOUNDS == 0.05


def _passing(data):
    s = _stains(data)
    s["queen"][1].update(dapi_r=0.8, dapi_shift_um=0.0)
    _write_stains(data, s)


def test_recorded_atlas_missing_is_not_substituted(ch, data, monkeypatch):
    _passing(data)
    mp = data / "histo/manifest.json"
    m = json.loads(mp.read_text())
    m["frame"]["atlas"] = "results/tangram/recorded_atlas.h5ad"
    mp.write_text(json.dumps(m))
    monkeypatch.setattr(ch, "_data_repo", lambda: None)
    rep = ch.run(data)
    assert not rep["ok"] and rep["bounds"] == "not checked"
    assert "recorded_atlas.h5ad" in rep["errors"][0]
    assert "no other atlas is substituted" in rep["errors"][0]
    assert "HISTOLOGY_CHECK_ARGS" in rep["hint"]
    assert "HISTOLOGY_CHECK_ARGS" in ch.format_text(rep)


def test_no_recorded_atlas_fails(ch, data):
    _passing(data)
    rep = ch.run(data)
    assert not rep["ok"] and "records no atlas" in rep["errors"][0]


def test_recorded_atlas_resolves_against_the_repo(ch, tmp_path, monkeypatch):
    monkeypatch.setattr(ch, "REPO", tmp_path / "repo")
    monkeypatch.setattr(ch, "_data_repo", lambda: tmp_path / "data_repo")
    m = {"frame": {"atlas": "/cluster/x/bimp-st/results/tangram/a_tangram.h5ad"}}
    assert ch.atlas_candidates(m, None) == [
        Path("/cluster/x/bimp-st/results/tangram/a_tangram.h5ad"),
        tmp_path / "repo/results/tangram/a_tangram.h5ad",
        tmp_path / "data_repo/results/tangram/a_tangram.h5ad",
    ]
    m = {"frame": {"atlas": "results/tangram/a_tangram.h5ad"}}
    assert (
        ch.atlas_candidates(m, None)[0]
        == tmp_path / "repo/results/tangram/a_tangram.h5ad"
    )
    assert ch.atlas_candidates({"frame": {}}, None) == []

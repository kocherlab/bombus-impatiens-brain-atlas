"""viewer/deploy/site_genes.py and combine_site.py on small synthetic sites: a
site build that drops the canonical inferred genes, the deployed gene entries or
a section's tiles, or that keeps an absolute path or another cell version than
its page, is refused; the overlay and the combined build keep them."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ATLAS_ABS = "/some/cluster/checkout/results/tangram/atlas.h5ad"
TILES = "https://tiles-{key}-1.example.dev/{caste}/{ii}/{key}/{l}/{tx}_{ty}.webp"


@pytest.fixture(scope="module")
def mods():
    mp = pytest.MonkeyPatch()
    mp.syspath_prepend(str(REPO / "viewer" / "deploy"))
    for m in ("site_genes", "combine_site"):
        sys.modules.pop(m, None)
    yield importlib.import_module("site_genes"), importlib.import_module("combine_site")
    mp.undo()


def _genes(prefix: str, hi: float) -> list[dict]:
    measured = [
        {
            "id": f"m{k}",
            "symbol": f"M{k}",
            "hi": 9.0,
            "file": f"genes/m{k:03d}.bin",
            "kind": "measured",
        }
        for k in range(2)
    ]
    inferred = [
        {
            "id": f"x{k}",
            "symbol": f"X{k}",
            "hi": hi + k,
            "file": f"genes/{prefix}{k + 2:04d}.b4",
            "kind": "inferred",
            "bits": 4,
            "flat": False,
        }
        for k in range(3)
    ]
    return measured + inferred


def _manifest(
    prefix: str, hi: float, mapping: str | None, base="https://genes.example.dev/"
):
    m = {"version": "pages-6-5", "n": 6, "genesBase": base, "genes": _genes(prefix, hi)}
    if mapping:
        m["inferredMapping"] = mapping
    return m


def _histo(atlas: str, tiles: bool = True) -> dict:
    sec = {"i": 0, "z": 0.0, "file": "queen/00.webp"}
    if tiles:
        sec["tiles"] = {"stains": ["dapi", "boundary"], "path": TILES}
    return {
        "castes": {"queen": {"sections": [sec]}},
        "frame": {"scale_um": 1.0, "atlas": atlas},
    }


def _site(root: Path, manifest: dict, histo: dict, of: str = "pages-6-5") -> Path:
    (root / "data" / "histo").mkdir(parents=True)
    (root / "assets").mkdir()
    (root / "data" / "manifest.json").write_text(
        json.dumps(manifest, separators=(",", ":"))
    )
    (root / "data" / "histo" / "manifest.json").write_text(
        json.dumps(histo, separators=(",", ":"))
    )
    (root / "data" / "base-hero.bin").write_bytes(b"hero")
    (root / "data" / "base-lite.idx").write_bytes(b"idx")
    (root / "assets" / "atlas.0a.js").write_text("// a")
    (root / "index.html").write_text(
        '<script>window.__BIMP_LITE_IDX__ = {"file":"base-lite.idx","n":3,'
        '"of":"%s"};</script>'
        '<script src="assets/atlas.0a.js"></script>' % of
    )
    return root


def test_canonical_site_passes(mods, tmp_path):
    sg, _ = mods
    site = _site(
        tmp_path / "s",
        _manifest("c", 0.5, "canonical"),
        _histo("results/tangram/atlas.h5ad"),
    )
    assert sg.problems(site) == []
    assert sg.main(["check", str(site)]) == 0


def test_exporter_named_manifest_is_refused(mods, tmp_path):
    """What a site built straight from a local pages/data holds."""
    sg, _ = mods
    site = _site(
        tmp_path / "s", _manifest("i", 0.5, "canonical"), _histo("results/x.h5ad")
    )
    bad = sg.problems(site)
    assert len(bad) == 1 and "genes/c<NNNN>.b4" in bad[0]
    assert sg.main(["check", str(site)]) == 1


def test_dropped_inferred_mapping_is_refused(mods, tmp_path):
    """What a merge that pops inferredMapping writes."""
    sg, _ = mods
    site = _site(tmp_path / "s", _manifest("c", 0.5, None), _histo("results/x.h5ad"))
    assert any("inferredMapping" in b for b in sg.problems(site))


def test_local_gene_host_absolute_path_and_stale_page_are_refused(mods, tmp_path):
    sg, _ = mods
    site = _site(
        tmp_path / "s",
        _manifest("c", 0.5, "canonical", base=""),
        _histo(ATLAS_ABS),
        of="pages-6-4",
    )
    bad = "\n".join(sg.problems(site))
    assert "genesBase" in bad and "absolute path" in bad and "lite index" in bad


def test_overlay_takes_deployed_entries_and_keeps_names(mods):
    sg, _ = mods
    built = _manifest("i", 0.25, None)
    built["genes"].reverse()
    built["genes"][0]["symbol"] = "renamed"
    built["version"] = "pages-6-5-new"
    deployed = _manifest("c", 0.5, "canonical")
    out = sg.overlay(built, deployed)
    assert sg.gene_problems(out) == []
    assert out["version"] == "pages-6-5-new"
    keys = ("id", "file", "hi", "kind")
    assert [[g[k] for k in keys] for g in out["genes"]] == [
        [g[k] for k in keys] for g in deployed["genes"]
    ]
    assert out["genes"][-1]["symbol"] == "renamed"
    assert built["genes"][0]["file"].startswith("genes/i")  # the input is not changed


def test_overlay_refuses_another_gene_set(mods):
    sg, _ = mods
    built = _manifest("i", 0.25, None)
    built["genes"].append(
        {"id": "new", "file": "genes/i0009.b4", "kind": "inferred", "hi": 1}
    )
    with pytest.raises(ValueError, match="gene sets differ"):
        sg.overlay(built, _manifest("c", 0.5, "canonical"))


def test_relative_atlas_changes_only_the_path(mods):
    sg, _ = mods
    raw = json.dumps(_histo(ATLAS_ABS), separators=(",", ":")).encode()
    new = sg.relative_atlas(raw)
    assert new == raw.replace(ATLAS_ABS.encode(), b"results/tangram/atlas.h5ad")
    assert sg.relative_atlas(new) == new


def test_deployed_entries_and_tiles_must_survive(mods, tmp_path):
    sg, _ = mods
    live = _site(
        tmp_path / "live", _manifest("c", 0.5, "canonical"), _histo("results/x.h5ad")
    )
    same = _site(
        tmp_path / "same", _manifest("c", 0.5, "canonical"), _histo("results/x.h5ad")
    )
    assert sg.problems(same, live) == []
    scale = _site(
        tmp_path / "scale", _manifest("c", 0.75, "canonical"), _histo("results/x.h5ad")
    )
    assert any("gene entries differ" in b for b in sg.problems(scale, live))
    no_tiles = _site(
        tmp_path / "nt",
        _manifest("c", 0.5, "canonical"),
        _histo("results/x.h5ad", tiles=False),
    )
    assert any("lose tiles" in b for b in sg.problems(no_tiles, live))


def test_combined_build_keeps_genes_and_tiles(mods, tmp_path):
    sg, cs = mods
    site = _site(tmp_path / "site", _manifest("i", 0.25, None), _histo(ATLAS_ABS))
    page = _site(tmp_path / "page", _manifest("i", 0.25, None), _histo(ATLAS_ABS))
    (page / "assets" / "atlas.0a.js").unlink()
    (page / "assets" / "atlas.0b.js").write_text("// b")
    (page / "index.html").write_text(
        (page / "index.html").read_text().replace("atlas.0a.js", "atlas.0b.js")
    )
    frag = tmp_path / "frag"
    frag.mkdir()
    deployed = _manifest("c", 0.5, "canonical")
    (frag / "manifest.json").write_text(json.dumps(deployed))
    meta = {
        "identity": {},
        "genes": [g for g in deployed["genes"] if g["kind"] == "inferred"],
    }
    (frag / "inferred_meta.json").write_text(json.dumps(meta))
    out = tmp_path / "out"
    d = cs.combine(site, out, page, frag / "manifest.json", frag / "inferred_meta.json")
    assert d["changed"] == [
        "data/histo/manifest.json",
        "data/manifest.json",
        "index.html",
    ]
    assert d["added"] == ["assets/atlas.0b.js", "data/inferred_meta.json"]
    assert d["removed"] == ["assets/atlas.0a.js"]
    m = json.loads((out / "data" / "manifest.json").read_text())
    h = json.loads((out / "data" / "histo" / "manifest.json").read_text())
    assert m["inferredMapping"] == "canonical"
    assert all(
        g["file"].startswith("genes/c") for g in m["genes"] if g["kind"] == "inferred"
    )
    assert h["castes"]["queen"]["sections"][0]["tiles"]["path"] == TILES
    assert h["frame"]["atlas"] == "results/tangram/atlas.h5ad"
    assert sg.problems(out, site) == []
    assert Path(str(out) + ".md5").read_text().count("\n") == d["files"]


def test_combined_build_refuses_a_page_built_on_other_cells(mods, tmp_path):
    _, cs = mods
    site = _site(
        tmp_path / "site", _manifest("c", 0.5, "canonical"), _histo("results/x.h5ad")
    )
    page = _site(
        tmp_path / "page", _manifest("c", 0.5, "canonical"), _histo("results/x.h5ad")
    )
    (page / "data" / "base-lite.idx").write_bytes(b"other")
    with pytest.raises(SystemExit, match="other cells"):
        cs.combine(site, tmp_path / "out", page)

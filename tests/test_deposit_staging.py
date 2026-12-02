"""Deposit staging: the plan names only canonical sources, and check_staging.py
catches each failure it is meant to (one planted failure per check)."""

from __future__ import annotations

import csv
import importlib
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from bimp_st import paths  # noqa: E402
from bimp_st.cluster_labels import (  # noqa: E402
    UNLABELED_SENTINEL,
    UNRESOLVED_TYPE_KEY,
    UNRESOLVED_TYPE_NAME,
)
from bimp_st.normalize import NORM_KEY, lognorm  # noqa: E402


@pytest.fixture(scope="module")
def cs():
    return importlib.import_module("deposit.check_staging")


@pytest.fixture(scope="module")
def bs():
    return importlib.import_module("deposit.build_staging")


@pytest.fixture(scope="module")
def layout():
    return importlib.import_module("deposit.staging_layout")


# ── the plan ────────────────────────────────────────────────────────────────


def test_plan_names_no_superseded_source(bs, layout):
    names = [*bs.FIGURE_SOURCES, bs.REGIONAL_DEGS, bs.CANONICAL_RUN, bs.SIDECAR_RUN]
    names += [*bs.SEED_RUNS, *(p.name for p, _ in bs.REGION_RUNS)]
    assert [n for n in names if layout.superseded_marker(n)] == []
    src = (REPO / "scripts/deposit/build_staging.py").read_text()
    for literal in ("colfix", "g2_R2", "aligned_clustered_9region.h5ad"):
        assert literal not in src, literal


def test_region_runs_are_the_canonical_paths(bs):
    assert [p for p, _ in bs.REGION_RUNS] == [
        paths.CANONICAL_CENTRAL,
        paths.CANONICAL_OPTIC,
        paths.CANONICAL_STITCHED,
    ]


def _tenseed_variants(rel: str) -> list[str]:
    parts = Path(rel).parts
    out = [
        str(
            Path(*parts[: i + 1])
            .with_name(parts[i] + "__tenseed")
            .joinpath(*parts[i + 1 :])
        )
        for i in range(len(parts) - 1)
    ]
    p = Path(rel)
    out.append(str(p.with_name(p.stem + "__tenseed" + p.suffix)))
    return out


def test_regional_effects_are_the_single_pass_tables(bs):
    # read as text: the module imports the analysis stack, which CI lacks
    src = (REPO / "scripts/caste_de/regional_degs_data.py").read_text()
    out, name = bs.REGIONAL_DEGS.split("/")
    assert f'"results/{out}"' in src
    assert f'EFFECTS_DIR_SINGLE_PASS = OUTPUT_DIR / "{name}"' in src


def test_exporter_writes_what_staging_lists(layout):
    ex = importlib.import_module("deposit.export_public_objects")
    assert ex.OUTPUTS is layout.PUBLIC_EXPORTS
    assert ex.OUT_REL == layout.PUBLIC_OUT
    readme = (REPO / "scripts/deposit/README.md").read_text()
    for name in layout.PUBLIC_EXPORTS:
        if name.endswith(".h5ad") and "9region" in name:
            assert name.split("_")[0] + "_atlas_9region_public.h5ad" in readme
        else:
            assert name in readme, name


def test_frame_unit_check(layout):
    ex = importlib.import_module("deposit.export_public_objects")
    rng = np.random.default_rng(0)
    um = rng.uniform(0, 500, size=(60, 2))
    t = np.radians(30)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    aligned = (um / ex.PX_UM - 7.0) @ rot.T  # rigid, in pixels
    slices = np.array(["a"] * 30 + ["b"] * 30)
    assert ex.check_frame_units(aligned, um, slices) < 1e-9
    with pytest.raises(SystemExit, match="wrong unit"):
        ex.check_frame_units(um @ rot.T, um, slices)  # microns, not pixels


# ── check (b): label vocabulary ─────────────────────────────────────────────


def test_vocabulary_accepts_display_names(cs):
    ok = ["Unknown", "Mixed", "Glia", "OL_3", "Optic lobe", "Large-type Kenyon cells"]
    assert cs.vocabulary_failures(ok, "x", cs.allowed_labels()) == []


@pytest.mark.parametrize("bad", ["Other", UNRESOLVED_TYPE_KEY, UNLABELED_SENTINEL])
def test_vocabulary_refuses_superseded_names(cs, bad):
    fails = cs.vocabulary_failures(["Glia", bad], "x", cs.allowed_labels())
    assert fails == [f"x: forbidden label {bad!r}"]


def test_vocabulary_refuses_unknown_names(cs):
    fails = cs.vocabulary_failures(["Kenyon"], "x", cs.allowed_labels())
    assert fails == ["x: 'Kenyon' is not a canonical display name"]
    assert UNRESOLVED_TYPE_NAME in cs.allowed_labels()


# ── check (c): single-pass X ────────────────────────────────────────────────


def _h5ad(path, x_passes=1, norm=True):
    rng = np.random.default_rng(1)
    counts = sp.csr_matrix(rng.poisson(2, size=(50, 6)).astype(np.float32))
    x = lognorm(counts)
    for _ in range(x_passes - 1):
        x = lognorm(x)
    a = ad.AnnData(X=x, layers={"counts": counts})
    if norm:
        a.uns[NORM_KEY] = {"source": "counts", "passes": 1}
    a.write_h5ad(path)
    return path


def test_single_pass_accepts_one_pass(cs, tmp_path):
    assert cs.single_pass_failures(_h5ad(tmp_path / "a.h5ad"), n_rows=20) == []


def test_single_pass_refuses_a_twice_normalised_x(cs, tmp_path):
    fails = cs.single_pass_failures(_h5ad(tmp_path / "a.h5ad", 2), n_rows=20)
    assert len(fails) == 1 and "one normalize-total + log1p pass" in fails[0]


def test_single_pass_refuses_a_missing_record(cs, tmp_path):
    fails = cs.single_pass_failures(_h5ad(tmp_path / "a.h5ad", norm=False), 20)
    assert fails == ["a.h5ad: uns['bimp_norm'] passes=None source=None"]


# ── check (a): manifest ─────────────────────────────────────────────────────


def _manifest(root: Path, rows):
    with open(root / "MANIFEST.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["staging_path", "source_path", "size_bytes", "md5", "description"])
        w.writerows(rows)


def test_manifest_catches_broken_missing_and_superseded(cs, bs, tmp_path):
    (tmp_path / "ok.csv").write_text("x\n")
    os.symlink(tmp_path / "gone.csv", tmp_path / "broken.csv")
    old = "results/tangram/combined_clustered_central_colfix_tangram.h5ad"
    _manifest(
        tmp_path,
        [
            ["ok.csv", "results/a.csv", 2, "", ""],
            ["broken.csv", "results/gone.csv", 0, "", ""],
            ["absent.csv", "results/absent.csv", 0, "", ""],
            ["ok.csv", old, 2, "", ""],
        ],
    )
    fails = cs.check_manifest(tmp_path, plan=bs.Plan())
    assert any(f.startswith("broken link broken.csv") for f in fails)
    assert "missing absent.csv" in fails
    assert any("names '_colfix'" in f for f in fails)
    assert not any(
        f.startswith(("broken link ok.csv", "missing ok.csv")) for f in fails
    )
    assert any(
        f.startswith("export not written: zenodo/Z1_atlas/public/") for f in fails
    )


def test_cellbender_staged_from_the_analysed_runs(cs, bs):
    assert bs.CB_SUFFIX == {
        "Trial1": "_halfLR_force",
        "Trial2": "_halfLR_force",
        "Trial3": "_halfLR_force",
        "OpticLobe": "",
    }
    base = "geo/snrna/processed"
    ok = [
        {
            "staging_path": f"{base}/Trial2/Trial2_BIMP_Queen/cellbender_filtered.h5",
            "source_path": "/x/BIMP_Queen_Trial2_CellbenderOut"
            "_halfLR_force_filtered.h5",
        },
        {
            "staging_path": f"{base}/OpticLobe/OpticLobe_BIMP_Worker/"
            "cellbender_metrics.csv",
            "source_path": "/x/BIMP_Worker_OpticLobe_CellbenderOut_metrics.csv",
        },
    ]
    assert cs.cellbender_failures(ok) == []
    default_run = {
        "staging_path": f"{base}/Trial1/Trial1_BIMP_Worker/cellbender_filtered.h5",
        "source_path": "/x/BIMP_Worker_Trial1_CellbenderOut_filtered.h5",
    }
    fails = cs.cellbender_failures([*ok, default_run])
    assert len(fails) == 1 and "_halfLR_force_filtered.h5" in fails[0]


def test_plan_stages_the_halflr_force_cellbender_runs(bs, tmp_path, monkeypatch):
    for run in bs.SN_RUNS:
        for caste in ("Queen", "Worker"):
            cbd = tmp_path / "out/cellbender" / bs.CB_DIR[run] / caste.lower()
            cbd.mkdir(parents=True, exist_ok=True)
            for suffix in ("", "_halfLR_force"):
                for kind in ("filtered.h5", "metrics.csv"):
                    f = f"BIMP_{caste}_{run}_CellbenderOut{suffix}_{kind}"
                    (cbd / f).write_bytes(b"x")
    monkeypatch.setattr(bs, "IT", lambda: tmp_path)
    monkeypatch.setattr(bs, "XENIUM_RUNS", {})
    p = bs.Plan()
    bs.plan_geo(p)
    staged = {
        rel: Path(src).name for rel, src, _ in p.rows if "/cellbender_" in rel
    } | {rel: src for rel, _, _, src in p.copies if "/cellbender_" in rel}
    assert len(staged) == 16
    rows = [{"staging_path": k, "source_path": str(v)} for k, v in staged.items()]
    import deposit.check_staging as cs

    assert cs.cellbender_failures(rows) == []
    assert sum("_halfLR_force_" in v for v in staged.values()) == 12


# ── check (d): Supplementary Data md5 ───────────────────────────────────────


def test_supp_data_md5_must_match_the_manuscript(cs, layout, tmp_path):
    from paper.manuscript_figure_registry import SUPPLEMENTARY_DATA

    root, ms = tmp_path / "root", tmp_path / "ms"
    for rel in SUPPLEMENTARY_DATA:
        for base in (root / layout.SUPP_DATA_PARENT, ms):
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            (base / rel).write_text(f"{rel}\n")
    assert cs.check_supp_data(root, ms) == []
    first = next(iter(SUPPLEMENTARY_DATA))
    (ms / first).write_text("edited\n")
    fails = cs.check_supp_data(root, ms)
    assert len(fails) == 1 and fails[0].startswith(f"{first}: staged md5")


def _maldi_plan(bs, tmp_path):
    """A plan whose MALDI source is absent (as with an unlinked data checkout)."""
    p = bs.Plan()
    (tmp_path / "src.csv").write_text("x\n")
    p.link("zenodo/Z3_resources/figure_source_data/a.csv", tmp_path / "src.csv", "")
    p.link(
        "zenodo/Z2_maldi/processed/aligned_queen_80524.h5ad",
        tmp_path / "pipelines/maldi/data/aligned_queen_80524.h5ad",
        "",
    )
    p.link("zenodo/Z3_resources/webviz_bundle", tmp_path / "viewer/pages/data", "")
    return p


def test_a_tree_without_maldi_fails(cs, bs, tmp_path):
    p = _maldi_plan(bs, tmp_path)
    root = tmp_path / "root"
    (root / "zenodo/Z3_resources/figure_source_data").mkdir(parents=True)
    os.symlink(tmp_path / "src.csv", root / p.rows[0][0])
    _manifest(root, [[p.rows[0][0], str(tmp_path / "src.csv"), 2, "", ""]])
    fails = cs.check_manifest(root, plan=p)
    maldi = [f for f in fails if f.startswith("required source missing")]
    assert len(maldi) == 1 and "Z2_maldi" in maldi[0]
    assert not any("webviz_bundle" in f for f in fails)  # known not produced
    # the builder refuses the same plan (the dry run only reports it)
    miss = bs.required_missing(p, root)
    assert [r for r, _ in miss if "Z2_maldi" in r] == [p.missing[0][0]]
    assert not any("webviz_bundle" in r for r, _ in miss)
    allowed = bs.required_missing(p, root, allow=[p.missing[0][0]])
    assert not any("Z2_maldi" in r for r, _ in allowed)


def test_a_planned_item_absent_from_the_manifest_fails(cs, bs, tmp_path):
    p = _maldi_plan(bs, tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    _manifest(root, [])
    fails = cs.check_manifest(root, plan=p)
    assert f"planned item not in MANIFEST.tsv: {p.rows[0][0]}" in fails


# ── check (e): absolute paths in staged text ────────────────────────────────


def test_staging_scrubs_absolute_paths(layout):
    run = "/" + "Genomics/lab/users/someone/jobs/x/code/results/tangram/run.json"
    ref = "/" + "home/u/ref/genome.fa"
    out = layout.scrub_text(f'{{"run": "{run}", "ref": "{ref}"}}'.encode()).decode()
    assert out == '{"run": "results/tangram/run.json", "ref": "genome.fa"}'
    assert layout.scrub_text(b'{"a": "results/x.csv"}') == b'{"a": "results/x.csv"}'


def test_link_of_a_text_file_with_a_path_is_a_scrubbed_copy(bs, tmp_path):
    f = tmp_path / "summary.json"
    f.write_text('{"src": "/' + 'Genomics/u/results/a.h5ad"}')
    p = bs.Plan()
    p.link("x/summary.json", f, "")
    assert p.rows == [] and p.copies[0][1] == b'{"src": "results/a.h5ad"}'


def test_paths_check_flags_absolute_paths(cs, tmp_path):
    (tmp_path / "ok.json").write_text('{"a": "results/x"}')
    (tmp_path / "bad.json").write_text('{"a": "/' + 'Genomics/lab/u/x"}')
    _manifest(
        tmp_path,
        [["ok.json", "results/ok.json", 1, "", ""], ["bad.json", "r", 1, "", ""]],
    )
    fails = cs.check_paths(tmp_path)
    assert len(fails) == 1 and fails[0].startswith("bad.json: absolute path")

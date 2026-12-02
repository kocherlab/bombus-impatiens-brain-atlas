"""Planted failures for the checks that test_paper_checks.py leaves unplanted.

One defect per check, each asserted to make the check fail: a superseded
Tangram read, a pre-correction fig5_kc table, a manuscript pointer to a missing
or superseded object, and (with a manuscript checkout)
an unregistered figure file or a float that lost its label.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "scripts" / "paper"
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(REPO / "scripts"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def prov(tmp_path, monkeypatch):
    mod = _load("prov_guard_under_test", PAPER / "check_data_provenance.py")
    monkeypatch.setattr(mod, "REPO", tmp_path)
    mod.findings.clear()
    return mod


def _keys(prov):
    return [k for k, _ in prov.findings]


# ── superseded reads ─────────────────────────────────────────────────────────


def test_superseded_tangram_read_is_flagged(prov, tmp_path):
    f = tmp_path / "scripts" / "x" / "bad.py"
    f.parent.mkdir(parents=True)
    f.write_text(
        "import anndata as ad\na = ad.read_h5ad('r/combined_clustered_tangram.h5ad')\n"
    )
    prov.check_superseded_reads([f])
    assert _keys(prov) == ["scripts/x/bad.py:superseded-read"]


def test_superseded_read_in_a_shell_script_is_flagged(prov, tmp_path):
    f = tmp_path / "run.sh"
    f.write_text("python go.py r/combined_clustered_optic_tangram.h5ad\n")
    prov.check_superseded_reads([f])
    assert _keys(prov) == ["run.sh:superseded-read"]


def test_canonical_read_is_clean(prov, tmp_path):
    f = tmp_path / "ok.py"
    f.write_text("from bimp_st.paths import load_tangram\na = load_tangram()\n")
    prov.check_superseded_reads([f])
    assert _keys(prov) == []


# ── pre-correction fig5_kc tables ────────────────────────────────────────────


def test_precorrection_fig5kc_read_is_flagged(prov, tmp_path):
    f = tmp_path / "scripts" / "k.py"
    f.parent.mkdir(parents=True)
    f.write_text(
        "import pandas as pd\nd = pd.read_csv('results/fig5_kc/restr_comp.csv')\n"
    )
    prov.check_precorrection_fig5kc([f])
    assert _keys(prov) == ["scripts/k.py:fig5kc-precorrection"]


def test_fig5kc_table_written_not_read_is_clean(prov, tmp_path):
    f = tmp_path / "k.py"
    f.write_text("df.to_csv('results/fig5_kc/restr_comp.csv')\n")
    prov.check_precorrection_fig5kc([f])
    assert _keys(prov) == []


# ── manuscript pointers, through main() ──────────────────────────────────────


def _manuscript(tmp_path, body):
    ms = tmp_path / "ms"
    ms.mkdir()
    (ms / "00_Article_Merge.tex").write_text("\\documentclass{article}\n")
    (ms / "01_Article_MainText.tex").write_text(body)
    return ms


@pytest.mark.parametrize(
    "body, key",
    [
        ("see \\texttt{scripts/gone.py} here", "cites-missing:scripts/gone.py"),
        (
            "see \\texttt{results/tangram/combined_clustered_tangram.h5ad}",
            "cites-superseded:results/tangram/combined_clustered_tangram.h5ad",
        ),
    ],
)
def test_manuscript_pointer_to_a_missing_or_superseded_object_fails(
    prov, tmp_path, monkeypatch, capsys, body, key
):
    monkeypatch.setattr(prov, "TEX_DIR", _manuscript(tmp_path, body))
    monkeypatch.setattr(prov, "tracked_files", lambda: [])
    monkeypatch.setattr(sys, "argv", ["check_data_provenance.py"])
    rc = prov.main()
    assert rc >= 1
    assert "01_Article_MainText.tex:" + key in _keys(prov)


def test_clean_manuscript_pointers_pass(prov, tmp_path, monkeypatch):
    monkeypatch.setattr(prov, "TEX_DIR", _manuscript(tmp_path, "no pointers here"))
    monkeypatch.setattr(prov, "tracked_files", lambda: [])
    monkeypatch.setattr(sys, "argv", ["check_data_provenance.py"])
    assert prov.main() == 0


# ── figure registry (needs a manuscript checkout) ────────────────────────────


def _manuscript_dir():
    env = os.environ.get("BIMP_MANUSCRIPT")
    cands = [Path(env)] if env else []
    cands.append(REPO / "submodules" / "bombus_impatiens_atlas_manuscript")
    for c in cands:
        if (c / "00_Article_Merge.tex").is_file() and (c / "figures").is_dir():
            return c
    return None


def _symlink_copy(src, dst):
    """A tree of symlinks to ``src`` (``.git`` left out): cheap to mutate."""
    dst.mkdir()
    for p in sorted(src.iterdir()):
        if p.name.startswith(".git"):
            continue
        if p.is_dir():
            _symlink_copy(p, dst / p.name)
        else:
            os.symlink(p, dst / p.name)


def _figures_check(ms):
    env = dict(
        os.environ,
        BIMP_MANUSCRIPT=str(ms),
        PYTHONPATH=f"{REPO / 'src'}:{REPO / 'scripts'}",
    )
    r = subprocess.run(
        [
            sys.executable,
            str(PAPER / "verify_manuscript_figures.py"),
            "--registry-only",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return r.returncode, r.stdout + r.stderr


@pytest.fixture(scope="module")
def ms_copy(tmp_path_factory):
    ms = _manuscript_dir()
    if ms is None:
        pytest.skip("no manuscript checkout (set BIMP_MANUSCRIPT)")
    pytest.importorskip("PIL")
    dst = tmp_path_factory.mktemp("ms") / "ms"
    _symlink_copy(ms, dst)
    return dst


def _own(path):
    """Replace a symlinked file by a private copy so it can be edited."""
    if path.is_symlink():
        text = path.read_bytes()
        path.unlink()
        path.write_bytes(text)
    return path


def test_unregistered_figure_file_fails(ms_copy):
    extra = ms_copy / "figures" / "main" / "zz_planted_unregistered.png"
    extra.write_bytes(b"\x89PNG\r\n")
    try:
        rc, out = _figures_check(ms_copy)
    finally:
        extra.unlink()
    assert rc == 1
    assert "unregistered figure file figures/main/zz_planted_unregistered.png" in out


def test_float_that_lost_its_label_fails(ms_copy):
    changed = []
    for tex in ms_copy.glob("0*.tex"):
        t = tex.read_text()
        if "\\label{fig:" in t:
            changed.append((tex, tex.resolve()))
            _own(tex).write_text(t.replace("\\label{fig:", "\\label{xfig:"))
    try:
        rc, out = _figures_check(ms_copy)
    finally:
        for tex, real in changed:
            tex.unlink()
            os.symlink(real, tex)
    assert rc == 1
    assert "its float is not labelled" in out

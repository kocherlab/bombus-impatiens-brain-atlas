"""The canonical Tangram object is repointed through one switch in bimp_st.paths.

Covers the switch and its readers (``paths``), the superseded guard, the sharded
LOO-CV and its merge, and the restricted-projection inputs
(``bimp_st.tangram_reference``). Synthetic data only; the scripts that need GPUs
or the atlas are checked as text.
"""

import importlib.util
import json
import re
import subprocess
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bimp_st import paths

REPO = Path(__file__).resolve().parents[1]
SEED = 20261121


def _read(rel):
    return (REPO / rel).read_text()


# ── the switch ──────────────────────────────────────────────────────────────


def _paths_with(source):
    """A fresh copy of bimp_st.paths with the switch set to ``source``."""
    text = _read("src/bimp_st/paths.py")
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


def test_branch_default_is_the_rebuilt_object():
    assert paths.CANONICAL_TANGRAM_SOURCE == "rebuilt"
    assert paths.CANONICAL_TANGRAM == paths.REBUILT_TANGRAM
    assert (
        paths.CANONICAL_TANGRAM.name
        == "combined_clustered_canon2_sq_ens10_tangram.h5ad"
    )
    assert paths.CANONICAL_RUN_TAG == "canon2_sq_s42"
    assert paths.tangram_fit_tag(43) == "canon2_sq_s43"
    assert paths.tangram_arm_tag("noolkc", 44) == "canon2_sq_noolkc_s44"
    assert paths.CANONICAL_LABELS == paths.REBUILT_LABELS
    assert paths.LOOCV_DIR.name == "loocv_canon2_sq"
    assert paths.LOOCV_NULL_DIR.name == "loocv_null_canon2_sq"
    assert paths.tangram_run_file("column_identity.csv").name == (
        "combined_clustered_canon2_sq_s42_column_identity.csv"
    )


def test_flipping_the_one_constant_restores_the_legacy_run():
    old = _paths_with("legacy")
    assert old.CANONICAL_TANGRAM == old.LEGACY_TANGRAM
    assert old.CANONICAL_TANGRAM.name == "combined_clustered_g2_R2_s42_tangram.h5ad"
    assert old.CANONICAL_RUN_TAG == "g2_R2_s42"
    assert old.tangram_fit_tag(43) == "g2_R2_s43"
    assert old.LOOCV_DIR.name == "loocv_0af3056_20261020"
    assert not old.is_legacy_tangram(old.LEGACY_TANGRAM)  # nothing superseded
    new = _paths_with("rebuilt")
    assert new.CANONICAL_TANGRAM == paths.CANONICAL_TANGRAM


def test_the_switch_rejects_other_values():
    with pytest.raises(ValueError, match="rebuilt"):
        _paths_with("both")


def test_legacy_objects_are_superseded_while_rebuilt_is_canonical(tmp_path):
    legacy = paths.TANGRAM_DIR / "combined_clustered_g2_R2_s43_tangram.h5ad"
    assert paths.is_legacy_tangram(legacy)
    assert not paths.is_legacy_tangram(paths.CANONICAL_TANGRAM)
    # refuses before touching the disk, whether or not the file was moved yet
    with pytest.raises(ValueError, match="superseded"):
        paths.load_tangram(paths.LEGACY_TANGRAM)
    with pytest.raises(ValueError, match="superseded"):
        paths.keyed_obs_column(pd.DataFrame(), path=paths.LEGACY_TANGRAM)
    # the opt-in gets past the guard to the file check (a name that exists nowhere)
    ghost = tmp_path / "combined_clustered_g2_R2_s42_tangram.h5ad"
    with pytest.raises(ValueError, match="superseded"):
        paths.load_tangram(ghost)
    with pytest.raises(FileNotFoundError):
        paths.load_tangram(ghost, allow_superseded=True)


def test_labels_env_override_keeps_its_semantics(monkeypatch):
    monkeypatch.delenv(paths.TANGRAM_LABELS_ENV, raising=False)
    assert paths.tangram_labels_path() == paths.CANONICAL_TANGRAM
    assert not paths.tangram_labels_overridden()
    monkeypatch.setenv(paths.TANGRAM_LABELS_ENV, "/some/other_run_tangram.h5ad")
    assert paths.tangram_labels_path() == Path("/some/other_run_tangram.h5ad")
    assert paths.tangram_labels_overridden()
    assert paths.CANONICAL_TANGRAM == paths.REBUILT_TANGRAM  # never moves
    # the one consumer still insists on a separate output directory
    s = _read("scripts/caste_de/si_deg_concordance.py")
    assert "BIMP_DEGCONC_OUT" in s and "tangram_labels_overridden()" in s


def test_launcher_gate_reads_the_rebuilt_tag():
    tag = paths.REBUILT_TANGRAM_TAG
    assert tag in str(paths.CANONICAL_TANGRAM)


# Files that may still name a legacy tag: the switch itself, the launchers that
# reproduce the legacy run, the pipeline's protected-tag list, summary-key labels.
_LEGACY_OK = {
    "src/bimp_st/paths.py",
    "pipelines/combined_atlas/Snakefile",
    "pipelines/combined_atlas/tangram_mapping.py",  # comments only
    "scripts/identity/run_loocv_tangram2_0af3056.sh",
}


def test_no_hardcoded_legacy_tangram_paths_in_code():
    pat = re.compile(
        r"g2_R2_s\d|combined_clustered_g2_|loocv_0af3056_\d|g2_R2_noolkc_s"
    )
    bad = []
    for top in ("src", "scripts", "pipelines", "viewer"):
        for p in (REPO / top).rglob("*"):
            rel = str(p.relative_to(REPO))
            if (
                not p.is_file()
                or p.suffix not in {".py", ".sh", ".smk", ".mjs", ".js"}
                or rel in _LEGACY_OK
                or "node_modules" in rel
                or rel.startswith("scripts/identity/run_tangram_remap")
                or rel.endswith("run_tangram_seed_replicate.sh")
                or rel.endswith("run_tangram_region.sh")
            ):
                continue
            for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                if pat.search(line):
                    bad.append(f"{rel}:{i}: {line.strip()[:100]}")
    assert not bad, "\n".join(bad)


def test_snakefile_protected_tags_equal_the_package_tuple():
    s = _read("pipelines/combined_atlas/Snakefile")
    m = re.search(r"PROTECTED_TAGS = \(([^)]*)\)", s)
    assert m
    tags = tuple(t.strip().strip('"') for t in m.group(1).split(",") if t.strip())
    assert tags == paths.PROTECTED_TANGRAM_TAGS


# ── supersede script ────────────────────────────────────────────────────────


def _supersede_module():
    spec = importlib.util.spec_from_file_location(
        "_sup", REPO / "scripts/identity/supersede_legacy_tangram.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_supersede_moves_legacy_files_with_a_readme(tmp_path, monkeypatch, capsys):
    tg = tmp_path / "tangram"
    tg.mkdir()
    for n in (
        "combined_clustered_g2_R2_s42_tangram.h5ad",
        "combined_clustered_g2_R2_s42_column_identity.csv",
        "combined_clustered_g2_R2_noolkc_s43_tangram.h5ad",
        "combined_clustered_canon2_sq_ens10_tangram.h5ad",
        "combined_clustered_canon2_sq_s42_tangram.h5ad",
    ):
        (tg / n).write_bytes(b"x")
    monkeypatch.setattr(paths, "TANGRAM_DIR", tg)
    monkeypatch.setattr(paths, "SUPERSEDED_DIR", tg / "_superseded")
    monkeypatch.setattr(
        paths, "REBUILT_TANGRAM", tg / "combined_clustered_canon2_sq_ens10_tangram.h5ad"
    )
    sup = _supersede_module()
    assert sup.main([]) == 0  # dry run
    assert not (tg / "_superseded").exists()
    assert sup.main(["--apply"]) == 0
    moved = sorted(p.name for p in (tg / "_superseded").iterdir())
    assert moved == [
        "README_g2_R2.md",
        "combined_clustered_g2_R2_noolkc_s43_tangram.h5ad",
        "combined_clustered_g2_R2_s42_column_identity.csv",
        "combined_clustered_g2_R2_s42_tangram.h5ad",
    ]
    assert "canon2_sq_ens10" in (tg / "_superseded/README_g2_R2.md").read_text()
    assert (tg / "combined_clustered_canon2_sq_s42_tangram.h5ad").exists()  # untouched
    assert sup.main(["--apply"]) == 0  # nothing left to move


def test_supersede_refuses_without_the_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TANGRAM_DIR", tmp_path)
    monkeypatch.setattr(paths, "REBUILT_TANGRAM", tmp_path / "missing.h5ad")
    assert _supersede_module().main(["--apply"]) == 3


# ── sharded LOO-CV ──────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def tm():
    pytest.importorskip("scanpy")
    pytest.importorskip("typer")
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(
        "_tm_repoint", REPO / "pipelines/combined_atlas/tangram_mapping.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("n_genes,n_shards", [(100, 10), (100, 7), (5, 8), (1, 1)])
def test_shards_partition_the_genes_in_order(tm, n_genes, n_shards):
    parts = [tm._shard_indices(n_genes, k, n_shards) for k in range(n_shards)]
    assert np.array_equal(np.concatenate(parts), np.arange(n_genes))
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1


def test_shard_arguments_are_checked(tm):
    import typer

    tm._check_shard_args(0, 1)
    tm._check_shard_args(9, 10)
    for shard, n in ((10, 10), (-1, 3), (0, 0)):
        with pytest.raises(typer.BadParameter):
            tm._check_shard_args(shard, n)


def _write_shards(tm, tmp_path, n_shards=4, n_genes=11, override=None):
    override = override or {}
    """What `cross-validate --shard k --n-shards n` leaves behind, synthetic."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    genes = [f"gene{i:02d}" for i in range(n_genes)]
    full = pd.DataFrame(
        {
            "cosine_sim": rng.uniform(0, 1, n_genes),
            "sparsity_sp": rng.uniform(0, 1, n_genes),
            "sparsity_sc": rng.uniform(0, 1, n_genes),
            "sparsity_diff": rng.uniform(-1, 1, n_genes),
            "train_loss": rng.uniform(0, 1, n_genes),
        },
        index=pd.Index(genes, name="gene"),
    )
    base = {
        "input_file": "combined_clustered",
        "spatial": "x.h5ad",
        "reference": "r.h5ad",
        "max_cells": 100000,
        "max_ref_cells": 15000,
        "n_spatial_cells": 100000,
        "n_ref_cells": 14564,
        "n_genes": n_genes,
        "num_epochs": 500,
        "density_prior": "uniform",
        "spatial_input": "sqrt",
        "mode": "cells",
        "seed": 42,
        "device": "cuda",
        "tangram2_commit": "abc",
        "median": 0.0,
        "mean": 0.0,
        "n_shards": n_shards,
        "subsample_md5": tm._subsample_md5(["a", "b"], ["c"]),
        "genes_md5": tm._genes_md5(genes),
    }
    for k in range(n_shards):
        idx = tm._shard_indices(n_genes, k, n_shards)
        part = full.iloc[idx]
        meta = {**base, "shard": k, "genes": list(part.index)}
        meta.update(override.get(k, {}))
        cv, run = tm._shard_paths(tmp_path, "combined_clustered", k, n_shards)
        part.to_csv(cv)
        run.write_text(json.dumps(meta))
    return full, base


def test_aggregate_restores_the_unsharded_run(tm, tmp_path):
    full, base = _write_shards(tm, tmp_path)
    df, meta = tm._aggregate_loocv(tmp_path, "combined_clustered", 4)
    pd.testing.assert_frame_equal(df, full)  # same rows, order, bit-exact floats
    assert df.to_csv() == full.to_csv()  # the bytes an unsharded run writes
    assert meta["median"] == float(full["cosine_sim"].median())
    assert meta["mean"] == float(full["cosine_sim"].mean())
    # the unsharded run record's keys, then the shard fields
    unsharded = [
        "input_file",
        "spatial",
        "reference",
        "max_cells",
        "max_ref_cells",
        "n_spatial_cells",
        "n_ref_cells",
        "n_genes",
        "num_epochs",
        "density_prior",
        "spatial_input",
        "mode",
        "seed",
        "device",
        "tangram2_commit",
        "median",
        "mean",
    ]
    assert list(meta)[: len(unsharded)] == unsharded
    assert set(meta) - set(unsharded) == {"n_shards", "subsample_md5", "genes_md5"}


def test_aggregate_refuses_unsafe_merges(tm, tmp_path):
    _write_shards(tm, tmp_path / "a")
    cv, run = tm._shard_paths(tmp_path / "a", "combined_clustered", 2, 4)
    cv.unlink()
    with pytest.raises(ValueError, match="missing shard"):
        tm._aggregate_loocv(tmp_path / "a", "combined_clustered", 4)

    _write_shards(tm, tmp_path / "b", override={1: {"subsample_md5": "different"}})
    with pytest.raises(ValueError, match="subsample_md5"):
        tm._aggregate_loocv(tmp_path / "b", "combined_clustered", 4)

    _write_shards(tm, tmp_path / "c", override={3: {"seed": 7}})
    with pytest.raises(ValueError, match="seed"):
        tm._aggregate_loocv(tmp_path / "c", "combined_clustered", 4)

    _write_shards(tm, tmp_path / "d")
    (tmp_path / "d" / "combined_clustered_loocv_scores.csv").write_text("")
    with pytest.raises(ValueError, match="already holds"):
        tm._aggregate_loocv(tmp_path / "d", "combined_clustered", 4)

    # shard 1 fitted shard 0's genes: duplicated, and the others are missing
    _write_shards(tm, tmp_path / "e")
    cv0, run0 = tm._shard_paths(tmp_path / "e", "combined_clustered", 0, 4)
    cv1, run1 = tm._shard_paths(tmp_path / "e", "combined_clustered", 1, 4)
    cv1.write_text(cv0.read_text())
    m = json.loads(run1.read_text())
    m["genes"] = json.loads(run0.read_text())["genes"]
    run1.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="more than one shard|gene list"):
        tm._aggregate_loocv(tmp_path / "e", "combined_clustered", 4)


def test_subsample_fingerprint_depends_on_the_cells_and_their_order(tm):
    a = tm._subsample_md5(["x", "y"], ["r"])
    assert a == tm._subsample_md5(["x", "y"], ["r"])
    assert a != tm._subsample_md5(["y", "x"], ["r"])
    assert a != tm._subsample_md5(["x", "y"], ["s"])
    assert a != tm._subsample_md5(["x"], ["y", "r"])  # the boundary counts


def test_cross_validate_defaults_are_the_pipeline_recipe(tm):
    import inspect

    p = inspect.signature(tm.cross_validate).parameters
    assert p["density_prior"].default.default == "uniform"
    assert p["spatial_input"].default.default == "sqrt"
    assert p["n_shards"].default.default == 1
    assert "cross-validate-aggregate" in [c.name for c in tm.app.registered_commands]


def test_loocv_launchers_agree_with_the_paths_api():
    run = _read("scripts/identity/run_loocv_sharded.sh")
    agg = _read("scripts/identity/run_loocv_aggregate.sh")
    assert "# bimp-sbatch: gpu_h100" in run and "# bimp-sbatch: cpu_short" in agg
    assert "#SBATCH --array=0-9" in run and 'N_SHARDS="${N_SHARDS:-10}"' in run
    assert 'N_SHARDS="${N_SHARDS:-10}"' in agg
    for needle in (
        "--tangram-input sqrt",
        "--density-prior uniform",
        "--seed 42",
        "--max-cells 100000",
        "--max-ref-cells 15000",
        "--num-epochs 500",
        '--shard "$SHARD" --n-shards "$N_SHARDS"',
    ):
        assert needle in run, needle
    assert "legacy-renormalize" not in run
    for s in (run, agg):
        assert paths.LOOCV_DIR.name in s
    for rel in ("run_loocv_sharded.sh", "run_loocv_aggregate.sh"):
        subprocess.run(["bash", "-n", str(REPO / "scripts/identity" / rel)], check=True)

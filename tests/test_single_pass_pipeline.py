"""The single-pass pipeline: combine, the Tangram input and its density prior.

The helpers in ``bimp_st.normalize`` (combine on sorted genes with ``.raw``
subset alike, depth normalization, the count-based prior) need only
numpy/scipy/anndata and run in CI. The tests that drive
``combined_analysis.py`` and ``tangram_mapping.py`` themselves need scanpy and
typer and are skipped where those are missing. The launcher and Snakefile tests
read text only.
"""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bimp_st import normalize as nz
from bimp_st.checks import (
    GuardError,
    assert_density_prior_informative,
    assert_single_normalization,
)

REPO = Path(__file__).resolve().parents[1]
SEED = 20261121


def _counts(n_cells, genes, seed):
    rng = np.random.default_rng(seed)
    x = rng.poisson(rng.gamma(0.8, 3.0, size=(n_cells, len(genes)))).astype(np.float32)
    x[:, 0] += 1  # no empty cells
    x *= rng.integers(1, 6, size=(n_cells, 1)).astype(np.float32)  # depth spread
    return x


def _brain(genes, n_cells, seed, prefix):
    """A per-brain object as align leaves it: X log-normalized, counts in .raw
    in their own gene order (not var_names order)."""
    x = _counts(n_cells, genes, seed)
    a = ad.AnnData(
        X=sp.csr_matrix(x),
        obs=pd.DataFrame(index=[f"{prefix}{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=list(genes)),
    )
    perm = np.random.default_rng(seed).permutation(len(genes))
    a.raw = a[:, perm].copy()
    nz.lognorm_once(a)
    del a.layers[nz.COUNTS_LAYER]  # counts only in .raw, as in aligned_clustered
    return a, x


def _by_hand(x):
    return np.log1p(x / x.sum(1, keepdims=True) * nz.TARGET_SUM)


# ── combine: sorted genes, .raw subset alike, X once ───────────────────────


def test_common_genes_are_sorted():
    a = ad.AnnData(np.zeros((1, 4)), var=pd.DataFrame(index=["d", "b", "a", "c"]))
    b = ad.AnnData(np.zeros((1, 3)), var=pd.DataFrame(index=["c", "a", "d"]))
    assert nz.common_genes(a, b) == ["a", "c", "d"]


def test_subset_genes_subsets_raw_in_the_same_order():
    a, x = _brain([f"g{i}" for i in range(8)], 30, SEED, "q")
    want = ["g5", "g1", "g7"]
    s = nz.subset_genes(a, want)
    assert list(s.var_names) == want
    assert list(s.raw.var_names) == want
    col = {g: i for i, g in enumerate(a.var_names)}
    np.testing.assert_array_equal(s.raw.X.toarray(), x[:, [col[g] for g in want]])


def test_subset_genes_raises_when_raw_lacks_a_gene():
    a, _ = _brain([f"g{i}" for i in range(5)], 10, SEED, "q")
    a.raw = a.raw.to_adata()[:, ["g0", "g1"]].copy()
    with pytest.raises(nz.NormalizationError, match="not in .raw"):
        nz.subset_genes(a, ["g0", "g3"])


def test_combine_single_pass_rebuilds_x_once_on_sorted_genes():
    qg = [f"G{i:02d}" for i in range(12)][::-1] + ["only_queen"]
    wg = [f"G{i:02d}" for i in range(12)] + ["only_worker"]
    q, xq = _brain(qg, 40, 1, "q")
    w, xw = _brain(wg, 50, 2, "w")
    # the stored X has been normalized again (as upstream objects were)
    for a in (q, w):
        a.X = sp.csr_matrix(_by_hand(a.X.toarray() + 0).astype(np.float32))
    c = nz.combine_single_pass([q, w], keys=["queen", "worker"])
    genes = sorted(f"G{i:02d}" for i in range(12))
    assert list(c.var_names) == genes
    assert list(c.raw.var_names) == genes
    qi = [qg.index(g) for g in genes]
    wi = [wg.index(g) for g in genes]
    counts = np.vstack([xq[:, qi], xw[:, wi]])
    np.testing.assert_array_equal(c.layers[nz.COUNTS_LAYER].toarray(), counts)
    np.testing.assert_array_equal(c.raw.X.toarray(), counts)
    np.testing.assert_allclose(c.X.toarray(), _by_hand(counts), atol=1e-5)
    assert c.uns[nz.NORM_KEY]["passes"] == 1
    assert list(c.obs["brain_source"].unique()) == ["queen", "worker"]
    assert_single_normalization(c, target_sum=nz.TARGET_SUM)


_ORDER_SCRIPT = textwrap.dedent(
    """
    import json
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from bimp_st import normalize as nz

    genes = [f"BIMP_vNP3.1_{i:05d}|gene{i}" for i in range(0, 600, 7)]

    def brain(order, prefix, seed):
        rng = np.random.default_rng(seed)
        x = rng.poisson(2.0, size=(20, len(order))).astype(np.float32) + 1
        a = ad.AnnData(
            X=sp.csr_matrix(x),
            obs=pd.DataFrame(index=[f"{prefix}{i}" for i in range(20)]),
            var=pd.DataFrame(index=order),
        )
        a.raw = a.copy()
        return a

    q = brain(genes, "q", 1)
    w = brain(genes[::-1], "w", 2)
    c = nz.combine_single_pass([q, w], keys=["queen", "worker"])
    legacy = list(set(q.var_names) & set(w.var_names))
    print(json.dumps({"var": list(c.var_names), "raw": list(c.raw.var_names),
                      "legacy": legacy}))
    """
)


def _order_under(hashseed):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed))
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), env.get("PYTHONPATH", "")])
    r = subprocess.run(
        [sys.executable, "-c", _ORDER_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_combined_gene_order_does_not_depend_on_pythonhashseed():
    a, b = _order_under(0), _order_under(1)
    # control: the old set-iteration order does move with the hash seed, so the
    # test can see a nondeterministic order
    assert a["legacy"] != b["legacy"]
    assert a["var"] == b["var"] == sorted(a["var"])
    assert a["raw"] == b["raw"] == a["var"]


# ── Tangram input: depth normalization and the explicit prior ──────────────


def test_depth_normalize_scales_rows_to_the_median_total():
    x = np.array([[1, 3, 0], [2, 2, 4], [0, 0, 0], [10, 0, 10]], dtype=np.float32)
    y, tot, target = nz.depth_normalize(x)
    np.testing.assert_array_equal(tot, [4, 8, 0, 20])
    assert target == 8.0
    np.testing.assert_allclose(y.sum(1), [8, 8, 0, 8])
    np.testing.assert_allclose(y[0], [2, 6, 0])
    assert y.dtype == np.float32


def test_count_prior_uses_training_genes_only_and_varies():
    x = _counts(300, list(range(10)), SEED)
    train = np.arange(10) != 4
    p = nz.count_density_prior(x, train)
    np.testing.assert_allclose(p.sum(), 1.0)
    np.testing.assert_allclose(p, x[:, train].sum(1) / x[:, train].sum())
    x2 = x.copy()
    x2[:, 4] *= 50  # the held-out gene never enters the prior
    np.testing.assert_array_equal(nz.count_density_prior(x2, train), p)
    assert_density_prior_informative(p)


def test_prior_from_a_depth_normalized_matrix_is_flat():
    """Why the prior must be set explicitly: pp_adatas would read row sums of X."""
    y, _, _ = nz.depth_normalize(_counts(300, list(range(10)), SEED))
    flat = y.sum(1) / y.sum()
    with pytest.raises(GuardError, match="flat"):
        assert_density_prior_informative(flat)


# ── the pipeline modules themselves (need scanpy + typer) ──────────────────


def _load(path, name):
    pytest.importorskip("scanpy")
    pytest.importorskip("typer")
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tm():
    return _load(REPO / "pipelines/combined_atlas/tangram_mapping.py", "_tm")


@pytest.fixture(scope="module")
def ca():
    return _load(REPO / "pipelines/combined_atlas/combined_analysis.py", "_ca")


def test_tangram_default_input_is_sqrt(tm):
    import inspect

    for fn in (tm.train, tm.cross_validate):
        sig = inspect.signature(fn)
        opt = sig.parameters["spatial_input"].default
        assert opt.default == "sqrt"
        assert "--tangram-input" in opt.param_decls
        assert "--spatial-input" in opt.param_decls  # the earlier name still works
        assert sig.parameters["legacy_renormalize"].default.default is False
    assert tm.SPATIAL_INPUTS == ("sqrt", "cp10k", "counts", "log1p")
    for kind in tm.SPATIAL_INPUTS:
        assert tm._resolve_spatial_input(kind, False) == kind


def test_tangram_default_recipe_is_the_grid_choice(tm):
    import inspect

    p = inspect.signature(tm.train).parameters
    want = {
        "mode": "clusters",
        "cluster_label": "cell_type",
        "density_prior": "uniform",
        "lambda_d": 1.0,
        "source_density": "cluster_density_within",
        "num_epochs": 500,
    }
    for name, value in want.items():
        assert p[name].default.default == value, name


def test_legacy_input_only_behind_the_flag_and_loud(tm, capsys):
    import typer

    with pytest.raises(typer.BadParameter, match="legacy-renormalize"):
        tm._resolve_spatial_input("expm1_x", False)
    with pytest.warns(UserWarning, match="near-binary"):
        assert tm._resolve_spatial_input("cp10k", True) == tm.LEGACY_INPUT
    assert "WARNING" in capsys.readouterr().err


def test_tangram_handoff_refuses_a_renormalized_object(tm):
    a, _ = _brain([f"g{i}" for i in range(30)], 80, SEED, "c")
    nz.lognorm_once(a)
    for kind in tm.SPATIAL_INPUTS:  # sqrt is derived from the same counts
        tm._check_handoff(a, kind)  # single pass: accepted
    # two more normalize + log1p passes, as the legacy objects had: the expm1
    # row sums stay at the target, so only the exact rebuild check sees it
    x = a.X.toarray()
    for _ in range(2):
        x = _by_hand(x)
    a.X = sp.csr_matrix(x.astype(np.float32))
    with pytest.raises((GuardError, nz.NormalizationError)):
        tm._check_handoff(a, "sqrt")
    tm._check_handoff(a, tm.LEGACY_INPUT)  # legacy reproduction is not checked
    del a.layers[nz.COUNTS_LAYER]
    with pytest.raises(GuardError, match="counts"):
        tm._check_handoff(a, "sqrt")


def test_tangram_prior_is_set_from_training_counts(tm):
    x = _counts(200, list(range(12)), SEED)
    sub = ad.AnnData(nz.depth_normalize(x)[0])
    sub.obs["rna_count_based_density"] = 1.0 / sub.n_obs  # what pp_adatas leaves
    train = np.arange(12)[np.arange(12) != 3]
    cv = tm._set_count_prior(sub, x, train, "rna_count_based")
    want = nz.count_density_prior(x, train)
    np.testing.assert_allclose(sub.obs["rna_count_based_density"], want)
    assert cv > tm.MIN_DENSITY_CV
    assert tm._set_count_prior(sub, x, train, "uniform") is None


def test_tangram_flat_prior_fails_before_training(tm):
    sub = ad.AnnData(np.ones((50, 3), dtype=np.float32))
    sub.obs["rna_count_based_density"] = 1.0 / 50
    with pytest.raises(GuardError, match="flat"):
        tm._check_count_density(sub, "rna_count_based")


def test_combine_command_end_to_end(ca, tmp_path, monkeypatch):
    genes = [f"G{i:02d}" for i in range(25)]
    q, xq = _brain(genes[::-1], 60, 1, "q")
    w, xw = _brain(genes, 70, 2, "w")
    for name, a in (("queen", q), ("worker", w)):
        (tmp_path / name / "data").mkdir(parents=True)
        a.write_h5ad(tmp_path / name / "data" / "aligned_clustered.h5ad")
    monkeypatch.setattr(ca, "QUEEN_DIR", tmp_path / "queen")
    monkeypatch.setattr(ca, "WORKER_DIR", tmp_path / "worker")
    out = tmp_path / "out"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ca.combine(
            queen_file="aligned_clustered",
            worker_file="aligned_clustered",
            output_file="combined",
            data_dir=str(out),
            legacy_renormalize=False,
        )
    c = ad.read_h5ad(out / "combined.h5ad")
    assert list(c.var_names) == sorted(genes)
    assert list(c.raw.var_names) == sorted(genes)
    assert_single_normalization(c, target_sum=nz.TARGET_SUM)
    counts = np.vstack([xq[:, [genes[::-1].index(g) for g in sorted(genes)]], xw])
    np.testing.assert_array_equal(c.layers[nz.COUNTS_LAYER].toarray(), counts)
    import typer

    with pytest.raises(typer.Exit):  # never overwrites
        ca.combine(
            queen_file="aligned_clustered",
            worker_file="aligned_clustered",
            output_file="combined",
            data_dir=str(out),
            legacy_renormalize=False,
        )


# ── launchers and Snakefiles (text) ────────────────────────────────────────


def _read(rel):
    return (REPO / rel).read_text()


LEGACY_LAUNCHERS = [
    "pipelines/combined_atlas/run_tangram_region.sh",
    "scripts/identity/run_loocv_tangram2_0af3056.sh",
    "scripts/identity/run_tangram_remap_grid.sh",
    "scripts/identity/run_tangram_remap_grid_fixed_epochs.sh",
    "scripts/identity/run_tangram_remap_no_optic_kc.sh",
    "scripts/identity/run_tangram_seed_replicate.sh",
]


@pytest.mark.parametrize("rel", LEGACY_LAUNCHERS)
def test_reproduction_launchers_pin_the_legacy_input(rel):
    s = _read(rel)
    assert "--legacy-renormalize" in s
    assert "expm1_x" not in s


#: train() defaults before the single-pass change (origin/main a5ef38ce). The
#: defaults moved (clusters/cell_type/uniform/1.0/cluster_density_within), so a
#: reproduction launcher must set every one of these flags itself.
MAIN_TRAIN_DEFAULTS = {
    "--mode": "cells",
    "--cluster-label": "leiden_k35",
    "--density-prior": "rna_count_based",
    "--lambda-d": "0",
    "--source-density": "none",
}
#: Launchers that used to rely on main's density defaults: they must pin them.
PINNED_TO_MAIN_DENSITY = (
    "pipelines/combined_atlas/run_tangram_region.sh",
    "scripts/identity/run_tangram_seed_replicate.sh",
)


def _train_flags(text):
    """flag -> value of the tangram_mapping.py train command in a launcher."""
    start = text.index("tangram_mapping.py train")
    cmd = []
    for line in text[start:].splitlines():
        cmd.append(line.rstrip("\\ "))
        if not line.rstrip().endswith("\\"):
            break
    toks = " ".join(cmd).split()
    return {
        t: (toks[i + 1] if i + 1 < len(toks) else "")
        for i, t in enumerate(toks)
        if t.startswith("--")
    }


TRAIN_LAUNCHERS = [
    r for r in LEGACY_LAUNCHERS if "tangram_mapping.py train" in _read(r)
]


def test_legacy_loocv_launcher_pins_mains_density_prior():
    """cross-validate's --density-prior default moved (rna_count_based -> uniform)."""
    s = _read("scripts/identity/run_loocv_tangram2_0af3056.sh")
    assert "--density-prior rna_count_based" in s


@pytest.mark.parametrize("rel", TRAIN_LAUNCHERS)
def test_reproduction_launchers_set_every_moved_default(rel):
    flags = _train_flags(_read(rel))
    missing = [f for f in MAIN_TRAIN_DEFAULTS if f not in flags]
    assert not missing, f"{rel} relies on moved train() defaults: {missing}"
    assert flags["--mode"] == "clusters" and flags["--cluster-label"] == "cell_type"


@pytest.mark.parametrize("rel", PINNED_TO_MAIN_DENSITY)
def test_reproduction_launchers_keep_mains_density_settings(rel):
    flags = _train_flags(_read(rel))
    for f in ("--density-prior", "--lambda-d", "--source-density"):
        assert flags[f] == MAIN_TRAIN_DEFAULTS[f], (rel, f, flags[f])


def test_main_defaults_table_is_what_moved(tm):
    """Every flag in MAIN_TRAIN_DEFAULTS now defaults to something else."""
    import inspect

    p = inspect.signature(tm.train).parameters
    now = {
        "--mode": p["mode"].default.default,
        "--cluster-label": p["cluster_label"].default.default,
        "--density-prior": p["density_prior"].default.default,
        "--lambda-d": str(p["lambda_d"].default.default),
        "--source-density": p["source_density"].default.default,
    }
    for f, old in MAIN_TRAIN_DEFAULTS.items():
        assert str(now[f]) not in (old, old + ".0"), f


def test_canonical_rebuild_launcher():
    rel = "scripts/identity/run_canonical_rebuild.sh"
    s = _read(rel)
    assert "# bimp-sbatch: cpu" in s
    assert "--legacy-renormalize" not in s
    for needle in (
        "combined_analysis.py combine",
        "cluster_spatial_atlas.py",
        "FIT_TAG_PREFIX=canon2_sq_s",
        "ENSEMBLE_TAG=canon2_sq_ens10",
        "--tangram-input sqrt",
        '--seed "$seed" --device cpu',
        "--density-prior uniform --lambda-d 1",
        "--source-density cluster_density_within",
        "--num-epochs 500",
        "--mode clusters",
        "tangram_seed_ensemble.py",
        "canonical_vote_tables.py",
    ):
        assert needle in s, needle
    assert "SEED0=42" in s and "N_SEEDS=10" in s and "TAG=canon2" in s
    assert "rna_count_based" not in s
    subprocess.run(["bash", "-n", str(REPO / rel)], check=True)
    # the rebuild never repoints the canonical object
    assert "CANONICAL_TANGRAM" not in s and "g2_R2_s42" not in s


# Stands in for the interpreter: logs each call and creates the output the real
# step would, so the launcher's resume logic runs without data. FAKE_FAIL=tangram
# makes the Tangram step write its output and then exit 1, as a failed
# column-identity gate does.
_FAKE_PY = r"""#!/bin/bash
echo "$*" >> "$FAKE_LOG"
args=("$@")
val() { for ((i=0; i<${#args[@]}; i++)); do
    [ "${args[$i]}" = "$1" ] && echo "${args[$((i+1))]}"; done; }
case "$*" in
  *"combined_analysis.py combine"*) touch "$(val --data-dir)/combined.h5ad" ;;
  *cluster_spatial_atlas.py*) touch "$(val --out)" ;;
  *"tangram_mapping.py train"*)
    mkdir -p "$BIMP_REPO/results/tangram"
    touch "$BIMP_REPO/results/tangram/combined_clustered_$(val --out-tag)_tangram.h5ad"
    [ "$FAKE_FAIL" = tangram ] && exit 1 ;;
  *tangram_seed_ensemble.py*)
    mkdir -p "$(dirname "$(val --out)")"
    touch "$(val --out)" ;;
  *canonical_vote_tables.py*) mkdir -p "$(val --out)" ;;
esac
exit 0
"""


def _fake_repo(tmp_path):
    repo = tmp_path / "repo"
    for d in ("pipelines/combined_atlas", "scripts/identity", "scripts/atlas"):
        (repo / d).mkdir(parents=True)
    py = tmp_path / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(_FAKE_PY)
    py.chmod(0o755)
    return repo


def _launch(repo, tmp_path, *stage, **env):
    e = dict(
        os.environ,
        BIMP_REPO=str(repo),
        BIMP_VENV=str(tmp_path / "venv"),
        FAKE_LOG=str(tmp_path / "calls.log"),
        **env,
    )
    sh = REPO / "scripts/identity/run_canonical_rebuild.sh"
    return subprocess.run(
        ["bash", str(sh), *stage], env=e, capture_output=True, text=True
    )


def _calls(tmp_path):
    log = tmp_path / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def test_canonical_rebuild_runs_each_step_once(tmp_path):
    repo = _fake_repo(tmp_path)
    r = _launch(repo, tmp_path)
    assert r.returncode == 0, r.stderr
    calls = _calls(tmp_path)
    assert len(calls) == 2 + 10 + 2  # combine, cluster, ten fits, ensemble, vote
    assert "combine" in calls[0] and "cluster_spatial_atlas" in calls[1]
    fits = calls[2:12]
    for i, c in enumerate(fits):
        seed = 42 + i
        assert "tangram_mapping.py train" in c
        assert f"--seed {seed} " in c and f"--out-tag canon2_sq_s{seed} " in c
        assert "--tangram-input sqrt" in c and "--density-prior uniform" in c
        # only the first seed imputes genes; the rest stop at the posterior
        assert ("--labels-only" in c) == (seed != 42)
    assert "tangram_seed_ensemble.py" in calls[12] and "--seeds 42-51" in calls[12]
    assert "canonical_vote_tables.py" in calls[13]
    assert "canon2_sq_ens10_tangram.h5ad" in calls[13]
    data = repo / "results/spatial_combined/canon2"
    assert (data / "combined_clustered.h5ad").exists()
    assert (repo / "results/labels/canon2_sq_ens10").is_dir()
    assert _launch(repo, tmp_path).returncode == 0  # resubmission: all stamped
    assert len(_calls(tmp_path)) == 14


def test_canonical_rebuild_array_task_fits_one_seed_after_prep(tmp_path):
    repo = _fake_repo(tmp_path)
    r = _launch(repo, tmp_path, "fit", SLURM_ARRAY_TASK_ID="3")
    assert r.returncode == 2 and "prep has not finished" in r.stderr
    assert _launch(repo, tmp_path, "prep").returncode == 0
    r = _launch(repo, tmp_path, "fit", SLURM_ARRAY_TASK_ID="3")
    assert r.returncode == 0, r.stderr
    assert "--seed 45 " in _calls(tmp_path)[-1]
    r = _launch(repo, tmp_path, "ensemble")  # nine fits are still missing
    assert r.returncode == 2 and "has not finished" in r.stderr
    assert not (repo / "results/labels").exists()


def test_canonical_rebuild_stops_on_a_failed_gate_and_never_votes(tmp_path):
    repo = _fake_repo(tmp_path)
    r = _launch(repo, tmp_path, FAKE_FAIL="tangram")
    assert r.returncode != 0
    assert not (repo / "results/labels").exists()
    # resubmitting does not vote on the failed run's outputs
    r = _launch(repo, tmp_path)
    assert r.returncode != 0
    assert "exists without" in r.stderr
    assert not (repo / "results/labels").exists()
    assert sum("tangram_mapping" in c for c in _calls(tmp_path)) == 1


def test_legacy_combined_tangram_command_needs_the_flag(ca):
    import typer

    with pytest.raises(typer.BadParameter, match="legacy-renormalize"):
        ca._require_legacy_tangram(False)
    with pytest.warns(UserWarning, match="near-binary"):
        ca._require_legacy_tangram(True)


def test_combined_snakefile_has_one_legacy_toggle():
    s = _read("pipelines/combined_atlas/Snakefile")
    assert 'config.get("legacy_renormalize", False)' in s
    assert 'config.get("tangram_spatial_input", "sqrt")' in s
    assert "--density-prior {density_prior}" in s
    assert "expm1_x" not in s
    assert 'combine" + LEGACY_ARG' in s


def test_region_relabel_join_declares_the_aligned_atlas():
    s = _read("pipelines/analyses/region_relabel.smk")
    join = s[s.index("rule join:") : s.index("rule coverage:")]
    assert "aligned_clustered.h5ad" in join.split("output:")[0]

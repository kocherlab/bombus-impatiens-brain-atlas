"""Promotion of the seed-consensus alignment: swaps coordinates, nothing else."""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from atlas import promote_robust_alignment as pr

from bimp_st.robust_align import PX_UM, apply_transform


def rot(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    crops, rows, cells = {}, [], []
    for k, (sec, old_theta, new_theta) in enumerate(
        [("crop_1A", 0.0, 0.0), ("crop_1B", 12.0, 7.0)]
    ):
        n = 50
        xy = rng.uniform(0, 3000, size=(n, 2)) + 5000.0 * k  # um
        ids = [f"{sec}-{i}" for i in range(n)]
        crops[("queen", sec)] = (np.array(ids), xy)
        c_um = xy.mean(0)
        rows.append(
            {
                "brain": "queen",
                "method": pr.METHOD,
                "section": sec,
                "theta_deg": new_theta,
                "cx_um": c_um[0],
                "cy_um": c_um[1],
            }
        )
        old = apply_transform(xy / PX_UM, c_um / PX_UM, old_theta)
        cells.append(
            pd.DataFrame(
                {"cell_id": ids, "slice_name": sec, "label": "KC", "x": old[:, 0]}
            ).assign(y=old[:, 1])
        )
    obs = pd.concat(cells, ignore_index=True)
    old = obs[["x", "y"]].to_numpy()
    a = ad.AnnData(
        X=np.ones((len(obs), 3), dtype=np.float32),
        obs=obs[["cell_id", "slice_name", "label"]].set_index(
            obs.cell_id + "|" + obs.slice_name
        ),
    )
    a.obs["brain"] = "queen"
    for col in ("cell_id", "slice_name", "brain"):
        a.obs[col] = a.obs[col].astype("category")  # as the pipeline writes them
    a.obsm["spatial"] = old.copy()
    a.obsm["spatial_aligned"] = old.copy()
    src = tmp_path / "repo" / "data" / "aligned_clustered.h5ad"
    src.parent.mkdir(parents=True)
    a.write_h5ad(src)
    tr = pd.DataFrame(rows)
    tfile = tmp_path / "repo" / "transforms.csv"
    tr.to_csv(tfile, index=False)
    monkeypatch.setattr(pr, "REPO", tmp_path / "repo")
    monkeypatch.setattr(pr, "SUPERSEDED_ROOT", tmp_path / "repo" / "_superseded")
    return src, tr, tfile, crops, old


def loader(crops):
    return lambda brain, section: crops[(brain, section)]


def test_new_coordinates_match_the_formula_and_check_rigidity(world):
    src, tr, _, crops, old = world
    new, rep = pr.new_coordinates(src, tr, "queen", loader(crops))
    pr.check(src, new, rep)
    r = pd.DataFrame(rep).set_index("section")
    assert r.loc["crop_1B", "old_theta_deg"] == pytest.approx(12.0, abs=1e-6)
    assert r.loc["crop_1B", "new_theta_deg"] == 7.0
    assert (r.n_unmatched == 0).all()
    ids, xy = crops[("queen", "crop_1B")]
    c = tr[tr.section == "crop_1B"].iloc[0]
    want = apply_transform(xy / PX_UM, np.array([c.cx_um, c.cy_um]) / PX_UM, 7.0)
    assert new[50:] == pytest.approx(want)


def test_check_refuses_nonrigid_or_unmatched(world):
    src, tr, _, crops, _ = world
    bad = {k: (v[0][:-1], v[1][:-1]) for k, v in crops.items()}  # drop a cell
    new, rep = pr.new_coordinates(src, tr, "queen", loader(bad))
    with pytest.raises(SystemExit, match="unmatched"):
        pr.check(src, new, rep)
    squashed = {k: (v[0], v[1] * [1.0, 0.5]) for k, v in crops.items()}
    new, rep = pr.new_coordinates(src, tr, "queen", loader(squashed))
    with pytest.raises(SystemExit, match="not a rigid image"):
        pr.check(src, new, rep)


def test_stage_swaps_only_the_coordinates_and_install_supersedes(world, tmp_path):
    src, tr, tfile, crops, old = world
    new, _ = pr.new_coordinates(src, tr, "queen", loader(crops))
    staged = tmp_path / "staged" / "aligned_clustered.h5ad"
    pr.stage_object(src, new, staged, tfile)
    a, b = ad.read_h5ad(src), ad.read_h5ad(staged)
    assert b.obsm["spatial"] == pytest.approx(new)
    assert b.obsm["spatial_aligned"] == pytest.approx(new)
    assert not np.allclose(b.obsm["spatial"], a.obsm["spatial"])
    pd.testing.assert_frame_equal(a.obs, b.obs)
    assert (a.X == b.X).all()
    assert pr.carries_alignment(staged) and not pr.carries_alignment(src)
    with h5py.File(staged) as f:
        assert f.attrs["alignment_transforms_md5"] == pr.md5(tfile)

    moved: list[str] = []
    pr.install(src, staged, "2026-01-01", moved)
    kept = tmp_path / "repo" / "_superseded" / "pre_robust_align_2026-01-01"
    assert (kept / "data" / "aligned_clustered.h5ad").exists()
    assert pr.carries_alignment(src)  # the canonical path now holds the new frame
    assert "data/aligned_clustered.h5ad" in pr.readme("2026-01-01", moved, tfile)
    with pytest.raises(SystemExit, match="REFUSE"):
        pr.install(src, staged, "2026-01-01", moved)


# ── review 2: Tangram objects, staged-file reuse, all-or-nothing install ─────


def test_default_objects_include_the_tangram_objects():
    from bimp_st import paths

    got = {str(p) for _, p in pr.default_objects()}
    for p in (
        paths.CANONICAL_TANGRAM,
        paths.REBUILT_TANGRAM,
        paths.LEGACY_TANGRAM,
        paths.CANONICAL_CENTRAL,
        paths.CANONICAL_OPTIC,
        paths.SPATIAL_COMBINED,
        paths.LEGACY_COMBINED,
        paths.ALIGNED_QUEEN,
        paths.ALIGNED_WORKER,
    ):
        assert str(p) in got, p
    assert len(got) == len(pr.default_objects())  # no object listed twice


def test_a_stale_or_truncated_stage_is_restaged(world, tmp_path):
    src, tr, tfile, crops, _ = world
    new, _ = pr.new_coordinates(src, tr, "queen", loader(crops))
    staged = tmp_path / "staged" / "aligned_clustered.h5ad"
    assert pr.stage_checked(src, new, staged, tfile) == "staged"
    assert pr.stage_checked(src, new, staged, tfile) == "reused"
    # other transforms under the same tag
    other = tmp_path / "other.csv"
    tr.assign(theta_deg=tr.theta_deg + 1).to_csv(other, index=False)
    assert "md5" in pr.staged_problem(staged, new, other, len(new))
    # coordinates that are not this run's
    assert "differs" in pr.staged_problem(staged, new + 1, tfile, len(new))
    # a truncated copy (killed run)
    staged.write_bytes(staged.read_bytes()[:1000])
    assert "unreadable" in pr.staged_problem(staged, new, tfile, len(new))
    assert pr.stage_checked(src, new, staged, tfile) == "staged"
    assert pr.staged_problem(staged, new, tfile, len(new)) is None


def test_install_all_rolls_back_when_one_object_fails(world, tmp_path):
    src, tr, tfile, crops, _ = world
    new, _ = pr.new_coordinates(src, tr, "queen", loader(crops))
    second = src.with_name("second.h5ad")
    second.write_bytes(src.read_bytes())
    staged = tmp_path / "staged" / "aligned_clustered.h5ad"
    pr.stage_checked(src, new, staged, tfile)
    before = src.read_bytes()
    missing_stage = tmp_path / "staged" / "never_written.h5ad"
    with pytest.raises(FileNotFoundError):
        pr.install_all([(src, staged), (second, missing_stage)], "t1", tfile)
    assert src.read_bytes() == before  # first object restored
    assert second.exists() and not pr.carries_alignment(second)
    kept = tmp_path / "repo" / "_superseded" / "pre_robust_align_t1"
    assert not (kept / "data" / "aligned_clustered.h5ad").exists()
    assert (kept / "README.md").exists()  # written before any move


def test_main_stages_everything_then_installs_all(world, tmp_path, monkeypatch):
    src, tr, tfile, crops, _ = world
    second = src.with_name("second.h5ad")
    second.write_bytes(src.read_bytes())
    monkeypatch.setattr(pr, "STAGE_ROOT", tmp_path / "repo" / "promoted")
    argv = ["--transforms", str(tfile), "--tag", "t2", "--apply"]
    argv += ["--object", f"queen:{src}", "--object", f"queen:{second}"]
    assert pr.main(argv, crop_loader=loader(crops)) == 0
    assert pr.carries_alignment(src) and pr.carries_alignment(second)
    assert not src.samefile(tmp_path / "repo" / "promoted" / "t2" / "data" / src.name)
    readme = tmp_path / "repo" / "_superseded" / "pre_robust_align_t2" / "README.md"
    text = readme.read_text()
    assert "data/aligned_clustered.h5ad" in text and "data/second.h5ad" in text

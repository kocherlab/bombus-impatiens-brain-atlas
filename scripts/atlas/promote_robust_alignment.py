"""Promote the seed-consensus alignment to the canonical aligned frame.

The alignment is one rigid map per section, so installing a new alignment in an
atlas object only replaces ``obsm['spatial_aligned']`` and ``obsm['spatial']``
(the two are identical in the aligned objects). Labels, regions, expression
and every other column are copied byte for byte, which makes this step
independent of the label rebuild: run it on the current objects, on the
rebuilt ones (``--object``), or on both.

For each object the new coordinates of every cell are

    aligned_px = ((raw_um - centroid_um) / 0.2125) @ R(theta).T

from its raw crop coordinates (``pipelines/wholebrain/<brain>/data/<crop>.h5ad``),
joined on ``(slice_name, cell_id)``, with ``centroid_um`` and ``theta`` per
crop from ``robust_s0-9/transforms.csv`` (``robust_paste3_stack.py``). Before
anything is written the script checks that every cell is matched and that the
object's current coordinates are an exact rigid image of the raw crop
coordinates in every section (a nonrigid or mislabelled object stops it).

Default is a dry run that stages nothing. ``--stage`` writes the new objects to
``results/registration_robust/promoted/<tag>/`` (the current objects are
untouched) and reports per section the angle change and displacement.
``--apply`` (after ``--stage``, or alone) additionally moves each current
object to ``results/_superseded/pre_robust_align_<tag>/<repo-relative path>``
with a README and installs the staged object at the canonical path. It
refuses to overwrite an existing destination and to promote an object that
already carries the alignment.

Every object is checked and staged before anything is installed. A staged file
left by an earlier run is reused only if it records this run's transforms
(md5), holds the same cells and exactly the new coordinates; otherwise it is
staged again. The install is all-or-nothing: the README (appended to, per tag)
is written first, and if any object fails to install the ones already
installed are moved back. Installed objects are copies of the staged files,
never hard links.

The default objects are every atlas object that carries the aligned frame: the
two per-brain objects, the combined object (rebuilt and legacy), the
nine-region per-brain objects, and the Tangram objects whose coordinates
readers use (the canonical run and its first seed, the legacy run, and the
central / optic / stitched runs).

Not covered: ``aligned_images.tif`` and the other image products, which need
the ``align`` rule (``--align-images``) and the viewer exports, and the
registration accuracy tables, which ``paste3_registration_accuracy.py``
recomputes.

    PYTHONPATH=src:scripts .venv/bin/python scripts/atlas/promote_robust_alignment.py \\
        [--object [brain:]PATH ...] [--stage] [--apply] [--tag YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from bimp_st.paths import (
    ALIGNED_QUEEN,
    ALIGNED_WORKER,
    CANONICAL_CENTRAL,
    CANONICAL_OPTIC,
    CANONICAL_STITCHED,
    CANONICAL_TANGRAM,
    LEGACY_COMBINED,
    LEGACY_TANGRAM,
    REBUILT_TANGRAM,
    REPO,
    RESULTS,
    SPATIAL_COMBINED,
    tangram_run_file,
)
from bimp_st.robust_align import PX_UM, apply_transform

METHOD = "robust_s0-9"
TRANSFORMS = RESULTS / "registration_robust" / METHOD / "transforms.csv"
STAGE_ROOT = RESULTS / "registration_robust" / "promoted"
SUPERSEDED_ROOT = RESULTS / "_superseded"
NINE_REGION_ATLAS = RESULTS / "nine_region" / "atlas"
ATTR = "alignment_method"
RIGID_TOL_PX = 1e-3  # promoted coordinates are rigid to ~1e-9 px


def default_objects() -> list[tuple[str | None, Path]]:
    """Every object carrying the aligned frame (absent ones are skipped later)."""
    objs: list[tuple[str | None, Path]] = [
        ("queen", ALIGNED_QUEEN),
        ("worker", ALIGNED_WORKER),
        (None, SPATIAL_COMBINED),
        (None, LEGACY_COMBINED),
    ]
    for brain in ("queen", "worker"):
        p = NINE_REGION_ATLAS / f"{brain}_aligned_clustered_9region.h5ad"
        if p.exists():
            objs.append((brain, p))
    # Tangram objects: readers take coordinates from them too
    # (si_probe_clusters, the deposit export via load_tangram)
    for p in (
        CANONICAL_TANGRAM,
        REBUILT_TANGRAM,
        tangram_run_file("tangram.h5ad"),  # the canonical run's first seed
        LEGACY_TANGRAM,
        CANONICAL_CENTRAL,
        CANONICAL_OPTIC,
        CANONICAL_STITCHED,
    ):
        objs.append((None, p))
    seen, out = set(), []
    for brain, p in objs:
        key = os.path.abspath(p)
        if key not in seen:
            seen.add(key)
            out.append((brain, p))
    return out


def crop_path(brain: str, section: str) -> Path:
    return REPO / "pipelines" / "wholebrain" / brain / "data" / f"{section}.h5ad"


def read_strings(g) -> np.ndarray:
    """Strings of an h5ad obs column (categorical or plain)."""

    def dec(a):
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])

    if isinstance(g, h5py.Dataset):
        return dec(g[:])
    if "categories" not in g:  # nullable string array
        return dec(g["values"][:])
    cats, codes = dec(g["categories"][:]), g["codes"][:]
    out = np.full(len(codes), "", dtype=object)
    ok = codes >= 0
    out[ok] = cats[codes[ok]]
    return out.astype(str)


def read_crop(brain: str, section: str, crop_loader=None):
    """(cell_id, xy in um) of a raw crop."""
    if crop_loader is not None:
        return crop_loader(brain, section)
    with h5py.File(crop_path(brain, section), "r") as f:
        return read_strings(f["obs"]["cell_id"]), f["obsm"]["spatial"][:].astype(float)


def rigid_fit(src: np.ndarray, dst: np.ndarray):
    """Proper rotation (degrees), determinant and RMSE of the best rigid map."""
    sc_, dc = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - sc_).T @ (dst - dc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rm = vt.T @ np.diag([1.0, d]) @ u.T
    pred = (src - sc_) @ rm.T + dc
    rmse = float(np.sqrt(((pred - dst) ** 2).sum(1).mean()))
    return float(np.degrees(np.arctan2(rm[1, 0], rm[0, 0]))), float(d), rmse


def section_row(tr: pd.DataFrame, brain: str, slice_name: str) -> pd.Series:
    row = tr[(tr.brain == brain) & (tr.section == slice_name)]
    if len(row) != 1:
        row = tr[(tr.brain == brain) & tr.section.str.endswith(slice_name)]
    if len(row) != 1:
        raise SystemExit(f"no unique transform for {brain}/{slice_name}")
    return row.iloc[0]


def new_coordinates(path: Path, tr: pd.DataFrame, brain: str | None, crop_loader=None):
    """(new px coordinates, per-section report rows) for every cell of ``path``."""
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        slice_name = read_strings(obs["slice_name"])
        cell_id = read_strings(obs["cell_id"])
        brains = (
            read_strings(obs["brain"])
            if "brain" in obs
            else np.full(len(slice_name), brain)
        )
        old = f["obsm"]["spatial_aligned"][:].astype(float)
    if None in set(brains):
        raise SystemExit(f"{path.name}: no obs['brain']; pass --object brain:PATH")
    new = np.full((len(slice_name), 2), np.nan)
    report = []
    for b in np.unique(brains):
        for s in pd.unique(slice_name[brains == b]):
            m = np.flatnonzero((brains == b) & (slice_name == s))
            row = section_row(tr, b, s)
            ids, xy = read_crop(b, row.section, crop_loader)
            pos = pd.Series(np.arange(len(ids)), index=ids).reindex(cell_id[m])
            if len(set(ids)) != len(ids):
                raise SystemExit(f"duplicate cell_id in crop {row.section}")
            ok = pos.notna().to_numpy()
            raw_um = xy[pos.to_numpy()[ok].astype(int)]
            c_px = np.array([row.cx_um, row.cy_um]) / PX_UM
            new[m[ok]] = apply_transform(raw_um / PX_UM, c_px, row.theta_deg)
            ang, det, rmse = rigid_fit(raw_um / PX_UM, old[m[ok]])
            report.append(
                {
                    "object": path.name,
                    "brain": b,
                    "section": row.section,
                    "n_cells": len(m),
                    "n_unmatched": int((~ok).sum()),
                    "old_theta_deg": ang,
                    "old_det": det,
                    "old_rigid_rmse_px": rmse,
                    "new_theta_deg": row.theta_deg,
                    "rms_displacement_um": float(
                        PX_UM * np.sqrt(((new[m[ok]] - old[m[ok]]) ** 2).sum(1).mean())
                    ),
                }
            )
    return new, report


def check(path: Path, new: np.ndarray, report: list[dict]) -> None:
    rep = pd.DataFrame(report)
    problems = []
    if not np.isfinite(new).all():
        problems.append(f"{int((~np.isfinite(new).all(1)).sum())} cells unmatched")
    if (rep.old_det <= 0).any() or (rep.old_rigid_rmse_px > RIGID_TOL_PX).any():
        bad = rep[(rep.old_det <= 0) | (rep.old_rigid_rmse_px > RIGID_TOL_PX)]
        problems.append(
            "current coordinates are not a rigid image of the raw crop in "
            + ", ".join(bad.section)
        )
    if problems:
        raise SystemExit(f"{path}: " + "; ".join(problems))


def stage_object(src: Path, new: np.ndarray, dst: Path, transforms: Path) -> None:
    """Copy ``src`` to ``dst`` and replace the two coordinate matrices."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        for key in ("spatial", "spatial_aligned"):
            if key in f["obsm"]:
                f["obsm"][key][...] = new.astype(f["obsm"][key].dtype)
        f.attrs[ATTR] = METHOD
        f.attrs["alignment_transforms_md5"] = md5(transforms)


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def staged_problem(
    staged: Path, new: np.ndarray, transforms: Path, n_cells: int
) -> str | None:
    """Why a staged file cannot be installed as this run's output (None: it can).

    It must record this method and the md5 of ``transforms``, hold ``n_cells``
    cells and exactly ``new`` in both coordinate matrices.
    """
    if not staged.exists():
        return "absent"
    try:
        with h5py.File(staged, "r") as f:
            if f.attrs.get(ATTR, "") != METHOD:
                return f"no {ATTR}={METHOD}"
            if f.attrs.get("alignment_transforms_md5", "") != md5(transforms):
                return "staged from other transforms (md5 differs)"
            for key in ("spatial", "spatial_aligned"):
                if key not in f["obsm"]:
                    continue
                xy = f["obsm"][key][:]
                if xy.shape[0] != n_cells:
                    return f"{key}: {xy.shape[0]} cells, expected {n_cells}"
                if not np.array_equal(xy, new.astype(xy.dtype)):
                    return f"{key} differs from the new coordinates"
    except OSError as err:  # truncated or unreadable (a killed copy)
        return f"unreadable ({err})"
    return None


def stage_checked(src: Path, new: np.ndarray, staged: Path, transforms: Path) -> str:
    """Stage ``src`` (or reuse a staged file that passes ``staged_problem``)."""
    why = staged_problem(staged, new, transforms, len(new))
    if why is None:
        return "reused"
    if staged.exists():
        staged.unlink()
    stage_object(src, new, staged, transforms)
    why = staged_problem(staged, new, transforms, len(new))
    if why is not None:
        raise SystemExit(f"{staged}: staging failed its own check ({why})")
    return "staged"


def carries_alignment(p: Path) -> bool:
    with h5py.File(p, "r") as f:
        return f.attrs.get(ATTR, "") == METHOD


def readme(tag: str, moved: list[str], transforms: Path) -> str:
    items = "\n".join(f"- `{m}`" for m in moved)
    return f"""# Superseded: coordinates before the seed-consensus alignment ({tag})

Objects moved here carried the single-seed PASTE3 alignment (one subsample draw
per adjacent pair, seed 0; reflected plans corrected rather than rejected;
rotation set to 0 where outside the range). Their `obsm['spatial']` and
`obsm['spatial_aligned']` were replaced by the seed-consensus transforms
(`{repo_rel(transforms)}`, method `{METHOD}`, md5 {md5(transforms)});
everything else in the objects was copied unchanged.

Moved:
{items}

Restore one by moving it back to its repo-relative path (after moving the
promoted object away). Do not read these for new work: figures and numbers
registered against them are recomputed on the promoted frame.
"""


def repo_rel(p: Path) -> Path:
    return Path(os.path.abspath(p)).relative_to(REPO)


def superseded_path(src: Path, tag: str) -> Path:
    return SUPERSEDED_ROOT / f"pre_robust_align_{tag}" / repo_rel(src)


def install(src: Path, staged: Path, tag: str, moved: list[str]) -> None:
    """Move ``src`` aside and copy ``staged`` to its path (a copy, not a link)."""
    rel = repo_rel(src)
    dest = superseded_path(src, tag)
    if dest.exists():
        raise SystemExit(f"REFUSE: {dest} exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = src.with_name(f".{src.name}.promote.tmp")
    shutil.copyfile(staged, tmp)
    shutil.move(src, dest)
    os.replace(tmp, src)
    moved.append(str(rel))


def uninstall(src: Path, tag: str) -> None:
    """Undo :func:`install`: put the superseded object back at ``src``."""
    dest = superseded_path(src, tag)
    if not dest.exists():
        raise SystemExit(f"cannot roll back {src}: {dest} is missing")
    if src.exists():
        src.unlink()
    shutil.move(dest, src)


def write_readme(tag: str, moved: list[str], transforms: Path) -> Path:
    """Append this run's list to the tag's README (earlier runs' entries stay)."""
    d = SUPERSEDED_ROOT / f"pre_robust_align_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "README.md"
    text = readme(tag, moved, transforms)
    if f.exists():
        items = "\n".join(f"- `{m}`" for m in moved)
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        text = f.read_text() + f"\n## Added {stamp}\n\nMoved:\n{items}\n"
    f.write_text(text)
    return f


def install_all(plan: list[tuple[Path, Path]], tag: str, transforms: Path) -> list[str]:
    """Install every (object, staged) pair or none.

    Destinations are checked first; the README is written before any move; if an
    install fails, the objects already installed are moved back and the error
    is raised.
    """
    taken = [str(superseded_path(src, tag)) for src, _ in plan]
    taken = [t for t in taken if Path(t).exists()]
    if taken:
        raise SystemExit(f"REFUSE: superseded paths exist: {taken}")
    write_readme(tag, [str(repo_rel(src)) for src, _ in plan], transforms)
    moved: list[str] = []
    done: list[Path] = []
    try:
        for src, staged in plan:
            install(src, staged, tag, moved)
            done.append(src)
    except BaseException:
        for src in reversed(done):
            uninstall(src, tag)
        raise
    return moved


def main(argv=None, crop_loader=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--transforms", type=Path, default=TRANSFORMS)
    ap.add_argument(
        "--object",
        action="append",
        default=[],
        help="[brain:]PATH of an atlas object (repeatable); brain is needed only "
        "when the object has no obs['brain']. Default: the current canonical "
        "objects.",
    )
    ap.add_argument("--tag", default=datetime.date.today().isoformat())
    ap.add_argument("--stage", action="store_true", help="write the new objects")
    ap.add_argument("--apply", action="store_true", help="supersede and install")
    args = ap.parse_args(argv)

    objs: list[tuple[str | None, Path]] = []
    for spec in args.object:
        brain, sep, rest = spec.partition(":")
        if sep and brain in ("queen", "worker"):
            objs.append((brain, Path(rest)))
        else:
            objs.append((None, Path(spec)))
    objs = objs or default_objects()

    t = pd.read_csv(args.transforms)
    tr = t[t.method == METHOD]
    if tr.empty:
        raise SystemExit(f"no {METHOD} rows in {args.transforms}")
    stage_dir = STAGE_ROOT / args.tag
    reports: list[dict] = []
    plan: list[tuple[Path, Path]] = []
    # Phase 1: check (and stage) every object; nothing is installed yet.
    for brain, path in objs:
        if not path.exists():
            print(f"skip (absent): {path}")
            continue
        if carries_alignment(path):
            print(f"skip (already {METHOD}): {path}")
            continue
        new, rep = new_coordinates(path, tr, brain, crop_loader)
        check(path, new, rep)
        reports += rep
        r = pd.DataFrame(rep)
        print(
            f"{path.name}: {len(new):,} cells, {len(r)} sections, all matched, "
            f"current frame rigid (max rmse {r.old_rigid_rmse_px.max():.1e} px); "
            f"mean section displacement {r.rms_displacement_um.mean():.0f} um"
        )
        if args.stage or args.apply:
            staged = stage_dir / repo_rel(path)
            how = stage_checked(path, new, staged, args.transforms)
            print(f"  {how} {staged}")
            plan.append((path, staged))
    if reports and (args.stage or args.apply):
        stage_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(reports).to_csv(stage_dir / "promotion_report.csv", index=False)
    # Phase 2: install all or none.
    if args.apply and plan:
        moved = install_all(plan, args.tag, args.transforms)
        for m in moved:
            print(f"  superseded -> installed {m}")
    if not (args.stage or args.apply):
        print("dry run: nothing written (use --stage, then --apply)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

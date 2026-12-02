#!/usr/bin/env python3
"""Check a deposit staging tree before upload. Read-only.

    PYTHONPATH=src:scripts .venv/bin/python scripts/deposit/check_staging.py \\
        [--root <staging root>] [--only manifest,labels,single_pass,supp_data,paths]

Five checks, each PASS or FAIL with the offending items (exit status 1 on any
FAIL):

manifest     every row of ``MANIFEST.tsv`` resolves under the root (no broken
             link), every file the exporters must write is there, and no staged
             path or source names a superseded object
             (``staging_layout.SUPERSEDED_MARKERS``: ``g2_R2_``, ``_colfix``,
             ``_superseded`` ...). The staging plan is rebuilt
             (``build_staging.build_plan``) and every item it names is required:
             a missing source, or a planned item absent from the manifest or the
             tree, fails, except those in ``staging_layout.KNOWN_NOT_PRODUCED``.
             Each staged CellBender file must come from the run the clustering
             read (``_halfLR_force`` for the central brain; ``cellbender_failures``).
labels       the exported label vocabulary is the canonical one: every
             ``cell_type`` / ``tangram_cell_type`` value is a display name of
             ``cluster_labels`` (canonical 17, fine OL_*, pooled groups, Mixed);
             no value is ``Other``, the unresolved cluster's internal key or the
             unlabeled sentinel, and the snRNA table prints ``Unknown``. The
             public atlas comes from ``paths.CANONICAL_TANGRAM`` and carries no
             superseded or poisoned column; the label table names no superseded
             run.
single_pass  ``X`` of every exported expression object
             (``staging_layout.EXPRESSION_OBJECTS``) equals one normalize_total +
             log1p pass of ``layers['counts']`` on a seeded row sample
             (``normalize.require_single_pass``), and ``uns['bimp_norm']`` says
             ``passes == 1``. Objects staged as they are must declare their X a
             Tangram input and carry ``layers['counts']``.
supp_data    md5 of every staged Supplementary Data file equals the copy in
             the LaTeX sources (the submodule, or the clone ``BIMP_MANUSCRIPT``
             names). Equal bytes are not freshness: a table whose producer has a
             pending rerun is equal on both sides and still stale.
paths        no staged small text file (``staging_layout.TEXT_SUFFIXES``, under
             5 MB) names an absolute path with a machine or user name
             (``staging_layout.ABSOLUTE_PATH``). build_staging.py stages such
             files as scrubbed copies; the manifests and the GEO sheet are not
             scanned (bookkeeping of the tree, not deposited files).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / d) for d in ("src", "scripts")
]
from deposit.staging_layout import (  # noqa: E402
    ABSOLUTE_PATH,
    AS_IS_DIR,
    EXPRESSION_OBJECTS,
    KNOWN_NOT_PRODUCED,
    LABEL_TABLE_EXPORT,
    PUBLIC_EXPORTS,
    PUBLIC_OUT,
    SUPP_DATA_PARENT,
    TEXT_SCAN_LIMIT,
    TEXT_SUFFIXES,
    superseded_marker,
)

from bimp_st import paths  # noqa: E402

SNRNA_OUT = "geo/snrna/processed/atlas"
SNRNA_LABELS = "snrna_reference_labels.csv.gz"
TRACKED_SNRNA_LABELS = paths.REPO / "data/annotations/snrna_reference/labels.csv.gz"
LABEL_COLUMNS = ("cell_type", "tangram_cell_type")


# ---------------------------------------------------------------- vocabulary
def forbidden_labels() -> set[str]:
    """Values no exported label may take: the bare word the unresolved cluster
    printed as before (``Other``, distinct from Other glia / neurons / Kenyon
    cells), its internal data key, and the unlabeled sentinel."""
    from bimp_st.cluster_labels import UNLABELED_SENTINEL, UNRESOLVED_TYPE_KEY

    return {"Other", UNRESOLVED_TYPE_KEY, UNLABELED_SENTINEL}


def allowed_labels() -> set[str]:
    """Display names of every cell-type vocabulary the exports use."""
    from bimp_st import cluster_labels as cl

    names = [*cl.CELL_TYPE_ORDER, *cl.CANONICAL_ORDER, *cl.POOLED_ORDER]
    return {cl.display_type(n) for n in names} | {cl.MIXED_DISPLAY}


def vocabulary_failures(values, where: str, allowed: set[str] | None) -> list[str]:
    """Problems with one label column's distinct values (NaN ignored)."""
    vals = {str(v) for v in values if v is not None and str(v) != "nan"}
    out = [f"{where}: forbidden label {v!r}" for v in sorted(vals & forbidden_labels())]
    if allowed is not None:
        out += [
            f"{where}: {v!r} is not a canonical display name"
            for v in sorted(vals - allowed - forbidden_labels())
        ]
    return out


# ---------------------------------------------------------------- h5ad readers
def obs_values(h, col: str):
    """Distinct values present in an obs column (only that column is read)."""
    import pandas as pd
    from anndata.io import read_elem

    return list(pd.Series(read_elem(h["obs"][col])).dropna().unique())


def csr_rows(group, rows):
    """Rows of an anndata CSR group as a scipy CSR matrix."""
    import numpy as np
    import scipy.sparse as sp

    if not hasattr(group, "keys"):  # dense dataset
        return sp.csr_matrix(np.asarray(group[np.sort(rows), :]))
    ptr = group["indptr"][:]
    n_cols = int(group.attrs["shape"][1])
    data, idx, out_ptr = [], [], [0]
    for r in np.sort(rows):
        a, b = int(ptr[r]), int(ptr[r + 1])
        data.append(group["data"][a:b])
        idx.append(group["indices"][a:b])
        out_ptr.append(out_ptr[-1] + (b - a))
    return sp.csr_matrix(
        (np.concatenate(data), np.concatenate(idx), np.asarray(out_ptr)),
        shape=(len(rows), n_cols),
    )


def uns_scalar(h, *keys):
    node = h["uns"]
    for k in keys:
        if k not in node:
            return None
        node = node[k]
    v = node[()]
    return v.decode() if isinstance(v, bytes) else v


def n_obs(h) -> int:
    x = h["X"]
    return int(x.attrs["shape"][0]) if hasattr(x, "keys") else int(x.shape[0])


# ---------------------------------------------------------------- checks
def check_manifest(root: Path, plan=None) -> list[str]:
    from deposit.build_staging import SNRNA_EXPORTS

    man = root / "MANIFEST.tsv"
    if not man.exists():
        return [f"{man} does not exist"]
    out = []
    rows = list(csv.DictReader(open(man), delimiter="\t"))
    listed = {r["staging_path"] for r in rows}
    for r in rows:
        f = root / r["staging_path"]
        if os.path.islink(f) and not f.exists():
            out.append(f"broken link {r['staging_path']} -> {os.readlink(f)}")
        elif not f.exists():
            out.append(f"missing {r['staging_path']}")
        for field in ("staging_path", "source_path"):
            m = superseded_marker(r[field])
            if m:
                out.append(f"{r['staging_path']}: {field} names {m!r}: {r[field]}")
    out += cellbender_failures(rows)
    expected = [f"{PUBLIC_OUT}/{n}" for n in PUBLIC_EXPORTS]
    expected += [f"{SNRNA_OUT}/{n}" for n in SNRNA_EXPORTS]
    for rel in expected:
        if not (root / rel).is_file():
            out.append(f"export not written: {rel}")
        elif rel not in listed:
            out.append(f"export not in MANIFEST.tsv: {rel}")
    # every item the plan names is required (KNOWN_NOT_PRODUCED excepted)
    try:
        plan = build_plan() if plan is None else plan
    except (SystemExit, KeyError, OSError) as e:  # SiteConfigError is a KeyError
        return out + [f"cannot rebuild the staging plan to compare: {e}"]
    for rel, src in plan.missing:
        if rel.rstrip("/") not in KNOWN_NOT_PRODUCED:
            out.append(f"required source missing: {rel} <- {src}")
    planned = [r[0] for r in plan.rows] + [c[0] for c in plan.copies]
    for rel in planned:
        if rel not in listed:
            out.append(f"planned item not in MANIFEST.tsv: {rel}")
        elif not (root / rel).exists():
            out.append(f"planned item not staged: {rel}")
    return out


CB_STAGED = {
    "cellbender_filtered.h5": "filtered.h5",
    "cellbender_metrics.csv": "metrics.csv",
}


def cellbender_failures(rows) -> list[str]:
    """Staged CellBender files whose source is not the run the analysis read
    (``build_staging.cellbender_name``: ``_halfLR_force`` for the central-brain
    libraries, per ``sd_cellranger_qc.RUNS``)."""
    from deposit.build_staging import CB_SUFFIX, cellbender_name

    out = []
    for r in rows:
        parts = Path(r["staging_path"]).parts
        if parts[-1] not in CB_STAGED or parts[:3] != ("geo", "snrna", "processed"):
            continue
        if len(parts) != 6 or parts[3] not in CB_SUFFIX:
            out.append(f"{r['staging_path']}: not a known snRNA library path")
            continue
        run, caste = parts[3], parts[4].rsplit("_", 1)[-1]
        want = cellbender_name(run, caste, CB_STAGED[parts[-1]])
        # a scrubbed copy's source reads "<path> (absolute paths made ...)"
        got = os.path.basename(r["source_path"].split(" (", 1)[0])
        if got != want:
            out.append(
                f"{r['staging_path']}: staged from {got}, not the analysed run {want}"
            )
    return out


def _build_plan():
    from deposit.build_staging import build_plan as bp

    return bp()


build_plan = _build_plan


def check_paths(root: Path) -> list[str]:
    """Staged small text files (those MANIFEST.tsv lists) that name an
    absolute path with a machine or user name. The manifests and the GEO sheet
    are the tree's bookkeeping and are not scanned."""
    man = root / "MANIFEST.tsv"
    if not man.exists():
        return [f"{man} does not exist"]
    out = []
    for r in csv.DictReader(open(man), delimiter="\t"):
        f = root / r["staging_path"]
        if (
            not f.is_file()
            or f.suffix not in TEXT_SUFFIXES
            or f.stat().st_size >= TEXT_SCAN_LIMIT
        ):
            continue
        text = f.read_bytes().decode("utf-8", errors="replace")
        hits = sorted({m.group(0) for m in ABSOLUTE_PATH.finditer(text)})
        if hits:
            out.append(f"{r['staging_path']}: absolute path(s) {hits[:3]}")
    return out


def check_labels(root: Path) -> list[str]:
    import h5py
    import pandas as pd

    allowed = allowed_labels()
    out = []
    for name in EXPRESSION_OBJECTS:
        f = root / PUBLIC_OUT / name
        if not f.is_file():
            out.append(f"{name}: absent, labels not checked")
            continue
        with h5py.File(f, "r") as h:
            cols = [c for c in h["obs"].keys() if c != "_index"]
            for c in cols:
                if c.endswith(paths.SUPERSEDED_SUFFIX) or c in paths.POISONED_COLUMNS:
                    out.append(f"{name}: obs carries superseded column {c!r}")
            for c in LABEL_COLUMNS:
                if c not in cols:
                    out.append(f"{name}: no obs[{c!r}]")
                    continue
                out += vocabulary_failures(obs_values(h, c), f"{name} {c}", allowed)
            if "tangram_ct_pred" in h["obsm"]:
                g = h["obsm"]["tangram_ct_pred"]
                names = [str(x) for x in g.attrs.get("column-order", [])]
                out += vocabulary_failures(
                    names, f"{name} obsm['tangram_ct_pred'] columns", allowed
                )
            src = uns_scalar(h, "deposit_provenance", "source")
            if name == EXPRESSION_OBJECTS[0] and src != paths.CANONICAL_TANGRAM.name:
                out.append(
                    f"{name}: built from {src!r}, not {paths.CANONICAL_TANGRAM.name}"
                )
            if src and superseded_marker(src):
                out.append(f"{name}: source {src!r} is superseded")
    f = root / PUBLIC_OUT / LABEL_TABLE_EXPORT
    if not f.is_file():
        out.append(f"{LABEL_TABLE_EXPORT}: absent, labels not checked")
    else:
        import pyarrow.parquet as pq

        names = pq.read_schema(f).names
        for c in names:
            if superseded_marker(c) or c.startswith("tangram_cell_type_stitched"):
                out.append(f"{LABEL_TABLE_EXPORT}: superseded column {c!r}")
        if "cell_type" not in names:
            out.append(f"{LABEL_TABLE_EXPORT}: no cell_type column")
        lab_cols = [
            c for c in names if c == "cell_type" or c.startswith(LABEL_COLUMNS[1])
        ]
        tab = pd.read_parquet(f, columns=lab_cols)
        for c in lab_cols:
            out += vocabulary_failures(
                tab[c].dropna().unique(), f"{LABEL_TABLE_EXPORT} {c}", allowed
            )
        rep = root / PUBLIC_OUT / "EXPORT_REPORT.json"
        if rep.is_file():
            srcs = json.loads(rep.read_text()).get("label_sources", {})
            for tag, s in srcs.items():
                m = superseded_marker(s.get("path", ""))
                if m:
                    out.append(f"label source {tag}: {s.get('path')} ({m!r})")
    for f in (root / SNRNA_OUT / SNRNA_LABELS, TRACKED_SNRNA_LABELS):
        if not f.is_file():
            out.append(f"{f.name}: absent, labels not checked")
            continue
        tab = pd.read_csv(f, usecols=["cell_type", "major_cell_type"])
        where = f"{f.parent.name}/{f.name}"
        out += vocabulary_failures(
            tab["cell_type"].unique(), f"{where} cell_type", allowed
        )
        out += vocabulary_failures(
            tab["major_cell_type"].unique(), f"{where} major_cell_type", None
        )
        from bimp_st.cluster_labels import UNRESOLVED_TYPE_NAME

        if UNRESOLVED_TYPE_NAME not in set(tab["cell_type"].astype(str)):
            out.append(f"{where}: no nucleus prints as {UNRESOLVED_TYPE_NAME!r}")
    return out


def single_pass_failures(path: Path, n_rows: int, seed: int = 0) -> list[str]:
    """Problems with ``X`` of one exported h5ad (see the module docstring)."""
    import anndata as ad
    import h5py
    import numpy as np

    from bimp_st.normalize import NormalizationError, require_single_pass

    out = []
    with h5py.File(path, "r") as h:
        passes = uns_scalar(h, "bimp_norm", "passes")
        source = uns_scalar(h, "bimp_norm", "source")
        if passes != 1 or source != "counts":
            out.append(
                f"{path.name}: uns['bimp_norm'] passes={passes!r} source={source!r}"
            )
        if "layers" not in h or "counts" not in h["layers"]:
            return out + [f"{path.name}: no layers['counts']"]
        n = n_obs(h)
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(n, min(n_rows, n), replace=False))
        x = csr_rows(h["X"], rows)
        counts = csr_rows(h["layers"]["counts"], rows)
    a = ad.AnnData(X=x, layers={"counts": counts})
    try:
        require_single_pass(a, where=path.name, n_rows=None)
    except NormalizationError as e:
        out.append(str(e))
    return out


def check_single_pass(root: Path, n_rows: int = 5000) -> list[str]:
    import h5py

    out = []
    for name in EXPRESSION_OBJECTS:
        f = root / PUBLIC_OUT / name
        if not f.is_file():
            out.append(f"{name}: absent, X not checked")
            continue
        out += single_pass_failures(f, n_rows)
    for f in sorted((root / AS_IS_DIR).rglob("*.h5ad")):
        if not f.exists():  # a broken link (the manifest check names it)
            out.append(f"{f.name}: broken link, not checked")
            continue
        with h5py.File(f, "r") as h:
            spatial_input = uns_scalar(h, "tangram_spatial_input")
            has_counts = "layers" in h and "counts" in h["layers"]
        if not spatial_input or spatial_input == "expm1_x":
            out.append(f"{f.name}: staged as is, but X is not declared a Tangram input")
        if not has_counts:
            out.append(f"{f.name}: staged as is without layers['counts']")
    return out


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_supp_data(root: Path, manuscript: Path) -> list[str]:
    from paper.manuscript_figure_registry import SUPPLEMENTARY_DATA

    out = []
    for ms_rel in SUPPLEMENTARY_DATA:
        staged = root / SUPP_DATA_PARENT / ms_rel
        ms = manuscript / ms_rel
        if not staged.is_file():
            out.append(f"not staged: {SUPP_DATA_PARENT}/{ms_rel}")
        elif not ms.is_file():
            out.append(f"not in the manuscript: {ms}")
        elif md5(staged) != md5(ms):
            out.append(f"{ms_rel}: staged md5 {md5(staged)} != manuscript {md5(ms)}")
    return out


CHECKS = ("manifest", "labels", "single_pass", "supp_data", "paths")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=None, help="default: site key")
    ap.add_argument("--only", default=",".join(CHECKS), help=",".join(CHECKS))
    ap.add_argument("--rows", type=int, default=5000, help="rows sampled per object")
    ap.add_argument("--manuscript", type=Path, default=paths.MANUSCRIPT)
    args = ap.parse_args(argv)
    if args.root is None:
        from bimp_st.site import get as site_path

        args.root = site_path("deposit_staging")
    only = [c.strip() for c in args.only.split(",") if c.strip()]
    unknown = sorted(set(only) - set(CHECKS))
    if unknown:
        ap.error(f"unknown checks {unknown}; known: {', '.join(CHECKS)}")
    run = {
        "manifest": lambda: check_manifest(args.root),
        "labels": lambda: check_labels(args.root),
        "single_pass": lambda: check_single_pass(args.root, args.rows),
        "supp_data": lambda: check_supp_data(args.root, args.manuscript),
        "paths": lambda: check_paths(args.root),
    }
    print(f"staging root: {args.root}")
    failed = 0
    for c in only:
        problems = run[c]()
        print(f"{'PASS' if not problems else 'FAIL'}  {c}  ({len(problems)} problems)")
        for p in problems[:40]:
            print(f"      {p}")
        if len(problems) > 40:
            print(f"      ... and {len(problems) - 40} more")
        failed += bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

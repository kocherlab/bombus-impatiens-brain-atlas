"""Build the tracked snRNA-seq reference label table from the annotated atlas.

    PYTHONPATH=src:scripts .venv/bin/python scripts/deposit/snrna_reference_labels.py

Reads the annotated central-brain and optic-lobe atlases in the snRNA-seq
analysis tree (site key ``snrna_source``), matches them by obs_name to the
copies the analysis reads (``paths.SN_CB``, ``SN_OL``, ``SN_COMBINED``) and
writes one row per reference nucleus to ``data/annotations/snrna_reference/``:

    labels.csv.gz     obs_name, sample, tissue, reference_cluster, cell_type,
                      major_cell_type, cell_type_source_label
    provenance.json   size, md5 and mtime of each source file, the checks run,
                      the script and the build date

``cell_type`` and ``major_cell_type`` use the display names
(``cluster_labels.display_type``). The one reference cluster whose identity
is unresolved is annotated ``Other`` in the source; it is written as
``cluster_labels.UNRESOLVED_TYPE_NAME`` in both columns.
``cell_type_source_label`` keeps the source annotation of every nucleus
(whitespace normalised: one source label carries a line break).

The script stops, writing nothing, unless: the two sources and the analysis
copies hold the same nuclei; the counts layers agree array for array; every
label other than the unresolved cluster's matches the analysis copy; the
unresolved cluster is exactly one Leiden cluster of the combined reference; and
no source file changes while it is read. Run it through Slurm (it hashes ~5 GB).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from bimp_st import paths
from bimp_st.cluster_labels import (
    UNRESOLVED_TYPE_KEY,
    UNRESOLVED_TYPE_NAME,
    _norm_ct,
)
from bimp_st.site import get as site_path

OUT_DIR = paths.REPO / "data/annotations/snrna_reference"
TABLE = OUT_DIR / "labels.csv.gz"
PROVENANCE = OUT_DIR / "provenance.json"
SOURCE_KEY = "snrna_source"
_ANNOTATED = "out/clustering_and_annotation"
SOURCES = {
    "CentralBrain": f"{_ANNOTATED}/BIMP_atlas_adata_qw_CentralBrain.h5ad",
    "OpticLobe": f"{_ANNOTATED}/BIMP_atlas_adata_qw_OpticLobe.h5ad",
}
COPIES = {"CentralBrain": paths.SN_CB, "OpticLobe": paths.SN_OL}
#: The source label of the unresolved cluster. Matched exactly: "Other glia",
#: "Other neurons" and "Other Kenyon cells" are different populations. The
#: source files it as "Other" in major_cell_type too, so both columns print
#: UNRESOLVED_TYPE_NAME, matching its own pooled group in
#: cluster_labels.POOL_MAP (decision 2026-11-24), never "Projection neurons".
SOURCE_UNRESOLVED = "Other"
COLUMNS = [
    "obs_name",
    "sample",
    "tissue",
    "reference_cluster",
    "cell_type",
    "major_cell_type",
    "cell_type_source_label",
]


def _col(obs: h5py.Group, key: str) -> np.ndarray:
    x = obs[key]
    if isinstance(x, h5py.Group):  # categorical
        cats = x["categories"][()].astype(str)
        return cats[x["codes"][()]]
    v = x[()]
    return v.astype(str) if v.dtype.kind in "SO" else v


def read_obs(path: Path, cols: list[str]) -> pd.DataFrame:
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        idx = _col(obs, obs.attrs["_index"])
        return pd.DataFrame({c: _col(obs, c) for c in cols}, index=pd.Index(idx))


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path) -> dict:
    st = path.stat()
    return {
        "size_bytes": st.st_size,
        "mtime": dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(),
        "md5": md5sum(path),
    }


def counts_digest(path: Path) -> dict:
    """md5 of each array of ``layers['counts']`` (CSR) plus its shape."""
    out = {}
    with h5py.File(path, "r") as f:
        g = f["layers/counts"]
        out["shape"] = [int(s) for s in g.attrs["shape"]]
        out["encoding"] = str(g.attrs.get("encoding-type"))
        for k in ("data", "indices", "indptr"):
            d, h = g[k], hashlib.md5()
            step = 50_000_000
            for i in range(0, d.shape[0], step):
                h.update(np.ascontiguousarray(d[i : i + step]).tobytes())
            out[k] = h.hexdigest()
    return out


def relabel(src: pd.DataFrame) -> pd.DataFrame:
    """Display-name labels from the source ``cell_type``/``major_cell_type``."""
    ct = src["cell_type"].map(_norm_ct)
    hit = ct == SOURCE_UNRESOLVED
    major = src["major_cell_type"].map(_norm_ct)
    return pd.DataFrame(
        {
            "cell_type": ct.where(~hit, UNRESOLVED_TYPE_NAME),
            "major_cell_type": major.where(~hit, UNRESOLVED_TYPE_NAME),
            "cell_type_source_label": ct,
        },
        index=src.index,
    )


def build(check_counts: bool = True) -> tuple[pd.DataFrame, dict]:
    root = site_path(SOURCE_KEY)
    lab_cols = ["cell_type", "major_cell_type", "sample"]
    comb = read_obs(
        paths.SN_COMBINED,
        ["cell_type", "major_cell_type", "sample", "leiden", "region"],
    )
    if comb.index.duplicated().any():
        raise SystemExit("duplicate obs_names in the combined reference")
    checks: dict = {"n_combined": len(comb)}
    sources: dict = {}
    parts = []
    for tissue, rel in SOURCES.items():
        sp = root / rel
        before = file_record(sp)
        src = read_obs(sp, lab_cols)
        cp = read_obs(COPIES[tissue], lab_cols)
        if not src.index.equals(cp.index):
            raise SystemExit(f"{tissue}: source and analysis copy differ in nuclei")
        if not (src["sample"].values == cp["sample"].values).all():
            raise SystemExit(f"{tissue}: sample differs between source and copy")
        if check_counts:
            a, b = counts_digest(sp), counts_digest(COPIES[tissue])
            if a != b:
                raise SystemExit(f"{tissue}: counts layer differs: {a} vs {b}")
            checks[f"counts_{tissue}"] = a
        after = file_record(sp)
        if after != before:
            raise SystemExit(f"{sp} changed while it was read; rerun")
        sources[tissue] = {"site_key": SOURCE_KEY, "path": rel, **before}

        lab = relabel(src)
        hit = lab["cell_type"] == UNRESOLVED_TYPE_NAME
        # every other nucleus keeps the analysis copy's label, by obs_name
        same_ct = lab["cell_type"].values == cp["cell_type"].map(_norm_ct).values
        same_mj = lab["major_cell_type"].values == cp["major_cell_type"].values
        if not (same_ct | hit.values).all() or not (same_mj | hit.values).all():
            bad = lab.index[~((same_ct & same_mj) | hit.values)][:5].tolist()
            raise SystemExit(f"{tissue}: labels differ outside the cluster: {bad}")
        if (cp["cell_type"].values[hit.values] != UNRESOLVED_TYPE_KEY).any():
            raise SystemExit(f"{tissue}: the relabeled nuclei are not the data key")
        if ((cp["cell_type"].values == UNRESOLVED_TYPE_KEY) != hit.values).any():
            raise SystemExit(f"{tissue}: the data key and the source cluster differ")
        checks[f"n_{tissue}"] = len(src)
        checks[f"relabeled_{tissue}"] = int(hit.sum())
        lab.insert(0, "tissue", tissue)
        lab.insert(0, "sample", src["sample"].values)
        parts.append(lab)

    lab = pd.concat(parts)
    if set(lab.index) != set(comb.index) or len(lab) != len(comb):
        raise SystemExit("combined reference nuclei != central brain + optic lobe")
    lab = lab.loc[comb.index]
    if not (lab["sample"].values == comb["sample"].values).all():
        raise SystemExit("sample differs between the combined reference and sources")
    lab.insert(2, "reference_cluster", comb["leiden"].values)
    hit = lab["cell_type"] == UNRESOLVED_TYPE_NAME
    clusters = sorted(lab.loc[hit, "reference_cluster"].unique())
    if len(clusters) != 1:
        raise SystemExit(f"the relabeled nuclei span clusters {clusters}")
    whole = lab["reference_cluster"] == clusters[0]
    if not (whole == hit).all():
        raise SystemExit(f"{clusters[0]} is not relabeled as a whole")
    disp_comb = comb["cell_type"].map(
        lambda s: UNRESOLVED_TYPE_NAME if s == UNRESOLVED_TYPE_KEY else _norm_ct(s)
    )
    if not (disp_comb.values == lab["cell_type"].values).all():
        raise SystemExit("combined reference labels differ from the sources")
    checks.update(
        relabeled_cluster=clusters[0],
        relabeled_nuclei=int(hit.sum()),
        source_label=SOURCE_UNRESOLVED,
        label=UNRESOLVED_TYPE_NAME,
        data_key="cluster_labels.UNRESOLVED_TYPE_KEY",
    )
    lab = lab.rename_axis("obs_name").reset_index()[COLUMNS]
    prov = {"sources": sources, "checks": checks}
    return lab, prov


def write_table(lab: pd.DataFrame, path: Path) -> bytes:
    """Gzip CSV with a fixed header (mtime 0, no name), so a rebuild is identical."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        gz.write(lab.to_csv(index=False, lineterminator="\n").encode())
    data = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument(
        "--skip-counts", action="store_true", help="skip the counts-layer comparison"
    )
    args = ap.parse_args()
    lab, prov = build(check_counts=not args.skip_counts)
    data = write_table(lab, args.out_dir / TABLE.name)
    prov.update(
        table=str(TABLE.relative_to(paths.REPO)),
        table_md5=hashlib.md5(data).hexdigest(),
        n_rows=len(lab),
        script="scripts/deposit/snrna_reference_labels.py",
        built=dt.date.today().isoformat(),
        counts_compared=not args.skip_counts,
    )
    p = args.out_dir / PROVENANCE.name
    p.write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n")
    print(json.dumps(prov["checks"], indent=1, sort_keys=True))
    print(f"wrote {args.out_dir / TABLE.name} ({len(lab):,} rows) and {p}")


if __name__ == "__main__":
    main()

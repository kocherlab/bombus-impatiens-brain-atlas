"""Write the snRNA-seq reference objects for the GEO deposit, with display-name labels.

    PY=.venv/bin/python
    PYTHONPATH=src:scripts $PY scripts/deposit/export_snrna_reference.py  # dry run
    PYTHONPATH=src:scripts $PY scripts/deposit/export_snrna_reference.py --run

The analysis reads ``paths.SN_COMBINED``, ``SN_CB`` and ``SN_OL``, whose
``cell_type`` carries the data key ``cluster_labels.UNRESOLVED_TYPE_KEY`` for the
one reference cluster of unresolved identity. The deposited copies print that
cluster as ``cluster_labels.UNRESOLVED_TYPE_NAME`` in ``cell_type`` and
``major_cell_type``, as the figures and Supplementary Data do. The labels come
from the tracked table ``data/annotations/snrna_reference/labels.csv.gz`` (built
by ``snrna_reference_labels.py``), joined by obs_name; a new obs column
``cell_type_source_label`` keeps the annotation in the source atlas. Nothing
else changes: ``X``, ``layers['counts']``, ``var``, ``obsm`` and the other obs
columns are written as read, and the counts layer is compared array for array
with its source after writing.

Outputs, under ``<staging>/geo/snrna/processed/atlas/``:

    BIMP_atlas_qw_combined.h5ad, BIMP_atlas_qw_CentralBrain.h5ad,
    BIMP_atlas_qw_OpticLobe.h5ad    the three reference objects
    snrna_reference_labels.csv.gz   the label table, and its provenance.json
    EXPORT_REPORT_snrna.json        counts and checks behind every file
    README_LABELS.md                what the label columns hold

Default is a dry run that lists inputs and outputs; ``--run`` writes. Needs
~32 GB RAM; run it through Slurm (``bash config/sbatch.sh <launcher>``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import pandas as pd

from bimp_st import paths
from bimp_st.cluster_labels import (
    UNRESOLVED_TYPE_COLOR,
    UNRESOLVED_TYPE_KEY,
    UNRESOLVED_TYPE_NAME,
    _norm_ct,
)
from bimp_st.site import get as site_path

LABELS_DIR = paths.REPO / "data/annotations/snrna_reference"
LABELS = LABELS_DIR / "labels.csv.gz"
PROVENANCE = LABELS_DIR / "provenance.json"
OUT_REL = "geo/snrna/processed/atlas"
OBJECTS = {
    "BIMP_atlas_qw_combined.h5ad": paths.SN_COMBINED,
    "BIMP_atlas_qw_CentralBrain.h5ad": paths.SN_CB,
    "BIMP_atlas_qw_OpticLobe.h5ad": paths.SN_OL,
}
#: Files this script writes next to the objects (build_staging lists them all).
SIDE_FILES = (
    "snrna_reference_labels.csv.gz",
    "snrna_reference_labels_provenance.json",
    "EXPORT_REPORT_snrna.json",
    "README_LABELS.md",
)
OUTPUTS = tuple(OBJECTS) + SIDE_FILES
LABEL_COLUMNS = ("cell_type", "major_cell_type")
SOURCE_COLUMN = "cell_type_source_label"

README = f"""# snRNA-seq reference: cell-type labels

`cell_type` and `major_cell_type` use the display names of the figures and tables. One
reference cluster (1,215 central-brain nuclei; Leiden cluster `CB_14` of
the combined reference) has no resolved identity and is labelled
`{UNRESOLVED_TYPE_NAME}` in both columns, as in the figures and Supplementary
Data. `{SOURCE_COLUMN}` holds each nucleus's label in the annotated source
atlas (`Other` for that cluster); for every other nucleus it equals
`cell_type`. `Other glia`, `Other neurons` and `Other Kenyon cells` are
separate populations.

`snrna_reference_labels.csv.gz` lists these labels for all 73,463 nuclei
(53,230 central brain, 20,233 optic lobe) by obs_name, with the sample, tissue
and Leiden cluster; `snrna_reference_labels_provenance.json` records the
source files (size, md5, modification time) and the checks behind the table.
The labels are the only change from the analysis copies: expression, counts
(`layers['counts']`), genes and embeddings are as analysed.
"""


def load_labels(path: Path = LABELS) -> pd.DataFrame:
    lab = pd.read_csv(path, dtype=str, keep_default_na=False)
    if lab["obs_name"].duplicated().any():
        raise SystemExit(f"{path}: duplicate obs_name")
    return lab.set_index("obs_name")


def _set_labels(a, col: str, values: pd.Series, rename: dict) -> None:
    """Replace categorical ``obs[col]`` by ``values``, carrying each category's
    colour in ``uns[col + '_colors']`` by name (old names through ``rename``;
    a new category takes UNRESOLVED_TYPE_COLOR)."""
    old = a.obs[col].astype("category")
    old_cats = [rename.get(_norm_ct(c), _norm_ct(c)) for c in old.cat.categories]
    key = f"{col}_colors"
    colors = None
    if key in a.uns and len(a.uns[key]) == len(old_cats):
        colors = dict(zip(old_cats, list(a.uns[key]), strict=True))
    present = set(values)
    cats = [c for c in dict.fromkeys(old_cats) if c in present]
    cats += sorted(present - set(cats))
    a.obs[col] = pd.Categorical(values.to_numpy(), categories=cats)
    if colors is not None:
        a.uns[key] = [colors.get(c, UNRESOLVED_TYPE_COLOR) for c in cats]


def apply_labels(a, labels: pd.DataFrame) -> dict:
    """Relabel ``a`` in place from the label table; return what changed.

    The only change allowed in ``cell_type`` is the data key to the display
    name, on exactly the nuclei that carry the key; ``major_cell_type`` may
    change only on those nuclei. Anything else stops the export.
    """
    lab = labels.reindex(a.obs_names)
    if lab["cell_type"].isna().any():
        missing = a.obs_names[lab["cell_type"].isna()][:5].tolist()
        raise SystemExit(f"nuclei missing from the label table: {missing}")
    old_ct = a.obs["cell_type"].astype(str).map(_norm_ct)
    key = (old_ct == UNRESOLVED_TYPE_KEY).to_numpy()
    want_ct = lab["cell_type"]
    changed = old_ct.to_numpy() != want_ct.to_numpy()
    if (changed != key).any() or (
        want_ct.to_numpy()[key] != UNRESOLVED_TYPE_NAME
    ).any():
        raise SystemExit("cell_type differs from the label table beyond the rename")
    old_mj = a.obs["major_cell_type"].astype(str).map(_norm_ct)
    want_mj = lab["major_cell_type"]
    mj_changed = old_mj.to_numpy() != want_mj.to_numpy()
    if (mj_changed & ~key).any():
        raise SystemExit("major_cell_type differs from the label table off the cluster")
    if (want_mj.to_numpy()[key] != UNRESOLVED_TYPE_NAME).any():
        raise SystemExit("major_cell_type of the cluster is not the display name")
    rename = {UNRESOLVED_TYPE_KEY: UNRESOLVED_TYPE_NAME}
    before_mj = old_mj[key].value_counts().to_dict()
    _set_labels(a, "cell_type", want_ct, rename)
    _set_labels(a, "major_cell_type", want_mj, {})
    a.obs[SOURCE_COLUMN] = pd.Categorical(lab["cell_type_source_label"].to_numpy())
    return {
        "n_obs": int(a.n_obs),
        "relabeled": int(key.sum()),
        "major_cell_type_before_on_relabeled": before_mj,
        "cell_type_counts": a.obs["cell_type"].value_counts().to_dict(),
        "major_cell_type_counts": a.obs["major_cell_type"].value_counts().to_dict(),
    }


def md5_bytes(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _target(out: Path) -> Path:
    if out.is_symlink():
        raise SystemExit(
            f"{out} is a symlink (an older staging linked the analysis copy); "
            "remove the link, never write through it"
        )
    return out


def main() -> None:
    import anndata as ad
    from deposit.snrna_reference_labels import counts_digest

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--staging", type=Path, default=None)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    root = args.staging or site_path("deposit_staging")
    out_dir = root / OUT_REL
    for name, src in OBJECTS.items():
        print(f"{src} -> {out_dir / name}")
    for name in SIDE_FILES:
        print(f"write {out_dir / name}")
    if not args.run:
        print("dry run; --run writes")
        return
    labels = load_labels()
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "labels_table": str(LABELS.relative_to(paths.REPO)),
        "labels_table_md5": md5_bytes(LABELS),
        "objects": {},
    }
    for name, src in OBJECTS.items():
        dst = _target(out_dir / name)
        a = ad.read_h5ad(src)
        rep = apply_labels(a, labels)
        a.uns["deposit_provenance"] = {
            "cell_type": (
                f"display names; the cluster of unresolved identity is "
                f"'{UNRESOLVED_TYPE_NAME}' in cell_type and major_cell_type"
            ),
            SOURCE_COLUMN: "label in the annotated source atlas",
            "labels_table": "snrna_reference_labels.csv.gz",
            "labels_table_md5": report["labels_table_md5"],
        }
        tmp = dst.with_name(dst.name + ".partial")
        a.write_h5ad(tmp)
        del a
        a_src, a_out = counts_digest(src), counts_digest(tmp)
        if a_src != a_out:
            raise SystemExit(f"{name}: counts layer changed on export")
        rep["counts_layer"] = a_out
        rep["counts_layer_identical_to_source"] = True
        os.replace(tmp, dst)
        report["objects"][name] = rep
        print(name, json.dumps({k: rep[k] for k in ("n_obs", "relabeled")}))
    shutil.copyfile(LABELS, _target(out_dir / SIDE_FILES[0]))
    shutil.copyfile(PROVENANCE, _target(out_dir / SIDE_FILES[1]))
    _target(out_dir / SIDE_FILES[3]).write_text(README)
    rep_path = _target(out_dir / SIDE_FILES[2])
    rep_path.write_text(
        json.dumps(report, indent=1, sort_keys=True, default=str) + "\n"
    )
    print(f"wrote {len(OUTPUTS)} files to {out_dir}")


if __name__ == "__main__":
    main()

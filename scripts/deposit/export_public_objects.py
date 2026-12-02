"""Write clean, release-ready copies of the atlas objects into the deposit staging area.

The canonical objects are correct but carry traps that are only safe inside
this repo, behind ``bimp_st.paths.load_tangram()``. A public copy has to be
safe for someone who opens it with plain ``anndata.read_h5ad``. This script
reads the canonical objects (never modifies them) and writes new files under
``<staging>/zenodo/Z1_atlas/public/``.

What the cleanup does, trap by trap (see ``bimp_st.paths``):

* **Duplicate obs_names** (562,028 in the canonical object). Rewritten as
  ``<brain>__<slice_name>__<cell_id>``, asserted unique; the original index is
  kept in ``obs['source_obs_name']``.
* **Poisoned column** ``tangram_cell_type_stitched`` (built from runs whose
  columns were named by position, not identity). Dropped. The correctly
  recomposed stitched labels go into the label table from
  ``paths.CANONICAL_STITCHED`` instead.
* **Pre-relabel region flags.** The canonical object's six ``in_*`` columns predate
  the nine-region relabel (``annotations_v4``; the per-brain 9-region objects
  keep the old values as ``in_*__prerepair``). They are dropped and replaced by
  the eight-region flags from ``nine_region_common.attach_region_flags``,
  joined on (slice_name, cell_id), kept as nullable booleans (NA = untraced,
  never filled with False).
* **Registration-frame ``obsm['spatial']``.** Verified identical to
  ``obsm['spatial_aligned']`` and then removed, so no reader mistakes the
  registration frame for slide microns. ``obsm['spatial_aligned']`` is kept: the
  promoted seed-consensus PASTE3 frame (the source's HDF5 root attribute
  ``alignment_method`` must be ``staging_layout.ALIGNMENT_METHOD``), in Xenium
  pixels (``robust_align.PX_UM`` um per pixel). ``obsm['spatial_um']`` is added:
  raw section coordinates in microns from the per-crop h5ads, joined on
  (slice_name, cell_id), never positionally. The export checks the unit on every
  section (rigid: pairwise distances in ``spatial_aligned`` times ``PX_UM``
  equal those in ``spatial_um``) and writes the frame into
  ``uns['deposit_provenance']['spatial_frame']`` (``SPATIAL_NOTE``).
* **Cell-type identity.** ``tangram_cell_type`` (per-cell argmax of the
  canonical run) is kept, and ``cell_type`` is added as the canonical label:
  ``cluster_labels.hierarchical_vote(cluster_col='leiden',
  label_col='tangram_cell_type')``, exactly as fig_atlas_overview /
  caste_comparison_sccoda /
  webviz export_data call it, and checked equal, cell for cell, to the stored
  canonical vote (``paths.canonical_vote``). ``anatomy_guided_vote`` is never
  used. Labels print display names (the unresolved reference cluster as
  ``cluster_labels.UNRESOLVED_TYPE_NAME``).
* The neighbour graph (``obsp``, ``uns['neighbors']``) is dropped; it is
  reproducible and is most of the file.
* **Expression scale.** ``.raw`` holds the integer counts under NP3.1 probe
  ids; ``layers['counts']`` is built from it over the panel genes, mapping probe
  to v4.3 id through the panel crosswalk by id (``counts_through_crosswalk``),
  and ``.raw`` is kept. The export then writes ``X`` itself, from those counts:
  one ``normalize_total(1e4)`` + ``log1p`` pass (``EXPRESSION_NOTE``), whatever
  the source object stored. When the source's ``X`` is a Tangram input (the
  rebuilt object: ``sqrt`` of depth-normalized counts), that matrix is kept in
  ``layers['tangram_input']``. The scale of ``X`` and the counts mapping go into
  ``uns['deposit_provenance']``, the report and a ``README_EXPRESSION.md`` next
  to the files. Scanpy's HVG state (computed on another matrix) is removed.
  ``normalize.require_single_pass`` is asserted on the rebuilt X before writing.
* **Per-brain eight-region objects** (``results/nine_region/atlas``): their
  stored X is normalised more than once and they carry no counts layer. The
  export rebuilds X from ``.raw`` (``normalize.lognorm_once``: one pass, counts
  in ``layers['counts']``, ``uns['bimp_norm']``), asserts
  ``require_single_pass`` on every row, drops the pre-repair region flags and
  the neighbour graph, adds the canonical ``cell_type`` / ``tangram_cell_type``
  joined on (slice_name, cell_id) from the canonical label table, and the same
  ``spatial_um`` and frame note. ``var_names`` stay panel probe ids (two probes
  share one gene); ``var['v43_id']`` gives the gene.

Outputs (``staging_layout.PUBLIC_EXPORTS``):

    public/bimp_atlas_xenium_public.h5ad      every atlas cell x the panel genes
    public/tangram_labels_public.parquet       per-cell canonical cell_type, and the
                                               Tangram labels of the canonical
                                               ensemble, two seed fits and the
                                               central / optic / stitched runs
    public/{queen,worker}_atlas_9region_public.h5ad
                                               per-brain objects, X single-pass
    public/EXPORT_REPORT.json                  counts and checks behind every step
    public/README_EXPRESSION.md                what X and the coordinates hold

Nothing is read from or written to ``results/`` except the canonical inputs
(read-only). Default is a dry run that lists inputs and outputs. ``--run``
writes into ``--staging`` (default: site key ``deposit_staging``) and refuses to
overwrite. Needs ~96 GB RAM; run it through Slurm, not on a login node:

    BIMP_DEPOSIT_STAGING=<new root> \\
      bash config/sbatch.sh scripts/deposit/run_deposit_exports.sh
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from deposit.staging_layout import (  # noqa: E402
    ALIGNMENT_METHOD,
    BRAINS,
    NINE_REGION_ATLAS,
    PUBLIC_EXPORTS,
    PUBLIC_OUT,
    data_path,
)

from bimp_st import paths  # noqa: E402
from bimp_st.cluster_labels import display_type  # noqa: E402
from bimp_st.nine_region_common import (  # noqa: E402
    DESCRIPTIVE_ONLY_REGIONS,
    STATISTICAL_REGIONS,
)
from bimp_st.normalize import (  # noqa: E402
    NORM_KEY,
    TANGRAM_INPUT_KEY,
    TARGET_SUM,
    lognorm,
    lognorm_once,
    require_single_pass,
    x_is_tangram_input,
)
from bimp_st.robust_align import PX_UM  # noqa: E402
from bimp_st.site import get as site_path  # noqa: E402

OUT_REL = PUBLIC_OUT
#: Files this script writes into OUT_REL (build_staging lists them all).
OUTPUTS = PUBLIC_EXPORTS
SEED_RUNS = tuple(
    f"combined_clustered_{paths.tangram_fit_tag(s)}" for s in (43, 44)
)
#: The canonical per-cell label table (cluster vote of the canonical ensemble).
LABEL_TABLE = paths.CANONICAL_LABELS / "cell_labels.parquet"
# Per-crop h5ads: this checkout's pipelines/*/data, else the data_repo checkout's.
CROP_DIRS = {b: data_path(f"pipelines/wholebrain/{b}/data") for b in BRAINS}
LABEL_COLS = (
    "tangram_cell_type",
    "tangram_confidence",
    "tangram_margin",
    "tangram_entropy",
)


def crop_files(brain: str) -> list[Path]:
    out = []
    for f in sorted(CROP_DIRS[brain].glob("output-XETG00151__*.h5ad")):
        if "_clustered" in f.name or "_labeled" in f.name:
            continue
        out.append(f)
    return out


def inputs() -> dict[str, list[Path]]:
    t = paths.TANGRAM_DIR
    return {
        "canonical": [paths.CANONICAL_TANGRAM],
        "seed_replicates": [t / f"{r}_tangram.h5ad" for r in SEED_RUNS],
        "region_runs": [
            paths.CANONICAL_CENTRAL,
            paths.CANONICAL_OPTIC,
            paths.CANONICAL_STITCHED,
        ],
        "region_flags": [paths.RESULTS / "nine_region/region_flags.parquet"],
        "labels": [LABEL_TABLE],
        "nine_region": [
            NINE_REGION_ATLAS / f"{b}_aligned_clustered_9region.h5ad" for b in BRAINS
        ],
        "crops": [f for b in CROP_DIRS for f in crop_files(b)],
    }


#: What X holds in the public object. The export rebuilds X from the counts
#: layer (one pass) instead of shipping the source object's X, whose scale
#: depends on the run (legacy: expm1 of a repeatedly normalized matrix;
#: rebuilt: the sqrt Tangram input).
EXPRESSION_NOTE = (
    "X is log1p(counts / total * 1e4): one normalize_total(1e4) + log1p pass "
    "over the panel genes, computed from layers['counts'] at export. Raw integer "
    "counts are in layers['counts'] (same genes as X, probe to v4.3 id by the "
    "panel crosswalk) and in .raw (NP3.1 probe ids); see "
    "uns['deposit_provenance']['counts_layer']. When present, "
    "layers['tangram_input'] holds the matrix the Tangram mapping was fitted on "
    "(uns['deposit_provenance']['tangram_input']: sqrt of counts scaled to the "
    "median cell total), not an expression matrix to analyse."
)

#: What the coordinates hold, in every exported h5ad.
SPATIAL_NOTE = (
    "obsm['spatial_aligned'] is the 3D stack of one brain's sections in the "
    f"seed-consensus PASTE3 registration (alignment_method {ALIGNMENT_METHOD}), "
    f"in Xenium pixels: multiply by {PX_UM} for microns. Each section is placed "
    "by a rigid rotation and translation, so distances within a section are "
    "preserved; it is not slide coordinates. obsm['spatial_um'] holds the raw "
    "section coordinates in microns (Xenium cell centroids of the per-crop "
    "output), joined on (slice_name, cell_id). obs['z_level'] orders the "
    "sections of a brain."
)

README_EXPRESSION = f"""# Read before using the expression matrix

**Read first.** {EXPRESSION_NOTE}

* `bimp_atlas_xenium_public.h5ad`: `X` as described above. Raw integer counts
  are in `layers['counts']` (same genes as `X`) and, under probe ids, in `.raw`;
  `uns['deposit_provenance']['counts_layer']` says how they were mapped.
* `queen_atlas_9region_public.h5ad`, `worker_atlas_9region_public.h5ad`: the
  per-brain objects; `X` is likewise one normalize_total(1e4) + log1p pass of
  `layers['counts']` (`uns['bimp_norm']`), over the 101 panel probes
  (`var['v43_id']` names the gene; two probes share one gene).
* `uns['bimp_norm']` records the transform: `passes` is 1, `source` is
  `counts`.
* Cell types: `obs['cell_type']` is the canonical label (a vote over each
  Leiden cluster of the combined atlas), `obs['tangram_cell_type']` the
  per-cell Tangram call (the argmax of the seed ensemble, which under-calls
  rare Kenyon-cell types; single-seed calls are in
  `tangram_labels_public.parquet`); the unresolved reference cluster prints as `Unknown`
  and a cluster without a confident majority as `Mixed`.

## Coordinates

{SPATIAL_NOTE}
"""


def aligned_frame(path: Path) -> dict:
    """The alignment attributes of ``path`` (HDF5 root attributes, which
    ``read_h5ad`` drops); refuses a frame other than the promoted one."""
    import h5py

    with h5py.File(path, "r") as h:
        attrs = {k: str(v) for k, v in h.attrs.items() if k.startswith("alignment")}
    if attrs.get("alignment_method") != ALIGNMENT_METHOD:
        raise SystemExit(
            f"{path.name}: alignment_method={attrs.get('alignment_method')!r}, "
            f"expected {ALIGNMENT_METHOD!r} (the promoted robust alignment)"
        )
    return attrs


def check_frame_units(
    aligned: np.ndarray,
    um: np.ndarray,
    slices: np.ndarray,
    n: int = 200,
    rtol: float = 1e-6,
    seed: int = 0,
) -> float:
    """Largest relative misfit of ``|d aligned| * PX_UM`` against ``|d um|`` over
    random cell pairs of every section. The alignment is rigid per section, so
    any misfit above ``rtol`` means a wrong unit or a wrong join."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for s in np.unique(slices):
        idx = np.flatnonzero(slices == s)
        if len(idx) < 3:
            continue
        i = rng.choice(idx, min(n, len(idx)))
        j = rng.choice(idx, min(n, len(idx)))
        da = np.linalg.norm(aligned[i] - aligned[j], axis=1) * PX_UM
        du = np.linalg.norm(um[i] - um[j], axis=1)
        ok = du > 1.0
        if ok.any():
            worst = max(worst, float(np.abs(da[ok] / du[ok] - 1).max()))
    if worst > rtol:
        raise SystemExit(
            f"spatial_aligned x {PX_UM} does not reproduce raw micron distances "
            f"(relative misfit up to {worst:.3g}); wrong unit or wrong join"
        )
    return worst


def attach_spatial_um(a, raw: pd.DataFrame, report: dict) -> None:
    """``obsm['spatial_um']`` by (slice_name, cell_id), the registration-frame
    ``obsm['spatial']`` duplicate removed, the unit checked per section."""
    if "spatial" in a.obsm:
        if not np.array_equal(
            np.asarray(a.obsm["spatial"]), np.asarray(a.obsm["spatial_aligned"])
        ):
            raise SystemExit(
                "obsm['spatial'] differs from obsm['spatial_aligned']; inspect "
                "before dropping"
            )
        del a.obsm["spatial"]
    idx = pd.Index(key(raw)).get_indexer(key(a.obs))
    report["cells_without_raw_coords"] = int((idx < 0).sum())
    if (idx < 0).any():
        raise SystemExit(
            f"{(idx < 0).sum():,} atlas cells have no raw per-crop coordinates"
        )
    a.obsm["spatial_um"] = raw[["x_um", "y_um"]].to_numpy()[idx]
    report["frame_unit_misfit"] = check_frame_units(
        np.asarray(a.obsm["spatial_aligned"], dtype=np.float64)[:, :2],
        a.obsm["spatial_um"],
        a.obs["slice_name"].astype(str).to_numpy(),
    )


def canonical_labels() -> pd.DataFrame:
    """The canonical label table indexed by ``slice_name||cell_id``."""
    lab = pd.read_parquet(
        LABEL_TABLE,
        columns=["slice_name", "cell_id", "tangram_cell_type", "cluster_vote"],
    )
    lab.index = pd.Index(key(lab))
    if not lab.index.is_unique:
        raise SystemExit(f"{LABEL_TABLE.name}: duplicate (slice_name, cell_id) keys")
    return lab


def display(values) -> pd.Categorical:
    return pd.Categorical(
        [x if pd.isna(x) else display_type(x) for x in pd.Series(values)]
    )


def raw_um_coords() -> pd.DataFrame:
    """(slice_name, cell_id) -> raw section microns, without loading uns['image']."""
    import h5py
    from anndata.io import read_elem  # anndata >= 0.11; fall back below

    frames = []
    for brain in CROP_DIRS:
        for f in crop_files(brain):
            with h5py.File(f, "r") as h:
                obs = h["obs"]
                cid = (
                    read_elem(obs["cell_id"])
                    if "cell_id" in obs
                    else read_elem(obs[obs.attrs["_index"]])
                )
                xy = h["obsm"]["spatial"][:, :2].astype(np.float64)
            frames.append(
                pd.DataFrame(
                    {
                        "slice_name": f.stem,
                        "cell_id": np.asarray(cid).astype(str),
                        "x_um": xy[:, 0],
                        "y_um": xy[:, 1],
                    }
                )
            )
    df = pd.concat(frames, ignore_index=True)
    if df.duplicated(["slice_name", "cell_id"]).any():
        raise SystemExit("(slice_name, cell_id) not unique across the per-crop h5ads")
    return df


def key(obs: pd.DataFrame) -> np.ndarray:
    return (
        obs["slice_name"].astype(str).to_numpy()
        + "||"
        + obs["cell_id"].astype(str).to_numpy()
    )


#: The eight region flags every export carries (nine_region_common vocabulary).
EXPORT_REGIONS = tuple(STATISTICAL_REGIONS + DESCRIPTIVE_ONLY_REGIONS)


def counts_through_crosswalk(a):
    """``.raw`` integer counts as a matrix over ``a.var_names``, plus a description.

    ``.raw`` columns are panel probes (``BIMP_vNP3.1_*|...``); ``a.var_names`` are
    v4.3 gene ids. Each probe is mapped by id through the panel crosswalk; every
    gene of ``a`` must have exactly one probe, and a probe whose gene is absent
    from ``a`` (two probes share one gene name) stays in ``.raw`` only.
    """
    import scipy.sparse as sp

    cw = pd.read_csv(paths.PANEL_CROSSWALK)
    to_v43 = dict(zip(cw["np31_id"], cw["v43_id"], strict=True))
    probes = [str(n).split("|")[0] for n in a.raw.var_names]
    unmapped = [p for p in probes if p not in to_v43]
    if unmapped:
        raise SystemExit(f".raw probes missing from the crosswalk: {unmapped[:5]}")
    # ids compare case-insensitively: the crosswalk writes BIMP_v4.3_*, the atlas
    # var_names may carry bimp_v4.3_*
    genes = pd.Index([to_v43[p].lower() for p in probes])
    var_ids = pd.Index([str(v).lower() for v in a.var_names])
    if genes.duplicated().any() or var_ids.duplicated().any():
        raise SystemExit("v4.3 ids are not unique after lower-casing")
    pos = genes.get_indexer(var_ids)
    if (pos < 0).any():
        missing = list(a.var_names[pos < 0][:5])
        raise SystemExit(f"genes of X without a probe in .raw: {missing}")
    rx = a.raw.X
    sample = rx[:2000].toarray() if sp.issparse(rx) else np.asarray(rx[:2000])
    if not np.allclose(sample, np.round(sample)):
        raise SystemExit(".raw.X is not integer counts")
    counts = sp.csr_matrix(rx)[:, pos]
    unused = len(genes) - len(a.var_names)
    return counts, (
        f"layers['counts']: integer counts of {a.n_vars} genes from .raw, mapped "
        f"probe -> v4.3 id by the panel crosswalk; {unused} probe(s) share a gene "
        "with another and stay in .raw only"
    )


def restore_id_case(a) -> int:
    """Rename the atlas genes to the crosswalk's spelling (``BIMP_v4.3_*``).

    The atlas objects carry lower-case ids (``bimp_v4.3_*``); the annotation, the
    GFF and the panel crosswalk write ``BIMP_v4.3_*``, and a public reader matches
    ids exactly. Gene-id lists in ``uns`` are renamed with ``var_names``. Returns
    the number of ``var_names`` renamed.
    """
    cw = pd.read_csv(paths.PANEL_CROSSWALK)
    case = {str(v).lower(): str(v) for v in cw["v43_id"]}
    old = [str(v) for v in a.var_names]
    new = [case.get(v.lower(), v) for v in old]
    a.var_names = pd.Index(new)
    for key in ("training_genes", "overlap_genes"):
        if key in a.uns:
            a.uns[key] = np.array(
                [case.get(str(g).lower(), str(g)) for g in a.uns[key]]
            )
    return sum(o != n for o, n in zip(old, new, strict=True))


def absolute_paths(obj, where="uns") -> list[str]:
    """Locations of string values in a nested uns that look like absolute paths."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += absolute_paths(v, f"{where}[{k!r}]")
    elif isinstance(obj, (list, tuple, np.ndarray)):
        for i, v in enumerate(np.asarray(obj, dtype=object).ravel()):
            out += absolute_paths(v, f"{where}[{i}]")
    elif isinstance(obj, (str, bytes)):
        s = obj.decode() if isinstance(obj, bytes) else obj
        if s.startswith("/") or s.startswith("~"):
            out.append(where)
    return out


def display_obsm_columns(a, key: str = "tangram_ct_pred") -> dict[str, str]:
    """Rename the cell-type columns of ``obsm[key]`` to their display names.

    Returns the renamed columns (old -> new); refuses a rename that would make
    two columns share a name.
    """
    df = a.obsm.get(key)
    if not isinstance(df, pd.DataFrame):
        return {}
    new = [display_type(c) for c in df.columns]
    if len(set(new)) != len(new):
        raise SystemExit(f"obsm['{key}']: display names collide: {new}")
    renamed = {str(o): n for o, n in zip(df.columns, new, strict=True) if str(o) != n}
    df.columns = new
    return renamed


def export_atlas(out_dir: Path, report: dict, raw: pd.DataFrame) -> Path:
    import scipy.sparse as sp

    from bimp_st.cluster_labels import hierarchical_vote
    from bimp_st.nine_region_common import attach_region_flags

    frame = aligned_frame(paths.CANONICAL_TANGRAM)
    a = paths.load_tangram()  # renames the poisoned column out of the way
    report["n_cells"] = int(a.n_obs)
    report["dup_obs_names_in_source"] = int(a.obs_names.duplicated().sum())

    a.obs["source_obs_name"] = a.obs_names.astype(str)
    a.obs_names = (
        a.obs["brain"].astype(str)
        + "__"
        + a.obs["slice_name"].astype(str)
        + "__"
        + a.obs["cell_id"].astype(str)
    ).to_numpy()
    if a.obs_names.duplicated().any():
        raise SystemExit("brain__slice_name__cell_id is not unique")

    drop = [c for c in a.obs.columns if c.endswith(paths.SUPERSEDED_SUFFIX)]
    stale = [c for c in a.obs.columns if c.startswith("in_")]
    report["dropped_obs_columns"] = drop + stale
    a.obs.drop(columns=drop + stale, inplace=True)
    report["region_columns_added"] = attach_region_flags(
        a, regions=EXPORT_REGIONS, strict=True
    )
    if report["region_columns_added"] != [f"in_{r}" for r in EXPORT_REGIONS]:
        raise SystemExit(
            f"region flags attached: {report['region_columns_added']}; expected "
            f"all of {list(EXPORT_REGIONS)}"
        )
    report["region_counts"] = {
        c: int(a.obs[c].sum(skipna=True)) for c in report["region_columns_added"]
    }
    report["region_nulls"] = {
        c: int(a.obs[c].isna().sum()) for c in report["region_columns_added"]
    }
    empty = [c for c, n in report["region_counts"].items() if n == 0]
    if empty:
        raise SystemExit(f"region flags with no cell inside: {empty}")

    hierarchical_vote(
        a, cluster_col="leiden", label_col="tangram_cell_type", dst="cell_type"
    )
    # The vote is the canonical one, cell for cell (results/labels/<tag>).
    stored = paths.canonical_vote(a)
    differ = int((a.obs["cell_type"].astype(str).to_numpy() != stored).sum())
    report["cell_type_differs_from_canonical_vote"] = differ
    if differ:
        raise SystemExit(
            f"{differ:,} cells: hierarchical_vote differs from the canonical vote in "
            f"{LABEL_TABLE}"
        )
    # Public labels print the renamed reference cluster under its display name
    # (cluster_labels.UNRESOLVED_TYPE_NAME), as the figures and Supplementary Data do.
    for c in ("tangram_cell_type", "cell_type"):
        a.obs[c] = pd.Categorical(a.obs[c].astype(str).map(display_type))
    report["cell_type_counts"] = a.obs["cell_type"].value_counts().to_dict()
    # the report names the new column names only: the old key stays out of it
    renamed = display_obsm_columns(a)
    report["tangram_ct_pred_renamed_to"] = sorted(renamed.values())

    attach_spatial_um(a, raw, report)

    # Expression: raw counts go into layers['counts'] under the same gene ids as
    # X, mapped through the panel crosswalk by id (never by position), and .raw
    # (probe ids) is kept as is. X is then rebuilt from those counts, one pass
    # (EXPRESSION_NOTE); a Tangram-input X moves to layers['tangram_input'].
    if a.raw is None:
        raise SystemExit("the canonical object has no .raw counts")
    a.layers["counts"], report["counts_layer"] = counts_through_crosswalk(a)
    report["var_ids_renamed_to_crosswalk_case"] = restore_id_case(a)
    tangram_input = None
    if x_is_tangram_input(a.uns):
        tangram_input = str(a.uns.pop(TANGRAM_INPUT_KEY))
        a.layers["tangram_input"] = sp.csr_matrix(a.X, dtype=np.float32)
    report["tangram_input_layer"] = tangram_input
    a.X = lognorm(a.layers["counts"])
    a.uns[NORM_KEY] = {
        "source": "counts",
        "passes": 1,
        "target_sum": float(TARGET_SUM),
        "transform": "log1p",
    }
    report["x_max_deviation_from_one_pass"] = require_single_pass(
        a, where="public atlas"
    )
    a.uns.pop("log1p", None)
    a.uns.pop("hvg", None)
    hvg_state = {"means", "dispersions", "dispersions_norm", "variances"}
    hvg_state |= {"variances_norm"}
    stale_var = [
        c for c in a.var.columns if c.startswith("highly_variable") or c in hvg_state
    ]
    a.var.drop(columns=stale_var, inplace=True)
    report["dropped_var_columns"] = stale_var
    for k in list(a.obsp.keys()):
        del a.obsp[k]
    for k in ("neighbors",):
        a.uns.pop(k, None)
    ens = a.uns.get("tangram_ensemble")
    if ens is not None and "members" in ens:
        ens["members"] = [Path(str(m)).name for m in ens["members"]]
    a.uns["deposit_provenance"] = {
        "source": paths.CANONICAL_TANGRAM.name,
        "region_flags": (
            "results/nine_region (annotations_v4), via "
            "nine_region_common.attach_region_flags"
        ),
        "cell_type": (
            "cluster_labels.hierarchical_vote(cluster_col='leiden', "
            "label_col='tangram_cell_type'), equal to the canonical vote "
            f"(labels/{paths.CANONICAL_TANGRAM_TAG}); display names"
        ),
        "spatial_frame": SPATIAL_NOTE,
        "alignment": frame,
        "px_um": PX_UM,
        "X": EXPRESSION_NOTE,
        "counts_layer": report["counts_layer"],
        "tangram_input": tangram_input,
    }
    leaked = absolute_paths(a.uns)
    if leaked:
        raise SystemExit(f"uns carries absolute paths (author-local): {leaked}")
    out = out_dir / "bimp_atlas_xenium_public.partial.h5ad"
    a.write_h5ad(out, compression="gzip")
    return out


def export_labels(out_dir: Path, report: dict) -> Path:
    """Per-cell label table across runs, written before the big h5ad.

    Rows follow the canonical object. The central / optic runs map a subset of
    cells (1,185,039 and 115,153 of 1,300,192), so cells a run did not map get NA
    and the report records each run's coverage. Duplicate keys within a run abort.
    """
    import anndata as ad

    canon = ad.read_h5ad(paths.CANONICAL_TANGRAM, backed="r")
    ref = (
        canon.obs[["brain", "slice_name", "cell_id"]].astype(str).reset_index(drop=True)
    )
    canon.file.close()
    tab = ref.copy()
    tab.insert(
        0,
        "obs_name",
        (ref["brain"] + "__" + ref["slice_name"] + "__" + ref["cell_id"]).to_numpy(),
    )
    if tab["obs_name"].duplicated().any():
        raise SystemExit("brain__slice_name__cell_id is not unique")
    lab = canonical_labels()
    lix = lab.index.get_indexer(key(ref))
    if (lix < 0).any():
        raise SystemExit(f"{(lix < 0).sum():,} cells missing from {LABEL_TABLE.name}")
    tab["cell_type"] = display(lab["cluster_vote"].to_numpy()[lix])
    report["label_table"] = f"labels/{paths.CANONICAL_TANGRAM_TAG}/{LABEL_TABLE.name}"
    # column suffix -> object; "canonical" is the seed ensemble (CANONICAL_TANGRAM)
    srcs = {
        "canonical": paths.CANONICAL_TANGRAM,
        **{
            r.rsplit("_", 1)[-1]: paths.TANGRAM_DIR / f"{r}_tangram.h5ad"
            for r in SEED_RUNS
        },
        "central": paths.CANONICAL_CENTRAL,
        "optic": paths.CANONICAL_OPTIC,
        "stitched": paths.CANONICAL_STITCHED,
    }
    for tag, p in srcs.items():
        b = ad.read_h5ad(p, backed="r")
        o = b.obs
        same = (
            len(o) == len(ref)
            and (
                o["slice_name"].astype(str).to_numpy() == ref["slice_name"].to_numpy()
            ).all()
            and (o["cell_id"].astype(str).to_numpy() == ref["cell_id"].to_numpy()).all()
        )
        if same:
            ix = np.arange(len(o))
        else:  # keyed join; a subset run leaves -1 for the cells it did not map
            okey = pd.Index(key(o))
            if okey.duplicated().any():
                raise SystemExit(f"{p.name}: duplicate (slice_name, cell_id) keys")
            ix = okey.get_indexer(key(ref))
        for c in LABEL_COLS:
            if c in o.columns:
                v = pd.Series(o[c].to_numpy()).reindex(ix)
                if c == "tangram_cell_type":
                    v = v.map(lambda x: x if pd.isna(x) else display_type(x))
                tab[f"{c}__{tag}"] = v.to_numpy()
        report.setdefault("label_sources", {})[tag] = {
            "path": p.name,
            "row_aligned": bool(same),
            "n_run": int(len(o)),
            "n_covered": int((ix >= 0).sum()),
        }
        b.file.close()
    out = out_dir / "tangram_labels_public.partial.parquet"
    tab.to_parquet(out, index=False)
    return out


def export_nine_region(
    brain: str, out_dir: Path, report: dict, raw: pd.DataFrame, lab: pd.DataFrame
) -> Path:
    """One per-brain eight-region object with X rebuilt once from its counts."""
    import anndata as ad

    src = NINE_REGION_ATLAS / f"{brain}_aligned_clustered_9region.h5ad"
    rep = report.setdefault("nine_region", {}).setdefault(brain, {})
    frame = aligned_frame(src)
    a = ad.read_h5ad(src)
    rep.update(source=src.name, n_cells=int(a.n_obs), n_vars=int(a.n_vars))

    # Expression: the stored X is normalised more than once and there is no
    # counts layer. Rebuild it from .raw (same probe ids as var_names), one pass.
    a.uns.pop("log1p", None)
    lognorm_once(a)
    rep["x_max_deviation_from_one_pass"] = require_single_pass(
        a, where=src.name, n_rows=None
    )
    cw = pd.read_csv(paths.PANEL_CROSSWALK)
    to_v43 = dict(zip(cw["np31_id"], cw["v43_id"], strict=True))
    probes = [str(v).split("|")[0] for v in a.var_names]
    unmapped = [p for p in probes if p not in to_v43]
    if unmapped:
        raise SystemExit(f"{src.name}: probes missing from the crosswalk: {unmapped}")
    a.var["v43_id"] = [to_v43[p] for p in probes]

    # Identity: unique names, canonical labels by key, no superseded flags.
    a.obs["source_obs_name"] = a.obs_names.astype(str)
    a.obs_names = (
        brain
        + "__"
        + a.obs["slice_name"].astype(str)
        + "__"
        + a.obs["cell_id"].astype(str)
    ).to_numpy()
    if a.obs_names.duplicated().any():
        raise SystemExit(f"{src.name}: brain__slice_name__cell_id is not unique")
    stale = [c for c in a.obs.columns if c.endswith("__prerepair")]
    stale += [c for c in a.obs.columns if c.endswith(paths.SUPERSEDED_SUFFIX)]
    a.obs.drop(columns=stale, inplace=True)
    rep["dropped_obs_columns"] = stale
    prov = a.uns.get("nine_region_provenance")
    if isinstance(prov, dict):  # these entries describe the dropped columns
        for k in ("note", "changed_vs_published"):
            prov.pop(k, None)
    ix = lab.index.get_indexer(key(a.obs))
    if (ix < 0).any():
        raise SystemExit(f"{src.name}: {(ix < 0).sum():,} cells not in {LABEL_TABLE}")
    a.obs["cell_type"] = display(lab["cluster_vote"].to_numpy()[ix])
    a.obs["tangram_cell_type"] = display(lab["tangram_cell_type"].to_numpy()[ix])
    a.obs.rename(columns={"leiden": "leiden_brain"}, inplace=True)
    rep["cell_type_counts"] = a.obs["cell_type"].value_counts().to_dict()

    attach_spatial_um(a, raw, rep)

    for k in list(a.obsp.keys()):
        del a.obsp[k]
    # PCA loadings belong to the stored X, not to the rebuilt one
    for k in ("neighbors", "hvg", "leiden", "pca"):
        a.uns.pop(k, None)
    a.obsm.pop("X_pca", None)
    a.varm.pop("PCs", None)
    hvg = {"means", "dispersions", "dispersions_norm", "variances", "variances_norm"}
    a.var.drop(
        columns=[
            c for c in a.var.columns if c.startswith("highly_variable") or c in hvg
        ],
        inplace=True,
    )
    a.uns["deposit_provenance"] = {
        "source": src.name,
        "X": (
            "log1p(counts / total * 1e4): one normalize_total(1e4) + log1p pass "
            "from layers['counts'] (integer counts from the source's .raw), "
            "rebuilt at export; the source's stored X was normalised more than once"
        ),
        "cell_type": (
            "canonical vote of the combined atlas "
            f"(labels/{paths.CANONICAL_TANGRAM_TAG}), joined on (slice_name, "
            "cell_id); display names"
        ),
        "leiden_brain": (
            "this brain's own Leiden clustering (not the combined atlas's); it and "
            "obsm['X_umap'] were computed upstream on the source's stored X and are "
            "kept as they are"
        ),
        "region_flags": "in_<region>: eight-region flags (annotations_v4), NA untraced",
        "spatial_frame": SPATIAL_NOTE,
        "alignment": frame,
        "px_um": PX_UM,
    }
    leaked = absolute_paths(a.uns)
    if leaked:
        raise SystemExit(f"{src.name}: uns carries absolute paths: {leaked}")
    out = out_dir / f"{brain}_atlas_9region_public.partial.h5ad"
    a.write_h5ad(out, compression="gzip")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--run", action="store_true", help="write the exports (default: list only)"
    )
    ap.add_argument(
        "--staging", type=Path, default=None, help="default: site key deposit_staging"
    )
    args = ap.parse_args()
    staging = args.staging or site_path("deposit_staging")
    out_dir = staging / OUT_REL

    ins = inputs()
    print("Inputs (read-only):")
    for grp, fs in ins.items():
        sz = sum(f.stat().st_size for f in fs if f.exists()) / 1e9
        miss = [str(f) for f in fs if not f.exists()]
        if grp == "crops":
            miss += [str(d) for b, d in CROP_DIRS.items() if not crop_files(b)]
        print(
            f"  {grp:16s} {len(fs):3d} files  {sz:7.1f} GB"
            + (f"  MISSING: {miss}" if miss else "")
        )
    print(f"Outputs -> {out_dir}:")
    for n, desc in OUTPUTS.items():
        have = "  (exists: --run refuses)" if (out_dir / n).exists() else ""
        print(f"  {n}{have}\n      {desc}")
    missing = any(not f.exists() for fs in ins.values() for f in fs) or any(
        not crop_files(b) for b in CROP_DIRS
    )
    if not args.run:
        print("Dry run. Pass --run (inside a Slurm job) to write.")
        return
    if missing:
        raise SystemExit("missing inputs; see list above")
    out_dir.mkdir(parents=True, exist_ok=True)
    clash = [n for n in OUTPUTS if (out_dir / n).exists()]
    if clash:
        raise SystemExit(
            f"{out_dir} already holds {clash}; refusing to overwrite. Export into a "
            "new --staging root (build_staging.py --root takes the same root)."
        )
    report: dict = {"expression_note": EXPRESSION_NOTE, "spatial_note": SPATIAL_NOTE}
    # Labels first (cheap, and they validate every run's row alignment), then the
    # atlas objects. All are written as *.partial.* and renamed only when everything
    # passed, so a failed run never leaves a final-named file that blocks a retry.
    raw = raw_um_coords()
    parts = [export_labels(out_dir, report), export_atlas(out_dir, report, raw)]
    lab = canonical_labels()
    parts += [export_nine_region(b, out_dir, report, raw, lab) for b in BRAINS]
    finals = []
    for part in parts:
        final = part.with_name(part.name.replace(".partial", ""))
        part.rename(final)
        finals.append(final.name)
    report["outputs"] = finals
    (out_dir / "README_EXPRESSION.md").write_text(README_EXPRESSION)
    (out_dir / "EXPORT_REPORT.json").write_text(
        json.dumps(report, indent=2, default=str)
    )
    print(json.dumps({k: report[k] for k in ("n_cells", "outputs")}, indent=2))


if __name__ == "__main__":
    main()

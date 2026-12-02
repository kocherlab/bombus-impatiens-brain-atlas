"""Canonical data paths, and a loader that guards against known data traps.

Import the constants here instead of hardcoding ``results/...`` strings, so
every script reads the same object.

Guarded invariants:

1. Cell-type column names must be keyed by name, not by position. Tangram
   objects whose column names were assigned by position live under
   ``results/tangram/_superseded/``, so a hardcoded path to one raises
   ``FileNotFoundError``; :func:`load_tangram` refuses them unless
   ``allow_superseded=True``. The same holds for the legacy ``g2_R2_*`` objects
   while :data:`CANONICAL_TANGRAM_SOURCE` is ``"rebuilt"``.

2. Columns listed in :data:`POISONED_COLUMNS` are not read from the canonical
   object; :func:`load_tangram` renames them out of the way.

3. :data:`SPATIAL_COMBINED` carries its own ``tangram_cell_type`` column, which
   is not the canonical labelling. Use that object for coordinates and
   expression, never for cell-type identity.

4. ``combined_clustered.h5ad`` has 562,028 duplicate ``obs_names``, so
   ``obs.loc[subset.index]`` silently pulls in rows outside the subset. Index
   positionally; :func:`load_tangram` can raise on duplicates
   (``allow_duplicate_obs_names=False``).

A missing input raises :class:`MissingInputError` (a ``FileNotFoundError``)
naming the file, where it goes and the README "Data" section that lists it
(:func:`require_input`, :func:`explain_missing_inputs`).

Run ``scripts/paper/check_data_provenance.py`` to lint for regressions.
"""

from __future__ import annotations

import contextlib
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"

#: The LaTeX-sources checkout scripts/paper reads and writes. Defaults to the
#: submodule; set ``BIMP_MANUSCRIPT`` to check a separate clone (a worktree
#: whose submodule is not initialised, or a feature branch of the sources).
MANUSCRIPT = Path(
    os.environ.get(
        "BIMP_MANUSCRIPT", REPO / "submodules" / "bombus_impatiens_atlas_manuscript"
    )
)
TANGRAM_DIR = RESULTS / "tangram"
SUPERSEDED_DIR = TANGRAM_DIR / "_superseded"

#: THE SWITCH. Which Tangram run every reader treats as canonical:
#:
#: * ``"rebuilt"``: the single-pass rebuild (:data:`REBUILT_TANGRAM`): sqrt input,
#:   uniform prior, ten-seed ensemble.
#: * ``"legacy"``: the earlier ``g2_R2_s42`` run (:data:`LEGACY_TANGRAM`).
#:
#: Flipping this ONE line repoints :data:`CANONICAL_TANGRAM`, the per-run files
#: (:data:`CANONICAL_RUN_TAG`), the LOO-CV directories, :func:`load_tangram` and the
#: label tables. The branch that introduced it ships ``"rebuilt"`` and must not be
#: merged before ``REBUILD_PHASE1`` validates the rebuilt object; if that fails,
#: set it to ``"legacy"`` (and nothing else changes). With ``"rebuilt"`` the
#: legacy objects are superseded: :func:`load_tangram` and :func:`keyed_obs_column`
#: raise on them, and ``scripts/identity/supersede_legacy_tangram.py`` moves them
#: to :data:`SUPERSEDED_DIR` with a README.
CANONICAL_TANGRAM_SOURCE = "rebuilt"

#: Environment variable that points the per-cell labels of one script at another
#: run (a generic-entry-free remap, a seed). Honored only where a script reads
#: :func:`tangram_labels_path`; it never changes :data:`CANONICAL_TANGRAM`, and a
#: script that writes registered outputs must then redirect them (see
#: ``scripts/caste_de/si_deg_concordance.py``).
TANGRAM_LABELS_ENV = "BIMP_TANGRAM_LABELS"

#: The earlier canonical run, chosen by a criterion fixed before mapping (4
#: configurations x seeds 42/43/44): mode=clusters, density term on with
#: ``density_prior='rna_count_based'``, ``lambda_d=1``, reference-side
#: ``cluster_density_within``, seed 42, on the multiply normalized input. Its
#: cell-type labels are replaced by the rebuild; keep it only for comparison.
LEGACY_TANGRAM_TAG = "g2_R2_s42"
LEGACY_TANGRAM = TANGRAM_DIR / f"combined_clustered_{LEGACY_TANGRAM_TAG}_tangram.h5ad"
#: Tag prefixes whose objects are superseded when the rebuilt run is canonical
#: (the seed replicates and the entry-removed reruns were fitted alike).
LEGACY_TANGRAM_PREFIXES = ("g2_R2_",)

#: Output of the single-pass rebuild (``scripts/identity/run_canonical_rebuild.sh``).
#: Configuration selected by the Tangram configuration grid (stage 2): input = sqrt
#: of the depth-normalized counts on both sides, uniform spatial density prior,
#: reference-side ``cluster_density_within``, ``lambda_d`` 1, 500 epochs,
#: mode=clusters; labels = ``hierarchical_vote`` on the mean of the per-cell
#: cluster probabilities over seeds 42-51. Its label tables are
#: :data:`REBUILT_LABELS`. Per-run files (column identity, imputed expression,
#: eval metrics) belong to its first seed, :data:`REBUILT_SEED0_TAG`.
REBUILT_TANGRAM_TAG = "canon2_sq_ens10"
REBUILT_CONFIG_TAG = "canon2_sq"  # the configuration; fits are <config>_s<seed>
REBUILT_FIT_PREFIX = f"{REBUILT_CONFIG_TAG}_s"  # seeds 42-51: canon2_sq_s42, ...
REBUILT_SEED0_TAG = f"{REBUILT_FIT_PREFIX}42"
REBUILT_TANGRAM = TANGRAM_DIR / f"combined_clustered_{REBUILT_TANGRAM_TAG}_tangram.h5ad"
REBUILT_LABELS = RESULTS / "labels" / REBUILT_TANGRAM_TAG

if CANONICAL_TANGRAM_SOURCE not in ("rebuilt", "legacy"):
    raise ValueError(
        f"CANONICAL_TANGRAM_SOURCE={CANONICAL_TANGRAM_SOURCE!r}: "
        "use 'rebuilt' or 'legacy'"
    )
_REBUILT = CANONICAL_TANGRAM_SOURCE == "rebuilt"

#: The canonical combined run. Caches are keyed on the file name; do not rename it.
CANONICAL_TANGRAM_TAG = REBUILT_TANGRAM_TAG if _REBUILT else LEGACY_TANGRAM_TAG
CANONICAL_TANGRAM = REBUILT_TANGRAM if _REBUILT else LEGACY_TANGRAM
#: Tag of the single fit whose per-run files (``_column_identity.csv``,
#: ``_imputed.h5ad``, ``_imputed_atlas_v2.h5ad``, ``_eval_metrics.json``) go with
#: the canonical object; the ensemble itself has none.
CANONICAL_RUN_TAG = REBUILT_SEED0_TAG if _REBUILT else LEGACY_TANGRAM_TAG
#: Tag of the canonical configuration; its per-seed fits are ``<config>_s<seed>``
#: (legacy ``g2_R2``: seeds 42-44 only) and its comparator arms
#: ``<config>_<arm>_s<seed>`` (:func:`tangram_arm_tag`).
CANONICAL_CONFIG_TAG = REBUILT_CONFIG_TAG if _REBUILT else "g2_R2"
CANONICAL_FIT_PREFIX = f"{CANONICAL_CONFIG_TAG}_s"
#: Tags no train run may write: the canonical object and the legacy one.
PROTECTED_TANGRAM_TAGS = (LEGACY_TANGRAM_TAG, REBUILT_TANGRAM_TAG)
#: Labels (``cell_labels.parquet`` and the vote tables) of the canonical run.
CANONICAL_LABELS = RESULTS / "labels" / CANONICAL_TANGRAM_TAG


def tangram_run_file(kind: str, tag: str | None = None) -> Path:
    """``results/tangram/combined_clustered_<tag>_<kind>`` (``kind`` carries its
    extension, e.g. ``"column_identity.csv"``, ``"imputed.h5ad"``). ``tag``
    defaults to :data:`CANONICAL_RUN_TAG`."""
    return TANGRAM_DIR / f"combined_clustered_{tag or CANONICAL_RUN_TAG}_{kind}"


def tangram_fit_tag(seed: int) -> str:
    """Tag of the canonical configuration's single fit at ``seed``."""
    return f"{CANONICAL_FIT_PREFIX}{seed}"


#: Per-cell fine labels come from SINGLE-seed fits, never from the ensemble: the
#: ten-seed mean posterior is right for the cluster vote but flattens per-cell
#: argmax labels toward the dominant types (Small-type, Middle-type and Class II
#: Kenyon cell calls nearly vanish). Analyses of per-cell labels run once per seed
#: with ``BIMP_PERCELL_SEED=<seed>`` (outputs go to ``percell_out(path)``) and
#: ``scripts/identity/percell_seed_mean.py`` averages them over the seeds into
#: ``<path>__tenseed``. Without the variable the first seed is used and outputs
#: keep their plain paths (the figure renders).
PERCELL_SEEDS = tuple(range(42, 52))
_PERCELL_ENV = os.environ.get("BIMP_PERCELL_SEED")
PERCELL_SEED = int(_PERCELL_ENV) if _PERCELL_ENV else PERCELL_SEEDS[0]


def percell_tangram(seed: int | None = None) -> Path:
    """The single-seed Tangram object per-cell labels are read from."""
    if not _REBUILT:
        return CANONICAL_TANGRAM
    return tangram_run_file("tangram.h5ad", tangram_fit_tag(seed or PERCELL_SEED))


def percell_out(path: Path | str) -> Path:
    """``path`` for this per-cell seed run (``<path>__s<seed>``), or ``path``
    itself when no ``BIMP_PERCELL_SEED`` is set."""
    path = Path(path)
    if not _PERCELL_ENV:
        return path
    return path.with_name(f"{path.stem}__s{PERCELL_SEED}{path.suffix}")


def canonical_vote(target, column: str = "cluster_vote"):
    """The canonical (ensemble) cluster vote for ``target``'s cells, joined on
    ``(slice_name, cell_id)`` from ``results/labels/<tag>/cell_labels.parquet``.
    Per-seed per-cell analyses compare against this, not against a vote of the
    seed's own labels. Returns a numpy array in ``target`` order."""
    import pandas as pd

    obs = target.obs if hasattr(target, "obs") else target
    lab = pd.read_parquet(
        RESULTS / "labels" / CANONICAL_TANGRAM_TAG / "cell_labels.parquet",
        columns=["slice_name", "cell_id", column],
    )
    lk = lab["slice_name"].astype(str) + "|" + lab["cell_id"].astype(str)
    if not lk.is_unique:
        raise ValueError("duplicate cell keys in the label table")
    key = obs["slice_name"].astype(str) + "|" + obs["cell_id"].astype(str)
    out = pd.Series(lab[column].astype(str).values, index=lk.values).reindex(key.values)
    if out.isna().any():
        raise KeyError(f"{int(out.isna().sum())} cells missing from the label table")
    return out.to_numpy()


def percell_mean(path: Path | str) -> Path:
    """Where percell_seed_mean.py writes the across-seed mean of ``path``."""
    path = Path(path)
    return path.with_name(f"{path.stem}__tenseed{path.suffix}")


def tangram_arm_tag(arm: str, seed: int) -> str:
    """Tag of a comparator arm of the canonical configuration, e.g.
    ``tangram_arm_tag("noolkc", 43)`` -> ``canon2_sq_noolkc_s43``."""
    return f"{CANONICAL_CONFIG_TAG}_{arm}_s{seed}"


def tangram_labels_path() -> Path:
    """Object the per-cell labels are read from: ``$BIMP_TANGRAM_LABELS`` if set
    (a sensitivity run), else :data:`CANONICAL_TANGRAM`."""
    env = os.environ.get(TANGRAM_LABELS_ENV)
    return Path(env) if env else CANONICAL_TANGRAM


def tangram_labels_overridden() -> bool:
    """True when :func:`tangram_labels_path` is not :data:`CANONICAL_TANGRAM`."""
    return str(tangram_labels_path()) != str(CANONICAL_TANGRAM)


def is_legacy_tangram(path: Path | str) -> bool:
    """True for a legacy-run object while the rebuilt run is canonical."""
    if not _REBUILT:
        return False
    name = Path(path).name
    return any(
        name.startswith(f"combined_clustered_{p}") for p in LEGACY_TANGRAM_PREFIXES
    )


#: Leave-one-out gene imputation (``tangram_mapping.py cross-validate``, sharded by
#: ``scripts/identity/run_loocv_sharded.sh``) and its random-pair null.
LOOCV_DIR = TANGRAM_DIR / ("loocv_canon2_sq" if _REBUILT else "loocv_0af3056_20261020")
LOOCV_NULL_DIR = (
    RESULTS
    / "reframe"
    / ("loocv_null_canon2_sq" if _REBUILT else "loocv_null_0af3056_20261020")
)
LOOCV_SCORES = LOOCV_DIR / "combined_clustered_loocv_scores.csv"
LOOCV_RUN = LOOCV_DIR / "combined_clustered_loocv_run.json"
LOOCV_NULL_SUMMARY = LOOCV_NULL_DIR / "summary.json"

#: The region-restricted comparator arms (central brain / optic lobe reference),
#: fitted in the canonical configuration (phase 2 steps arm_central / arm_optic).
_ARM = "canon2_sq_{}_s42" if _REBUILT else "{}_colfix"
CANONICAL_CENTRAL = (
    TANGRAM_DIR / f"combined_clustered_{_ARM.format('central')}_tangram.h5ad"
)
CANONICAL_OPTIC = (
    TANGRAM_DIR / f"combined_clustered_{_ARM.format('optic')}_tangram.h5ad"
)

#: Stitched labels composed from the central+optic runs by
#: scripts/atlas/build_region_stitched_labels.py.
CANONICAL_STITCHED = TANGRAM_DIR / (
    "combined_clustered_canon2_sq_stitched_tangram.h5ad"
    if _REBUILT
    else "combined_clustered_stitched_colfix_tangram.h5ad"
)

#: The 101 Xenium panel probes: NP_31 symbol <-> BIMP v4.3 id <-> LOC id, with the
#: NCBI description (read with :func:`bimp_st.genes.read_panel_crosswalk`).
PANEL_CROSSWALK = REPO / "data" / "panel" / "np31_to_v43_mapping.csv"

#: The snRNA-seq reference atlas. The combined CB+OL file is the mapping
#: reference; the region-specific files feed the separate CB/OL Tangram runs.
SN_DIR = REPO / "data" / "sn"
SN_COMBINED = SN_DIR / "BIMP_atlas_qw_combined.h5ad"
SN_CB = SN_DIR / "BIMP_atlas_qw_CentralBrain.h5ad"
SN_OL = SN_DIR / "BIMP_atlas_qw_OpticLobe.h5ad"

#: Per-brain aligned+clustered wholebrain objects (queen/worker Snakemake
#: pipelines' `cluster` rule output). Own per-brain `leiden` numbering, the
#: `in_*` region flags, `spatial_aligned`.
ALIGNED_QUEEN = REPO / "pipelines/wholebrain/queen/data/aligned_clustered.h5ad"
ALIGNED_WORKER = REPO / "pipelines/wholebrain/worker/data/aligned_clustered.h5ad"

#: The combined_atlas pipeline's data directory (the legacy combined object, the
#: v4.3 gene lookup). Not where the rebuilt object lives.
COMBINED_DATA_DIR = REPO / "pipelines" / "combined_atlas" / "data"
#: The v4.3 <-> LOC gene lookup next to the legacy combined object.
V43_LOOKUP = COMBINED_DATA_DIR / "BIMP_v4.3_lookup.tsv"
#: The combined object the legacy Tangram run was fitted on (Leiden 2.8, 32
#: clusters, multiply normalized X).
LEGACY_COMBINED = COMBINED_DATA_DIR / "combined_clustered.h5ad"
#: Prep outputs of the single-pass rebuild (``run_canonical_rebuild.sh`` writes
#: ``results/spatial_combined/<TAG>/``): the combined object the ``canon2_sq_*``
#: fits read, so its ``leiden`` (r=2.2, 30 clusters) is the one the rebuilt
#: Tangram object carries and the vote uses.
REBUILT_COMBINED_TAG = "canon2"
REBUILT_COMBINED_DIR = RESULTS / "spatial_combined" / REBUILT_COMBINED_TAG
REBUILT_COMBINED = REBUILT_COMBINED_DIR / "combined_clustered.h5ad"

#: The pipeline's spatial object, switched with :data:`CANONICAL_TANGRAM_SOURCE`
#: so its ``leiden`` is always the clustering of :data:`CANONICAL_TANGRAM`
#: (``tests/test_spatial_combined_leiden.py``). Its own ``tangram_cell_type``
#: column is not the canonical labelling. Use it for coordinates and expression;
#: take labels from :data:`CANONICAL_TANGRAM`.
SPATIAL_COMBINED = REBUILT_COMBINED if _REBUILT else LEGACY_COMBINED

#: Tk 3D spillover tables (scripts/neuropeptides/tk_3d_spillover.py): per-section
#: Kenyon-vs-rest fold, 3D distance medians and rank-biserial effect sizes (no P
#: values), on the nullable nine-region Kenyon mask.
TK_3D_SPILLOVER = RESULTS / "reframe" / "tk_3d_spillover_v2"

#: Columns that are wrong even in the canonical object, and why.
POISONED_COLUMNS = {
    "tangram_cell_type_stitched": (
        "the copy stored inside the canonical object is not composed from "
        "CANONICAL_CENTRAL and CANONICAL_OPTIC. Read CANONICAL_STITCHED "
        "(combined_clustered_stitched_colfix_tangram.h5ad), or compose it from "
        "CANONICAL_CENTRAL and CANONICAL_OPTIC as "
        "scripts/identity/si_label_sensitivity.py does."
    ),
}

SUPERSEDED_SUFFIX = "__SUPERSEDED_DO_NOT_USE"


def tangram_object(name: str) -> Path:
    """Resolve a Tangram object by basename, looking in ``_superseded/`` too,
    so a script can name an object without hardcoding that location."""
    live = TANGRAM_DIR / name
    if live.exists():
        return live
    old = SUPERSEDED_DIR / name
    if old.exists():
        return old
    raise FileNotFoundError(
        f"No Tangram object named {name!r} in {TANGRAM_DIR} or {SUPERSEDED_DIR}"
    )


def assert_unique_obs_names(adata, where: str = "") -> None:
    """Raise if ``obs_names`` are duplicated, naming the safe alternative.

    A duplicated index makes every ``.loc[labels]`` lookup silently wrong. Index
    positionally (boolean masks, ``.values``) instead of by label.
    """
    dup = int(adata.obs_names.duplicated().sum())
    if dup:
        raise ValueError(
            f"{where or 'object'} has {dup:,} duplicated obs_names. Label-based "
            f".loc lookups will silently expand and fold in unrelated rows -- "
            f"index positionally instead. Pass allow_duplicate_obs_names=True "
            f"only if every access in this script is positional."
        )


def _refuse_legacy(path: Path) -> None:
    """Raise for a legacy-run object while the rebuilt run is canonical, whether or
    not the file has been moved to :data:`SUPERSEDED_DIR` yet."""
    if is_legacy_tangram(path):
        raise ValueError(
            f"{path.name} is superseded: its labels come from the earlier "
            f"{LEGACY_TANGRAM_TAG} configuration. Read paths.CANONICAL_TANGRAM "
            f"({CANONICAL_TANGRAM.name}), or pass allow_superseded=True to compare "
            f"against it."
        )


def keyed_obs_column(
    target,
    column: str = "tangram_cell_type",
    path: Path | str | None = None,
    *,
    allow_superseded: bool = False,
):
    """``column`` of ``path``'s obs (default :data:`CANONICAL_TANGRAM`), aligned to
    ``target`` row by row on the cell key ``(slice_name, cell_id)``.

    ``target`` is an AnnData or an obs DataFrame with ``slice_name`` and
    ``cell_id`` columns. obs_names cannot be the key (562,028 duplicates), and a
    length check does not prove two objects list cells in the same order; this
    joins on the key and raises if either side repeats a key or if any target
    cell is missing from the source. Returns a numpy array in ``target`` order.
    Raises ``ValueError`` when ``path`` resolves into :data:`SUPERSEDED_DIR`
    (also through a symlink), as :func:`load_tangram` does.
    """
    import h5py
    import numpy as np
    import pandas as pd
    from anndata.io import read_elem

    path = Path(path) if path is not None else CANONICAL_TANGRAM
    if path.resolve().is_relative_to(SUPERSEDED_DIR.resolve()):
        raise ValueError(
            f"{path} resolves into {SUPERSEDED_DIR}: an object whose cell-type "
            f"column names were assigned by position."
        )
    if not allow_superseded:
        _refuse_legacy(path)
    if path.resolve() == CANONICAL_TANGRAM.resolve() and column in POISONED_COLUMNS:
        raise KeyError(
            f"{column} is poisoned in {path.name}: {POISONED_COLUMNS[column]}"
        )
    obs = getattr(target, "obs", target)

    def _key(slice_name, cell_id) -> pd.Index:
        return pd.Index(
            pd.Series(np.asarray(slice_name)).astype(str).to_numpy()
            + "||"
            + pd.Series(np.asarray(cell_id)).astype(str).to_numpy()
        )

    with h5py.File(path, "r") as f:
        g = f["obs"]
        src_key = _key(read_elem(g["slice_name"]), read_elem(g["cell_id"]))
        values = np.asarray(read_elem(g[column]))
    tgt_key = _key(obs["slice_name"], obs["cell_id"])
    for name, k in (("source " + path.name, src_key), ("target", tgt_key)):
        if k.has_duplicates:
            raise ValueError(f"(slice_name, cell_id) repeats in the {name}")
    pos = src_key.get_indexer(tgt_key)
    if (pos < 0).any():
        raise ValueError(
            f"{int((pos < 0).sum()):,} target cells have no (slice_name, cell_id) "
            f"match in {path.name}"
        )
    return values[pos]


def load_tangram(
    path: Path | str | None = None,
    *,
    allow_duplicate_obs_names: bool = True,
    keep_poisoned_columns: bool = False,
    allow_superseded: bool = False,
    **kwargs,
):
    """Read a Tangram object with the known traps disarmed.

    Parameters
    ----------
    path
        Defaults to :data:`CANONICAL_TANGRAM`.
    allow_duplicate_obs_names
        Default ``True`` because the canonical object legitimately has them and
        most callers index positionally. Set ``False`` in any script that uses
        ``.loc`` on ``obs``, to turn a silent corruption into an exception.
    keep_poisoned_columns
        Default ``False``: in :data:`CANONICAL_TANGRAM` only, columns in
        :data:`POISONED_COLUMNS` are renamed with :data:`SUPERSEDED_SUFFIX` so
        that reading them raises ``KeyError`` instead of returning stale labels.
        (Other objects, e.g. :data:`CANONICAL_STITCHED`, carry a correct column
        of the same name.)
    allow_superseded
        Default ``False``: refuse any path that resolves into
        :data:`SUPERSEDED_DIR`, including through a symlink.
    """
    import anndata as ad

    path = Path(path) if path is not None else CANONICAL_TANGRAM
    if not allow_superseded:
        _refuse_legacy(path)
    if not path.exists():
        if (SUPERSEDED_DIR / path.name).exists():
            raise FileNotFoundError(
                f"{path} does not exist.\n  {SUPERSEDED_DIR / path.name} is "
                f"superseded (cell-type labels from an earlier configuration). Use "
                f"paths.CANONICAL_TANGRAM, or pass that path with "
                f"allow_superseded=True."
            )
        raise missing_input(path)

    resolved = path.resolve()
    if not allow_superseded and resolved.is_relative_to(SUPERSEDED_DIR.resolve()):
        raise ValueError(
            f"{path} resolves into {SUPERSEDED_DIR}: an object whose cell-type "
            f"column names were assigned by position. Pass allow_superseded=True "
            f"only to compare against it."
        )

    adata = ad.read_h5ad(path, **kwargs)
    from bimp_st.normalize import NORM_KEY, x_is_tangram_input

    if x_is_tangram_input(adata.uns):
        # X is the Tangram input; an inherited uns['bimp_norm'] describes the
        # input object's log1p X, not this one (expression: normalize.
        # expression_matrix). Dropped so no reader trusts it.
        adata.uns.pop(NORM_KEY, None)
    if not allow_duplicate_obs_names:
        assert_unique_obs_names(adata, where=str(path))
    if not keep_poisoned_columns and resolved == CANONICAL_TANGRAM.resolve():
        rename = {c: c + SUPERSEDED_SUFFIX for c in POISONED_COLUMNS if c in adata.obs}
        if rename:
            adata.obs.rename(columns=rename, inplace=True)
    return adata


# ── snRNA caste DE (the ~ trial + caste fit; bimp_st.caste_de) ──────────────────
#: Fine-type pseudobulk builder outputs (and an unblocked fit no figure or
#: table uses).
CASTE_DE_PSEUDOBULK_DIR = RESULTS / "caste_de_pseudobulk"
#: Directory names of the snRNA-seq caste-DE results that caches, md5 pins and
#: the figure registry key on. They are spelled here only; use the constants.
_SAVED_DE_DIRNAME = "caste_de_ian_port"
_SAVED_INPUTS_DIRNAME = "ian_inputs"
_MB_OL_CALLS_DIRNAME = "ian_round2"
#: Repository port of the caste-DE analysis (fine-type DE, panel tables) and the
#: frozen copies of the analysis's saved outputs it is compared with.
CASTE_DE_SAVED_DIR = RESULTS / _SAVED_DE_DIRNAME
#: Frozen saved outputs of the snRNA-seq caste-DE / cNMF / GSEA analysis
#: (de_all.csv.gz, joint cNMF usages and program labels, BIMP_lookup.csv).
CASTE_DE_SAVED_INPUTS = CASTE_DE_SAVED_DIR / _SAVED_INPUTS_DIRNAME
#: Joint cNMF / GSEA pipeline (scripts/caste_de/cnmf_gsea/run_pipeline.sh).
CASTE_PROGRAMS_DIR = RESULTS / "caste_programs"
#: Pseudobulk counts per fine type (``counts_<fn(type)>.csv``, ``groups.json``)
#: and nuclei per sample x fine type; written by
#: ``scripts/caste_de/fine_type_deseq2.py`` (pseudobulk builder).
CASTE_DE_PSEUDOBULK_FINE = CASTE_DE_PSEUDOBULK_DIR / "fine_de" / "pseudobulk"
CASTE_DE_NUCLEI = CASTE_DE_PSEUDOBULK_DIR / "fine_de" / "nuclei_per_sample.csv"
#: Pseudobulk counts of the whole brain (``all``) and the pooled classes, and the
#: gene descriptions; written by ``scripts/caste_de/pseudobulk_deseq2.py``.
CASTE_DE_PSEUDOBULK_COARSE = RESULTS / "figures" / "fig3" / "pseudobulk"
#: Folder of the caste-DE analyses (benchmarks, concordance, controls).
CASTE_DE_DIR = RESULTS / "caste_de"
#: The fit itself (``scripts/caste_de/caste_de_blocked_all.py``): samples kept
#: only as whole queen + worker trial pairs, and a type tested only with all
#: three pairs (bimp_st.caste_de.MIN_PER_CASTE), so Other glia is untested.
CASTE_DE_FIT_DIR = CASTE_DE_DIR / "three_trial_pairs"
#: The same fit requiring only two trial pairs (Other glia fit 2 vs 2 with one
#: residual df); every other type is identical (parity_previous.csv).
CASTE_DE_FIT_DIR_TWO_PAIRS = CASTE_DE_DIR / "trial_pairs"
CASTE_DE_FINE = CASTE_DE_FIT_DIR / "de_fine_blocked.csv"
CASTE_DE_COARSE = CASTE_DE_FIT_DIR / "de_coarse_blocked.csv"
CASTE_DE_COUNTS = CASTE_DE_FIT_DIR / "deg_counts.csv"
CASTE_DE_FOCAL = CASTE_DE_FIT_DIR / "focal_genes.csv"
#: Per-trial queen/worker log ratio sign of every DEG row (per_trial_consistency).
CASTE_DE_TRIAL_SIGNS = CASTE_DE_FIT_DIR / "per_trial_signs.csv"
#: Agreement of the repository fit with the saved DE table
#: (``scripts/caste_de/parity_saved_de.py``).
CASTE_DE_PARITY_SAVED = CASTE_DE_FIT_DIR / "parity_saved.csv"
#: CellBender ambient profiles of the snRNA-seq libraries, frozen with md5s
#: (``scripts/caste_de/freeze_cellbender_ambient.py``).
CASTE_DE_AMBIENT_DIR = CASTE_DE_DIR / _SAVED_INPUTS_DIRNAME
#: BIMP v4.3 gene annotation (frozen copy; symbol, description, biotype per
#: gene_id; tab-separated).
BIMP_GENE_LOOKUP = CASTE_PROGRAMS_DIR / "inputs" / "BIMP_lookup.csv"
#: Recurrence of caste DEGs across cell-type lists (``si_deg_recurrence.py``,
#: read by ``snrna_controls.py``); no registered figure or table.
CASTE_DE_RECURRENCE = CASTE_DE_DIR / "cross_list"

#: Mushroom-body / optic-lobe Kenyon-cell calls and the compartment ceiling
#: (``scripts/kenyon/project_kc_populations_with_optic.py``,
#: ``kc_compartment_ceiling.py``; read by ``table_mb_ol_kc_labels.py``).
MB_OL_CALLS_DIR = RESULTS / "round4" / _MB_OL_CALLS_DIRNAME


# ── missing inputs ──────────────────────────────────────────────────────────────
#: README section that lists every input, its size and where it goes.
DATA_README = "README.md, section 'Data'"

#: Repository-relative prefix -> (what it is, site key or None when the file
#: goes at that path in the checkout). Longest match wins; it names the input in
#: :class:`MissingInputError`.
DATA_MAP: dict[str, tuple[str, str | None]] = {
    "results/tangram/": ("Tangram cell-type mapping of the atlas", None),
    "results/spatial_combined/": (
        "combined two-brain atlas object of the single-pass rebuild "
        "(scripts/identity/run_canonical_rebuild.sh prep)",
        None,
    ),
    "results/": (
        "an analysis output: run the analysis step that writes it (the paper "
        "Snakefile, scripts/paper/Snakefile, runs them before the generators)",
        None,
    ),
    "data/sn/": ("snRNA-seq reference AnnData", None),
    "pipelines/combined_atlas/data/": (
        "combined two-brain atlas object (pipelines/combined_atlas)",
        None,
    ),
    "pipelines/wholebrain/": (
        "per-brain Xenium object (pipelines/wholebrain/{queen,worker})",
        None,
    ),
    "pipelines/maldi/": ("MALDI-MSI input (pipelines/maldi)", None),
    "pipelines/subcellular/": ("subcellular localisation output", None),
    "pipelines/snrna_reference/": ("snRNA-seq reference pipeline output", None),
}


class MissingInputError(FileNotFoundError):
    """An input file is absent; the message says what it is and where it goes."""

    def __str__(self) -> str:
        return self.args[0] if self.args else ""


def missing_input(
    path: Path | str, *, what: str | None = None, site_key: str | None = None
) -> MissingInputError:
    """A :class:`MissingInputError` for ``path`` (returned, not raised)."""
    p = Path(path)
    try:
        full = Path(os.path.abspath(p if p.is_absolute() else REPO / p))
        rel = str(full.relative_to(REPO))
    except ValueError:
        rel = str(p)
    hit = max((k for k in DATA_MAP if rel.startswith(k)), key=len, default=None)
    if hit is not None:
        what = what or DATA_MAP[hit][0]
        site_key = site_key or DATA_MAP[hit][1]
    lines = [f"missing input: {rel}"]
    if what:
        lines.append(f"  what: {what}")
    if site_key:
        lines.append(
            f"  where: the path set by site key {site_key!r} "
            f"(${'BIMP_' + site_key.upper()}; template config/site.example.toml)"
        )
    else:
        lines.append(f"  where: {rel} in this checkout (a symlink is fine)")
    lines.append(f"  see: {DATA_README}")
    err = MissingInputError("\n".join(lines))
    err.filename = str(p)
    return err


def require_input(
    path: Path | str, *, what: str | None = None, site_key: str | None = None
) -> Path:
    """Return ``path`` if it exists, else raise :class:`MissingInputError`."""
    if not Path(path).exists():
        raise missing_input(path, what=what, site_key=site_key)
    return Path(path)


_H5_NAME = re.compile(r"name = '([^']+)'")


@contextlib.contextmanager
def explain_missing_inputs():
    """Re-raise a bare ``FileNotFoundError`` (pandas, h5py, open) inside the block
    as a :class:`MissingInputError` naming the file. Wrap a generator's main."""
    try:
        yield
    except MissingInputError:
        raise
    except FileNotFoundError as e:
        name = e.filename
        if name is None:
            m = _H5_NAME.search(str(e))
            name = m.group(1) if m else None
        if name is None:
            raise
        raise missing_input(name) from e

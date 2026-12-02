#!/usr/bin/env python3
"""Build the public-deposit staging tree (symlinks + manifests), read-only on sources.

Repo paths and the canonical objects come from bimp_st.paths, gitignored inputs
from this checkout or the ``data_repo`` checkout (``staging_layout.data_path``),
off-repo inputs from bimp_st.site keys. It never moves, renames or deletes a
source file: everything under the staging root is a symlink to a source, a small
tracked file copied as bytes (GeoJSON annotations, panel tables, the README), a
file an exporter wrote (``export_public_objects.py``,
``export_snrna_reference.py``), or a manifest written here. What the tree holds
and how to rebuild it: ``scripts/deposit/README.md``.

    PY=.venv/bin/python
    PYTHONPATH=src:scripts $PY scripts/deposit/build_staging.py --dry-run  # plan
    PYTHONPATH=src:scripts $PY scripts/deposit/build_staging.py --root <new dir>
    PYTHONPATH=src:scripts $PY scripts/deposit/build_staging.py --root <dir> --md5
    PYTHONPATH=src:scripts $PY scripts/deposit/check_staging.py --root <dir>

The exporters write into the same root first (Slurm; see
``scripts/deposit/run_deposit_exports.sh``). A link that already points
elsewhere, or a copied file whose bytes differ, stops the build: stage into a new
``--root`` rather than over an older tree.

Superseded objects (``results/tangram/_superseded``, the legacy Tangram
configuration and its column-fix runs: ``staging_layout.SUPERSEDED_MARKERS``),
``*_imputed.h5ad`` and the per-brain atlas objects with their stored multi-pass X
are deliberately absent; a plan that names a superseded source stops the build.
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / d) for d in ("src", "scripts")
]
from deposit.sd_cellranger_qc import RUNS as CB_RUNS  # noqa: E402
from deposit.staging_layout import (  # noqa: E402
    AS_IS_DIR,
    KNOWN_NOT_PRODUCED,
    PUBLIC_EXPORTER,
    PUBLIC_EXPORTS,
    PUBLIC_OUT,
    SUPP_DATA_PARENT,
    TEXT_SCAN_LIMIT,
    TEXT_SUFFIXES,
    data_path,
    scrub_text,
    superseded_marker,
)
from paper.manuscript_figure_registry import SUPPLEMENTARY_DATA  # noqa: E402

from bimp_st import paths  # noqa: E402
from bimp_st.site import get as site_path  # noqa: E402
from bimp_st.site import value as site_value  # noqa: E402

# Off-repo locations (bimp_st.site keys), resolved lazily: a dry run of one part
# should not need every key set.
REPO = paths.REPO
MD5_LIMIT = 5 * 1024**3
README = REPO / "scripts/deposit/README.md"


def staging_root():
    return site_path("deposit_staging")


def IT():
    return site_path("snrna_source")


def GENOMES():
    return site_path("genomes_dir")


XENIUM_RUNS = {
    "queen": "data/20251204__194847___20251204",
    "worker": "data/20260115__193720__20260115",
}
CROP_DIRS = {b: f"pipelines/wholebrain/{b}/data" for b in XENIUM_RUNS}
SN_RUNS = {  # cellranger multi run dir name, FASTQ dir, pool id
    "Trial1": (
        "Trial1_centralBrain_out/20260615_BIMP_QW_atlas_Trial1",
        "Trial1_cb",
        "BIMP_QW_snucAtlas_pool_A_1-4",
        "CentralBrain",
        "t1",
    ),
    "Trial2": (
        "Trial2_centralBrain_out/20260615_BIMP_QW_atlas_Trial2",
        "Trial2_cb",
        "BIMP_QW_snucAtlas_pool_A_5-8",
        "CentralBrain",
        "t2",
    ),
    "Trial3": (
        "Trial3_centralBrain_out/20260615_BIMP_QW_atlas_Trial3",
        "Trial3_cb",
        "BIMP_QW_snucAtlas_pool_A_9-12",
        "CentralBrain",
        "t3",
    ),
    "OpticLobe": (
        "opticLobe_out/20260615_BIMP_QW_atlas_OpticLobe",
        "opticLobe",
        "BIMP_QW_snucAtlas_pool_A_13-16",
        "OpticLobe",
        "OpticLobe",
    ),
}
CB_DIR = {
    "Trial1": "Trial1",
    "Trial2": "Trial2",
    "Trial3": "Trial3",
    "OpticLobe": "opticLobe",
}
OCM = {"Queen": "OB1|OB2", "Worker": "OB3|OB4"}
# The CellBender run each library's clustering read: the suffix of its output
# files, from sd_cellranger_qc.RUNS (the table the Supplementary Data prints).
CB_SUFFIX = {run: suffix for _tissue, run, _cr, _cb, suffix in CB_RUNS}
CB_SETTING = {"_halfLR_force": "half learning rate + force cells", "": "default"}


def cellbender_name(run: str, caste: str, kind: str) -> str:
    """File name of one CellBender output (``kind``: ``filtered.h5``,
    ``metrics.csv``) of the run the analysis read for ``run`` / ``caste``."""
    return f"BIMP_{caste}_{run}_CellbenderOut{CB_SUFFIX[run]}_{kind}"


CANONICAL_RUN = paths.CANONICAL_TANGRAM.name.removesuffix("_tangram.h5ad")
# Sidecars (column identity, eval metrics, gene tables) belong to one fit: the
# canonical object itself, or the ensemble's first seed.
SIDECAR_RUN = f"combined_clustered_{paths.CANONICAL_RUN_TAG}"
SEED_RUNS = [f"combined_clustered_{paths.tangram_fit_tag(s)}" for s in (43, 44)]
SMALL_RUN_FILES = [
    "column_identity.csv",
    "eval_metrics.json",
    "gene_scores.csv",
    "gene_split.json",
    "train_genes.csv",
]
#: The region-restricted comparator runs of the canonical configuration
#: (label-sensitivity SI), named through bimp_st.paths, never by a run tag.
REGION_RUNS = (
    (
        paths.CANONICAL_CENTRAL,
        "central-brain-only reference run (paths.CANONICAL_CENTRAL)",
    ),
    (paths.CANONICAL_OPTIC, "optic-lobe-only reference run (paths.CANONICAL_OPTIC)"),
    (
        paths.CANONICAL_STITCHED,
        "region-stitched labels composed from the central and optic runs "
        "(paths.CANONICAL_STITCHED)",
    ),
)
AS_IS_NOTE = (
    "as-is: X is the Tangram input (uns['tangram_spatial_input']), not "
    "expression; counts in layers['counts']; duplicate obs_names. The public "
    f"copy is {PUBLIC_OUT}/"
)

# Figure and number source tables (results-relative): the tables the figures
# plot and the quoted numbers are recomputed from. Where a per-cell analysis has
# a ten-seed mean (``paths.percell_mean``: ``<dir>__tenseed``), the quoted
# numbers read the mean, so that is what is staged
# (tests/test_deposit_staging.py checks that no plain sibling of a cited
# ``__tenseed`` table is listed).
_LOOCV_SCORES = str(paths.LOOCV_SCORES.relative_to(paths.RESULTS))
_LOOCV_RUN = str(paths.LOOCV_RUN.relative_to(paths.RESULTS))
_LOOCV_NULL_SUMMARY = str(paths.LOOCV_NULL_SUMMARY.relative_to(paths.RESULTS))
_LS = f"figures/si__tenseed/_cache_label_sensitivity_{paths.CANONICAL_TANGRAM_TAG}"
FIGURE_SOURCES = f"""
fig5_kc/kc_prob_mass_by_region.csv fig5_kc/morph_comp_by_region.csv
fig5_kc/morph_expectation_check.csv fig5_kc/morph_share_of_kc_mass.csv
fig5_kc/subzone_stats.csv figures/fig2/abundance_tangram_ct.csv
figures/fig2/atlas_vote_composition_by_caste.csv
region_composition/composition_by_region.csv
region_composition/composition_by_region_pooled.csv
region_composition/region_cell_counts.csv
figures/fig2/slice_composition.csv figures/fig2/sn_composition_by_caste.csv
{_LS}/label_sensitivity_obs.parquet
{_LS}/sccoda_combined.csv
{_LS}/sccoda_stitched.csv
figures/si/fig_s_kc_restricted_confidence_stats.json
figures/si__tenseed/fig_s_label_sensitivity_agreement.csv
figures/si/fig_s_probe_clusters_stats.json
figures/si__tenseed/fig_s_tangram_confidence_stats.json
figures/si/fig_s_vg_localization_stats.json
figures/si_percell_vs_vote__tenseed/fig_s_percell_vs_vote_stats.json
handoff/A_leiden_stability/leiden_stability.csv
caste_de/B_caste_benchmark_single_pass/caste_benchmark_counts.csv
handoff/C_antennal_lobe/adequacy/halo_summary.csv
handoff/C_antennal_lobe/adequacy/prevalence_under_hypotheses.csv
handoff/C_antennal_lobe__tenseed/step1_al_composition_agreement.csv
handoff/C_antennal_lobe__tenseed/step1_prevalence_scenarios.csv
handoff/C_antennal_lobe__tenseed/step2_classifier_metrics.csv
handoff/C_antennal_lobe__tenseed/step3_classifier_metrics.csv
handoff/C_antennal_lobe__tenseed/tracing_by_section.csv
handoff/tk_carryover/depth_bins.csv
handoff/tk_carryover/summary.csv nine_region/coverage.json
reframe/caste_sd_ratio/sd_ratios.csv
reframe/celltype_anatomy__tenseed/counts_percell_canonical17.csv
reframe/celltype_territory_check/summary.json reframe/cluster_vote_null/summary.csv
reframe/cluster_vote_purity/hierarchical_vote_clusters.csv
reframe/cluster_vote_purity/summary.json reframe/foldwise_leiden_v2/foldwise_leiden.csv
reframe/foldwise_leiden_v2_res2.0/foldwise_leiden.csv
reframe/kc5pop_negative_control/negcontrol_comparison.txt
reframe/kc_subcluster_separability/summary.json
reframe/kc_threshold__tenseed/definition_overlap.csv
reframe/kc_threshold__tenseed/threshold_sweep.csv
{_LOOCV_NULL_SUMMARY}
{_LOOCV_SCORES}
{_LOOCV_RUN}
reframe/mapping_ceiling/ceiling_per_type.csv reframe/mapping_ceiling/summary.json
reframe/panel_concordance_from_counts__tenseed/bulk.csv
reframe/panel_concordance_from_counts__tenseed/class_agreement.csv
reframe/panel_concordance_from_counts__tenseed/per_cell_type.csv
reframe/panel_concordance_from_counts__tenseed/per_gene.csv
reframe/posterior_resolution__tenseed/summary.json
reframe/region_prediction_3d_v2__tenseed/cross_z_diagnostics.csv
reframe/region_prediction_3d_v2__tenseed/summary_2d_vs_3d.csv
reframe/region_prediction_v3__tenseed/per_region_f1.csv
reframe/region_prediction_v3__tenseed/scheme_comparison.csv
reframe/spatial_coherence_c17__tenseed/summary.csv
reframe/spatial_relabel_test/vote_stability_decomposition.csv
reframe/tangram_seed_stability/percell_churn_by_group.csv
reframe/tangram_seed_stability/seed_accuracy.csv
reframe/tangram_seed_stability/seed_pair_agreement.csv
reframe/tangram_seed_stability/summary.csv
reframe/tk_3d_spillover_v2/distance_gradient_summary.csv
reframe/tk_3d_spillover_v2/per_section_fold.csv
reframe/tk_3d_spillover_v2/render_optic_tk_counts.csv
reframe/xenium_pct_expressing_confound/summary.json
regional_degs/composition_by_region.csv
""".split()
#: Per-region caste effects (scripts/caste_de/si_regional_degs.py
#: --single-pass, i.e. regional_degs_data.EFFECTS_DIR_SINGLE_PASS): one
#: normalize_total + log1p pass from counts. The plain results/regional_degs/
#: degs_*.csv are the earlier multi-pass tables.
REGIONAL_DEGS = "regional_degs/caste_effects_single_pass"

#: Tracked panel tables copied into the atlas record (data/panel).
PANEL_FILES = (
    "np31_to_v43_mapping.csv",
    "bimp_v43_gene_names.csv",
    "README_gene_names.md",
    "XeniumBrainPanel_BIMP+MGEN_vers2.csv",
)

SNRNA_OUT = "geo/snrna/processed/atlas"
SNRNA_EXPORTER = "scripts/deposit/export_snrna_reference.py"
#: Files export_snrna_reference.py writes into SNRNA_OUT (its OUTPUTS).
SNRNA_EXPORTS = {
    "BIMP_atlas_qw_combined.h5ad": "snRNA reference used by the manuscript (CB+OL, "
    "73,463 nuclei x 10,469 genes; layers['counts'] raw; display-name labels)",
    "BIMP_atlas_qw_CentralBrain.h5ad": "annotated central-brain atlas (3 trials x 2 "
    "castes; n=3 DESeq2 input; display-name labels)",
    "BIMP_atlas_qw_OpticLobe.h5ad": "annotated optic-lobe atlas (1 queen + 1 worker)",
    "snrna_reference_labels.csv.gz": "per-nucleus cell-type labels of the three "
    "objects (data/annotations/snrna_reference/labels.csv.gz)",
    "snrna_reference_labels_provenance.json": "source files and checks behind the "
    "label table",
    "EXPORT_REPORT_snrna.json": "counts and checks behind the exported objects",
    "README_LABELS.md": "what the cell-type label columns hold",
}


class Plan:
    def __init__(self):
        self.rows = []  # (staging_rel, source, description)
        self.copies = []  # (staging_rel, bytes, description, source label)
        self.missing = []  # (staging_rel, source)
        self.exports = []  # (staging_rel, description, exporter)

    def export(self, rel, desc, exporter):
        self.exports.append((rel, desc, exporter))

    def link(self, rel, src, desc):
        src = Path(src)
        if not src.exists():
            self.missing.append((rel, str(src)))
            return
        src = src.resolve()  # the file itself, not a path through symlinks
        if (
            src.is_file()
            and src.suffix in TEXT_SUFFIXES
            and src.stat().st_size < TEXT_SCAN_LIMIT
        ):
            data = src.read_bytes()
            clean = scrub_text(data)
            if clean != data:  # carries absolute paths: stage a scrubbed copy
                self.copy_bytes(
                    rel, clean, desc, f"{src} (absolute paths made repo-relative)"
                )
                return
        self.rows.append((rel, src, desc))

    def copy_bytes(self, rel, data, desc, source):
        self.copies.append((rel, data, desc, source))

    def copy_file(self, rel, path, desc):
        path = Path(path)
        label = tracked_label(path) if path.is_file() else None
        if label is None:  # absent, or not tracked: a reader could not find it
            self.missing.append((rel, f"{path} (absent or not tracked)"))
            return
        self.copy_bytes(rel, path.read_bytes(), desc, label)


def _git(*args):
    r = subprocess.run(
        ["git", "-C", str(REPO), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return r.stdout.decode().strip() if r.returncode == 0 else None


def tracked_label(path):
    """``<repo-relative path> @ <HEAD>`` for a tracked file, None for an untracked
    one (a copied file must be one a reader can find in the repository)."""
    rel = str(Path(path).resolve().relative_to(REPO.resolve()))
    head = _git("rev-parse", "HEAD")
    if head is None:  # not a git checkout (e.g. an exported snapshot)
        return rel
    if not _git("ls-files", "--error-unmatch", rel):
        return None
    return f"{rel} @ {head[:12]}"


# ---------------------------------------------------------------------------- GEO
def plan_geo(p: Plan):
    it = IT()
    for run, (rdir, fqdir, pool, tissue, _trial) in SN_RUNS.items():
        for rn in ("1", "4"):
            f = it / "data" / fqdir / f"3697__{pool}-read-{rn}.fastq.gz"
            p.link(
                f"geo/snrna/fastq/{run}/{f.name}",
                f,
                f"snRNA-seq FASTQ, GEM well {run} ({tissue}; queen OB1|OB2 + worker "
                "OB3|OB4 "
                f"on-chip multiplexed), read-{rn} "
                f"({'R1 28 bp barcode+UMI' if rn == '1' else 'R2 94 bp cDNA'})",
            )
        out = it / "out/aligned" / rdir / "outs"
        p.link(
            f"geo/snrna/processed/{run}/multi_config.csv",
            out / "config.csv",
            f"cellranger multi config for {run} (OCM barcode -> sample)",
        )
        p.link(
            f"geo/snrna/processed/{run}/qc_library_metrics.csv",
            out / "qc_library_metrics.csv",
            f"cellranger multi library QC for {run}",
        )
        for caste in ("Queen", "Worker"):
            sid = f"{run}_BIMP_{caste}"
            so = out / "per_sample_outs" / sid
            base = f"geo/snrna/processed/{run}/{sid}"
            p.link(
                f"{base}/sample_filtered_feature_bc_matrix.h5",
                so / "sample_filtered_feature_bc_matrix.h5",
                f"cellranger 10.0.0 filtered matrix, {sid} (BIMP_v4 + OGS v4.3 "
                "reference)",
            )
            p.link(
                f"{base}/sample_raw_feature_bc_matrix.h5",
                so / "sample_raw_feature_bc_matrix.h5",
                f"cellranger 10.0.0 raw matrix, {sid} (CellBender input)",
            )
            p.link(
                f"{base}/metrics_summary.csv",
                so / "metrics_summary.csv",
                f"cellranger metrics, {sid}",
            )
            cbd = it / "out/cellbender" / CB_DIR[run] / caste.lower()
            setting = CB_SETTING[CB_SUFFIX[run]]
            cb = cbd / cellbender_name(run, caste, "filtered.h5")
            p.link(
                f"{base}/cellbender_filtered.h5",
                cb,
                f"CellBender remove-background ({setting}) filtered output, {sid}; "
                f"source file {cb.name}",
            )
            p.link(
                f"{base}/cellbender_metrics.csv",
                cbd / cellbender_name(run, caste, "metrics.csv"),
                f"CellBender metrics ({setting}), {sid}",
            )
    # Written by export_snrna_reference.py (run it first), not linked: the
    # deposited objects carry the display-name labels of
    # data/annotations/snrna_reference.
    for name, desc in SNRNA_EXPORTS.items():
        p.export(f"{SNRNA_OUT}/{name}", desc, SNRNA_EXPORTER)

    for brain, rel in XENIUM_RUNS.items():
        run = data_path(rel)
        bundles = sorted(run.glob("output-XETG00151__*"))
        if not bundles:  # an absent run directory is a missing source, not zero
            p.missing.append((f"geo/xenium/{brain}/", f"{run}/output-XETG00151__*"))
        for d in bundles:
            p.link(
                f"geo/xenium/{brain}/{d.name}",
                d,
                f"Xenium Onboard Analysis output bundle ({brain}; directory; tar "
                "before upload)",
            )


# ---------------------------------------------------------------------------- Zenodo
def check_source_table(rel):
    """Refuse scCODA source tables that still carry placeholder values.

    An older writer stored p_adj 0.001/0.5 and a shared log2fc of 0.0 for every
    category that scCODA did not select; neither is a computed value. A missing
    file is reported by the manifest, not here.
    """
    path = REPO / "results" / rel
    if path.name != "abundance_tangram_ct.csv" or not path.exists():
        return
    import pandas as pd

    d = pd.read_csv(path)
    cod = d[d["method"].eq("scCODA")] if "method" in d.columns else d.iloc[0:0]
    if cod.empty:
        return
    placeholder_p = "p_adj" in cod and cod["p_adj"].notna().any()
    placeholder_fc = cod.loc[~cod["credible"].astype(bool), "log2fc"].eq(0).any()
    if placeholder_p or placeholder_fc:
        raise SystemExit(
            f"{rel} holds scCODA placeholder values (p_adj or a shared log2fc of "
            "0.0); delete it and rerun scripts/regions/caste_comparison_sccoda.py"
        )


def plan_zenodo(p: Plan):
    T = paths.TANGRAM_DIR
    a = AS_IS_DIR
    p.link(
        f"{a}/{CANONICAL_RUN}_tangram.h5ad",
        paths.CANONICAL_TANGRAM,
        "canonical Tangram ensemble (paths.CANONICAL_TANGRAM); " + AS_IS_NOTE,
    )
    if SIDECAR_RUN != CANONICAL_RUN:
        p.link(
            f"{a}/{SIDECAR_RUN}_tangram.h5ad",
            T / f"{SIDECAR_RUN}_tangram.h5ad",
            "first-seed fit of the canonical ensemble (owns the sidecars below); "
            + AS_IS_NOTE,
        )
    for f in SMALL_RUN_FILES:
        p.link(
            f"{a}/{SIDECAR_RUN}_{f}",
            T / f"{SIDECAR_RUN}_{f}",
            f"canonical Tangram run sidecar: {f}",
        )
    for run in SEED_RUNS:
        p.link(
            f"{a}/seed_replicates/{run}_tangram.h5ad",
            T / f"{run}_tangram.h5ad",
            "seed fit of the canonical configuration (stability check); " + AS_IS_NOTE,
        )
        for f in ("eval_metrics.json", "gene_scores.csv"):
            if not (T / f"{run}_{f}").exists():
                continue  # labels-only fits write neither
            p.link(
                f"{a}/seed_replicates/{run}_{f}",
                T / f"{run}_{f}",
                f"seed replicate sidecar: {f}",
            )
    for obj, desc in REGION_RUNS:
        p.link(f"{a}/region_reference_runs/{obj.name}", obj, f"{desc}; " + AS_IS_NOTE)
        stem = obj.name.removesuffix("_tangram.h5ad")
        for f in ("column_identity.csv", "gene_split.json", "train_genes.csv"):
            side = T / f"{stem}_{f}"
            if side.exists():  # the stitched object is composed, not fitted
                p.link(
                    f"{a}/region_reference_runs/{side.name}",
                    side,
                    f"region run sidecar: {f}",
                )
    NR = paths.RESULTS / "nine_region"
    p.link(
        f"{a}/region_flags.parquet",
        NR / "region_flags.parquet",
        "per-cell region flags keyed by (slice_name, cell_id), nullable booleans (NA "
        "= untraced)",
    )
    p.link(
        f"{a}/coverage.json",
        NR / "coverage.json",
        "region coverage counts (eight/seven-region blocks)",
    )
    p.link(
        f"{a}/region_crops_sidecars",
        NR / "crops",
        "per-crop region-flag sidecars (directory)",
    )
    # The per-brain eight-region objects are exported (X rebuilt as one pass from
    # counts), not linked: their stored X is normalised more than once. The raw
    # per-crop h5ads are not staged (2.8-3.5 GB each, uns['image'] embeds the
    # morphology crop); the public exports carry their raw-um coordinates.
    for name, desc in PUBLIC_EXPORTS.items():
        p.export(f"{PUBLIC_OUT}/{name}", desc, PUBLIC_EXPORTER)

    for f in PANEL_FILES:
        p.copy_file(
            f"zenodo/Z1_atlas/panel/{f}",
            REPO / "data/panel" / f,
            "Xenium panel: probe -> BIMP v4.3 id crosswalk, gene names (data/panel)",
        )

    m = "zenodo/Z2_maldi"
    for sid in ("queen_80524", "worker_80642"):
        p.link(
            f"{m}/processed/aligned_{sid}.h5ad",
            data_path(f"pipelines/maldi/data/aligned_{sid}.h5ad"),
            f"MALDI-MSI per-spot peptide intensities, PASTE3-aligned, {sid} "
            "(fig:neuropeptide_spatial input)",
        )
        p.link(
            f"{m}/processed/volume_{sid}.zarr",
            data_path(f"pipelines/maldi/data/volume_{sid}.zarr"),
            f"MALDI 20 um voxel volume, {sid} (directory; "
            "fig:neuropeptide_spatial input)",
        )
        n = sid.split("_")[1]
        for f in (
            f"aligned_panel_princeton_{n}.h5ad",
            f"features_princeton_{n}_ppm15.parquet",
            f"ionimg_princeton_{n}_ppm15.h5",
        ):
            p.link(
                f"{m}/processed/princeton_pipeline/{f}",
                data_path(f"pipelines/maldi/raw_extraction/ion_out/{f}"),
                f"imzML-derived sNPF@974.5891 / Tk2@993.4757 panel, {sid} "
                "(fig:neuropeptide_spatial caste difference)",
            )
        maldi_raw = site_path("maldi_raw")
        p.link(
            f"{m}/raw_imzml/princeton_{n}.imzML",
            maldi_raw / f"Princeton_imzmls/princeton_{n}.imzML",
            f"raw MALDI imzML header, {sid}",
        )
        p.link(
            f"{m}/raw_imzml/princeton_{n}.ibd",
            maldi_raw / f"Princeton_imzmls/princeton_{n}.ibd",
            f"raw MALDI imzML binary, {sid} (exceeds Zenodo 50 GB record limit on "
            "its own)",
        )

    r = SUPP_DATA_PARENT  # also the resources record
    p.link(
        f"{r}/microct/Z1224-18TF_Segmentation-Interpolated.tif",
        data_path("data/microct/Z1224-18TF_Segmentation-Interpolated.tif"),
        "micro-CT worker brain volume (THIRD-PARTY, K. Pfeiffer, unpublished): "
        "deposit only with written permission",
    )
    p.link(
        f"{r}/webviz_bundle",
        data_path("viewer/pages/data"),
        "exported web-atlas data (viewer/export_data.py; cells, per-gene files, "
        "histology tiles); directory",
    )
    for rel in FIGURE_SOURCES:
        check_source_table(rel)
        p.link(
            f"{r}/figure_source_data/{rel}",
            REPO / "results" / rel,
            "manuscript figure/number source table",
        )
    degs = sorted(glob.glob(str(REPO / "results" / REGIONAL_DEGS / "degs_*.csv")))
    if not degs:
        p.missing.append(
            (f"{r}/figure_source_data/{REGIONAL_DEGS}/", f"results/{REGIONAL_DEGS}")
        )
    for f in degs:
        p.link(
            f"{r}/figure_source_data/{REGIONAL_DEGS}/{os.path.basename(f)}",
            f,
            "per-region caste effects (single-pass expression)",
        )
    # Supplementary Data: the registry's files, as written into results/;
    # check_staging.py compares them with the copies in the LaTeX sources.
    for ms_rel, res_rel in SUPPLEMENTARY_DATA.items():
        p.link(
            f"{r}/{ms_rel}",
            REPO / res_rel,
            "Supplementary Data (manuscript_figure_registry.SUPPLEMENTARY_DATA)",
        )

    # GeoJSON annotations: the tracked set the region flags read (v4).
    ann = REPO / "data/annotations"
    p.copy_file(
        "zenodo/Z1_atlas/annotations_v4/README.md",
        ann / "README.md",
        "what the annotation sets are (data/annotations/README.md)",
    )
    for brain in ("queen", "worker"):
        files = sorted((ann / brain / "v4").glob("*.geojson"))
        if not files:
            p.missing.append((f"zenodo/Z1_atlas/annotations_v4/{brain}/", str(ann)))
        for f in files:
            p.copy_file(
                f"zenodo/Z1_atlas/annotations_v4/{brain}/{f.name}",
                f,
                f"hand-drawn region polygons, {brain} (QuPath pixels, 0.2125 um/px)",
            )
    p.copy_file("README.md", README, "what the staging tree holds and how to rebuild")


# ---------------------------------------------------------------------------- NCBI
def plan_ncbi(p: Plan):
    G = IT() / "src/reference_genome/genome"
    genomes = GENOMES()
    p.link(
        "ncbi/assembly/BIMP_genome_v4.fasta",
        G / "BIMP_genome_v4.fasta",
        "BIMP_v4 assembly, 19 scaffolds (the cellranger mkref input)",
    )
    p.link(
        "ncbi/annotation/BIMP_OGS_v4.3.gtf",
        G / "BIMP_OGS_v4.3.gtf",
        "BIMP OGS v4.3 gene models (GTF; NCBI needs GFF3/.sqn via table2asn)",
    )
    p.link(
        "ncbi/sra_candidates/hic_3346__Hi-C_BIMP_Brain_3__BIMP-HI-C-Full-read-1.fastq.gz",
        genomes
        / "2025_BIMPv3+CAL/hic/3346__Hi-C_BIMP_Brain_3__BIMP-HI-C-Full-read-1.fastq.gz",
        "CANDIDATE proximity-ligation reads for the assembly (to be confirmed)",
    )
    p.link(
        "ncbi/sra_candidates/hic_3346__Hi-C_BIMP_Brain_3__BIMP-HI-C-Full-read-4.fastq.gz",
        genomes
        / "2025_BIMPv3+CAL/hic/3346__Hi-C_BIMP_Brain_3__BIMP-HI-C-Full-read-4.fastq.gz",
        "CANDIDATE proximity-ligation reads for the assembly (to be confirmed)",
    )
    p.link(
        "ncbi/sra_candidates/pacbio_5875_hifi_reads",
        genomes / "2025_BIMPv3+CAL/hifi/5875__hifi_reads",
        "CANDIDATE PacBio HiFi reads (directory; to be confirmed)",
    )
    p.link(
        "ncbi/sra_candidates/pacbio_5876_hifi_reads",
        genomes / "2025_UMB+CAL_secondCell/5876__hifi_reads",
        "CANDIDATE PacBio HiFi reads, second cell (directory; to be confirmed)",
    )


# ---------------------------------------------------------------------------- GEO sheet
def geo_sheet(root):
    # Author-confirmed metadata with no default: an unset key stops here with
    # an error naming it (bimp_st.site; template config/site.example.toml).
    individuals = site_value("snrna_individuals_per_sample")
    instrument = site_value("snrna_instrument")
    it = IT()
    rows = []
    # per-crop cell counts in the canonical atlas (slice_name -> n), written by
    # a one-off read of obs['slice_name']; optional, the column stays blank without it
    atlas_cells = {}
    f = root / "_tools/atlas_cells_per_slice.csv"
    if f.exists():
        for r in csv.DictReader(open(f)):
            atlas_cells[r["slice_name"]] = int(r["n_cells"])
    hdr = [
        "sample_name",
        "title",
        "source_name",
        "organism",
        "assay",
        "caste",
        "trial_or_batch",
        "tissue",
        "brain_region",
        "individuals",
        "sex",
        "age",
        "library_strategy",
        "chemistry",
        "gem_well_or_slide",
        "multiplex_barcodes",
        "cellranger_sample_id",
        "raw_files",
        "raw_file_md5",
        "processed_files",
        "instrument",
        "read_lengths",
        "reference",
        "cells_called_by_pipeline",
        "cells_in_published_object",
        "notes",
    ]
    md5 = {}
    for line in (it / "data/md5sum.txt").read_text().splitlines():
        h, n = line.split()
        md5[n] = h
    atlas_counts = {
        "Queen_t1": 6208,
        "Queen_t2": 8971,
        "Queen_t3": 8825,
        "Worker_t1": 9681,
        "Worker_t2": 8368,
        "Worker_t3": 11177,
        "Queen_OpticLobe": 12312,
        "Worker_OpticLobe": 7921,
    }  # BIMP_atlas_qw_combined.h5ad obs['sample']
    for run, (rdir, _fqdir, pool, tissue, trial) in SN_RUNS.items():
        out = it / "out/aligned" / rdir / "outs"
        ocm_cells = {}
        for r in csv.reader(open(out / "qc_library_metrics.csv")):
            if len(r) == 6 and r[4] == "Cells per OCM barcode":
                ocm_cells[r[3]] = int(r[5])
        fq = [f"3697__{pool}-read-1.fastq.gz", f"3697__{pool}-read-4.fastq.gz"]
        for caste in ("Queen", "Worker"):
            sid = f"{run}_BIMP_{caste}"
            cells = None
            for r in csv.reader(
                open(out / "per_sample_outs" / sid / "metrics_summary.csv")
            ):
                if len(r) == 6 and r[0] == "Cells" and r[4] == "Cells":
                    cells = r[5]
            obs = ocm_cells
            bcs = OCM[caste]
            rows.append(
                {
                    "sample_name": f"snRNA_{caste}_{trial}",
                    "title": f"B. impatiens {caste.lower()} {tissue} snRNA-seq {trial}",
                    "source_name": f"{tissue} nuclei",
                    "organism": "Bombus impatiens",
                    "assay": "snRNA-seq",
                    "caste": caste.lower(),
                    "trial_or_batch": trial,
                    "tissue": "brain",
                    "brain_region": "central brain"
                    if tissue == "CentralBrain"
                    else "optic lobes",
                    "individuals": individuals,
                    "sex": "female",
                    "age": "worker ~10 d post-eclosion; queen = colony foundress",
                    "library_strategy": "RNA-Seq (single-nucleus)",
                    "chemistry": "10x GEM-X Single Cell 3' v4 (polyA) OCM",
                    "gem_well_or_slide": f"{run} ({pool})",
                    "multiplex_barcodes": f"{bcs} (cells/OCM: "
                    + ", ".join(f"{b}={obs.get(b)}" for b in bcs.split("|"))
                    + ")",
                    "cellranger_sample_id": sid,
                    "raw_files": "; ".join(fq)
                    + "  [SHARED with the other caste of this GEM well]",
                    "raw_file_md5": "; ".join(md5.get(f, "?") for f in fq),
                    "processed_files": (
                        f"{sid}/sample_filtered_feature_bc_matrix.h5; "
                        f"{sid}/cellbender_filtered.h5"
                    ),
                    "instrument": instrument,
                    "read_lengths": "R1 28; R2 94",
                    "reference": "BIMP_v4 + OGS v4.3 (cellranger 10.0.0 mkref)",
                    "cells_called_by_pipeline": cells,
                    "cells_in_published_object": atlas_counts[f"{caste}_{trial}"],
                    "notes": (
                        "Index-read FASTQs (I1/I2) not retained in delivery; core "
                        "demultiplexed by dual index."
                    ),
                }
            )
    for brain, rel in XENIUM_RUNS.items():
        crops = {}
        datadir = data_path(CROP_DIRS[brain])
        found = sorted(datadir.glob("output-XETG00151__*.h5ad"))
        if not found:  # the sheet's crop list and cell counts would go blank
            raise SystemExit(f"no per-crop h5ads under {datadir} for the GEO sheet")
        for h in found:
            stem = h.name[:-5]
            region_key = tuple(stem.split("__")[1:3])  # (slide, Region_N)
            crops.setdefault(region_key, []).append(stem)
        for d in sorted(data_path(rel).glob("output-XETG00151__*")):
            exp = json.loads((d / "experiment.xenium").read_text())
            key = tuple(d.name.split("__")[1:3])
            stems = crops.get(key, [])
            n_pub = sum(atlas_cells.get(st, 0) for st in stems) if atlas_cells else ""
            rows.append(
                {
                    "sample_name": (
                        f"xenium_{brain}_{exp['slide_id']}_{exp['region_name']}"
                    ),
                    "title": (
                        f"B. impatiens {brain} brain Xenium slide {exp['slide_id']} "
                        f"{exp['region_name']}"
                    ),
                    "source_name": "fresh-frozen brain, 10 um serial coronal sections",
                    "organism": "Bombus impatiens",
                    "assay": "Xenium In Situ",
                    "caste": brain,
                    "trial_or_batch": exp["run_name"].strip("_"),
                    "tissue": "whole brain",
                    "brain_region": "whole brain (serial sections)",
                    "individuals": "1",
                    "sex": "female",
                    "age": "worker ~10 d post-eclosion; queen = colony foundress",
                    "library_strategy": "OTHER (in situ imaging)",
                    "chemistry": (
                        f"Xenium chemistry {exp.get('chemistry_version')}; "
                        f"{exp.get('segmentation_stain')}"
                    ),
                    "gem_well_or_slide": (
                        f"slide {exp['slide_id']}, {exp['region_name']}"
                    ),
                    "multiplex_barcodes": "",
                    "cellranger_sample_id": "",
                    "raw_files": f"{d.name}.tar",
                    "raw_file_md5": "deferred",
                    "processed_files": (
                        "cell_feature_matrix.h5; cells.parquet; "
                        "cell_boundaries.parquet (in bundle)"
                    ),
                    "instrument": (
                        f"Xenium Analyzer {exp['instrument_sn']} (sw "
                        f"{exp['instrument_sw_version']}, "
                        f"{exp['analysis_sw_version']})"
                    ),
                    "read_lengths": "",
                    "reference": (
                        f"custom panel {exp['panel_name']} "
                        f"({exp['panel_design_id']}, "
                        f"{exp['panel_num_targets_custom']} genes; BIMP vNP3.1 IDs)"
                    ),
                    "cells_called_by_pipeline": exp.get("num_cells"),
                    "cells_in_published_object": n_pub,
                    "notes": "sections (crops) in this capture region: "
                    f"{','.join(st.rsplit('_', 1)[-1] for st in stems) or '?'}; "
                    "experiment.xenium says "
                    f"panel_organism={exp.get('panel_organism')} "
                    "(designer template, not the species)",
                }
            )
    return hdr, rows


# ---------------------------------------------------------------------------- write
def dir_size(path):
    total, n = 0, 0
    for dp, _, fs in os.walk(path, followlinks=False):
        for f in fs:
            try:
                total += os.lstat(os.path.join(dp, f)).st_size
                n += 1
            except OSError:
                pass
    return total, n


def core_md5s():
    """basename -> md5 from the md5sum.txt files the sequencing core delivered."""
    out = {}
    for f in (IT() / "data/md5sum.txt", GENOMES() / "2025_BIMPv3+CAL/hic/md5sum.txt"):
        if f.exists():
            for line in f.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2:
                    out[os.path.basename(parts[1])] = parts[0]
    return out


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(16 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def build_plan() -> Plan:
    p = Plan()
    plan_geo(p)
    plan_zenodo(p)
    plan_ncbi(p)
    bad = [
        (rel, str(src))
        for rel, src, _ in p.rows
        if superseded_marker(rel) or superseded_marker(src)
    ]
    if bad:
        raise SystemExit(f"plan names superseded sources: {bad[:5]}")
    return p


def required_missing(p: Plan, root: Path, allow=()) -> list[tuple[str, str]]:
    """Planned items that are absent, exporter outputs not yet written under
    ``root`` included, less ``staging_layout.KNOWN_NOT_PRODUCED`` and ``allow``."""
    miss = list(p.missing)
    miss += [
        (rel, f"{exporter} --run --staging {root}")
        for rel, _, exporter in p.exports
        if not (root / rel).is_file() or (root / rel).is_symlink()
    ]
    ok = set(KNOWN_NOT_PRODUCED) | set(allow)
    return [(rel, src) for rel, src in miss if rel.rstrip("/") not in ok]


def _human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def print_plan(p: Plan, root: Path):
    """The plan with sizes, totals per record and what changes against ``root``'s
    MANIFEST.tsv. Reads only."""
    totals = {}

    def add(rel, size):
        top = "/".join(rel.split("/")[:2]) if "/" in rel else rel
        n, s = totals.get(top, (0, 0))
        totals[top] = (n + 1, s + size)

    for rel, src, _ in p.rows:
        if src.is_dir():
            size, n = dir_size(src)
            note = f"directory, {n} files"
        else:
            size, note = src.stat().st_size, "file"
        add(rel, size)
        print(f"link    {rel}  <-  {src}  [{_human(size)}; {note}]")
    for rel, data, _, source in p.copies:
        add(rel, len(data))
        print(f"copy    {rel}  <-  {source}  [{_human(len(data))}]")
    for rel, _, exporter in p.exports:
        f = root / rel
        if f.is_symlink():
            have = "a link from an older staging: export into a new --root"
        elif f.is_file():
            have = f"present in --root, {_human(f.stat().st_size)}"
        else:
            have = "not yet written"
        add(rel, f.stat().st_size if f.is_file() and not f.is_symlink() else 0)
        print(f"export  {rel}  <-  {exporter}  [{have}]")
    for rel, src in p.missing:
        why = KNOWN_NOT_PRODUCED.get(rel.rstrip("/"))
        tag = f"known not produced: {why}" if why else "REQUIRED: a build stops"
        print(f"MISSING {rel}  <-  {src}  [{tag}]")
    print("\nTotals by record (exports counted only where already written):")
    for top in sorted(totals):
        n, s = totals[top]
        print(f"  {top:32s} {n:5d} items  {_human(s)}")
    n = len(p.rows) + len(p.copies) + len(p.exports)
    print(
        f"  {'all':32s} {n:5d} items  {_human(sum(s for _, s in totals.values()))}; "
        f"{len(p.missing)} missing sources"
    )
    man = root / "MANIFEST.tsv"
    if not man.exists():
        print(f"\n{root} has no MANIFEST.tsv; nothing to compare.")
        return
    old = {r["staging_path"]: r for r in csv.DictReader(open(man), delimiter="\t")}
    new = {rel: str(src) for rel, src, _ in p.rows}
    new.update({rel: src for rel, _, _, src in p.copies})
    new.update({rel: exp for rel, _, exp in p.exports})
    new.update({rel: src for rel, src in p.missing})
    dropped = sorted(set(old) - set(new))
    added = sorted(set(new) - set(old))
    linked = {rel for rel, _, _ in p.rows}
    moved = sorted(r for r in set(old) & linked if p_rows_src(old[r]) != new[r])
    broken = []
    for r in old:
        f = root / r
        if os.path.islink(f) and not os.path.exists(f):
            broken.append((r, os.readlink(f)))
    print(f"\nAgainst {man}: {len(old)} rows now, {len(new)} planned.")
    print(f"  broken links in that tree: {len(broken)}")
    for r, t in sorted(broken):
        print(f"    BROKEN  {r} -> {t}")
    print(f"  dropped from the plan: {len(dropped)}")
    for r in dropped:
        print(f"    DROP    {r}  (was {p_rows_src(old[r])})")
    print(f"  new in the plan: {len(added)}")
    for r in added:
        print(f"    NEW     {r}  <-  {new[r]}")
    print(f"  same path, new source: {len(moved)}")
    for r in moved:
        print(f"    SOURCE  {r}: {p_rows_src(old[r])}  ->  {new[r]}")


def p_rows_src(row):
    return row.get("source_path", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=None, help="default: site key")
    ap.add_argument("--md5", action="store_true", help="md5 every regular file < 5 GB")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan (sources, sizes, changes against --root); write nothing",
    )
    ap.add_argument(
        "--check-sources",
        action="store_true",
        help="exit non-zero if a required linked or copied source is missing "
        "(exporter outputs not counted); write nothing",
    )
    ap.add_argument(
        "--allow-missing",
        action="append",
        default=[],
        metavar="STAGING_PATH",
        help="build although this planned item is absent (repeatable); "
        "staging_layout.KNOWN_NOT_PRODUCED is always allowed",
    )
    args = ap.parse_args()
    root = args.root or staging_root()

    p = build_plan()
    if args.dry_run:
        print_plan(p, root)
        return
    if args.check_sources:  # before the exports: every linked or copied source
        miss = [
            (rel, src)
            for rel, src in required_missing(p, root, args.allow_missing)
            if rel not in {e[0] for e in p.exports}
        ]
        for rel, src in miss:
            print(f"  MISSING {rel} <- {src}", file=sys.stderr)
        if miss:
            raise SystemExit(f"{len(miss)} required source(s) missing")
        print(f"all {len(p.rows) + len(p.copies)} linked and copied sources present")
        return
    # every planned item is required: stop before writing anything
    miss = required_missing(p, root, args.allow_missing)
    if miss:
        for rel, src in miss:
            print(f"  MISSING {rel} <- {src}", file=sys.stderr)
        raise SystemExit(
            f"{len(miss)} required source(s) missing; nothing written (produce them, "
            "or pass --allow-missing for one that is knowingly left out)"
        )
    geo_sheet(root)  # fails now, not after the links, on unset metadata keys

    old = {}
    man = root / "MANIFEST.tsv"
    if man.exists():  # keep md5s already computed
        for r in csv.DictReader(open(man), delimiter="\t"):
            old[r["staging_path"]] = r
    core = core_md5s()
    out_rows = []
    for rel, src, desc in p.rows:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            if os.readlink(dst) != str(src):
                raise SystemExit(
                    f"{dst} already links to {os.readlink(dst)}, not {src}; stage "
                    "into a new --root"
                )
        elif dst.exists():
            raise SystemExit(f"{dst} exists and is not a symlink; refusing to touch it")
        else:
            os.symlink(src, dst)
        if src.is_dir():
            size, n = dir_size(src)
            md5 = f"deferred (directory, {n} files)"
        else:
            size = src.stat().st_size
            prev = old.get(rel, {})
            if (
                prev.get("md5", "").strip()
                and len(prev["md5"]) == 32
                and prev.get("size_bytes") == str(size)
                and prev.get("source_path") == str(src)
            ):
                md5 = prev["md5"]
            elif src.name in core:
                md5 = core[src.name]  # from the sequencing core's md5sum.txt
            elif size >= MD5_LIMIT:
                md5 = "deferred"
            elif args.md5:
                md5 = md5sum(src)
            else:
                md5 = "pending"
        out_rows.append([rel, str(src), size, md5, desc])
    for rel, data, desc, source in p.copies:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or (dst.exists() and dst.read_bytes() != data):
            raise SystemExit(
                f"{dst} exists with other content; stage into a new --root"
            )
        if not dst.exists():
            dst.write_bytes(data)
        out_rows.append([rel, source, len(data), hashlib.md5(data).hexdigest(), desc])
    for rel, desc, exporter in p.exports:
        dst = root / rel
        if dst.is_symlink():
            raise SystemExit(
                f"{dst} is a symlink from an older staging; remove it and run "
                f"{exporter}"
            )
        if not dst.is_file():
            p.missing.append((rel, f"{exporter} --run --staging {root}"))
            continue
        size = dst.stat().st_size
        md5 = md5sum(dst) if args.md5 and size < MD5_LIMIT else "pending"
        out_rows.append([rel, exporter, size, md5, desc])
    with open(man, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["staging_path", "source_path", "size_bytes", "md5", "description"])
        w.writerows(out_rows)
    for top in ("geo", "zenodo", "ncbi"):
        sub = [r for r in out_rows if r[0].startswith(top + "/")]
        (root / top).mkdir(parents=True, exist_ok=True)
        with open(root / top / "MANIFEST.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(
                ["staging_path", "source_path", "size_bytes", "md5", "description"]
            )
            w.writerows(sub)
    hdr, rows = geo_sheet(root)
    with open(root / "geo_metadata_draft.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_exp = sum((root / rel).is_file() for rel, _, _ in p.exports)
    print(
        f"{len(p.rows)} links, {len(p.copies)} copied files, {n_exp} exported "
        f"files, {len(p.missing)} missing sources"
    )
    for rel, src in p.missing:
        print(f"  MISSING {rel} <- {src}", file=sys.stderr)


if __name__ == "__main__":
    main()

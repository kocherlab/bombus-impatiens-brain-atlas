#!/usr/bin/env python
"""Supplementary Data CSVs: data tables for the reader to look up.

Data the reader looks up rather than reads as part of an argument go out as CSV files
(``supplementary_data/<slug>.csv`` beside the LaTeX sources), with a one-line entry each
in the Supplementary Information's Supplementary Data list. File names carry no
number: LaTeX numbers the items (with \\suppdata) in order of first citation, and
``manuscript_figure_registry.SUPPLEMENTARY_DATA_ITEMS`` holds that order, the slugs
and the labels. ``deposit/export_numbered_si.py`` writes numbered copies for a
journal from the .aux files of a LaTeX build.

Nothing is recomputed here. Each file is a renamed, LaTeX-free view of a table an
analysis script already wrote, plus Drosophila ortholog columns:

  panel_key                  results/handoff/D_tables/S1_panel_key.csv
                             (gene_annotation/tables_s1_s2.py)
  xenium_qc_metrics          the per-capture-region Xenium Ranger metrics_summary.csv
                             files, read by atlas/si_xenium_run_qc.py::load_metrics
  snrna_populations_top50    results/handoff/D_tables/S2_snrna_annotations.csv and
                             snrna_markers_top50.csv (both gene_annotation/tables_s1_s2.py)
  cnmf_program_caste         results/caste_programs/pipeline/fig3_inputs/
                             joint_k50_caste.csv and program_labels.csv
                             (caste_de/cnmf_gsea/fig3_inputs.py)
  regional_caste_de          results/round4/regional_degs/caste_effects/
                             supp_table_caste_effects_by_region.csv
                             (caste_de/regional_deg_table.py)
  glia_caste_de_top10        results/caste_de/glia_top10/glia_top10_degs.csv
                             (caste_de/table_glia_top10_degs.py)
  regional_caste_benchmark   results/caste_de/regional_benchmark_table/
                             regional_caste_benchmark_table.csv
                             (caste_de/table_regional_caste_benchmark.py)
  glia_subtype_caste_de_top10  results/caste_de/glia_subtype_top10/
                             glia_subtype_top10_degs.csv
                             (caste_de/table_glia_subtype_top10_degs.py)
  snrna_markers_top500       results/handoff/D_tables/snrna_markers_top500_canonical17.csv
                             (gene_annotation/snrna_markers_top500.py)
  spatial_markers_top500     results/handoff/D_tables/spatial_markers_top500.csv
  spatial_measured_gene_scores  results/handoff/D_tables/spatial_markers_panel_scores.csv
                             (both gene_annotation/spatial_markers_top500.py)
  snrna_annotation_markers   author-curated, not generated: copied byte for byte from
                             data/sn_annotation/snrna_annotation_markers.csv, checked
                             against the md5 in
                             manuscript_figure_registry.CURATED_SUPPLEMENTARY_DATA

Orthologs: the panel key and the regional table (panel genes only) carry the panel
key's curated calls; the other gene tables carry the genome-wide reciprocal best hit
of ``results/round5/glia_labels/v43_dmel_rbh.csv.gz`` (gene_annotation/
genome_dmel_orthologs.py), only where the call is a reciprocal best hit, except the
glial-subtype table, which carries the reciprocal best hits of
``data/panel/bimp_v43_gene_names.csv`` as its generator writes them.

Items in ``SUPPLEMENTARY_DATA_UNCITED`` are written and documented like the others
but listed apart in SUPPLEMENTARY_DATA.md until the text cites them.

Writes only results/supplementary_data/ (the files named in
manuscript_figure_registry.SUPPLEMENTARY_DATA plus SUPPLEMENTARY_DATA.md). Copy the
directory into supplementary_data/ of the LaTeX sources;
verify_manuscript_figures.py byte-compares the two.

    PYTHONPATH=src:scripts .venv/bin/python scripts/deposit/supplementary_data_csvs.py
"""

# ruff: noqa: E501  (README text strings)
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from paper.manuscript_figure_registry import (  # noqa: E402
    CURATED_SUPPLEMENTARY_DATA,
    SUPPLEMENTARY_DATA_ITEMS,
    SUPPLEMENTARY_DATA_UNCITED,
)

from bimp_st.cluster_labels import (  # noqa: E402
    UNRESOLVED_TYPE_KEY,
    UNRESOLVED_TYPE_NAME,
    _norm_ct,
)
from bimp_st.genes import GENE_SYMBOLS, read_panel_crosswalk  # noqa: E402
from bimp_st.paths import (  # noqa: E402
    CASTE_DE_DIR,
    CASTE_PROGRAMS_DIR,
    PANEL_CROSSWALK,
    explain_missing_inputs,
)

D = ROOT / "results" / "handoff" / "D_tables"
REGDEG = (
    ROOT
    / "results"
    / "round4"
    / "regional_degs"
    / "caste_effects"
    / "supp_table_caste_effects_by_region.csv"
)
CNMF = CASTE_PROGRAMS_DIR / "pipeline" / "fig3_inputs"
GLIA10 = CASTE_DE_DIR / "glia_top10" / "glia_top10_degs.csv"
REGBENCH = (
    CASTE_DE_DIR / "regional_benchmark_table" / "regional_caste_benchmark_table.csv"
)
GLIASUB = CASTE_DE_DIR / "glia_subtype_top10" / "glia_subtype_top10_degs.csv"
RBH = ROOT / "results" / "round5" / "glia_labels" / "v43_dmel_rbh.csv.gz"
MAP = PANEL_CROSSWALK
OUT = Path(os.environ.get("SD_OUT", ROOT / "results" / "supplementary_data"))
FLOAT = "%.6g"
# Replicated program x cell type call (label_swap_null.py; the stars in panel D of
# fig:caste_de): one sign in all three trials, |mean| >= 0.5 SD, weakest trial
# >= 0.25 SD, usage >= 2%.
CNMF_MEAN_MIN, CNMF_WEAKEST_MIN, CNMF_USE_MIN = 0.5, 0.25, 2.0


# Published file name and LaTeX label of each Supplementary Data item, by slug, in
# first-citation order, then the items not yet cited.
CITED_ITEMS = [d.slug for d in SUPPLEMENTARY_DATA_ITEMS]
UNCITED_ITEMS = [d.slug for d in SUPPLEMENTARY_DATA_UNCITED]
NAME = {d.slug: f"{d.slug}.csv" for d in SUPPLEMENTARY_DATA_ITEMS}
NAME |= {d.slug: f"{d.slug}.csv" for d in SUPPLEMENTARY_DATA_UNCITED}
LABEL = {d.slug: d.label for d in SUPPLEMENTARY_DATA_ITEMS}
LABEL |= {d.slug: d.label for d in SUPPLEMENTARY_DATA_UNCITED}

# Regional DE region keys -> display names, in the order of the registered table.
REGIONS = {
    "kc_ic": "Small-type compartment",
    "kc_nc": "Large-type compartment",
    "kc_oc": "Class II compartment",
    "lamina": "Lamina",
    "medulla": "Medulla",
    "lobula": "Lobula",
}
# All eight traced regions (regional_caste_benchmark): the six above, then the two
# regions without matched coverage.
BENCH_REGIONS = REGIONS | {"al": "Antennal lobe", "central_complex": "Central complex"}
# spatial_markers_top500.py region names -> the same paper names.
SPATIAL_REGIONS = {
    "Small-type": "Small-type compartment",
    "Large-type": "Large-type compartment",
    "Class II": "Class II compartment",
}
TYPO = {"serotinergic": "serotonergic", "seritonergic": "serotonergic"}

# Xenium Ranger metrics_summary.csv fields, one row per capture region.
QC_FIELDS = [
    "median_transcripts_per_cell",
    "median_genes_per_cell",
    "num_cells_detected",
    "adjusted_negative_control_probe_rate",
    "adjusted_negative_control_codeword_rate",
    "negative_control_probe_counts_per_control_per_cell",
    "estimated_number_of_false_positive_transcripts_per_cell",
    "fraction_transcripts_decoded_q20",
    "fraction_transcripts_assigned",
    "decoded_transcripts_per_100um2",
]


def rbh_orthologs() -> pd.DataFrame:
    """v4.3 gene -> Drosophila ortholog, reciprocal best hits only."""
    r = pd.read_csv(RBH, dtype=str, keep_default_na=False)
    ok = r.call.str.startswith("reciprocal best hit")
    r = r[ok].set_index("gene")
    return pd.DataFrame(
        {
            "dmel_ortholog_symbol": r.dmel_symbol.str.replace(
                "Dmel\\", "", regex=False
            ),
            "dmel_flybase_id": r.dmel_FBgn,
            "dmel_ortholog_call": r.call,
        }
    )


def add_rbh(df: pd.DataFrame, orth: pd.DataFrame, after: str) -> pd.DataFrame:
    o = orth.reindex(df.gene_id).fillna("").reset_index(drop=True)
    df = df.reset_index(drop=True)
    i = df.columns.get_loc(after) + 1
    for k, c in enumerate(o.columns):
        df.insert(i + k, c, o[c])
    return df


NAME_COLUMNS = (
    "symbol",
    "description",
    "ncbi_protein_name",
    "gene_name",
    "display_name",
)


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Presentation fixes shared by every file: protein names garbled in the design
    sheet and annotation, the current name of BIMP_v4.3_006191, and leading-edge
    ratios split into two counts (Excel reads "11/19" as a date)."""
    df = df.copy()
    for c in df.columns.intersection(NAME_COLUMNS):
        for old, new in (
            ("LOW QUALITY PROTEIN_ ", ""),
            ("_cytosine-5_-", "(cytosine-5)-"),
            ("_ ", ", "),
        ):
            df[c] = df[c].map(
                lambda v, a=old, b=new: v.replace(a, b) if isinstance(v, str) else v
            )
        if "symbol" in df.columns:  # design sheet cuts "glutamate [NMDA] receptor ..."
            cut = (df.symbol == "Nmdar1") & (df[c] == "glutamate")
            df.loc[cut, c] = "glutamate [NMDA] receptor subunit 1"
        if "gene_id" in df.columns and c != "description":
            hit = (df.gene_id.str.lower() == "bimp_v4.3_006191") & (df[c] == "GlyRα1")
            df.loc[hit, c] = GENE_SYMBOLS["bimp_v4.3_006191"]
    if "tag_pct" in df.columns:
        counts = df.tag_pct.str.split("/", expand=True)
        at = df.columns.get_loc("tag_pct")
        df = df.drop(columns="tag_pct")
        if "n_leading_edge" not in df.columns:
            df.insert(at, "n_leading_edge", counts[0])
        df.insert(at, "n_genes_in_set", counts[1])
    return df


def write(
    slug: str, df: pd.DataFrame, float_format: str | None = FLOAT
) -> pd.DataFrame:
    # Cell-type values print as the figures do: the renamed reference cluster
    # (cluster_labels.UNRESOLVED_TYPE_KEY) under UNRESOLVED_TYPE_NAME.
    df = tidy(df)
    for c in df.columns:
        if df[c].dtype == object:
            hit = df[c].map(
                lambda v: isinstance(v, str) and _norm_ct(v) == UNRESOLVED_TYPE_KEY
            )
            if hit.any():
                df.loc[hit, c] = UNRESOLVED_TYPE_NAME
    df.to_csv(
        OUT / NAME[slug], index=False, float_format=float_format, encoding="utf-8"
    )
    return df


# snRNA caste tables. The builders (ported from the
# analysis notebook and out/fig4_supp scripts) keep the saved tables' columns and
# full float precision. The two tables that depend on the DE fit read the repo's
# fit (``source="repo"``: pyDESeq2 0.5.4, ~ trial + caste, caste_de_blocked_all.py,
# bimp_st.paths.CASTE_DE_FINE), the one fit behind fig:caste_de and every DE
# number. The saved pyDESeq2 0.5.2 fit (``source="saved"``) is kept for
# comparison only (bimp_st.paths.CASTE_DE_PARITY_SAVED).
CNMF_GSEA_DIR = ROOT / "scripts" / "caste_de" / "cnmf_gsea"
SNRNA_SOURCE = "repo"
# EGAPx inputs: rebuilt from the run's own parameter file
# (data/genome/egapx_run_params.yaml) by deposit/sd_egapx_inputs.py. The short-read
# table reproduces the author-supplied sheet byte for byte (checked there).


def snrna_caste_tables() -> dict[str, pd.DataFrame]:
    sys.path.insert(0, str(CNMF_GSEA_DIR))
    sys.path.insert(0, str(ROOT / "scripts" / "deposit"))
    import sd_cellranger_qc
    import sd_celltype_go
    import sd_program_go
    import sd_pseudobulk_degs

    return {
        "snrna_caste_degs": sd_pseudobulk_degs.build(SNRNA_SOURCE),
        "snrna_caste_gsea_celltypes": sd_celltype_go.build(SNRNA_SOURCE),
        "cnmf_program_go_terms": sd_program_go.build("repo"),
        "snrna_library_qc": sd_cellranger_qc.build(),
    }


def blank(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str)


def curated_copy(slug: str) -> pd.DataFrame:
    """Copy an author-curated file (CURATED_SUPPLEMENTARY_DATA) to the output
    byte for byte, after checking it against its md5 pin. Returns the rows that
    carry a cluster, for the row count."""
    import hashlib

    src, md5 = CURATED_SUPPLEMENTARY_DATA[slug]
    raw = (ROOT / src).read_bytes()
    got = hashlib.md5(raw).hexdigest()
    if got != md5:
        raise SystemExit(
            f"{src} md5 {got} does not match the pin {md5} in "
            "manuscript_figure_registry.CURATED_SUPPLEMENTARY_DATA: re-pin it "
            "after reviewing the change"
        )
    (OUT / NAME[slug]).write_bytes(raw)
    df = pd.read_csv(ROOT / src, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key = df.columns[0]
    return df[df[key] != ""].reset_index(drop=True)


def xenium_qc() -> pd.DataFrame:
    """One row per capture region plus the median over the 32 (the values the
    Results quote), from the Xenium Ranger metrics files."""
    from atlas.si_xenium_run_qc import load_metrics

    cwd = Path.cwd()
    os.chdir(ROOT)  # load_metrics globs data/... relative to the repo root
    try:
        df = load_metrics()
    finally:
        os.chdir(cwd)
    q = df[["caste", "slide", "section"] + QC_FIELDS].rename(
        columns={"section": "capture_region"}
    )
    q["false_positives_pct_of_median_transcripts"] = (
        100
        * q["estimated_number_of_false_positive_transcripts_per_cell"]
        / q["median_transcripts_per_cell"]
    )
    q = q.sort_values(["caste", "capture_region"]).reset_index(drop=True)
    med = q[QC_FIELDS + ["false_positives_pct_of_median_transcripts"]].median()
    pooled = pd.DataFrame(
        [{"caste": "all", "slide": "", "capture_region": f"median of {len(q)}", **med}]
    )
    return pd.concat([q, pooled], ignore_index=True)


def panel_key_corrections(pk: pd.DataFrame) -> pd.DataFrame:
    """Repair protein names garbled in the design sheet and three transmitter
    categories that contradict the gene's own name."""
    pk = pk.copy()
    name = pk.ncbi_protein_name.str.replace("LOW QUALITY PROTEIN_ ", "", regex=False)
    name = name.str.replace("_cytosine-5_-", "(cytosine-5)-", regex=False)
    name[pk.symbol == "Nmdar1"] = "glutamate [NMDA] receptor subunit 1"
    pk["symbol"] = pk.symbol.str.replace("LOW QUALITY PROTEIN_ ", "", regex=False)
    pk["ncbi_protein_name"] = name
    ach = pk.ncbi_protein_name.str.contains("acetylcholine receptor") & (
        pk.category == "serotonergic"
    )
    for c in (
        "category",
        "molecular_class",
        "circuit_sender",
        "circuit_receiver",
    ):
        pk.loc[ach, c] = pk.loc[ach, c].replace("serotonergic", "cholinergic")
    pk.loc[ach, "relevance"] = "acetylcholine binding"
    tbh = pk.symbol == "Tbh"
    for c in (
        "category",
        "molecular_class",
        "circuit_sender",
        "circuit_receiver",
    ):
        pk.loc[tbh, c] = pk.loc[tbh, c].replace("dopaminergic", "octopaminergic")
    pk.loc[tbh, "relevance"] = "octopamine synthesis"
    # repo marks all glia; the design sheet reads "optic lobe?"
    repo = pk.symbol == "repo"
    pk.loc[repo, ["category", "anatomical_marker"]] = "pan-glia"
    # "Fab4" is an internal design-sheet label with no meaning to a reader
    pk.loc[pk.relevance == "Fab4", "relevance"] = ""
    return pk


def coverage_note(r: pd.Series) -> str:
    """Sections without the region, per brain: untraced (null flag) or traced and
    holding none of its cells; blank when the region has cells on every section."""
    out = []
    for b in ("queen", "worker"):
        tot, unt = r[f"n_sections_total_{b}"], r[f"n_sections_untraced_{b}"]
        empty = tot - unt - r[f"n_sections_with_cells_{b}"]
        if unt:
            out.append(f"{b}: {unt} of {tot} sections untraced")
        if empty:
            out.append(f"{b}: {empty} of {tot - unt} sections hold no region cells")
    return "; ".join(out)


def regional_benchmark(s1: pd.DataFrame) -> pd.DataFrame:
    """Eight regions x 101 panel genes, ranked within a region by |log2FC| over
    the benchmark."""
    rb = pd.read_csv(REGBENCH)
    assert len(rb) == len(BENCH_REGIONS) * 101 and set(rb.region) == set(BENCH_REGIONS)
    k = s1.set_index("v43_id")
    rb["ratio"] = rb.log2fc_worker_over_queen.abs() / rb.benchmark_p95
    rb["order"] = rb.region.map({r: i for i, r in enumerate(BENCH_REGIONS)})
    rb = rb.sort_values(
        ["order", "ratio", "gene_id"], ascending=[True, False, True], kind="mergesort"
    )
    rb["rank_in_region"] = rb.groupby("region").cumcount() + 1
    sn = rb.snrna_log2fc_worker_over_queen
    same = (sn * rb.log2fc_worker_over_queen) > 0
    t = pd.DataFrame(
        {
            "region": rb.region.map(BENCH_REGIONS),
            "region_class": rb.region_class,
            "rank_in_region": rb.rank_in_region,
            "gene_id": rb.gene_id,
            "xenium_probe_id": rb.xenium_probe_id,
            "symbol": rb.gene_id.map(k.symbol),
            "description": rb.gene_id.map(k.protein),
            "dmel_ortholog_symbol": rb.gene_id.map(k.dmel_symbol),
            "dmel_flybase_id": rb.gene_id.map(k.dmel_flybase_id),
            "dmel_ortholog_method": rb.gene_id.map(k.dmel_method),
            "log2_fold_change_worker_over_queen": rb.log2fc_worker_over_queen,
            "slice_consistency": rb.slice_consistency,
            "mean_expression_queen": rb.mean_queen,
            "mean_expression_worker": rb.mean_worker,
            "benchmark_p95_abs_log2_fold_change": rb.benchmark_p95,
            "ratio_to_benchmark": rb.ratio,
            "exceeds_benchmark": rb.exceeds_benchmark.astype(bool),
            "region_median_log2_fold_change": rb.region_median_log2fc,
            "log2_fold_change_centred": rb.log2fc_centred,
            "benchmark_p95_centred": rb.benchmark_p95_centred,
            "exceeds_benchmark_centred": rb.exceeds_benchmark_centred.astype(bool),
            "snrna_comparator": rb.snrna_comparator.map(
                {"Kenyon_cells": "Kenyon cells", "all": "all central brain nuclei"}
            ),
            "snrna_log2_fold_change_worker_over_queen": sn,
            "snrna_adjusted_p_value": rb.snrna_padj,
            "same_direction_as_snrna": same.where(
                sn.notna() & (sn != 0) & (rb.log2fc_worker_over_queen != 0)
            ),
            "cells_queen": rb.n_cells_queen,
            "cells_worker": rb.n_cells_worker,
            "sections_queen": rb.n_sections_queen,
            "sections_worker": rb.n_sections_worker,
            "sections_total_queen": rb.n_sections_total_queen,
            "sections_total_worker": rb.n_sections_total_worker,
            "sections_untraced_queen": rb.n_sections_untraced_queen,
            "sections_untraced_worker": rb.n_sections_untraced_worker,
            "benchmark_null_draws": rb.n_null_draws,
            "coverage_note": rb.apply(coverage_note, axis=1),
        }
    )
    assert t.region.notna().all() and t.symbol.notna().all()
    assert t.snrna_comparator.notna().all()
    return t


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    orth = rbh_orthologs()
    s1 = pd.read_csv(D / "S1_panel_key.csv", dtype=str, keep_default_na=False)
    out: dict[str, pd.DataFrame] = {}

    # ---- Xenium panel key ----------------------------------------------------------
    pk = pd.DataFrame(
        {
            "symbol": s1.symbol,
            "symbol_source": s1.symbol_source,
            "gene_id": s1.v43_id,
            "xenium_probe_id": s1.BIMP_NP_Symbol,
            "ncbi_gene": s1.loc_id,
            "ncbi_protein_name": s1.protein,
            "dmel_ortholog_symbol": s1.dmel_symbol,
            "dmel_flybase_id": s1.dmel_flybase_id,
            "dmel_ortholog_method": s1.dmel_method,
            "category": s1.marker_class,
            "relevance": s1.selection_category,
            "anatomical_marker": s1.anatomical_marker,
            "molecular_class": s1.molecular_class,
            "circuit_sender": s1.circuit_sender.replace(TYPO),
            "circuit_receiver": s1.circuit_receiver.replace(TYPO),
            "in_snrna_reference": s1.in_snrna_reference.map(
                {"True": "yes", "False": "no"}
            ),
            "probe_note": s1.probe_note,
        }
    )
    pk = panel_key_corrections(pk)
    assert len(pk) == 101 and pk.in_snrna_reference.isin(["yes", "no"]).all()
    out["xenium_panel_key"] = write("xenium_panel_key", pk)

    # ---- Xenium run metrics per capture region ---------------------------------------
    qc = xenium_qc()
    assert len(qc) == 33 and set(qc.caste) == {"queen", "worker", "all"}
    out["xenium_qc_metrics"] = write("xenium_qc_metrics", qc)

    # ---- snRNA populations, top 50 markers each -----------------------------------
    s2 = pd.read_csv(D / "S2_snrna_annotations.csv")
    top = pd.read_csv(D / "snrna_markers_top50.csv")
    assert set(top.cell_type) == set(s2.annotation), "population names differ"
    for r in s2.itertuples():  # S2's top-10 column is this file's ranks 1-10
        t10 = top[top.cell_type == r.annotation].sort_values("rank").gene_id.head(10)
        assert list(t10) == r.top10_gene_ids.split("; "), r.annotation
    pop = s2.set_index("annotation")
    top = top.assign(pid=top.cell_type.map(pop["id"])).sort_values(["pid", "rank"])
    p5 = pd.DataFrame(
        {
            "population_id": top.pid,
            "population": top.cell_type,
            "pooled_group": top.cell_type.map(pop.pooled_group),
            "nuclei_queen": top.cell_type.map(pop.n_queen),
            "nuclei_worker": top.cell_type.map(pop.n_worker),
            "panel_genes_in_top50": top.cell_type.map(pop.n_panel_in_top50),
            "rank": top["rank"],
            "gene_id": top.gene_id,
            "symbol": blank(top.symbol),
            "description": blank(top.description),
            "wilcoxon_score": top.score,
            "log2_fold_change": top.logfoldchange,
            "adjusted_p_value": top.pval_adj,
            "on_xenium_panel": top.on_panel.astype(bool),
        }
    )
    chk = p5[p5.on_xenium_panel].groupby("population").size()
    assert (chk.reindex(pop.index).fillna(0).astype(int) == pop.n_panel_in_top50).all()
    out["snrna_populations_top50"] = write(
        "snrna_populations_top50", add_rbh(p5, orth, "description")
    )

    # ---- cNMF program usage by caste, per cell type (snRNA-seq) ---------------------
    jc = pd.read_csv(CNMF / "joint_k50_caste.csv")
    lab = pd.read_csv(CNMF / "program_labels.csv").set_index("program")
    assert len(jc) == 650 and (jc.k == 50).all()
    eff = jc[["t1", "t2", "t3"]]
    rep_call = (
        jc.same.astype(bool)
        & (jc["mean"].abs() >= CNMF_MEAN_MIN)
        & (eff.abs().min(1) >= CNMF_WEAKEST_MIN)
        & (jc.usage_pct >= CNMF_USE_MIN)
    )
    assert int(rep_call.sum()) == 9, int(rep_call.sum())
    cn = pd.DataFrame(
        {
            "cell_type": jc.cell_type,
            "program": jc.program,
            "effect_trial_1": jc.t1,
            "effect_trial_2": jc.t2,
            "effect_trial_3": jc.t3,
            "mean_effect": jc["mean"],
            "weakest_trial_abs_effect": jc.min_abs,
            "same_sign_all_trials": jc.same.astype(bool),
            "usage_pct": jc.usage_pct,
            "replicated": rep_call,
            "program_home_cell_type": jc.home,
            "program_home_fraction": jc.home_frac,
            "program_label": jc.program.map(lab.label).fillna(""),
            "program_label_go_id": jc.program.map(lab.go_id).fillna(""),
            "program_label_go_fdr": jc.program.map(lab.fdr),
        }
    ).sort_values(["program", "cell_type"])
    out["cnmf_program_caste"] = write("cnmf_program_caste", cn)

    # ---- regional queen vs worker panel DE (spatial arm) ----------------------------
    rd = pd.read_csv(REGDEG)
    m = read_panel_crosswalk()
    np2v = dict(zip(m.np31_id, m.v43_id, strict=True))
    rd["xenium_probe_id"] = rd.gene.str.split("|").str[0]
    rd["gene_id"] = rd.xenium_probe_id.map(np2v)
    assert rd.gene_id.notna().all()
    k = s1.set_index("v43_id")
    rd["order"] = rd.region.map({r: i for i, r in enumerate(REGIONS)})
    rd["absfc"] = rd.log2FC_worker_over_queen.abs()
    rd["abscons"] = rd.slice_consistency.abs()
    rd = rd.sort_values(
        ["order", "abscons", "absfc"], ascending=[True, False, False], kind="mergesort"
    )
    rd["rank_in_region"] = rd.groupby("region").cumcount() + 1
    r6 = pd.DataFrame(
        {
            "region": rd.region.map(REGIONS),
            "rank_in_region": rd.rank_in_region,
            "gene_id": rd.gene_id,
            "xenium_probe_id": rd.xenium_probe_id,
            "symbol": rd.gene_id.map(k.symbol),
            "description": rd.gene_id.map(k.protein),
            "dmel_ortholog_symbol": rd.gene_id.map(k.dmel_symbol),
            "dmel_flybase_id": rd.gene_id.map(k.dmel_flybase_id),
            "dmel_ortholog_method": rd.gene_id.map(k.dmel_method),
            "log2_fold_change_worker_over_queen": rd.log2FC_worker_over_queen,
            "slice_consistency": rd.slice_consistency,
            "mean_expression_queen": rd.mean_queen,
            "mean_expression_worker": rd.mean_worker,
            "sections_queen": rd.n_sections_queen,
            "sections_worker": rd.n_sections_worker,
            "cells_queen": rd.n_cells_queen,
            "cells_worker": rd.n_cells_worker,
        }
    )
    assert r6.region.notna().all() and r6.symbol.notna().all()
    out["regional_caste_de"] = write("regional_caste_de", r6)

    # ---- ten most significant pooled-glia caste DEGs (snRNA-seq) --------------------
    g = pd.read_csv(GLIA10, dtype={"apis_geneid": str}, keep_default_na=False)
    assert list(g["rank"]) == list(range(1, 11)), "expected the ten top glia DEGs"
    gd = g.short_description.where(~g.short_description.str.endswith("no annotation"))
    g10 = pd.DataFrame(
        {
            "rank": g["rank"],
            "gene_id": g.bimp_v43_id,
            "description": blank(gd),
            "gene_biotype": g.gene_biotype,
            "higher_in": g.direction.map({"queen-up": "queen", "worker-up": "worker"}),
            "log2_fold_change_queen_over_worker": g.log2FC_queen_over_worker,
            "adjusted_p_value": g.padj.astype(float),
            "on_xenium_panel": g.on_101_gene_panel.map({"yes": True, "no": False}),
        }
    )
    assert g10.higher_in.notna().all() and g10.on_xenium_panel.notna().all()
    out["glia_caste_de_top10"] = write(
        "glia_caste_de_top10", add_rbh(g10, orth, "gene_biotype")
    )

    # ---- all eight regions x 101 panel genes against the benchmark (spatial arm) ----
    out["regional_caste_benchmark"] = write(
        "regional_caste_benchmark", regional_benchmark(s1)
    )

    # ---- ten most significant caste DEGs per glial subtype (snRNA-seq) --------------
    gs = pd.read_csv(GLIASUB, dtype=str, keep_default_na=False)
    assert len(gs) == 40 and gs.groupby("cell_type").size().eq(10).all()
    gs10 = pd.DataFrame(
        {
            "cell_type": gs.cell_type,
            "rank": gs["rank"].astype(int),
            "gene_id": gs.gene_id,
            "description": gs.description,
            "gene_biotype": gs.gene_biotype,
            "higher_in": gs.higher_in,
            "log2_fold_change_queen_over_worker": gs.log2_fold_change_queen_over_worker.astype(
                float
            ),
            "adjusted_p_value": gs.adjusted_p_value.astype(float),
            "degs_in_cell_type": gs.degs_in_cell_type.astype(int),
            "genes_tested_in_cell_type": gs.genes_tested_in_cell_type.astype(int),
            "on_xenium_panel": gs.on_xenium_panel.map({"True": True, "False": False}),
        }
    )
    assert gs10.on_xenium_panel.notna().all()
    assert gs10.higher_in.isin(["queen", "worker"]).all()
    # Same ortholog table as the pooled-glia and marker files.
    out["glia_subtype_caste_de_top10"] = write(
        "glia_subtype_caste_de_top10", add_rbh(gs10, orth, "gene_biotype")
    )

    # ---- snRNA markers, 17 atlas types x 500 ---------------------------------------
    sn = pd.read_csv(D / "snrna_markers_top500_canonical17.csv")
    sn = pd.DataFrame(
        {
            "cell_type": sn.cell_type,
            "pooled_group": sn.pooled_group,
            "rank": sn["rank"],
            "gene_id": sn.gene_id,
            "symbol": blank(sn.symbol),
            "description": blank(sn.description),
            "wilcoxon_score": sn.score,
            "log2_fold_change": sn.logfoldchange,
            "adjusted_p_value": sn.pval_adj,
            "cohens_d": sn.cohens_d,
            "on_xenium_panel": sn.on_panel.astype(bool),
        }
    )
    out["snrna_markers_top500"] = write(
        "snrna_markers_top500", add_rbh(sn, orth, "description")
    )

    # ---- regional top 500, measured and inferred -----------------------------------
    sp = pd.read_csv(D / "spatial_markers_top500.csv")
    sp = pd.DataFrame(
        {
            "region": sp.region.replace(SPATIAL_REGIONS),
            "rank": sp["rank"],
            "gene_id": sp.gene_id,
            "symbol": blank(sp.symbol),
            "description": blank(sp.description),
            "basis": sp.basis,
            "cohens_d": sp.score,
            "log2_fold_change": sp.log2fc,
            "mean_expression_in_region": sp.mean_in,
            "mean_expression_elsewhere": sp.mean_out,
        }
    )
    out["spatial_markers_top500"] = write(
        "spatial_markers_top500", add_rbh(sp, orth, "description")
    )

    # ---- the 100 measured genes in every region ------------------------------------
    pn = pd.read_csv(D / "spatial_markers_panel_scores.csv")
    regs = [c for c in pn.columns if c not in ("gene_id", "symbol", "description")]
    pl = pn.melt(
        id_vars=["gene_id", "symbol", "description"],
        value_vars=regs,
        var_name="region",
        value_name="cohens_d",
    )
    pl["region_order"] = pl.region.map({r: i for i, r in enumerate(regs)})
    pl = pl.sort_values(["region_order", "cohens_d"], ascending=[True, False])
    pl["rank_among_measured"] = pl.groupby("region").cumcount() + 1
    pl = pd.DataFrame(
        {
            "region": pl.region.replace(SPATIAL_REGIONS),
            "rank_among_measured": pl.rank_among_measured,
            "gene_id": pl.gene_id,
            "symbol": blank(pl.symbol),
            "description": blank(pl.description),
            "cohens_d": pl.cohens_d,
        }
    )
    out["spatial_measured_gene_scores"] = write(
        "spatial_measured_gene_scores", add_rbh(pl, orth, "description")
    )

    for slug, df in snrna_caste_tables().items():
        out[slug] = write(slug, df, float_format=None)
    sys.path.insert(0, str(ROOT / "scripts" / "deposit"))
    import sd_egapx_inputs

    out["egapx_rnaseq_samples"] = write(
        "egapx_rnaseq_samples",
        sd_egapx_inputs.distinct_libraries(),
        float_format=None,
    )
    out["egapx_isoseq_flnc"] = write(
        "egapx_isoseq_flnc", sd_egapx_inputs.long_reads(), float_format=None
    )
    out["snrna_annotation_markers"] = curated_copy("snrna_annotation_markers")

    assert set(out) == set(NAME), set(NAME) ^ set(out)
    (OUT / "SUPPLEMENTARY_DATA.md").write_text(readme(out), encoding="utf-8")
    for s in NAME:
        p = OUT / NAME[s]
        print(f"{p.name}  {len(out[s])} rows  {p.stat().st_size / 1024:.0f} KiB")


# ---------------------------------------------------------------- README
def sd(slug: str) -> str:
    return f"`{NAME[slug]}`"


# One line per file, saying only what it holds.
ABOUT = {
    "xenium_panel_key": "The 101 Xenium probes: gene IDs, fly orthologs, design category",
    "xenium_qc_metrics": "Xenium run metrics per capture region; last row is the median",
    "snrna_populations_top50": "The 29 snRNA-seq populations: nuclei per caste and top 50 markers",
    "cnmf_program_caste": "Queen vs worker usage of 50 expression programs (cNMF) per cell type",
    "regional_caste_de": "Queen vs worker, 101 panel genes, six brain regions (Xenium)",
    "glia_caste_de_top10": "Top 10 caste-different genes, pooled glia (snRNA-seq)",
    "snrna_markers_top500": "Top 500 marker genes of each of the 17 cell types",
    "spatial_markers_top500": "Top 500 genes of each brain region",
    "spatial_measured_gene_scores": "100 panel genes (all but corazonin) in every region",
    "snrna_caste_degs": "Caste-different genes (FDR < 0.05) by central brain cell type (snRNA-seq)",
    "snrna_caste_gsea_celltypes": "GO enrichment of the caste contrast, every term tested",
    "egapx_rnaseq_samples": "RNA-seq libraries used to annotate the genome",
    "egapx_isoseq_flnc": "Iso-Seq read sets used to annotate the genome",
    "snrna_library_qc": "Cell Ranger metrics and CellBender settings per snRNA-seq sample",
    "snrna_annotation_markers": "Marker genes and references used to name the central brain clusters",
    "cnmf_program_go_terms": "GO terms enriched in the expression programs (FDR < 0.25)",
    "regional_caste_benchmark": "Regional queen vs worker differences vs differences within one brain",
    "glia_subtype_caste_de_top10": "Top 10 caste-different genes in each of four glial subtypes",
}


# Column -> meaning. COLUMNS holds names that mean the same in every file;
# FILE_COLUMNS overrides or adds per file. readme() fails on a column with neither.
COLUMNS = {
    "cell_type": "Cell type",
    "region": "Brain region (Kenyon cell compartments are named by their cell type)",
    "rank": "1 = top of this file's ranking",
    "gene_id": "*B. impatiens* gene ID (BIMP_v4.3); MT-* for mitochondrial genes",
    "symbol": "Gene name; blank if none",
    "description": "Gene product; blank if none",
    "gene_biotype": "Gene type (protein coding, lncRNA, ...)",
    "dmel_ortholog_symbol": "Fly ortholog name; blank if none was called or no name was retrieved",
    "dmel_flybase_id": "Fly ortholog FlyBase ID; blank if none was called",
    "dmel_ortholog_call": "Reciprocal best hit, one-to-one or one-to-many",
    "dmel_ortholog_method": "How the panel's fly ortholog was called",
    "xenium_probe_id": "Xenium panel probe ID",
    "on_xenium_panel": "Gene is one of the 101 panel genes",
    "pooled_group": "Broader group the cell type belongs to",
    "wilcoxon_score": "Wilcoxon test z-score, cell type vs all others",
    "log2_fold_change": "log2 fold change, this group vs the rest",
    "adjusted_p_value": "Benjamini-Hochberg adjusted P",
    "cohens_d": "Effect size: difference in means / pooled SD",
    "higher_in": "Caste with higher expression",
    "log2_fold_change_queen_over_worker": "Positive = higher in queens",
    "log2_fold_change_worker_over_queen": "Positive = higher in workers",
    "slice_consistency": "+1 = every worker section above every queen section; -1 = reverse",
    "mean_expression_queen": "Mean log-normalized expression, averaged over sections (queen)",
    "mean_expression_worker": "Same, worker",
    "rank_in_region": "Gene rank within the region",
    "cells_queen": "Queen cells used",
    "cells_worker": "Worker cells used",
    "sections_queen": "Queen sections used",
    "sections_worker": "Worker sections used",
    "program": "Expression program number",
    "go_id": "GO term ID",
    "term": "GO term name",
    "namespace": "BP (process), MF (function) or CC (component)",
    "NES": "Normalized enrichment score",
    "nominal_p": "Unadjusted P (1,000 permutations)",
    "n_genes_in_set": "Genes in the set",
    "n_leading_edge": "Genes of the set in the leading edge",
    "gene_pct": "Percent of the ranked list reached at the leading edge",
    "leading_edge_genes": "Genes driving the enrichment; a bare number is a BIMP_v4.3 ID",
}

FILE_COLUMNS = {
    "xenium_panel_key": {
        "symbol": "Gene name used in the paper",
        "symbol_source": "Where that name comes from",
        "ncbi_gene": "NCBI (LOC) gene ID",
        "ncbi_protein_name": "NCBI protein name",
        "category": "Cell type or signalling class marked; blank if none",
        "relevance": "Function the gene was chosen for; blank if none",
        "anatomical_marker": "Cell type or region marked; blank if none",
        "molecular_class": "Transmitter system or protein class; blank if none",
        "circuit_sender": "Signal the cells send; blank if none",
        "circuit_receiver": "Signal the cells receive; blank if none",
        "in_snrna_reference": "Gene is in the combined snRNA-seq reference",
        "probe_note": "Marks the two fatty acid synthase probes",
    },
    "xenium_qc_metrics": {
        "caste": "queen, worker, or all (median row)",
        "slide": "Xenium slide serial number (seven digits)",
        "capture_region": "Xenium output folder for the region",
        "median_transcripts_per_cell": "Median transcripts per cell",
        "median_genes_per_cell": "Median genes per cell",
        "num_cells_detected": "Cells detected",
        "adjusted_negative_control_probe_rate": "Negative control probe rate",
        "adjusted_negative_control_codeword_rate": "Negative control codeword rate",
        "negative_control_probe_counts_per_control_per_cell": "Negative control counts per control per cell",
        "estimated_number_of_false_positive_transcripts_per_cell": "Estimated false transcripts per cell",
        "fraction_transcripts_decoded_q20": "Fraction of transcripts with quality Q20 or better",
        "fraction_transcripts_assigned": "Fraction of Q20 transcripts assigned to a cell",
        "decoded_transcripts_per_100um2": "Assigned transcripts per 100 um2 of cell area",
        "false_positives_pct_of_median_transcripts": "False transcripts as % of median transcripts per cell",
    },
    "snrna_populations_top50": {
        "population_id": "Population number, paper order",
        "population": "Population name",
        "nuclei_queen": "Queen nuclei",
        "nuclei_worker": "Worker nuclei",
        "panel_genes_in_top50": "Panel genes among the 50 markers",
    },
    "cnmf_program_caste": {
        "effect_trial_1": "Queen minus worker usage, in SD, trial 1",
        "effect_trial_2": "Same, trial 2; blank for hemocytes (too few nuclei)",
        "effect_trial_3": "Same, trial 3",
        "mean_effect": "Mean of the trials",
        "weakest_trial_abs_effect": "Smallest absolute trial effect",
        "same_sign_all_trials": "All three trials agree in direction (False for hemocytes)",
        "usage_pct": "Mean program usage in this cell type (%)",
        "replicated": "Passes the replication rule above",
        "program_home_cell_type": "Cell type with the most total usage (favors abundant types)",
        "program_home_fraction": "Its share of the program's total usage",
        "program_label": "Figure label; blank if not shown; dagger = from top genes, no GO term",
        "program_label_go_id": "GO term behind the label",
        "program_label_go_fdr": "FDR of that term",
    },
    "cnmf_program_go_terms": {
        "in_figure": "Program is shown in the caste figure",
        "replicated_caste_effect": "Cell types passing the replication rule; blank if none",
        "FDR_all_GO_library": "FDR across all GO terms",
        "FDR_BP_only_library": "FDR across process terms only (figure programs)",
        "tier": "FDR band: below 0.05, 0.05 to 0.25, or no term",
        "n_leading_edge": "Number of leading-edge genes",
    },
    "regional_caste_benchmark": {
        "region_class": "statistical, statistical_no_pvalue (antennal lobe) or descriptive_only (central complex)",
        "rank_in_region": "1 = largest ratio to benchmark",
        "benchmark_p95_abs_log2_fold_change": "How much two halves of one brain differ (95th percentile)",
        "ratio_to_benchmark": "Absolute caste log2 fold change / benchmark",
        "exceeds_benchmark": "Ratio above 1 (a yardstick, not a significance test)",
        "region_median_log2_fold_change": "Median shift across all panel genes in the region",
        "log2_fold_change_centred": "Fold change after removing that shift",
        "benchmark_p95_centred": "Benchmark with each split centred the same way",
        "exceeds_benchmark_centred": "Centred fold change exceeds centred benchmark",
        "snrna_comparator": "snRNA-seq group compared: Kenyon cells for the three compartments, "
        "all central brain nuclei elsewhere",
        "snrna_log2_fold_change_worker_over_queen": "snRNA-seq fold change; positive = higher in workers",
        "snrna_adjusted_p_value": "snRNA-seq adjusted P",
        "same_direction_as_snrna": "Xenium and snRNA-seq agree in direction",
        "sections_total_queen": "All queen sections",
        "sections_total_worker": "All worker sections",
        "sections_untraced_queen": "Queen sections on slides with no outline for the region",
        "sections_untraced_worker": "Same, worker",
        "benchmark_null_draws": "Splits into contiguous half-blocks of sections",
        "coverage_note": "Sections missing the region, if any",
    },
    "glia_subtype_caste_de_top10": {
        "degs_in_cell_type": "Caste-different genes in this subtype",
        "genes_tested_in_cell_type": "Genes tested in this subtype",
    },
    "snrna_caste_degs": {
        "gene_name": "Annotation gene name; blank if none",
        "display_name": "Name, else description, else ID",
        "chromosome": "Chromosome",
        "direction": "Caste with higher expression",
        "baseMean": "Mean normalized counts (DESeq2)",
        "log2FoldChange": "Positive = higher in queens",
        "lfcSE": "Standard error of the fold change",
        "stat": "Wald statistic",
        "pvalue": "P value",
        "padj": "Benjamini-Hochberg adjusted P",
        "flag": "Rows to treat with care (photoreceptors, vitellogenin)",
    },
    "snrna_caste_gsea_celltypes": {
        "direction": "queen-up (NES > 0) or worker-up",
        "term": "GO term name; blank for GO IDs since merged into another",
        "namespace": "BP, MF or CC; blank for merged GO IDs",
        "leading_edge_genes": "Genes driving the enrichment (BIMP_v4.3 IDs)",
        "FDR_q": "FDR",
        "FWER_p": "Family-wise error P",
        "n_ranked": "Genes ranked",
    },
    "egapx_rnaseq_samples": {
        "#": "Row number",
        "Source": "NCBI SRA or in-house",
        "Sample": "Run or library name",
        "R1 file": "Read 1 file",
        "R2 file": "Read 2 file",
        "EGAPx entries": "Times the library appears in the annotation input",
    },
    "egapx_isoseq_flnc": {
        "egapx_set": "Read set name",
        "egapx_input_fasta": "FASTA given to the annotation pipeline",
        "smrt_link_flnc_bam": "Source BAM",
        "pacbio_bio_sample": "PacBio sample name",
        "barcode": "Barcode",
        "library": "Library name",
        "movie": "Movie name",
        "run_id": "Sequencing run ID",
        "smrt_cell_id": "SMRT Cell ID",
        "segmented_reads_with_primers": "Reads with both primers",
        "flnc_reads": "Full-length reads before the poly(A) filter",
        "flnc_polya_reads": "Of those, with a poly(A) tail (the set used)",
    },
    "snrna_library_qc": {
        "Tissue": "Central brain or optic lobe",
        "Run": "Trial",
        "Sample ID": "Sample name",
        "Caste": "Queen or worker",
        "Cells": "Nuclei called by Cell Ranger, before filtering",
        "Median UMI counts per cell": "Median UMIs per cell",
        "Median genes per cell": "Median genes per cell",
        "Number of reads in cells": "Reads in cells",
        "Total genes detected": "Genes detected",
        "Cellbender_Notes": "CellBender settings",
    },
    "snrna_annotation_markers": {
        "leiden cluster (res = 0.60)": "Cluster number",
        "lineage": "Broad lineage",
        "major_cellType": "Major cell type",
        "fine_cellType": "Fine cell type",
        "markers": "Marker genes used to name the cluster",
        "references": "Sources for those markers",
    },
}


def column_meaning(slug: str, col: str) -> str:
    if col in FILE_COLUMNS.get(slug, {}):
        return FILE_COLUMNS[slug][col]
    if col == "Confidently mapped reads in cells":
        return "Fraction of mapped reads in called cells (low = more ambient RNA)"
    if col.startswith(("Confidently mapped", "Mapped to")):
        return "Cell Ranger mapping fraction of reads (0-1)"
    return COLUMNS[col]


def readme(out: dict[str, pd.DataFrame]) -> str:
    sdeg = out["snrna_caste_degs"]
    n_deg_genes_text = sdeg[sdeg.cell_type != "Photoreceptors"].gene_id.nunique()
    pk = out["xenium_panel_key"]
    in_ref = int((pk.in_snrna_reference == "yes").sum())
    n_names = pk.symbol.str.replace(r" \(probe \d\)$", "", regex=True).nunique()
    npop = out["snrna_populations_top50"].population.nunique()
    assert set(ABOUT) == set(NAME), set(ABOUT) ^ set(NAME)
    have = set(out["cnmf_program_go_terms"].program.astype(int))
    none = ", ".join(str(p) for p in range(1, 51) if p not in have)
    notes = {
        "cnmf_program_go_terms": [
            f"Programs with no term at FDR < 0.25 have no rows ({none}), except "
            "program 18, shown in the figure, which has one empty row.",
        ],
        "xenium_panel_key": [
            f"{in_ref} of 101 probes are in the snRNA-seq reference (corazonin is missing from the optic lobe data).",
            "Two genes are both named fatty acid synthase, so there are 101 probes but "
            f"{n_names} distinct gene names.",
        ],
        "snrna_populations_top50": [
            f"The {npop} transcriptionally distinct populations. OL_1 to OL_13 are "
            "unannotated optic lobe subclusters.",
        ],
        "snrna_caste_degs": [
            f"The gene total quoted in the text ({n_deg_genes_text:,}) leaves out "
            "photoreceptors. Gene names are the genome annotation's; for the paper's "
            "panel names match `gene_id` in `xenium_panel_key.csv`.",
        ],
        "spatial_markers_top500": [
            "Measured means are log(1 + counts per 10,000); Inferred means are predicted "
            "from square-rooted reference expression, not measured. The two are on "
            "different scales.",
        ],
        "cnmf_program_caste": [
            "Replication rule: same direction in all three trials, |mean| >= 0.5 SD, "
            "the weakest trial >= 0.25 SD and mean usage >= 2 percent. Descriptive only: the "
            "smallest attainable permutation P is 0.25.",
        ],
        "regional_caste_de": [
            "No P values: there is one brain per caste.",
        ],
        "regional_caste_benchmark": [
            "No P values for the Xenium comparison: there is one brain per caste.",
        ],
    }
    by_wilcoxon = {"rank": "1 = highest Wilcoxon score in the cell type"}
    by_p = {"rank": "1 = smallest adjusted P"}
    extra = {
        "snrna_markers_top500": by_wilcoxon,
        "snrna_populations_top50": by_wilcoxon,
        "glia_caste_de_top10": by_p,
        "glia_subtype_caste_de_top10": by_p,
        "regional_caste_de": {
            "rank_in_region": "1 = most consistent across sections, then largest "
            "fold change",
        },
        "spatial_markers_top500": {
            "basis": "Measured (panel gene, Xenium counts) or Inferred (predicted from "
            "the snRNA-seq reference)",
            "rank": "1 = largest Cohen's d",
            "log2_fold_change": "log2((region mean + 0.001) / (mean elsewhere + 0.001))",
            "mean_expression_in_region": "Mean expression per cell in the region",
            "mean_expression_elsewhere": "Mean expression per cell elsewhere",
        },
        "spatial_measured_gene_scores": {
            "rank_among_measured": "Rank among the 100 measured genes in the region",
        },
    }
    L = [
        "# Supplementary Data",
        "",
        "CSV files, UTF-8, one header row. Methods are in the paper. Code: "
        "https://github.com/kocherlab/bombus-impatiens-brain-atlas",
        "",
        "**Caste fold changes:** `snrna_*` and `glia_*` files are queen/worker; every "
        "caste column in the `regional_*` files is worker/queen.",
        "",
        "**Fly orthologs:** `dmel_ortholog_call` columns are genome-wide reciprocal best "
        "hits; `dmel_ortholog_method` columns are the panel's curated calls, so a panel "
        "gene can be blank in one and filled in the other.",
        "",
        "| File | Contents | Rows |",
        "|---|---|---|",
        *[f"| {sd(s)} | {ABOUT[s]} | {len(out[s]):,} |" for s in CITED_ITEMS + UNCITED_ITEMS],
        "",
    ]
    for s in CITED_ITEMS + UNCITED_ITEMS:
        L += [f"## {sd(s)}", "", *[f"{n}\n" for n in notes.get(s, [])]]
        L += ["| Column | Meaning |", "|---|---|"]
        for c in out[s].columns:
            meaning = extra.get(s, {}).get(c) or column_meaning(s, c)
            L.append(f"| `{c}` | {meaning} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    with explain_missing_inputs():
        main()

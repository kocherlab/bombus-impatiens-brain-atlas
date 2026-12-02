#!/usr/bin/env python3
"""Spatial caste contrasts, region x panel gene, with the within-brain benchmark.

One row per region x Xenium panel probe (8 regions x 101 probes): the contrast and
benchmark of ``regional_caste_benchmark.py``, the median-centred variant of
``regional_caste_benchmark_offset.py``, the slice consistency of
``regional_deg_table.py``, the snRNA-seq comparator from the trial-blocked fit and
per-region cell, section and coverage counts.

Nothing is redefined. ``section_means``, ``l2fc``, ``split_half_null`` and the
constants (``SEED``, ``N_SPLITS``, ``CUT_Q``, ``MIN_SECTIONS``, ...) are imported
from ``regional_caste_benchmark.py`` and the rng stream is replayed in its order,
so the contrast, benchmark and exceedance equal the stored
``results/caste_de/B_caste_benchmark_single_pass/caste_benchmark_table.csv``
(asserted). The centred variant reuses the same split draws (as the offset script
does) and is asserted against
``B_caste_benchmark_offset_single_pass/offset_benchmark_table.csv``; the slice
consistency (rank-biserial r of the section means, as ``regional_degs_data.py``),
log2FC and cell and section counts are asserted against the 606 rows of
``round4/regional_degs/caste_effects/supp_table_caste_effects_by_region.csv``
(``regional_deg_table.py``, which must run first).

* log2FC = log2((worker + 0.01) / (queen + 0.01)) of the mean of per-section mean
  log-normalised ``.X`` (sections with >= 5 region cells): positive = worker-up.
  ``.X`` is rebuilt from the counts in ``.raw`` with one normalize-total (1e4) +
  log1p pass (``regional_caste_benchmark.expression``); the stored X of the
  nine-region objects was normalized twice.
* benchmark = 95th percentile of |log2FC| between a random contiguous half-block of
  sections (z order) and the rest of the same brain, 200 draws per brain with
  >= 4 sections, pooled. Exceeding it is not a significance test; no P value is
  computed for any spatial contrast (one brain per caste).
* centred: log2FC minus the region's median log2FC over the panel; each split draw
  centred on its own median.
* snRNA comparator (``~ trial + caste``, bimp_st.paths.CASTE_DE_COARSE):
  Kenyon_cells for the three Kenyon cell compartments, the all-nuclei central-brain
  pseudobulk (``all``) for every other region (the reference has no optic-lobe,
  antennal-lobe or central-complex type). Its log2FC is flipped to worker/queen.

Writes NEW files only, under results/caste_de/regional_benchmark_table/ (or
``--out``): ``regional_caste_benchmark_table.csv`` (written as Supplementary Data
by ``deposit/supplementary_data_csvs.py``) and ``region_coverage.csv``.

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/caste_de/table_regional_caste_benchmark.py [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from caste_de.regional_caste_benchmark import (
    ATLAS,
    CUT_Q,
    DESEQ,
    MIN_CELLS_PER_SLICE,
    MIN_SECTIONS,
    N_SPLITS,
    REGION_CELLTYPE,
    SEED,
    expression,
    l2fc,
    section_means,
)
from scipy.stats import mannwhitneyu

from bimp_st.genes import read_panel_crosswalk
from bimp_st.nine_region_common import (
    DESCRIPTIVE_ONLY_REGIONS,
    DESCRIPTIVE_REGIONS,
    NO_PVALUE_REGIONS,
)
from bimp_st.paths import CASTE_DE_DIR, REPO

OUT = CASTE_DE_DIR / "regional_benchmark_table"
STORED = CASTE_DE_DIR / "B_caste_benchmark_single_pass" / "caste_benchmark_table.csv"
STORED_OFFSET = (
    CASTE_DE_DIR / "B_caste_benchmark_offset_single_pass" / "offset_benchmark_table.csv"
)
STORED_CONSISTENCY = (
    REPO
    / "results/round4/regional_degs/caste_effects"
    / "supp_table_caste_effects_by_region.csv"
)
SN_ALL = "all"  # the all-nuclei central-brain pseudobulk of the blocked fit


def split_draws(S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Signed log2FC of N_SPLITS contiguous half-blocks vs the rest, (N_SPLITS, G).

    Draws the block starts with the same rng calls, in the same order, as
    ``regional_caste_benchmark.split_half_null`` (whose output is the absolute
    value of this)."""
    k = S.shape[0]
    h = k // 2
    out = np.empty((N_SPLITS, S.shape[1]))
    for i in range(N_SPLITS):
        start = rng.integers(0, k - h + 1)
        sel = np.zeros(k, bool)
        sel[start : start + h] = True
        out[i] = l2fc(S[sel].mean(0), S[~sel].mean(0))
    return out


def slice_consistency(Sq: np.ndarray, Sw: np.ndarray) -> np.ndarray:
    """Rank-biserial r of the section means, 1 - 2 U_queen / (n_q n_w), per gene."""
    nq, nw = Sq.shape[0], Sw.shape[0]
    out = np.full(Sq.shape[1], np.nan)
    for g in range(Sq.shape[1]):
        if Sq[:, g].std() == 0 and Sw[:, g].std() == 0:
            continue
        u = mannwhitneyu(Sq[:, g], Sw[:, g], alternative="two-sided").statistic
        out[g] = 1 - 2 * u / (nq * nw)
    return out


def coverage(a: ad.AnnData, region: str) -> dict:
    """Cells and sections of a region in one brain; untraced (null) kept apart."""
    s = a.obs[f"in_{region}"]
    per = pd.DataFrame(
        {
            "sl": a.obs["slice_name"].astype(str).to_numpy(),
            "na": s.isna().to_numpy(),
            "in": s.to_numpy(dtype=bool, na_value=False),
        }
    )
    g = per.groupby("sl")
    untraced = g["na"].all()
    vc = per.loc[per["in"], "sl"].value_counts()
    return dict(
        n_sections_total=int(per.sl.nunique()),
        n_sections_untraced=int(untraced.sum()),
        n_sections_with_region_cells=int((vc > 0).sum()),
        n_sections_ge_min_cells=int((vc >= MIN_CELLS_PER_SLICE).sum()),
        n_cells_in_region=int(per["in"].sum()),
        untraced_sections=";".join(sorted(untraced[untraced].index)),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    out_dir = ap.parse_args().out
    out_dir.mkdir(parents=True, exist_ok=True)

    ads, Xs = {}, {}
    for brain, p in ATLAS.items():
        a = ad.read_h5ad(p)
        X = expression(a)  # one pass from .raw counts; the stored X is not read
        ads[brain], Xs[brain] = a, X.astype(np.float64)
        print(brain, a.shape, flush=True)
    genes = list(ads["queen"].var_names)
    assert genes == list(ads["worker"].var_names)
    probe = [g.split("|")[0] for g in genes]
    v43 = read_panel_crosswalk().set_index("np31_id").v43_id
    gene_id = [v43.get(s) for s in probe]
    assert all(gene_id), "panel probe without a v4.3 gene"

    de = pd.read_csv(DESEQ, index_col=0)
    de = de.drop_duplicates(["cell_type", "gene"]).set_index(["cell_type", "gene"])

    cov_rows = []
    rng = np.random.default_rng(SEED)  # the stream of regional_caste_benchmark.main
    rows = []
    for region in DESCRIPTIVE_REGIONS:
        cov = {b: coverage(ads[b], region) for b in ads}
        cov_rows += [dict(region=region, brain=b, **c) for b, c in cov.items()]
        S = {b: section_means(ads[b], Xs[b], region) for b in ads}
        nsec = {b: S[b].shape[0] for b in S}
        assert nsec["queen"] and nsec["worker"], region
        elig = [b for b in S if nsec[b] >= MIN_SECTIONS]
        assert elig, f"{region}: no brain with {MIN_SECTIONS} sections"
        mq, mw = S["queen"].mean(0), S["worker"].mean(0)
        fc = l2fc(mw, mq)
        d = np.vstack([split_draws(S[b], rng) for b in elig])
        p95 = np.percentile(np.abs(d), CUT_Q, axis=0)
        off = float(np.median(fc))
        fc_c = fc - off
        p95_c = np.percentile(
            np.abs(d - np.median(d, axis=1, keepdims=True)), CUT_Q, axis=0
        )
        cons = slice_consistency(S["queen"], S["worker"])
        ct = REGION_CELLTYPE[region] or SN_ALL
        for gi in range(len(genes)):
            key = (ct, gene_id[gi])
            sn_fc = -float(de.loc[key].log2FoldChange) if key in de.index else np.nan
            sn_padj = float(de.loc[key].padj) if key in de.index else np.nan
            rows.append(
                dict(
                    region=region,
                    region_class=(
                        "descriptive_only"
                        if region in DESCRIPTIVE_ONLY_REGIONS
                        else "statistical_no_pvalue"
                        if region in NO_PVALUE_REGIONS
                        else "statistical"
                    ),
                    gene=genes[gi],
                    xenium_probe_id=probe[gi],
                    gene_id=gene_id[gi],
                    mean_queen=mq[gi],
                    mean_worker=mw[gi],
                    log2fc_worker_over_queen=fc[gi],
                    slice_consistency=cons[gi],
                    benchmark_p95=p95[gi],
                    exceeds_benchmark=bool(abs(fc[gi]) > p95[gi]),
                    region_median_log2fc=off,
                    log2fc_centred=fc_c[gi],
                    benchmark_p95_centred=p95_c[gi],
                    exceeds_benchmark_centred=bool(abs(fc_c[gi]) > p95_c[gi]),
                    snrna_comparator=ct,
                    snrna_log2fc_worker_over_queen=sn_fc,
                    snrna_padj=sn_padj,
                    n_cells_queen=cov["queen"]["n_cells_in_region"],
                    n_cells_worker=cov["worker"]["n_cells_in_region"],
                    n_sections_queen=nsec["queen"],
                    n_sections_worker=nsec["worker"],
                    n_sections_total_queen=cov["queen"]["n_sections_total"],
                    n_sections_total_worker=cov["worker"]["n_sections_total"],
                    n_sections_untraced_queen=cov["queen"]["n_sections_untraced"],
                    n_sections_untraced_worker=cov["worker"]["n_sections_untraced"],
                    n_sections_with_cells_queen=cov["queen"][
                        "n_sections_with_region_cells"
                    ],
                    n_sections_with_cells_worker=cov["worker"][
                        "n_sections_with_region_cells"
                    ],
                    n_null_draws=d.shape[0],
                    benchmark_brains="+".join(elig),
                )
            )
    tab = pd.DataFrame(rows)
    assert len(tab) == len(DESCRIPTIVE_REGIONS) * len(genes)
    check(tab)
    tab.to_csv(out_dir / "regional_caste_benchmark_table.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(out_dir / "region_coverage.csv", index=False)
    print(
        tab.groupby("region", sort=False)[
            ["exceeds_benchmark", "exceeds_benchmark_centred"]
        ].sum()
    )
    print("wrote", len(tab), "rows to", out_dir)


def check(tab: pd.DataFrame) -> None:
    """The stored analyses, reproduced (no tolerance beyond their rounding)."""
    st = pd.read_csv(STORED)
    j = tab.merge(st, left_on=["region", "gene"], right_on=["region", "gene"])
    assert len(j) == len(tab) == len(st), (len(j), len(tab), len(st))
    assert (j.log2fc_worker_over_queen_x.round(4) == j.log2fc_worker_over_queen_y).all()
    assert (j.benchmark_p95.round(4) == j.null_p95).all()
    assert (j.exceeds_benchmark == j.exceeds).all()
    kc = j.region.map(REGION_CELLTYPE).notna().to_numpy()  # the stored matched type
    assert kc.sum() == 3 * 101
    assert np.allclose(
        j.loc[kc, "snrna_log2fc_worker_over_queen_x"],
        j.loc[kc, "snrna_log2fc_worker_over_queen_y"],
        equal_nan=True,
        rtol=0,
        atol=1e-12,
    )

    off = pd.read_csv(STORED_OFFSET)
    for v, fc, p95, ex in (
        ("original", "log2fc_worker_over_queen", "benchmark_p95", "exceeds_benchmark"),
        (
            "centred",
            "log2fc_centred",
            "benchmark_p95_centred",
            "exceeds_benchmark_centred",
        ),
    ):
        o = off[off.variant == v]
        k = tab.merge(o, on=["region", "gene"], suffixes=("", "_stored"))
        assert len(k) == len(tab), (v, len(k))
        assert np.allclose(k[fc], k.log2fc_worker_over_queen_stored, rtol=0, atol=1e-9)
        assert np.allclose(k[p95], k.null_p95, rtol=0, atol=1e-9)
        assert (k[ex] == k.exceeds).all(), v

    sc = pd.read_csv(STORED_CONSISTENCY)
    k = tab.merge(sc, on=["region", "gene"], suffixes=("", "_stored"))
    assert len(k) == len(sc) == 606, len(k)
    dc = (k.slice_consistency.round(4) - k.slice_consistency_stored).abs().max()
    assert dc < 1e-9, dc
    dfc = (k.log2fc_worker_over_queen - k.log2FC_worker_over_queen).abs().max()
    assert dfc <= 5e-5, dfc  # the stored table's 4-decimal rounding
    for b in ("queen", "worker"):
        for c in (f"n_cells_{b}", f"n_sections_{b}"):
            assert (k[c] == k[f"{c}_stored"]).all(), c
    print("stored tables reproduced (benchmark, offset variants, consistency)")


if __name__ == "__main__":
    main()

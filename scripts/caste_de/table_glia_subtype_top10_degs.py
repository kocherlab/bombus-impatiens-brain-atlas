#!/usr/bin/env python
"""Top 10 caste DEGs of each annotated glial subtype (replicated snRNA DESeq2,
queen vs worker, ``~ trial + caste``, FDR < 0.05).

For astrocyte-like, cortex, perineurial and subperineurial glia, the ten genes with
the smallest adjusted P (ties broken by P, then gene ID) in the trial-blocked fine
fit (``bimp_st.paths.CASTE_DE_FINE``; positive log2FC = queen-up), with:

* *Drosophila* ortholog: ``data/panel/bimp_v43_gene_names.csv``, only where its
  ``method`` is a reciprocal best hit (``rbh`` or ``rbh_one_to_many``); a
  non-reciprocal best hit is not given as an ortholog;
* product description and biotype: the same file (BIMP_v4.3 annotation);
* panel membership: v4.3 IDs of ``bimp_st.paths.PANEL_CROSSWALK``.

The fifth reference glial type, Other glia, has no fit (``deg_counts.csv`` status
``skipped``: too few nuclei for three trial pairs), asserted here. Pooled glia is
``table_glia_top10_degs.py``.

Writes NEW files only: ``results/caste_de/glia_subtype_top10/
glia_subtype_top10_degs.csv`` (or ``--out``), which
``deposit/supplementary_data_csvs.py`` ships as Supplementary Data.

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/caste_de/table_glia_subtype_top10_degs.py [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bimp_st.genes import read_panel_crosswalk
from bimp_st.paths import CASTE_DE_COUNTS, CASTE_DE_DIR, CASTE_DE_FINE, REPO

OUT = CASTE_DE_DIR / "glia_subtype_top10"
NAMES = REPO / "data" / "panel" / "bimp_v43_gene_names.csv"
FDR = 0.05
TOP = 10
SUBTYPES = [
    "Astrocyte-like glia",
    "Cortex glia",
    "Perineurial glia",
    "Subperineurial glia",
]
UNTESTED = "Other glia"
RBH = ("rbh", "rbh_one_to_many")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    out_dir = ap.parse_args().out
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = pd.read_csv(CASTE_DE_COUNTS)
    fine = counts[counts.level == "fine"].set_index("cell_type")
    assert fine.loc[UNTESTED, "status"] == "skipped", "Other glia now has a fit"
    assert (fine.loc[SUBTYPES, "status"] == "tested").all()

    de = pd.read_csv(CASTE_DE_FINE, index_col=0)
    names = pd.read_csv(NAMES, dtype=str, keep_default_na=False).set_index("bimp_id")
    panel = set(read_panel_crosswalk().v43_id)

    rows = []
    for ct in SUBTYPES:
        sub = de[(de.cell_type == ct)].dropna(subset=["padj"])
        sig = sub[sub.padj < FDR]
        assert len(sig) >= TOP, ct
        top = sig.sort_values(["padj", "pvalue", "gene"], kind="mergesort").head(TOP)
        for i, r in enumerate(top.itertuples(index=False), 1):
            n = names.loc[r.gene] if r.gene in names.index else None
            rbh = n is not None and n["method"] in RBH
            rows.append(
                dict(
                    cell_type=ct,
                    rank=i,
                    gene_id=r.gene,
                    description="" if n is None else n["bee_desc"],
                    gene_biotype="" if n is None else n["biotype"],
                    dmel_ortholog_symbol=n["dmel_symbol"] if rbh else "",
                    dmel_flybase_id=n["dmel_fbgn"] if rbh else "",
                    dmel_ortholog_method=n["method"] if rbh else "",
                    higher_in="queen" if r.log2FoldChange > 0 else "worker",
                    log2_fold_change_queen_over_worker=float(r.log2FoldChange),
                    adjusted_p_value=float(r.padj),
                    degs_in_cell_type=len(sig),
                    genes_tested_in_cell_type=len(sub),
                    on_xenium_panel=r.gene in panel,
                )
            )
    t = pd.DataFrame(rows)
    assert len(t) == TOP * len(SUBTYPES)
    p = out_dir / "glia_subtype_top10_degs.csv"
    t.to_csv(p, index=False)
    print(t.drop(columns=["description"]).to_string(index=False))
    print("saved", p)


if __name__ == "__main__":
    main()

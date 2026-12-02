#!/usr/bin/env python
"""Trial-pair caste-label swap control for the n=3 vs n=3 snRNA caste DE.

For each coarse type of the coarse-level caste comparison (projection
neurons, other neurons, glia, Kenyon cells) the observed ``~ trial + caste``
fit is repeated with the queen and worker labels of ONE trial pair swapped
(t1, t2, t3 in turn); the number of DEGs at FDR 0.05 under each swap is the
reference range the observed count is compared with.

Reads the coarse pseudobulks and nuclei counts (no h5ad); same recipe as every
caste-DE script (``bimp_st.caste_de``).

Output: results/caste_de/trial_swap/trial_swap_degs.csv
        columns cell_type, swap (observed|t1|t2|t3), n_sig

Run (pyDESeq2 lives in its own environment, not .venv)
    PYTHONPATH=src:scripts <pydeseq2-0.5.4 env>/bin/python \
        scripts/caste_de/trial_swap_degs.py
"""

from __future__ import annotations

import warnings

import pandas as pd

from bimp_st import caste_de as cd
from bimp_st.paths import (
    CASTE_DE_DIR,
    CASTE_DE_NUCLEI,
    CASTE_DE_PSEUDOBULK_COARSE,
)

warnings.filterwarnings("ignore")
OUT = CASTE_DE_DIR / "trial_swap"
TYPES = ("Projection_neurons", "Other_neurons", "Glia", "Kenyon_cells")
SWAPS = (None, *cd.TRIALS)
FLIP = {"Queen": "Worker", "Worker": "Queen"}


def main() -> None:
    nuc = pd.read_csv(CASTE_DE_NUCLEI, index_col=0)
    coarse = nuc.groupby("major_cell_type").sum()
    coarse.index = [cd.fn(c) for c in coarse.index]
    rows = []
    for ct in TYPES:
        counts = pd.read_csv(
            CASTE_DE_PSEUDOBULK_COARSE / f"counts_{ct}.csv", index_col=0
        )
        for swap in SWAPS:
            meta = cd.sample_meta(counts.index)
            if swap:
                m = meta.trial == swap
                meta.loc[m, "caste"] = meta.loc[m, "caste"].map(FLIP)
            res, _ = cd.fit(counts, coarse.loc[ct], cd.DESIGN, meta)
            n = sum(cd.n_sig(res))
            rows.append({"cell_type": ct, "swap": swap or "observed", "n_sig": n})
            print(ct, swap or "observed", n, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "trial_swap_degs.csv", index=False)


if __name__ == "__main__":
    main()

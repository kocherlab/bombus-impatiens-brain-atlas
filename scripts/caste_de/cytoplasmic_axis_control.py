#!/usr/bin/env python
"""Is the snRNA caste DE robust to the per-nucleus cytoplasmic-content axis?

Every mitochondrial-encoded DEG and every cytosolic ribosomal-protein DEG of the
``~ trial + caste`` fit is queen-up, and the per-nucleus mitochondrial read share
is higher in queen than worker in each trial. This refits the same recipe
(``bimp_st.caste_de``: pseudobulk PyDESeq2, whole trial pairs, Wald queen vs
worker, BH, FDR 0.05) for the whole brain, pooled glia, pooled Kenyon cells and
the four glial and four Kenyon-cell fine types under

- ``original``: the canonical fit, refitted; must reproduce
  ``paths.CASTE_DE_COUNTS`` exactly (the script exits non-zero if not);
- ``drop``: mitochondrial-encoded (``MT-*``) and cytosolic ribosomal-protein
  genes removed from the counts before the fit, so the median-of-ratios size
  factors are recomputed without them;
- ``cov_mito`` / ``cov_cyto``: ``~ trial + <x> + caste`` with ``x`` the
  z-scored per-sample mean per-nucleus fraction of mitochondrial reads
  (``mito``) or of mitochondrial plus cytosolic ribosomal-protein reads
  (``cyto``) among the nuclei of the type. Six samples and five coefficients
  leave one residual df, and ``x`` is partly collinear with caste; its R^2 on
  trial + caste and the design rank are reported;
- ``null`` (whole brain, pooled glia, pooled Kenyon cells): ``N_NULL`` seeded
  covariates with the same trial + caste-explained part as ``mito`` and the
  same residual norm in a random direction of the residual space, so a DEG loss
  under ``cov_mito`` can be compared with the loss from the lost df and the
  collinearity alone.

Inputs (read only): pseudobulk counts ``paths.CASTE_DE_PSEUDOBULK_COARSE`` and
``paths.CASTE_DE_PSEUDOBULK_FINE``, nuclei ``paths.CASTE_DE_NUCLEI``, the canonical
fit ``paths.CASTE_DE_FIT_DIR`` and, for the covariates, ``paths.SN_CB``
(``layers['counts']``, the CellBender counts the pseudobulks sum).

Output: ``results/caste_de_controls/cytoplasmic_axis/``
  covariates.csv       per level x type x sample: nuclei, mean per-nucleus mito
                       and cyto fractions
  covariate_design.csv per type x covariate: design rank, residual df, R^2 of
                       the covariate on trial + caste
  removed_genes.csv    the genes the ``drop`` arm removes
  size_factors.csv     per type x sample: size factors, original and ``drop``
  de_<arm>.csv         the fits (``null`` with a ``draw`` column)
  summary.csv          per type x arm: DEGs, queen-biased fraction, overlap with
                       the original DEG list (Jaccard; retained with the same
                       sign; same sign regardless of padj)
  focal.csv            mfe and path (glia) and Kr-h1 (Kenyon cells) per arm
  top20.csv            the original top 20 pooled-glia and pooled-KC DEGs per arm

Run (Slurm; ``.venv-deseq2`` has anndata and PyDESeq2):
    PYTHONPATH=src:scripts .venv-deseq2/bin/python -u \\
        scripts/caste_de/cytoplasmic_axis_control.py --stage all --jobs 8
"""

from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from bimp_st import caste_de as cd
from bimp_st.paths import (
    BIMP_GENE_LOOKUP,
    CASTE_DE_COARSE,
    CASTE_DE_COUNTS,
    CASTE_DE_FINE,
    CASTE_DE_NUCLEI,
    CASTE_DE_PSEUDOBULK_COARSE,
    CASTE_DE_PSEUDOBULK_FINE,
    RESULTS,
    SN_CB,
)

warnings.filterwarnings("ignore")

SEED = 1121
N_NULL = 10
OUT = RESULTS / "caste_de_controls" / "cytoplasmic_axis"
COARSE = ["all", "Glia", "Kenyon_cells"]
GLIA = [
    "Astrocyte-like glia",
    "Perineurial glia",
    "Subperineurial glia",
    "Cortex glia",
]
KC = [
    "Large-type Kenyon cells",
    "Small-type Kenyon cells",
    "Middle-type Kenyon cells",
    "Class II Kenyon cells",
]
TYPES = [("coarse", c) for c in COARSE] + [("fine", t) for t in GLIA + KC]
NULL_TYPES = [("coarse", c) for c in COARSE]
ARMS = ["original", "drop", "cov_mito", "cov_cyto"]
COVARIATES = {"cov_mito": "mito", "cov_cyto": "cyto"}
#: cytosolic ribosomal proteins by description, in both naming schemes of the
#: v4.3 annotation ("ribosomal protein L/S..." and the new-nomenclature
#: "small/large ribosomal subunit protein eS/uS/eL/uL<n>"); excludes the
#: mitochondrial ribosomal proteins (new-nomenclature names carry an "m": uS3m,
#: mL62, mS37) and the S6 kinases
RP_PATTERN = (
    r"^(?:(?:stubarista 40S )?ribosomal protein [LS]"
    r"|(?:small|large) ribosomal subunit protein [eu][SL]\d+[A-Z]?(?:-like)?$)"
)


# ── gene sets ──────────────────────────────────────────────────────────────────
def gene_desc() -> pd.Series:
    d = pd.read_csv(CASTE_DE_PSEUDOBULK_COARSE / "gene_desc.csv", index_col=0)
    return d.iloc[:, 0].astype(str)


def cyto_genes(desc: pd.Series) -> tuple[pd.Index, pd.Index]:
    """(mitochondrial-encoded, cytosolic ribosomal-protein) gene ids."""
    mt = desc.index[desc.index.str.startswith("MT-")]
    rp = desc.index[
        desc.str.match(RP_PATTERN)
        & ~desc.str.contains("kinase")
        & ~desc.str.contains("mitochondrial")
    ]
    return mt, rp


def focal_ids() -> dict[str, str]:
    lk = pd.read_csv(BIMP_GENE_LOOKUP, sep="\t")
    hit = lk.gene_id[lk.description == "methyl farnesoate epoxidase"].unique()
    if len(hit) != 1:
        raise ValueError(f"mfe: {len(hit)} genes named methyl farnesoate epoxidase")
    # pathetic (BIMP_v4.3_003962; fly best hit "coch"), the queen-biased copy
    return {
        "mfe": hit[0],
        "path": "BIMP_v4.3_003962",
        "Kr-h1": cd.focal_gene_ids()["Kr-h1"],
    }


# ── covariates ─────────────────────────────────────────────────────────────────
def stage_covariates() -> None:
    import anndata as ad
    import scipy.sparse as sp

    OUT.mkdir(parents=True, exist_ok=True)
    a = ad.read_h5ad(SN_CB)
    X = sp.csr_matrix(a.layers["counts"])
    desc = gene_desc()
    mt, rp = cyto_genes(desc)
    tot = np.asarray(X.sum(axis=1)).ravel()
    n_mt = np.asarray(X[:, a.var_names.isin(mt)].sum(axis=1)).ravel()
    n_rp = np.asarray(X[:, a.var_names.isin(rp)].sum(axis=1)).ravel()
    o = pd.DataFrame(
        {
            "sample": a.obs["sample"].astype(str).to_numpy(),
            "fine": a.obs["cell_type"].astype(str).to_numpy(),
            "coarse": [cd.fn(c) for c in a.obs["major_cell_type"].astype(str)],
            "mito": n_mt / tot,
            "cyto": (n_mt + n_rp) / tot,
        }
    )
    o["all"] = "all"
    rows = []
    for level, col in (("coarse", "all"), ("coarse", "coarse"), ("fine", "fine")):
        g = o.groupby([col, "sample"], observed=True)
        t = g[["mito", "cyto"]].mean()
        t["nuclei"] = g.size()
        t = t.reset_index().rename(columns={col: "cell_type"})
        t.insert(0, "level", level)
        rows.append(t)
    cov = pd.concat(rows, ignore_index=True)
    # the pseudobulks sum exactly these nuclei
    nuc = pd.read_csv(CASTE_DE_NUCLEI, index_col=0).drop(columns="major_cell_type")
    fine = cov[cov.level == "fine"].pivot(
        index="cell_type", columns="sample", values="nuclei"
    )
    assert (fine.loc[nuc.index, nuc.columns].to_numpy() == nuc.to_numpy()).all()
    cov.to_csv(OUT / "covariates.csv", index=False)
    print(cov[cov.cell_type.isin(COARSE + GLIA + KC)].to_string(), flush=True)


# ── fits ───────────────────────────────────────────────────────────────────────
def load_counts(level: str, ct: str) -> tuple[pd.DataFrame, pd.Series | None]:
    nuc = pd.read_csv(CASTE_DE_NUCLEI, index_col=0)
    if level == "fine":
        c = pd.read_csv(
            CASTE_DE_PSEUDOBULK_FINE / f"counts_{cd.fn(ct)}.csv", index_col=0
        )
        return c, nuc.drop(columns="major_cell_type").loc[ct]
    c = pd.read_csv(CASTE_DE_PSEUDOBULK_COARSE / f"counts_{ct}.csv", index_col=0)
    if ct == "all":
        return c, None
    coarse = nuc.groupby("major_cell_type").sum()
    coarse.index = [cd.fn(i) for i in coarse.index]
    return c, coarse.loc[ct]


def _trial_caste_matrix(meta: pd.DataFrame) -> np.ndarray:
    t = pd.get_dummies(meta.trial, drop_first=True).to_numpy(float)
    q = (meta.caste == "Queen").to_numpy(float)[:, None]
    return np.column_stack([np.ones(len(meta)), t, q])


def covariate_design(x: pd.Series, meta: pd.DataFrame) -> dict:
    """Rank, residual df and R^2 of ``x`` on trial + caste."""
    Z = _trial_caste_matrix(meta)
    beta, *_ = np.linalg.lstsq(Z, x.to_numpy(), rcond=None)
    res = x.to_numpy() - Z @ beta
    ss = ((x - x.mean()) ** 2).sum()
    full = np.column_stack([Z, x.to_numpy()])
    rank = int(np.linalg.matrix_rank(full))
    return dict(
        design_rank=rank,
        n_coef=full.shape[1],
        residual_df=len(x) - rank,
        r2_on_trial_caste=float(1 - (res**2).sum() / ss),
    )


def null_covariates(x: pd.Series, meta: pd.DataFrame, rng) -> list[pd.Series]:
    """Covariates with ``x``'s trial + caste fit and residual norm, residual in a
    random direction of the residual space of trial + caste."""
    Z = _trial_caste_matrix(meta)
    beta, *_ = np.linalg.lstsq(Z, x.to_numpy(), rcond=None)
    fitted = Z @ beta
    norm = np.linalg.norm(x.to_numpy() - fitted)
    q, _ = np.linalg.qr(Z, mode="complete")
    basis = q[:, Z.shape[1] :]  # orthonormal residual space
    out = []
    for _ in range(N_NULL):
        u = basis @ rng.standard_normal(basis.shape[1])
        out.append(pd.Series(fitted + norm * u / np.linalg.norm(u), index=x.index))
    return out


def _zscore(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=0)


def _pinv_fallback() -> None:
    """Covariate fits leave one residual df, so PyDESeq2's Cox-Reid dispersion
    term can meet a singular X'WX for a gene; use the pseudo-inverse there.
    The original and drop arms never reach the fallback (their parity with the
    canonical fit is checked)."""
    inv = np.linalg.inv

    def safe_inv(a):
        try:
            return inv(a)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(a)

    np.linalg.inv = safe_inv


def _fit_one(task: dict) -> dict:
    """One PyDESeq2 fit (run in a worker process)."""
    if task.get("x") is not None:
        _pinv_fallback()
    c, nuclei = load_counts(task["level"], task["cell_type"])
    if task.get("drop") is not None:
        c = c.drop(columns=[g for g in task["drop"] if g in c.columns])
    meta, design = None, cd.DESIGN
    if task.get("x") is not None:
        meta = cd.sample_meta(c.index)
        meta["x"] = task["x"].reindex(c.index)
        design = "~ trial + x + caste"
    r, dds = cd.fit(c, nuclei, design, meta)
    r["cell_type"] = task["cell_type"]
    r["gene"] = r.index
    sf = pd.Series(np.asarray(dds.obs["size_factors"]), index=dds.obs_names)
    return dict(task, res=r, size_factors=sf, design=design)


def stage_fit(jobs: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    desc = gene_desc()
    mt, rp = cyto_genes(desc)
    removed = pd.DataFrame(
        {"gene": list(mt) + list(rp), "set": ["mito"] * len(mt) + ["rp"] * len(rp)}
    )
    removed["description"] = desc.reindex(removed.gene).to_numpy()
    removed.to_csv(OUT / "removed_genes.csv", index=False)
    drop = removed.gene.tolist()
    cov = pd.read_csv(OUT / "covariates.csv")
    rng = np.random.default_rng(SEED)

    tasks, design_rows = [], []
    for level, ct in TYPES:
        c, nuclei = load_counts(level, ct)
        keep = cd.retained_samples(nuclei) if nuclei is not None else list(c.index)
        meta = cd.sample_meta(keep)
        cv = cov[(cov.level == level) & (cov.cell_type == ct)].set_index("sample")
        base = dict(level=level, cell_type=ct)
        tasks += [base | dict(arm="original"), base | dict(arm="drop", drop=drop)]
        for arm, col in COVARIATES.items():
            x = cv[col].loc[keep]
            design_rows.append(base | dict(covariate=col) | covariate_design(x, meta))
            tasks.append(base | dict(arm=arm, x=_zscore(x)))
        if (level, ct) in NULL_TYPES:
            x = cv["mito"].loc[keep]
            for i, xn in enumerate(null_covariates(x, meta, rng)):
                tasks.append(base | dict(arm="null", draw=i, x=_zscore(xn)))
    pd.DataFrame(design_rows).to_csv(OUT / "covariate_design.csv", index=False)
    print(pd.DataFrame(design_rows).to_string(), flush=True)

    print(f"{len(tasks)} fits on {jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        done = list(ex.map(_fit_one, tasks))

    by_arm: dict[str, list] = {}
    sfs = []
    for d in done:
        r = d["res"].copy()
        r.insert(0, "arm", d["arm"])
        if d["arm"] == "null":
            r.insert(1, "draw", d["draw"])
        by_arm.setdefault(d["arm"], []).append(r)
        if d["arm"] in ("original", "drop"):
            sfs.append(
                pd.DataFrame(
                    dict(
                        cell_type=d["cell_type"],
                        arm=d["arm"],
                        sample=d["size_factors"].index,
                        size_factor=d["size_factors"].to_numpy(),
                    )
                )
            )
    for arm, rs in by_arm.items():
        t = pd.concat(rs)
        t.index.name = None
        t.to_csv(OUT / f"de_{arm}.csv")
    sf = pd.concat(sfs).pivot_table(
        index=["cell_type", "sample"], columns="arm", values="size_factor"
    )
    sf["log2_ratio"] = np.log2(sf["drop"] / sf["original"])
    sf.to_csv(OUT / "size_factors.csv")
    return parity()


def parity() -> int:
    """The refitted original arm must reproduce the canonical DEG counts."""
    shipped = pd.read_csv(CASTE_DE_COUNTS).set_index(["level", "cell_type"])
    t = pd.read_csv(OUT / "de_original.csv", index_col=0)
    ok = True
    for level, ct in TYPES:
        q, w = cd.n_sig(t[t.cell_type == ct])
        s = shipped.loc[(level, ct)]
        same = (q, w) == (int(s.queen_up), int(s.worker_up))
        ok &= same
        print(f"parity {ct}: {q}/{w} vs shipped {s.queen_up}/{s.worker_up}", same)
    print("PARITY:", "OK" if ok else "FAILED", flush=True)
    return 0 if ok else 1


# ── summary ────────────────────────────────────────────────────────────────────
def _sig(r: pd.DataFrame) -> pd.Series:
    """gene -> sign of log2FC for DEGs."""
    s = r[r.padj < cd.FDR]
    return np.sign(s.set_index("gene").log2FoldChange)


def _compare(orig: pd.DataFrame, new: pd.DataFrame, removed: set) -> dict:
    o, n = _sig(orig), _sig(new)
    elig = o[~o.index.isin(removed)]
    union = set(o.index) | set(n.index)
    union_e = set(elig.index) | set(n.index)
    kept = n.reindex(elig.index)
    lfc = new.set_index("gene").log2FoldChange.reindex(elig.index)
    q, w = int((n > 0).sum()), int((n < 0).sum())
    return dict(
        n_deg=q + w,
        queen_up=q,
        worker_up=w,
        queen_frac=q / (q + w) if q + w else np.nan,
        n_orig_deg=len(o),
        n_orig_removed=len(o) - len(elig),
        jaccard=len(set(o.index) & set(n.index)) / len(union) if union else np.nan,
        jaccard_eligible=(
            len(set(elig.index) & set(n.index)) / len(union_e) if union_e else np.nan
        ),
        retained_same_sign=int((kept == elig).sum()),
        retained_same_sign_frac=float((kept == elig).mean()),
        same_sign_any_padj_frac=float((np.sign(lfc) == elig).mean()),
        new_only=len(set(n.index) - set(o.index)),
    )


def stage_summary() -> None:
    removed = set(pd.read_csv(OUT / "removed_genes.csv").gene)
    design = pd.read_csv(OUT / "covariate_design.csv")
    arms = {a: pd.read_csv(OUT / f"de_{a}.csv", index_col=0) for a in ARMS + ["null"]}
    # the canonical tables are the reference list
    shipped = pd.concat([pd.read_csv(CASTE_DE_COARSE), pd.read_csv(CASTE_DE_FINE)])
    rows = []
    for level, ct in TYPES:
        orig = shipped[shipped.cell_type == ct]
        for arm in ARMS:
            new = arms[arm][arms[arm].cell_type == ct]
            rm = removed if arm == "drop" else set()
            row = dict(level=level, cell_type=ct, arm=arm) | _compare(orig, new, rm)
            col = COVARIATES.get(arm)
            if col:
                d = design[(design.cell_type == ct) & (design.covariate == col)].iloc[0]
                row |= dict(
                    residual_df=int(d.residual_df),
                    r2_on_trial_caste=float(d.r2_on_trial_caste),
                )
            rows.append(row)
        if (level, ct) in NULL_TYPES:
            nl = arms["null"][arms["null"].cell_type == ct]
            draws = pd.DataFrame(
                [_compare(orig, g, set()) for _, g in nl.groupby("draw")]
            )
            real = next(
                r for r in rows if r["cell_type"] == ct and r["arm"] == "cov_mito"
            )
            rows.append(
                dict(level=level, cell_type=ct, arm=f"null_median_of_{N_NULL}")
                | draws.median().to_dict()
                | dict(
                    null_n_deg_min=int(draws.n_deg.min()),
                    null_n_deg_max=int(draws.n_deg.max()),
                    null_frac_le_cov_mito=float((draws.n_deg <= real["n_deg"]).mean()),
                )
            )
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(), flush=True)

    sf = pd.read_csv(OUT / "size_factors.csv")
    print(
        "drop arm size factors, max |log2 ratio| per type:\n",
        sf.groupby("cell_type").log2_ratio.apply(lambda v: v.abs().max()).round(4),
    )

    # focal genes
    ids = focal_ids()
    want = [(s, ct) for s in ("mfe", "path") for ct in ["Glia"] + GLIA] + [
        ("Kr-h1", ct) for ct in ["Kenyon_cells"] + KC
    ]
    frows = []
    for sym, ct in want:
        g = ids[sym]
        o = shipped[(shipped.cell_type == ct) & (shipped.gene == g)]
        row = dict(gene=sym, gene_id=g, cell_type=ct)
        row |= dict(
            shipped_log2FC=float(o.log2FoldChange.iloc[0]),
            shipped_padj=float(o.padj.iloc[0]),
        )
        for arm in ARMS:
            t = arms[arm]
            r = t[(t.cell_type == ct) & (t.gene == g)]
            row[f"{arm}_log2FC"] = float(r.log2FoldChange.iloc[0])
            row[f"{arm}_padj"] = float(r.padj.iloc[0])
        frows.append(row)
    f = pd.DataFrame(frows)
    f.to_csv(OUT / "focal.csv", index=False)
    print(f.to_string(), flush=True)

    # top 20 pooled-glia and pooled-KC DEGs
    trows = []
    for ct in ["Glia", "Kenyon_cells"]:
        o = shipped[(shipped.cell_type == ct) & (shipped.padj < cd.FDR)]
        top = o.sort_values(["padj", "pvalue"]).head(20)
        for _, g in top.iterrows():
            row = dict(
                cell_type=ct,
                gene=g.gene,
                gene_name=g.gene_name,
                shipped_log2FC=g.log2FoldChange,
                shipped_padj=g.padj,
            )
            for arm in ARMS:
                t = arms[arm]
                r = t[(t.cell_type == ct) & (t.gene == g.gene)]
                if r.empty:
                    row[arm] = "removed"
                    continue
                ok = (r.padj.iloc[0] < cd.FDR) and (
                    np.sign(r.log2FoldChange.iloc[0]) == np.sign(g.log2FoldChange)
                )
                row[arm] = "kept" if ok else "lost"
                row[f"{arm}_padj"] = float(r.padj.iloc[0])
            trows.append(row)
    t20 = pd.DataFrame(trows)
    t20.to_csv(OUT / "top20.csv", index=False)
    print(
        t20.groupby("cell_type")[ARMS].agg(lambda v: (v == "kept").sum()),
        flush=True,
    )


def check_gene_sets() -> None:
    """The removed sets cover every mito / cytosolic-RP DEG row of the fit."""
    mt, rp = cyto_genes(gene_desc())
    f = pd.read_csv(CASTE_DE_FINE)
    s = f[f.padj < cd.FDR]
    for name, ids in (("mito", mt), ("rp", rp)):
        x = s[s.gene.isin(ids)]
        print(
            f"{name}: {len(ids)} genes; fine-type DEG rows {len(x)}, "
            f"genes {x.gene.nunique()}, queen-up rows {(x.log2FoldChange > 0).sum()}",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage", default="all", choices=["covariates", "fit", "summary", "all"]
    )
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    check_gene_sets()
    rc = 0
    if a.stage in ("covariates", "all"):
        stage_covariates()
    if a.stage in ("fit", "all"):
        rc = stage_fit(a.jobs)
        if rc:
            return rc
    if a.stage in ("summary", "all"):
        stage_summary()
    return rc


if __name__ == "__main__":
    sys.exit(main())

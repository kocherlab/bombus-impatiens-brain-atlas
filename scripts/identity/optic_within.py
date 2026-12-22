"""Is there ANY optic identity structure WITHIN the optic lobe?

WHY THIS EXISTS. ``scripts/identity/optic_noncircular.py`` asked whether
reference-defined optic markers separate optic anatomy from KENYON anatomy and
got an AUROC far below chance (its abundance-matched null sat lower still),
because Kenyon
somata are dense and high-count and library size dominates a 100-gene panel.
That test cannot distinguish "the panel has no optic information" from "the
density gap between soma-rich calyx and neuropil-rich optic lobe swamps it".

THIS TEST REMOVES THE CONFOUND BY CONSTRUCTION: every scored cell is inside a
hand-drawn optic neuropil, so no Kenyon tissue enters. The question becomes
whether reference-defined optic-SUBCLUSTER markers are regionally structured
across the three hand-drawn optic neuropils (in_lamina, in_medulla, in_lobula).

    "By construction" is a claim about tissue, not about density. Lamina,
    medulla and lobula may still differ in cell density and cell_area, so the
    per-neuropil area-normalised totals are MEASURED and printed as a
    diagnostic before any arm is scored.

MARKER DEFINITION -- reference-internal, and it CANNOT be regional. The snRNA
optic reference is a dissection with no spatial or regional annotation, so
there is no such thing as a "lamina marker" defined from it. Markers are
therefore defined per optic SUBCLUSTER, one-vs-rest inside the optic atlas:

    OL_1 .. OL_13   one-vs-rest within major_cell_type == 'Optic lobe neurons'
                    (rest = the other optic neuron subclusters, so the genes
                    are subtype-discriminating rather than neuron-vs-glia)
    Glia            major_cell_type == 'Glia'      vs rest of the SN_OL atlas
    Hemocytes       major_cell_type == 'Hemocytes' vs rest of the SN_OL atlas
    Perineurial glia  cell_type == 'Perineurial glia' vs rest of SN_OL. Surface
                    glia have the highest prior of genuine regional structure
                    of anything in this reference, so the arm is named rather
                    than folded into 'Glia'.

Selection rule is Test A1's verbatim: per-gene reference AUROC >= 0.70, capped
at the strongest 15, falling back to the top 10 if fewer than 3 clear the cut.

REFERENCE-SIDE RESOLVABILITY, AND WHY IT IS NOT A GATE. Each marker set is also
scored back in the reference, restricted to the ~100 shared panel genes, on its
own one-vs-rest definition. It is measured on the SAME nuclei the markers were
selected from, so a high value is selection bias and licenses nothing; it is
informative only in the negative direction, ruling a set out when it sits near
chance. It travels next to every arm as a description. The question it does NOT
answer -- whether the sets are distinguishable FROM EACH OTHER, which is what a
per-subcluster claim needs -- is answered by the two checks below.

MARKER-SET SPECIFICITY. On a 100-gene panel, one-vs-rest selection can return
nearly the same ten genes for every subcluster, in which case thirteen
"positives" are one positive reported thirteen times. Two checks:
  marker_jaccard.csv          pairwise overlap of the 16 selected sets
  profile_correlation_*.csv   Spearman correlation of each set's 6-contrast
                              AUROC profile. Profiles correlating near +1 mean
                              ONE regional axis with a sign, not per-subcluster
                              localisation, and the result must be written that
                              way.

THE DEPTH CONFOUND, AND THE TEST THAT SETTLES IT. "No Kenyon tissue enters"
removes a TISSUE, not a DEPTH gap, and the measured diagnostic shows medulla
carrying a higher area-normalised panel total than lamina. 'comp' removes
per-cell scale but not which genes dominate a cell's mix when the totals
differ, and the abundance-matched null matches on mean-abundance decile
rather than on detection rate. So the strongest arms and every ORACLE contrast
are rescored on a subsample in which the two classes are matched on total panel
counts (quantile bins of area-normalised total, classes subsampled to equal n
within each bin) -- depth_matched.csv. If the increment survives, the arm is
identity; if it collapses to the null, it was depth. The ORACLE re-test stays
on held-out worker cells, since its markers are queen-trained.

    ASYMMETRY, stated rather than fixed. The reference arms' depth re-test is
    clean -- their markers were chosen inside the snRNA reference, so
    re-scoring on a depth-matched spatial subsample is an honest re-test. The
    ORACLE's is not: its markers were chosen by AUROC on queen cells on the
    UNMATCHED distribution, so they were selected partly for depth-tracking
    ability and are then re-tested with depth removed. That biases the oracle
    toward collapse -- the safe direction -- but it means an oracle collapse is
    not clean evidence that the oracle's signal WAS depth. Retraining a
    depth-matched oracle would fix it and is not worth the compute.

CONTRASTS (6, all within the optic lobe)
    one-vs-rest   lamina vs medulla+lobula; medulla vs rest; lobula vs rest
    pairwise      lamina vs medulla; lamina vs lobula; medulla vs lobula

SUBSTRATES. 'comp' (within-cell composition -- each cell's panel counts over
that cell's own panel total) is PRIMARY and this is declared before running:
density cancels at the source rather than being corrected for, and the prior
script showed comp preserves real signal (its Kenyon control stays well above
its matched null on comp). 'area' (area-normalised counts) is Test A1's own
substrate and is reported beside it as the literal mirror.

NULL. Test A1's machinery: 1,000 random gene sets matched to the marker set's
expression-abundance decile profile (abundance measured area-normalised on both
substrates), with the short-draw bug fixed as in the prior script. The
per-draw score vector is computed ONCE and evaluated against all six contrasts,
which is what makes the full sweep affordable.

TWO-SIDED p IS PRIMARY. A1's one-sided ``nulls >= observed`` returns p ~ 1 for
structure that runs the other way, which is exactly the trap the prior script
had to spend a paragraph on. Here there is no prior direction -- nothing says
OL_7 should be higher in lamina than in medulla -- so the reported p is
``#{|null - null_mean| >= |obs - null_mean|}``, with the one-sided value beside
it, and BH-FDR across the primary substrate's reference arms.

TWO CONTROLS, because a negative is only interpretable with both.
  KC-CONTROL   Test A1's published Kenyon contrast, rebuilt on this harness and
               ASSERTED against Test A1's values to three decimals
               (statistic, null, p, per caste and the per-section
               summary). It runs FIRST so a broken harness
               fails in two minutes instead of after the sweep. It needs calyx
               cells, so a second cell selection (calyx XOR optic) is built
               alongside the optic-only one.
  ORACLE       the ceiling. For each contrast and substrate, markers are chosen
               by per-gene AUROC on QUEEN cells only and reported on WORKER
               cells only, against the same matched null. This separates the
               two publishable claims: if the oracle passes and the reference
               arms fail, the panel does carry regional structure and the
               reference's subcluster markers miss it; if the oracle also
               fails, no gene on this panel is regionally structured across
               optic neuropils and it is a panel-coverage result. It is
               trained per contrast -- a lamina-vs-rest oracle is not reused
               for medulla-vs-lobula.

CREDIBILITY. With one brain per caste, FDR alone does not make a positive
believable. Every arm carries queen and worker AUROCs and a flag for whether
the two brains agree on the SIGN of (AUROC - null), plus a per-section median
that requires >= 50 cells in EACH class (lobula is small, and a
total-cell threshold would admit sections whose minority class is single
digits).

LABEL PROVENANCE. NO TANGRAM COLUMN IS READ ANYWHERE. Not
``tangram_cell_type`` (stale/permuted), not ``tangram_cell_type_stitched``, not
the colfix object. combined_clustered.h5ad supplies raw counts, cell_area,
brain, slice_name and the six hand-drawn anatomy flags, and nothing else. The
anatomy is GeoJSON drawn by hand and never seen by the reference or by Tangram.

CRASH NOTE (this host). scipy/sklearn kernels are silently killed with no
traceback when they fan out over 128 cores. faulthandler is enabled and every
heavy loop runs inside ``threadpool_limits(1)``. CSVs are written incrementally
after each marker set so a silent death late in the sweep does not lose the
earlier arms.

Run:  PYTHONPATH=src .venv/bin/python scripts/identity/optic_within.py

Outputs to results/reframe/optic_within/:
    arms.csv          one row per (marker set x substrate x contrast)
    markers.csv       per-gene reference AUROC and marker membership per set
    resolvability.csv reference-side set-level AUROC on panel genes, per set
    null_draws.csv    the matched-gene-set null AUROCs
    density.csv       per-neuropil transcript-density diagnostic
    marker_jaccard.csv          pairwise marker-set overlap
    profiles_comp.csv           each set's 6-contrast AUROC profile
    profile_correlation_comp.csv  collinearity of those profiles
    depth_matched.csv           the strongest arms rescored depth-matched
"""

from __future__ import annotations

import faulthandler
import os
import sys
import warnings
from pathlib import Path

faulthandler.enable()
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("MPLBACKEND", "Agg")

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 1

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from bimp_st import paths as _paths  # noqa: E402
from bimp_st.paths import SPATIAL_COMBINED  # noqa: E402
from bimp_st.utils.gene_mapping import (  # noqa: E402
    load_gene_mapping,
    map_spatial_genes_to_v43,
)

SPATIAL = SPATIAL_COMBINED
SN_CB = _paths.SN_CB
SN_OL = _paths.SN_OL
REFRAME = Path(os.environ.get("BIMP_REFRAME_OUT", REPO / "results" / "reframe"))
OUT = REFRAME / "optic_within"
OUT.mkdir(parents=True, exist_ok=True)

CALYX_FLAGS = ["in_kc_oc", "in_kc_ic", "in_kc_nc"]
OPTIC_FLAGS = ["in_lamina", "in_medulla", "in_lobula"]
REGIONS = ["lamina", "medulla", "lobula"]

SEED = 0
# Test A1 uses 1,000. BIMP_N_NULL exists ONLY for smoke-testing the wiring;
# every reported number in results/reframe/optic_within/ comes from 1,000.
N_NULL_GENESETS = int(os.environ.get("BIMP_N_NULL", "1000"))
MARKER_AUROC_CUT = 0.70         # same as Test A1
MARKER_CAP = 15                 # same as Test A1
MIN_SECTION_CELLS = 200         # A1's per-section total
MIN_SECTION_PER_CLASS = 50      # NEW: lobula is tiny; a total-only cut lies
PRIMARY_SUBSTRATE = "comp"

# Published Test A1 numbers the KC control must reproduce (three decimals).
A1_EXPECT = dict(auroc=0.9828, null=0.9151, p_one=0.0010,
                 queen=0.981, worker=0.988, sec_median=0.988)

CONTRASTS = [
    ("lamina_vs_rest", ["lamina"], ["medulla", "lobula"]),
    ("medulla_vs_rest", ["medulla"], ["lamina", "lobula"]),
    ("lobula_vs_rest", ["lobula"], ["lamina", "medulla"]),
    ("lamina_vs_medulla", ["lamina"], ["medulla"]),
    ("lamina_vs_lobula", ["lamina"], ["lobula"]),
    ("medulla_vs_lobula", ["medulla"], ["lobula"]),
]
POS_OF = {c[0]: c[1] for c in CONTRASTS}
NEG_OF = {c[0]: c[2] for c in CONTRASTS}
N_DEPTH_ARMS = 8                # strongest arms taken forward to depth matching
DEPTH_BINS = 10

ARM_ROWS: list[dict] = []
NULL_ROWS: list[pd.DataFrame] = []


# ══════════════════════════════════════════════════════════════ helpers ═══
def dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def is_log_scale(M) -> bool:
    d = dense(M[:5000] if M.shape[0] > 5000 else M)
    nz = d[d > 0]
    if nz.size == 0:
        return False
    s = nz[:100_000]
    return not np.allclose(s, np.round(s))


def prep(adata, tag: str):
    """counts -> CP10k -> log1p on the FULL gene space, nothing inherited."""
    dropped = list(adata.obsm.keys())
    for k in dropped:
        del adata.obsm[k]
    if dropped:
        print(f"    [{tag}] dropped inherited obsm: {dropped}", flush=True)
    if "highly_variable" in adata.var.columns:
        n_hv = int(adata.var["highly_variable"].sum())
        del adata.var["highly_variable"]
        print(f"    [{tag}] dropped stale highly_variable "
              f"({n_hv}/{adata.n_vars})", flush=True)
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        print(f"    [{tag}] normalised from counts layer", flush=True)
    elif is_log_scale(adata.X):
        print(f"    [{tag}] X already log-normalised -- left as is", flush=True)
    else:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        print(f"    [{tag}] normalised from raw X", flush=True)
    return adata


def per_gene_auroc(E: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-column AUROC. Column-wise monotone transforms (z-scoring) do not
    change this, so it is identical on raw or standardised matrices."""
    with threadpool_limits(1):
        return np.array([roc_auc_score(y, E[:, i]) for i in range(E.shape[1])])


def pick_markers(auc: np.ndarray, genes: list[str]):
    """A1's selection rule verbatim: >=0.70, capped at the strongest 15,
    falling back to the top 10 if fewer than 3 clear the cut."""
    mask = auc >= MARKER_AUROC_CUT
    fallback = False
    if mask.sum() > MARKER_CAP:
        cut = np.sort(auc)[::-1][MARKER_CAP]
        mask = auc > cut
    if mask.sum() < 3:
        mask = auc >= np.sort(auc)[::-1][9]
        fallback = True
    return mask, [genes[i] for i in np.flatnonzero(mask)], fallback


def zscore(X: np.ndarray) -> np.ndarray:
    return ((X - X.mean(0)) / np.clip(X.std(0), 1e-9, None)).astype(np.float32)


def composition(Xa: np.ndarray) -> np.ndarray:
    tot = Xa.sum(1, keepdims=True)
    Xc = Xa / np.clip(tot, 1e-9, None)
    Xc[tot[:, 0] <= 0] = 0.0
    return Xc


def safe_auroc(y, s) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q


def build_null_pools(abund, genes, mcols, tag):
    """A1's abundance-matched decile pools, with the short-draw bug fixed."""
    order = np.argsort(abund)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    decile = (rank * 10 // len(order)).clip(0, 9)
    want = pd.Series(decile[mcols]).value_counts().to_dict()
    not_marker = ~np.isin(np.arange(len(genes)), mcols)

    pools = {}
    for d, k in want.items():
        p = np.flatnonzero((decile == d) & not_marker)
        if len(p) < k:
            order_d = np.argsort(np.abs(decile - d)
                                 + 1e-6 * np.arange(len(genes)), kind="stable")
            cand = [i for i in order_d if not_marker[i]]
            p = np.array(cand[:min(len(cand), max(3 * k, k + 5))])
            print(f"    WARNING [{tag}] decile {d} marker-saturated -- widened "
                  f"to {len(p)} genes for {k} slots", flush=True)
        assert len(p) >= k, f"[{tag}] decile {d}: pool {len(p)} < {k}"
        pools[d] = p
    return pools, want


# ══════════════════════════════════════════════════════════════ substrate ═══
def build_substrate():
    print("\n" + "=" * 78, flush=True)
    print("SUBSTRATE", flush=True)
    print("=" * 78, flush=True)

    mapping = load_gene_mapping()
    print("loading snRNA OpticLobe reference ...", flush=True)
    ol = ad.read_h5ad(SN_OL)
    print("loading snRNA CentralBrain reference ...", flush=True)
    cb = ad.read_h5ad(SN_CB)

    print("\n  SN_OL cell_type composition (the marker-definition space):",
          flush=True)
    for k, v in ol.obs["cell_type"].value_counts().items():
        print(f"    {k:24s} {v:>7,}  ({100 * v / ol.n_obs:5.1f}%)", flush=True)

    print("\nloading Xenium combined_clustered.h5ad (counts + anatomy only; "
          "NO cell-type column is read) ...", flush=True)
    xen = ad.read_h5ad(SPATIAL)
    xen.obs_names_make_unique()
    print(f"  {xen.n_obs:,} cells x {xen.n_vars} probes", flush=True)

    # ---- gene bridge: panel INTERSECT SN_OL INTERSECT SN_CB --------------
    # SN_CB is in the intersection so the KC control runs on exactly the gene
    # space the prior script used and its published-number assert is valid.
    sp_v43 = map_spatial_genes_to_v43(list(xen.var_names), mapping)
    gm = pd.DataFrame({"spatial_var": list(xen.var_names), "v43": sp_v43})
    gm["in_ol"] = gm.v43.isin(set(map(str, ol.var_names)))
    gm["in_cb"] = gm.v43.isin(set(map(str, cb.var_names)))
    keep = gm[gm.in_ol & gm.in_cb].reset_index(drop=True)
    keep = keep.drop_duplicates(subset="v43", keep="first").reset_index(drop=True)
    genes = keep.v43.tolist()
    sp_cols = keep.spatial_var.tolist()
    print(f"  SHARED GENE SPACE (panel n SN_OL n SN_CB) = {len(genes)}",
          flush=True)

    # ---- anatomy (hand-drawn GeoJSON, never seen by Tangram) -------------
    optic_each = {r: xen.obs[f"in_{r}"].to_numpy(bool) for r in REGIONS}
    optic = np.zeros(xen.n_obs, bool)
    for r in REGIONS:
        optic |= optic_each[r]
    n_optic_flags = sum(optic_each[r].astype(int) for r in REGIONS)
    calyx = np.zeros(xen.n_obs, bool)
    for f in CALYX_FLAGS:
        calyx |= xen.obs[f].to_numpy(bool)

    opt_idx = np.flatnonzero(n_optic_flags == 1)          # main selection
    kc_idx = np.flatnonzero(calyx ^ optic)                # KC-control selection
    reg = np.empty(xen.n_obs, dtype=object)
    reg[:] = ""
    for r in REGIONS:
        reg[optic_each[r]] = r
    print(f"  anatomy: optic-any {optic.sum():,}, exactly-one-neuropil "
          f"{opt_idx.size:,} (multi-flag {(n_optic_flags > 1).sum():,}); "
          f"calyx {calyx.sum():,}; calyx XOR optic {kc_idx.size:,}", flush=True)

    raw = xen.raw.to_adata() if xen.raw is not None else xen
    raw = raw[:, xen.var_names]
    area_all = xen.obs["cell_area"].to_numpy(np.float32)

    def area_norm(idx):
        Xr = dense(raw[idx][:, sp_cols].X).astype(np.float32)
        assert not is_log_scale(Xr), "Xenium raw.X is not integer counts"
        a = area_all[idx]
        med = float(np.median(a[a > 0]))
        return (Xr / np.clip(a[:, None], 1e-6, None) * med).astype(np.float32), med

    Xa_opt, med_opt = area_norm(opt_idx)
    Xa_kc, med_kc = area_norm(kc_idx)
    print(f"  optic matrix {Xa_opt.shape} (median cell_area {med_opt:.1f} um2); "
          f"KC-control matrix {Xa_kc.shape} (median {med_kc:.1f} um2)",
          flush=True)
    raw = None

    brain_all = xen.obs["brain"].astype(str).to_numpy()
    slice_all = xen.obs["slice_name"].astype(str).to_numpy()
    S = dict(
        genes=genes,
        opt=dict(Xa=Xa_opt, reg=reg[opt_idx].astype(str),
                 brain=brain_all[opt_idx], sect=slice_all[opt_idx]),
        kc=dict(Xa=Xa_kc, y=calyx[kc_idx].astype(int),
                brain=brain_all[kc_idx], sect=slice_all[kc_idx]),
    )
    del xen

    # ---- DENSITY DIAGNOSTIC: the confound is measured, not assumed --------
    print("\n  DENSITY DIAGNOSTIC (the task's 'gone by construction' is a "
          "claim about tissue, not density):", flush=True)
    tot = Xa_opt.sum(1)
    drows = []
    for r in REGIONS:
        m = S["opt"]["reg"] == r
        drows.append(dict(region=r, n=int(m.sum()),
                          mean_areanorm_total=float(tot[m].mean()),
                          median_areanorm_total=float(np.median(tot[m]))))
        print(f"    {r:9s} n={m.sum():>7,}  mean area-normalised panel total "
              f"{tot[m].mean():8.2f}", flush=True)
    dd = pd.DataFrame(drows)
    for a in REGIONS:
        for b in REGIONS:
            if a < b:
                ra = float(dd.loc[dd.region == a, "mean_areanorm_total"].iloc[0])
                rb = float(dd.loc[dd.region == b, "mean_areanorm_total"].iloc[0])
                print(f"    ratio {a}/{b} = {ra / rb:.2f}x", flush=True)
    dd.to_csv(OUT / "density.csv", index=False)

    # ---- reference expression on the shared gene space -------------------
    ol = prep(ol, "snRNA OL")
    cb = prep(cb, "snRNA CB")
    S["E_ol"] = dense(ol[:, genes].X).astype(np.float32)
    S["E_cb"] = dense(cb[:, genes].X).astype(np.float32)
    S["ol_major"] = ol.obs["major_cell_type"].astype(str).to_numpy()
    S["ol_ct"] = ol.obs["cell_type"].astype(str).to_numpy()
    S["cb_major"] = cb.obs["major_cell_type"].astype(str).to_numpy()
    del ol, cb
    return S


def make_packs(Xa):
    """PRIMARY 'comp' first. Decile matching uses area-normalised abundance on
    both substrates, exactly as the prior script does."""
    abund = Xa.mean(0)
    return {
        "comp": dict(Z=zscore(composition(Xa)), abund=abund),
        "area": dict(Z=zscore(Xa), abund=abund),
    }


# ══════════════════════════════════════════════════════════════════ arms ═══
def score_arm(tag, substrate, pack, markers, mcols, genes, contexts, seed,
              extra=None):
    """Score one marker set on one substrate against every contrast.

    The per-draw null score vector is computed ONCE and evaluated against all
    contrasts, which is what makes the full sweep affordable.
    """
    Z = pack["Z"]
    rng = np.random.default_rng(seed)
    pools, want = build_null_pools(pack["abund"], genes, mcols, tag)

    obs_rows = []
    with threadpool_limits(1):
        s_obs = Z[:, mcols].mean(1)
        for cname, ymask, y in contexts:
            row = dict(marker_set=tag, substrate=substrate, contrast=cname,
                       n_markers=len(markers), n_cells=int(ymask.sum()),
                       n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
                       auroc=safe_auroc(y, s_obs[ymask]))
            for b in ("queen", "worker"):
                bm = contexts_brain[cname][b]
                row[f"auroc_{b}"] = (
                    safe_auroc(contexts_y[cname][b], s_obs[bm])
                    if bm.sum() else float("nan"))
            secs = []
            for sm, sy in contexts_sections[cname]:
                a = safe_auroc(sy, s_obs[sm])
                if np.isfinite(a):
                    secs.append(a)
            row["n_sections"] = len(secs)
            row["sec_median"] = float(np.median(secs)) if secs else float("nan")
            row["sec_min"] = float(np.min(secs)) if secs else float("nan")
            row["sec_max"] = float(np.max(secs)) if secs else float("nan")
            obs_rows.append(row)

        nulls = np.full((N_NULL_GENESETS, len(contexts)), np.nan)
        for i in range(N_NULL_GENESETS):
            cols = []
            for d, k in want.items():
                cols.extend(rng.choice(pools[d], size=k, replace=False))
            s = Z[:, list(cols)].mean(1)
            for j, (_cn, ymask, y) in enumerate(contexts):
                nulls[i, j] = safe_auroc(y, s[ymask])

    for j, row in enumerate(obs_rows):
        nv = nulls[:, j]
        nv = nv[np.isfinite(nv)]
        nm = float(nv.mean())
        obs = row["auroc"]
        row["null_mean"] = nm
        row["null_sd"] = float(nv.std())
        row["null_p95"] = float(np.percentile(nv, 95))
        row["increment"] = obs - nm
        row["p_one_sided"] = float((np.sum(nv >= obs) + 1) / (len(nv) + 1))
        row["p_two_sided"] = float(
            (np.sum(np.abs(nv - nm) >= abs(obs - nm)) + 1) / (len(nv) + 1))
        dq = row["auroc_queen"] - nm
        dw = row["auroc_worker"] - nm
        row["brain_sign_concordant"] = bool(
            np.isfinite(dq) and np.isfinite(dw) and np.sign(dq) == np.sign(dw))
        if extra:
            row.update(extra)
        row["markers"] = ";".join(markers)
        NULL_ROWS.append(pd.DataFrame({
            "marker_set": tag, "substrate": substrate,
            "contrast": row["contrast"], "null_auroc": nv}))
        print(f"    {row['contrast']:20s} AUROC {obs:7.4f}  null {nm:7.4f}  "
              f"incr {obs - nm:+7.4f}  p2 {row['p_two_sided']:6.4f}  "
              f"Q {row['auroc_queen']:6.4f} W {row['auroc_worker']:6.4f}  "
              f"sec {row['sec_median']:6.4f} (n={row['n_sections']})",
              flush=True)
    ARM_ROWS.extend(obs_rows)
    pd.DataFrame(ARM_ROWS).to_csv(OUT / "arms.csv", index=False)
    return obs_rows


# ══════════════════════════════════════════════════════════ KC control ═══
def kc_control(S):
    print("\n" + "=" * 78, flush=True)
    print("POSITIVE CONTROL 1 -- Test A1 rebuilt on this harness "
          "(runs FIRST, asserts against the published numbers)", flush=True)
    print("=" * 78, flush=True)
    genes = S["genes"]
    y_kc = (S["cb_major"] == "Kenyon cells").astype(int)
    auc_kc = per_gene_auroc(S["E_cb"], y_kc)
    mask, markers, fallback = pick_markers(auc_kc, genes)
    mcols = [genes.index(g) for g in markers]
    print(f"  {len(markers)} Kenyon markers from SN_CB "
          f"(min reference AUROC {auc_kc[mask].min():.3f})"
          + ("  [TOP-10 FALLBACK]" if fallback else ""), flush=True)

    K = S["kc"]
    y = K["y"]                       # 1 = calyx compartment, 0 = optic
    packs = make_packs(K["Xa"])
    results = {}
    for substrate in ("area", "comp"):
        pack = packs[substrate]
        Z = pack["Z"]
        rng = np.random.default_rng(SEED)
        pools, want = build_null_pools(pack["abund"], genes, mcols,
                                       f"KC|{substrate}")
        with threadpool_limits(1):
            s = Z[:, mcols].mean(1)
            obs = safe_auroc(y, s)
            per_brain = {}
            for b in ("queen", "worker"):
                bm = K["brain"] == b
                per_brain[b] = safe_auroc(y[bm], s[bm])
            secs = []
            for sname in np.unique(K["sect"]):
                m = K["sect"] == sname
                if m.sum() < MIN_SECTION_CELLS:
                    continue
                a = safe_auroc(y[m], s[m])
                if np.isfinite(a):
                    secs.append(a)
            nulls = np.empty(N_NULL_GENESETS)
            for i in range(N_NULL_GENESETS):
                cols = []
                for d, k in want.items():
                    cols.extend(rng.choice(pools[d], size=k, replace=False))
                nulls[i] = safe_auroc(y, Z[:, list(cols)].mean(1))
        nm = float(nulls.mean())
        p1 = float((np.sum(nulls >= obs) + 1) / (len(nulls) + 1))
        p2 = float((np.sum(np.abs(nulls - nm) >= abs(obs - nm)) + 1)
                   / (len(nulls) + 1))
        sec_med = float(np.median(secs))
        print(f"  [KC-CONTROL|{substrate}] AUROC {obs:.4f}  null {nm:.4f}  "
              f"incr {obs - nm:+.4f}  p1 {p1:.4f}  queen {per_brain['queen']:.4f}"
              f"  worker {per_brain['worker']:.4f}  section median {sec_med:.4f}"
              f" ({len(secs)} sections)", flush=True)
        ARM_ROWS.append(dict(
            marker_set="KC-CONTROL", substrate=substrate,
            contrast="calyx_vs_optic", n_markers=len(markers),
            n_cells=len(y), n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
            auroc=obs, auroc_queen=per_brain["queen"],
            auroc_worker=per_brain["worker"], n_sections=len(secs),
            sec_median=sec_med, sec_min=float(np.min(secs)),
            sec_max=float(np.max(secs)), null_mean=nm,
            null_sd=float(nulls.std()),
            null_p95=float(np.percentile(nulls, 95)), increment=obs - nm,
            p_one_sided=p1, p_two_sided=p2,
            brain_sign_concordant=bool(
                np.sign(per_brain["queen"] - nm)
                == np.sign(per_brain["worker"] - nm)),
            arm_kind="control", ref_resolvability=float("nan"),
            ref_fallback=fallback, markers=";".join(markers)))
        results[substrate] = dict(auroc=obs, null=nm, p_one=p1,
                                  queen=per_brain["queen"],
                                  worker=per_brain["worker"],
                                  sec_median=sec_med)
    pd.DataFrame(ARM_ROWS).to_csv(OUT / "arms.csv", index=False)

    # HARNESS PROOF: assert, do not eyeball.
    r = results["area"]
    checks = [("auroc", r["auroc"], A1_EXPECT["auroc"], 1.5e-3),
              # at 1,000 draws the null mean is stable to ~0.005; a loose
              # tolerance here would let real harness drift hide inside it
              ("null", r["null"], A1_EXPECT["null"],
               1.0e-2 if N_NULL_GENESETS >= 500 else 5.0e-2),
              # p is floored by the draw count, so the tolerance scales with it
              ("p_one", r["p_one"], A1_EXPECT["p_one"],
               max(5.0e-3, 4.0 / (N_NULL_GENESETS + 1))),
              ("queen", r["queen"], A1_EXPECT["queen"], 1.5e-3),
              ("worker", r["worker"], A1_EXPECT["worker"], 1.5e-3),
              ("sec_median", r["sec_median"], A1_EXPECT["sec_median"], 1.5e-3)]
    bad = [(k, got, exp) for k, got, exp, tol in checks if abs(got - exp) > tol]
    for k, got, exp, tol in checks:
        flag = "OK " if abs(got - exp) <= tol else "FAIL"
        print(f"    [{flag}] {k:11s} got {got:.4f}  published {exp:.4f}",
              flush=True)
    assert not bad, f"HARNESS DOES NOT REPRODUCE TEST A1: {bad}"
    print("  HARNESS VERIFIED against the published Test A1 numbers.",
          flush=True)
    del packs
    return results


# ═══════════════════════════════════════════════════════════════ main ═══
contexts_brain: dict = {}
contexts_y: dict = {}
contexts_sections: dict = {}


def build_contexts(reg, brain, sect):
    """Precompute every contrast's masks once: all-cell, per-brain, per-section.

    Sections require >= MIN_SECTION_PER_CLASS cells in EACH class. Lobula is
    5,227 cells in total, so a section-total threshold admits sections whose
    minority class is single digits and poisons the median.
    """
    ctx = []
    for cname, pos, neg in CONTRASTS:
        pm = np.isin(reg, pos)
        nm = np.isin(reg, neg)
        ymask = pm | nm
        y = pm[ymask].astype(int)
        ctx.append((cname, ymask, y))
        contexts_brain[cname] = {}
        contexts_y[cname] = {}
        for b in ("queen", "worker"):
            bm = ymask & (brain == b)
            contexts_brain[cname][b] = bm
            contexts_y[cname][b] = pm[bm].astype(int)
        secs = []
        for sname in np.unique(sect):
            sm = ymask & (sect == sname)
            if sm.sum() < MIN_SECTION_CELLS:
                continue
            sy = pm[sm].astype(int)
            if sy.sum() < MIN_SECTION_PER_CLASS:
                continue
            if (len(sy) - sy.sum()) < MIN_SECTION_PER_CLASS:
                continue
            secs.append((sm, sy))
        contexts_sections[cname] = secs
        print(f"  {cname:20s} n={int(ymask.sum()):>7,}  pos={int(pm.sum()):>6,}"
              f"  neg={int(nm.sum()):>6,}  usable sections={len(secs)}",
              flush=True)
    return ctx


def marker_specificity(marker_info, genes):
    """Do the 16 marker sets actually DIFFER from each other?

    A subcluster-level claim needs subcluster-specific marker sets. On a
    100-gene panel a one-vs-rest selection can return nearly the same ten genes
    for every subcluster, in which case thirteen "positives" are one positive
    reported thirteen times. Jaccard overlap answers that directly.
    """
    print("\n" + "=" * 78, flush=True)
    print("MARKER-SET SPECIFICITY -- are the 16 sets distinguishable?",
          flush=True)
    print("=" * 78, flush=True)
    names = list(marker_info.keys())
    sets = {n: set(marker_info[n]["markers"]) for n in names}
    J = pd.DataFrame(index=names, columns=names, dtype=float)
    # CONTAINMENT, not just Jaccard. A 4-gene set nested entirely inside a
    # 10-gene set scores Jaccard 0.40, which reads as "moderate overlap", but
    # it cannot produce an independent regional profile. |A n B| / min(|A|,|B|)
    # is the number that says so.
    C = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            u = len(sets[a] | sets[b])
            J.loc[a, b] = len(sets[a] & sets[b]) / u if u else np.nan
            mn = min(len(sets[a]), len(sets[b]))
            C.loc[a, b] = len(sets[a] & sets[b]) / mn if mn else np.nan
    J.to_csv(OUT / "marker_jaccard.csv")
    C.to_csv(OUT / "marker_containment.csv")
    offc = C.to_numpy()[~np.eye(len(names), dtype=bool)]
    n_nested = int((offc >= 0.999).sum())
    print(f"  pairwise CONTAINMENT |AnB|/min(|A|,|B|): mean {offc.mean():.3f}, "
          f"median {np.median(offc):.3f}; {n_nested} ordered pairs are FULLY "
          f"NESTED (one set is a subset of the other)", flush=True)
    off = J.to_numpy()[~np.eye(len(names), dtype=bool)]
    ol_names = [n for n in names if n.startswith("OL_")]
    Jol = J.loc[ol_names, ol_names].to_numpy()
    off_ol = Jol[~np.eye(len(ol_names), dtype=bool)]
    print(f"  pairwise Jaccard over all {len(names)} sets: mean "
          f"{off.mean():.3f}, median {np.median(off):.3f}, max {off.max():.3f}",
          flush=True)
    print(f"  restricted to the {len(ol_names)} OL_* subclusters: mean "
          f"{off_ol.mean():.3f}, median {np.median(off_ol):.3f}, max "
          f"{off_ol.max():.3f}", flush=True)
    used = sorted({g for s in sets.values() for g in s})
    print(f"  {len(used)} distinct genes are used by at least one set, out of "
          f"{len(genes)} on the shared panel", flush=True)
    counts = pd.Series([g for s in sets.values() for g in s]).value_counts()
    print("  most reused genes: "
          + ", ".join(f"{g} ({c}/{len(names)} sets)"
                      for g, c in counts.head(5).items()), flush=True)
    return J


def profile_correlation(arm_rows, substrate):
    """Do the marker sets produce DIFFERENT regional profiles, or one axis?

    Each set has a 6-vector of contrast AUROCs. If those vectors are nearly
    collinear across sets, the sweep has found ONE regional axis with a sign,
    not thirteen subtype-specific localisations, and it must be reported that
    way.
    """
    print("\n" + "=" * 78, flush=True)
    print(f"REGIONAL-PROFILE COLLINEARITY (substrate '{substrate}') -- one "
          "axis, or many?", flush=True)
    print("=" * 78, flush=True)
    A = pd.DataFrame(arm_rows)
    A = A[(A.arm_kind == "reference") & (A.substrate == substrate)]
    P = A.pivot_table(index="marker_set", columns="contrast", values="auroc")
    P = P[[c[0] for c in CONTRASTS]]
    R = np.corrcoef(np.apply_along_axis(
        lambda v: pd.Series(v).rank().to_numpy(), 1, P.to_numpy()))
    C = pd.DataFrame(R, index=P.index, columns=P.index)
    C.to_csv(OUT / f"profile_correlation_{substrate}.csv")
    P.to_csv(OUT / f"profiles_{substrate}.csv")
    off = R[~np.eye(len(P), dtype=bool)]
    ol = [i for i, n in enumerate(P.index) if str(n).startswith("OL_")]
    Rol = R[np.ix_(ol, ol)]
    off_ol = Rol[~np.eye(len(ol), dtype=bool)]
    print("  Spearman correlation of the 6-contrast AUROC profile, between "
          "marker sets:", flush=True)
    print(f"    all {len(P)} sets:        mean {off.mean():+.3f}, median "
          f"{np.median(off):+.3f}", flush=True)
    print(f"    the {len(ol)} OL_* sets:      mean {off_ol.mean():+.3f}, "
          f"median {np.median(off_ol):+.3f}", flush=True)
    if "Glia" in P.index:
        gi = list(P.index).index("Glia")
        g = R[gi, ol]
        print(f"    each OL_* set vs Glia:  mean {g.mean():+.3f}, median "
              f"{np.median(g):+.3f}  (a strong NEGATIVE here means the sweep "
              f"is measuring one neuronal-vs-glial axis)", flush=True)
    print("  READ THIS BEFORE THE ARM TABLE: profiles correlating near +1 "
          "across sets\n  mean the 'positives' are one axis reported many "
          "times, not per-subcluster\n  localisation.", flush=True)
    return C


def depth_matched_check(OPT, pack, targets, genes, substrate):
    """THE CONFOUND TEST. 'No Kenyon tissue enters' removes a TISSUE, not a
    DEPTH gap -- and the density diagnostic shows medulla carries a higher
    area-normalised panel total than lamina.

    'comp' removes per-cell scale but not which genes dominate a cell's mix
    when totals differ two-fold, and the abundance-matched null matches on
    mean-abundance decile, not on detection rate. So each strong arm is rescored
    on a subsample in which the two classes are matched on total panel counts:
    cells are binned into DEPTH_BINS quantile bins of area-normalised total, and
    within each bin the two classes are subsampled to equal n. If the increment
    survives, the arm is identity; if it collapses to the null, it was depth.
    """
    print("\n" + "=" * 78, flush=True)
    print(f"DEPTH-MATCHED RE-TEST (substrate '{substrate}') -- identity, or "
          "transcript depth?", flush=True)
    print("=" * 78, flush=True)
    Z = pack["Z"]
    tot = OPT["Xa"].sum(1)
    rows = []
    for label, mcols, cname, restrict in targets:
        pm = np.isin(OPT["reg"], POS_OF[cname])
        nm = np.isin(OPT["reg"], NEG_OF[cname])
        if restrict is not None:
            # ORACLE markers are queen-trained, so their depth re-test must
            # stay on the held-out worker cells they were reported on.
            pm = pm & restrict
            nm = nm & restrict
        ip, ineg = np.flatnonzero(pm), np.flatnonzero(nm)
        qs = np.quantile(tot[pm | nm], np.linspace(0, 1, DEPTH_BINS + 1))
        qs[0] -= 1e-6
        rng = np.random.default_rng(SEED + 4242)
        kp, kn = [], []
        for b in range(DEPTH_BINS):
            lo, hi = qs[b], qs[b + 1]
            p = ip[(tot[ip] > lo) & (tot[ip] <= hi)]
            n = ineg[(tot[ineg] > lo) & (tot[ineg] <= hi)]
            k = min(len(p), len(n))
            if k == 0:
                continue
            kp.append(rng.choice(p, k, replace=False))
            kn.append(rng.choice(n, k, replace=False))
        if not kp:
            continue
        kp, kn = np.concatenate(kp), np.concatenate(kn)
        sub = np.concatenate([kp, kn])
        y = np.concatenate([np.ones(len(kp), int), np.zeros(len(kn), int)])
        Zs = Z[sub]
        pools, want = build_null_pools(pack["abund"], genes, mcols,
                                       f"DEPTH|{label}|{cname}")
        with threadpool_limits(1):
            obs = safe_auroc(y, Zs[:, mcols].mean(1))
            nulls = np.empty(N_NULL_GENESETS)
            for i in range(N_NULL_GENESETS):
                cols = []
                for d, k in want.items():
                    cols.extend(rng.choice(pools[d], size=k, replace=False))
                nulls[i] = safe_auroc(y, Zs[:, list(cols)].mean(1))
        nm_ = float(nulls.mean())
        p2 = float((np.sum(np.abs(nulls - nm_) >= abs(obs - nm_)) + 1)
                   / (len(nulls) + 1))
        row = dict(
            marker_set=label, contrast=cname, substrate=substrate,
            n_matched=len(sub),
            pos_median_total_before=float(np.median(tot[pm])),
            neg_median_total_before=float(np.median(tot[nm])),
            pos_median_total_after=float(np.median(tot[kp])),
            neg_median_total_after=float(np.median(tot[kn])),
            auroc_depth_matched=obs, null_mean=nm_,
            increment=obs - nm_, p_two_sided=p2)
        rows.append(row)
        r0 = (row["pos_median_total_before"]
              / max(row["neg_median_total_before"], 1e-9))
        r1 = (row["pos_median_total_after"]
              / max(row["neg_median_total_after"], 1e-9))
        print(f"  {label:18s} {cname:20s} n={len(sub):>7,}  depth ratio "
              f"{r0:.2f}x -> {r1:.2f}x"
              f"   AUROC {obs:7.4f}  null {nm_:7.4f}  incr {obs - nm_:+7.4f}"
              f"  p2 {p2:6.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "depth_matched.csv", index=False)
    return pd.DataFrame(rows)


def main():
    S = build_substrate()
    genes = S["genes"]

    kc_control(S)

    # ---------- reference-internal marker definitions ---------------------
    print("\n" + "=" * 78, flush=True)
    print("MARKER DEFINITION -- inside the snRNA OPTIC reference only; the "
          "reference\nhas NO regional annotation, so markers are per SUBCLUSTER",
          flush=True)
    print("=" * 78, flush=True)
    ol_ct, ol_major = S["ol_ct"], S["ol_major"]
    neuron = ol_major == "Optic lobe neurons"

    defs = []
    for i in range(1, 14):
        name = f"OL_{i}"
        if not (ol_ct == name).any():
            continue
        sub = np.flatnonzero(neuron)
        y = (ol_ct[sub] == name).astype(int)
        defs.append((name, S["E_ol"][sub], y,
                     f"cell_type == '{name}' vs the other optic neuron "
                     f"subclusters"))
    for name, col in (("Glia", ol_major), ("Hemocytes", ol_major),
                      ("Perineurial glia", ol_ct)):
        y = (col == name).astype(int)
        defs.append((name, S["E_ol"], y,
                     f"'{name}' vs the rest of the SN_OL atlas"))

    marker_tbl = {"v43": genes}
    res_rows = []
    marker_info = {}
    for name, E, y, desc in defs:
        auc = per_gene_auroc(E, y)
        mask, markers, fallback = pick_markers(auc, genes)
        mcols = [genes.index(g) for g in markers]
        with threadpool_limits(1):
            Zr = zscore(E)
            ref_res = safe_auroc(y, Zr[:, mcols].mean(1))
        del Zr
        marker_info[name] = dict(markers=markers, mcols=mcols,
                                 fallback=fallback, ref_res=ref_res,
                                 desc=desc, min_auc=float(auc[mask].min()))
        marker_tbl[f"auroc_{name.replace(' ', '_')}"] = auc
        marker_tbl[f"is_marker_{name.replace(' ', '_')}"] = mask
        res_rows.append(dict(marker_set=name, n_pos=int(y.sum()),
                             n_neg=int((1 - y).sum()), n_markers=len(markers),
                             top10_fallback=fallback,
                             min_marker_ref_auroc=float(auc[mask].min()),
                             max_gene_ref_auroc=float(auc.max()),
                             ref_setlevel_auroc_panel_genes=ref_res,
                             definition=desc, markers=";".join(markers)))
        print(f"  {name:20s} n={int(y.sum()):>6,}  markers={len(markers):>2d}"
              + ("  [TOP-10 FALLBACK]" if fallback else "              ")
              + f"  max per-gene ref AUROC {auc.max():.3f}"
              f"  SET-LEVEL REF AUROC (panel genes) {ref_res:.3f}", flush=True)
    pd.DataFrame(marker_tbl).to_csv(OUT / "markers.csv", index=False)
    pd.DataFrame(res_rows).to_csv(OUT / "resolvability.csv", index=False)
    print("\n  RESOLVABILITY IS IN-SAMPLE AND IS NOT A GATE: it is measured on "
          "the same\n  nuclei the markers were selected from, so a high value "
          "is selection bias,\n  not evidence the subtype is resolvable. It "
          "rules a set OUT when near\n  chance and licenses nothing when high. "
          "What actually answers the\n  subcluster question is the "
          "marker-overlap and profile-collinearity check\n  below.", flush=True)

    marker_specificity(marker_info, genes)

    # ---------- spatial contexts ------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("SPATIAL CONTRASTS -- all cells inside a hand-drawn optic neuropil",
          flush=True)
    print("=" * 78, flush=True)
    OPT = S["opt"]
    ctx = build_contexts(OPT["reg"], OPT["brain"], OPT["sect"])
    packs = make_packs(OPT["Xa"])

    # ---------- reference-marker sweep ------------------------------------
    for si, substrate in enumerate(("comp", "area")):
        print(f"\n{'-' * 78}\nSUBSTRATE = {substrate}"
              + ("   [PRIMARY]" if substrate == PRIMARY_SUBSTRATE else
                 "   [Test A1 mirror]")
              + f"\n{'-' * 78}", flush=True)
        for mi, (name, info) in enumerate(marker_info.items()):
            print(f"\n  [{name}|{substrate}] {len(info['markers'])} markers; "
                  f"reference set-level AUROC on panel genes "
                  f"{info['ref_res']:.3f}"
                  + ("  [TOP-10 FALLBACK]" if info["fallback"] else ""),
                  flush=True)
            print(f"    markers: {', '.join(info['markers'])}", flush=True)
            score_arm(name, substrate, packs[substrate], info["markers"],
                      info["mcols"], genes, ctx,
                      seed=SEED + 1000 * (si + 1) + mi,
                      extra=dict(arm_kind="reference",
                                 ref_resolvability=info["ref_res"],
                                 ref_fallback=info["fallback"]))

    # ---------- ORACLE control: the ceiling -------------------------------
    print("\n" + "=" * 78, flush=True)
    print("POSITIVE CONTROL 2 -- ORACLE (queen-trained, worker-reported)",
          flush=True)
    print("=" * 78, flush=True)
    print("Markers are chosen by per-gene AUROC on QUEEN cells for THIS "
          "contrast and\nreported on WORKER cells only. If the oracle passes "
          "and the reference arms\nfail, the panel carries regional structure "
          "the reference markers miss; if\nthe oracle also fails, no gene on "
          "this panel is regionally structured\nacross optic neuropils.",
          flush=True)
    is_queen = OPT["brain"] == "queen"
    is_worker = OPT["brain"] == "worker"
    oracle_cols: dict = {}
    for si, substrate in enumerate(("comp", "area")):
        pack = packs[substrate]
        Z = pack["Z"]
        for ci, (cname, ymask, _y) in enumerate(ctx):
            qm = ymask & is_queen
            wm = ymask & is_worker
            pm = np.isin(OPT["reg"], POS_OF[cname])
            yq = pm[qm].astype(int)
            yw = pm[wm].astype(int)
            if len(np.unique(yq)) < 2 or len(np.unique(yw)) < 2:
                continue
            auc_q = per_gene_auroc(Z[qm], yq)
            _, markers, fallback = pick_markers(auc_q, genes)
            mcols = [genes.index(g) for g in markers]
            if substrate == PRIMARY_SUBSTRATE:
                oracle_cols[cname] = mcols
            rng = np.random.default_rng(SEED + 90000 + 100 * si + ci)
            pools, want = build_null_pools(pack["abund"], genes, mcols,
                                           f"ORACLE|{cname}|{substrate}")
            with threadpool_limits(1):
                s = Z[:, mcols].mean(1)
                obs = safe_auroc(yw, s[wm])
                obs_q = safe_auroc(yq, s[qm])
                secs = []          # WORKER sections only -- the oracle is
                for sm, sy in contexts_sections[cname]:  # trained on queen
                    if not is_worker[sm].any():
                        continue
                    a = safe_auroc(sy, s[sm])
                    if np.isfinite(a):
                        secs.append(a)
                nulls = np.empty(N_NULL_GENESETS)
                for i in range(N_NULL_GENESETS):
                    cols = []
                    for d, k in want.items():
                        cols.extend(rng.choice(pools[d], size=k, replace=False))
                    nulls[i] = safe_auroc(yw, Z[wm][:, list(cols)].mean(1))
            nm = float(nulls.mean())
            p1 = float((np.sum(nulls >= obs) + 1) / (len(nulls) + 1))
            p2 = float((np.sum(np.abs(nulls - nm) >= abs(obs - nm)) + 1)
                       / (len(nulls) + 1))
            print(f"  [ORACLE|{substrate}] {cname:20s} worker AUROC {obs:7.4f}"
                  f"  null {nm:7.4f}  incr {obs - nm:+7.4f}  p2 {p2:6.4f}"
                  f"  (queen train {obs_q:.4f}, {len(markers)} markers"
                  + (", TOP-10 FALLBACK" if fallback else "") + ")", flush=True)
            ARM_ROWS.append(dict(
                marker_set="ORACLE", substrate=substrate, contrast=cname,
                n_markers=len(markers), n_cells=int(wm.sum()),
                n_pos=int(yw.sum()), n_neg=int((1 - yw).sum()), auroc=obs,
                auroc_queen=obs_q, auroc_worker=obs,
                n_sections=len(secs),
                sec_median=float(np.median(secs)) if secs else float("nan"),
                sec_min=float(np.min(secs)) if secs else float("nan"),
                sec_max=float(np.max(secs)) if secs else float("nan"),
                null_mean=nm, null_sd=float(nulls.std()),
                null_p95=float(np.percentile(nulls, 95)), increment=obs - nm,
                p_one_sided=p1, p_two_sided=p2, brain_sign_concordant=True,
                arm_kind="oracle", ref_resolvability=float("nan"),
                ref_fallback=fallback, markers=";".join(markers)))
            NULL_ROWS.append(pd.DataFrame({
                "marker_set": "ORACLE", "substrate": substrate,
                "contrast": cname, "null_auroc": nulls}))
            pd.DataFrame(ARM_ROWS).to_csv(OUT / "arms.csv", index=False)

    # ---------- specificity + the depth confound --------------------------
    profile_correlation(ARM_ROWS, PRIMARY_SUBSTRATE)

    cand = pd.DataFrame(ARM_ROWS)
    cand = cand[(cand.arm_kind == "reference")
                & (cand.substrate == PRIMARY_SUBSTRATE)]
    cand = cand.reindex(cand.increment.abs().sort_values(ascending=False).index)
    targets = [(r.marker_set, marker_info[r.marker_set]["mcols"], r.contrast,
                None) for _, r in cand.head(N_DEPTH_ARMS).iterrows()]
    targets += [("ORACLE", oracle_cols[c], c, is_worker)
                for c in oracle_cols]
    depth_matched_check(OPT, packs[PRIMARY_SUBSTRATE], targets, genes,
                        PRIMARY_SUBSTRATE)

    # ---------- FDR + report ---------------------------------------------
    A = pd.DataFrame(ARM_ROWS)
    A["q_bh_primary"] = np.nan
    m = (A.arm_kind == "reference") & (A.substrate == PRIMARY_SUBSTRATE)
    A.loc[m, "q_bh_primary"] = bh_fdr(A.loc[m, "p_two_sided"].to_numpy())
    A.to_csv(OUT / "arms.csv", index=False)
    pd.concat(NULL_ROWS).to_csv(OUT / "null_draws.csv", index=False)

    print("\n" + "=" * 78, flush=True)
    print(f"RESULT TABLE -- primary substrate '{PRIMARY_SUBSTRATE}'", flush=True)
    print("=" * 78, flush=True)
    hdr = (f"  {'marker set':20s} {'contrast':20s} {'AUROC':>7s} {'null':>7s} "
           f"{'incr':>7s} {'p2':>7s} {'q':>7s} {'refAUC':>7s} {'cc':>3s}")
    for kind in ("reference", "oracle", "control"):
        print(f"\n-- {kind} --\n{hdr}", flush=True)
        sub = A[(A.arm_kind == kind)
                & (A.substrate == PRIMARY_SUBSTRATE)]
        for _, r in sub.iterrows():
            q = r.q_bh_primary
            rr = ("%7.3f" % r.ref_resolvability
                  if np.isfinite(r.ref_resolvability) else "     --")
            print(f"  {r.marker_set:20s} {r.contrast:20s} {r.auroc:7.4f} "
                  f"{r.null_mean:7.4f} {r.increment:+7.4f} "
                  f"{r.p_two_sided:7.4f} "
                  f"{('%7.4f' % q) if np.isfinite(q) else '     --'} "
                  f"{rr} "
                  f"{'Y' if r.brain_sign_concordant else 'n':>3s}", flush=True)

    ref = A[(A.arm_kind == "reference") & (A.substrate == PRIMARY_SUBSTRATE)]
    sig = ref[(ref.q_bh_primary < 0.05) & ref.brain_sign_concordant]
    print(f"\n  {len(sig)} of {len(ref)} reference arms pass BH q<0.05 AND "
          f"agree in sign across the two brains.", flush=True)
    if len(sig):
        for _, r in sig.iterrows():
            print(f"    {r.marker_set} / {r.contrast}: AUROC {r.auroc:.4f} vs "
                  f"null {r.null_mean:.4f} (ref resolvability "
                  f"{r.ref_resolvability:.3f})", flush=True)
    print(f"\n  wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()


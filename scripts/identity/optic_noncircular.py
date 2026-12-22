"""Optic-lobe equivalent of the non-circular Test A1.

WHY THIS EXISTS. The cell-type mapping is validated with three
non-circular tests, and all three are central-brain / Kenyon-cell only
(scripts/reframe_noncircular_validation.py, Tests A1/B/C). "Optic lobe cells"
is a large share of the atlas and the anatomy-guided cluster vote assigns clusters
sitting >50% inside optic neuropils directly, so the single largest category
carries no non-circular validation. This script runs the optic mirror of
Test A1.

THE TEST. Optic-lobe marker genes are defined ENTIRELY INSIDE the snRNA-seq
optic-lobe reference, using only that atlas's own curated labels. Those genes
are then scored on Xenium cells (area-normalised panel counts, and again on
within-cell composition -- see TWO SUBSTRATES below), and we ask
whether the score separates hand-drawn optic-neuropil anatomy
(in_lamina | in_medulla | in_lobula) from hand-drawn Kenyon-compartment
anatomy (in_kc_ic | in_kc_nc | in_kc_oc). Nothing Tangram-derived is attached
to any Xenium cell: the reference contributes a GENE LIST, the Xenium data
contributes measured expression, and the anatomy is hand-drawn GeoJSON that
neither the reference nor Tangram has ever seen.

MARKER DEFINITION (two arms, both reference-internal)
  "within-OL": one-vs-rest AUROC of major_cell_type == 'Optic lobe neurons'
           against the REST OF THE OPTIC-LOBE ATLAS (glia, hemocytes, the
           atlas's KC nuclei). This is the literal structural mirror of A1,
           whose KC markers are 'Kenyon cells' vs rest-of-the-CB-atlas.
  "OL-vs-CB": the same one-vs-rest AUROC computed after concatenating the
           optic-lobe and central-brain atlases, so the negative set is the
           whole central brain. Broader contrast, better matched to the
           spatial optic-vs-calyx question, but it uses the dissection split
           rather than a single atlas.

THE TWO OPTIC ARMS AGREE, SO NOTHING TURNS ON PICKING ONE. They land close
together on the area substrate, so both are reported and neither is
privileged. The reference-side check below is a DIAGNOSTIC ONLY and is
deliberately not used to choose between them: it cannot separate "these
genes are optic-specific" from "Kenyon nuclei are sparse for these genes",
which turns out to be the operative distinction here.

A DIAGNOSTIC, NOT AN ADJUDICATOR. In the optic atlas 'Optic lobe neurons'
dominates and the negative set is mostly glia, so a naive one-vs-rest
selection can return PAN-NEURONAL genes rather than optic-vs-central genes.
The selected markers are therefore also scored REFERENCE-SIDE on optic-lobe
neurons (SN_OL) versus Kenyon-cell nuclei (SN_CB), written to
reference_check.csv. Read that number as a description, not a verdict: a
high value is equally consistent with "these genes are optic-specific" and
with "Kenyon nuclei are sparse for these genes", which it cannot separate.
What settles the question is the identity of the selected genes -- see WHY
below.

NULL. Identical machinery to A1: 1,000 random gene sets matched to the
markers' expression-abundance decile profile, one-sided empirical p
(nulls >= observed). NOTE THE DIRECTION REVERSES relative to A1. Kenyon-cell
soma carries a higher area-normalised transcript density than optic tissue, so
with optic as the POSITIVE class the abundance-matched null sits BELOW 0.5,
not above it as in A1.

TWO SUBSTRATES, AND A SYMMETRIC KENYON CONTROL. On Test A1's own
area-normalised substrate the Kenyon compartment carries the higher transcript
density, and that gap can be larger than any marker signal on a 100-gene
panel: an optic arm can then score raw AUROC far below chance while still
sitting above an abundance-matched null that is itself far below 0.5. The
matched null corrects the comparison but cannot rescue the statistic. So each
marker set is also scored on WITHIN-CELL COMPOSITION (each cell's panel counts
over that cell's own panel total), where density cancels at the source, and
Test A1's own Kenyon-cell marker definition is run through the identical
machinery with calyx as the positive class. Decile matching uses
area-normalised abundance on both substrates. That gives a 3x2 table --
{optic within-OL, optic OL-vs-CB, Kenyon control} x {area, composition} -- so
the optic number is read against the published direction measured the same
way, not against a number from another script. The area arms remain the
literal mirror and are reported as such. summary.csv holds the table.

READ THE RAW AUROC AND ITS DIRECTION, NOT THE P-VALUE. An AUROC below 0.5
means the reference's optic markers score optic tissue LOWER than Kenyon
tissue, which is a different statement from "weak".

The KC control must reproduce Test A1 on this substrate to three decimals
(statistic, null, p, per caste and the per-section summary), so the harness
is a faithful mirror and the optic arms differ from the published test only
in which marker set goes in. On the composition substrate the optic arms are
compared with random genes of matched abundance on transcript MIX rather than
amount; the Kenyon control is run there too.

WHY. The 100 shared panel genes contain no optic-specific probe. Kenyon
markers clear reference AUROC >= 0.80; few optic markers do under either arm,
and an arm with fewer than three genes above ``MARKER_AUROC_CUT`` falls back
to its top ten (``pick_markers``). The genes the panel supplies for optic are
pan-neuronal synaptic machinery and housekeeping genes (syntaxin 1A, VGlut,
VAChT, nAChR alpha3, NMDA-R1, glycine-R alpha1, AChE, oct-beta-2R, eEF-1
alpha, Hsp90), which are DENSER in Kenyon somata than in optic neuropil. That
is how the score can run backwards rather than merely flat.

BUG NOT INHERITED FROM A1. A1's null builder draws
``rng.choice(pool[d], size=min(k, len(pool[d])))``, which silently returns
FEWER genes than the marker count when a decile is marker-saturated, shifting
the null's mean and variance. Here the pool is asserted, and a saturated
decile widens to the nearest deciles with a printed warning.

WHAT THIS CAN AND CANNOT LICENSE. What this test found is a PANEL-COVERAGE
result, not a mapping-quality one. Cells inside the hand-drawn optic neuropils
are optic-lobe cells as a matter of location and nothing here disputes that;
what has no independent support is any claim that they were TRANSCRIPTOMICALLY
identified as optic types. A pass would have licensed "reference-defined optic
identity tracks hand-drawn optic anatomy in the spatial data". It does NOT
validate the OL_1..OL_13 subtype calls, and it does NOT validate the
anatomy-guided vote's RULE -- that rule assigns clusters BY anatomical
membership, so any anatomy-scored test of the vote's output is circular (the
spatial-coherence analysis excludes the vote for exactly this reason). This
test is non-circular because it uses reference markers plus
anatomy and no vote output; the claim it supports is correspondingly narrower
than "the optic assignment is validated".

CRASH NOTE (this host). scipy/sklearn numeric kernels are silently killed with
no traceback when they fan out over the 128 cores here. faulthandler is
enabled and the heavy loops (per-gene reference AUROC, the 1,000-draw null,
the spatial scoring) run inside ``threadpoolctl.threadpool_limits(1)``
preemptively. That combination ran clean; if a future edit reintroduces a
silent death, the offending block is the one outside a threadpool_limits
context.

LABEL PROVENANCE. No Tangram column is read at all -- not from
combined_clustered.h5ad (whose own ``tangram_cell_type`` is the stale permuted
one) and not from the colfix object. The Xenium file is used only for raw
counts, cell_area, brain, slice_name and the six hand-drawn anatomy flags.

Run:  PYTHONPATH=src .venv/bin/python scripts/identity/optic_noncircular.py

Outputs to results/reframe/optic_noncircular/:
    summary.csv            one row per reported number, with its null
    markerscore.csv        per arm x split (all / brain / section) AUROC
    null_draws.csv         the 1,000 matched-gene-set null AUROCs, per arm
    markers.csv            per-gene reference AUROCs and marker membership
    reference_check.csv    reference-side OL-neuron vs KC-nucleus separation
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
OUT = REFRAME / "optic_noncircular"
OUT.mkdir(parents=True, exist_ok=True)

CALYX_FLAGS = ["in_kc_oc", "in_kc_ic", "in_kc_nc"]
OPTIC_FLAGS = ["in_lamina", "in_medulla", "in_lobula"]
SEED = 0
N_NULL_GENESETS = 1000          # same as Test A1
MARKER_AUROC_CUT = 0.70         # same as Test A1
MARKER_CAP = 15                 # same as Test A1
MIN_SECTION_CELLS = 200         # same as Test A1

rng = np.random.default_rng(SEED)
SUMMARY: list[dict] = []


def record(arm, quantity, value, null_value, null_desc, verdict, note=""):
    SUMMARY.append(dict(arm=arm, quantity=quantity, value=value,
                        null=null_value, null_description=null_desc,
                        circularity=verdict, note=note))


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
    """counts -> CP10k -> log1p on the FULL gene space, nothing inherited.

    Traps guarded (documented in reframe_noncircular_validation.py):
    stale var['highly_variable'], inherited obsm, already-log1p X.
    """
    dropped = list(adata.obsm.keys())
    for k in dropped:
        del adata.obsm[k]
    if dropped:
        print(f"    [{tag}] dropped inherited obsm: {dropped}", flush=True)
    if "highly_variable" in adata.var.columns:
        n_hv = int(adata.var["highly_variable"].sum())
        del adata.var["highly_variable"]
        print(f"    [{tag}] dropped stale highly_variable ({n_hv}/{adata.n_vars})",
              flush=True)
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


# ══════════════════════════════════════════════════════════ substrate ═══
def build_substrate():
    print("\n" + "=" * 78, flush=True)
    print("SUBSTRATE", flush=True)
    print("=" * 78, flush=True)

    mapping = load_gene_mapping()

    print("loading snRNA OpticLobe reference ...", flush=True)
    ol = ad.read_h5ad(SN_OL)
    print("loading snRNA CentralBrain reference ...", flush=True)
    cb = ad.read_h5ad(SN_CB)

    print("\n  SN_OL composition (the negative set for the PRIMARY arm):",
          flush=True)
    ol_comp = ol.obs["major_cell_type"].value_counts()
    for k, v in ol_comp.items():
        print(f"    {k:24s} {v:>7,}  ({100 * v / ol.n_obs:5.1f}%)", flush=True)
    print("  SN_CB composition:", flush=True)
    for k, v in cb.obs["major_cell_type"].value_counts().items():
        print(f"    {k:24s} {v:>7,}  ({100 * v / cb.n_obs:5.1f}%)", flush=True)

    print("\nloading Xenium combined_clustered.h5ad "
          "(counts + anatomy only; NO cell-type column is read) ...", flush=True)
    xen = ad.read_h5ad(SPATIAL)
    xen.obs_names_make_unique()
    print(f"  {xen.n_obs:,} cells x {xen.n_vars} probes", flush=True)

    # ---- gene bridge: panel INTERSECT SN_CB INTERSECT SN_OL --------------
    sp_v43 = map_spatial_genes_to_v43(list(xen.var_names), mapping)
    gm = pd.DataFrame({"spatial_var": list(xen.var_names), "v43": sp_v43})
    ol_v43, cb_v43 = set(map(str, ol.var_names)), set(map(str, cb.var_names))
    gm["in_ol"] = gm.v43.isin(ol_v43)
    gm["in_cb"] = gm.v43.isin(cb_v43)
    keep = gm[gm.in_ol & gm.in_cb].reset_index(drop=True)
    dup = int(keep.v43.duplicated(keep=False).sum())
    keep = keep.drop_duplicates(subset="v43", keep="first").reset_index(drop=True)
    genes = keep.v43.tolist()
    sp_cols = keep.spatial_var.tolist()
    print(f"  panel probes {len(gm)}; in SN_OL {int(gm.in_ol.sum())}; "
          f"in SN_CB {int(gm.in_cb.sum())}; duplicate v43 probes {dup}; "
          f"SHARED GENE SPACE (panel n SN_OL n SN_CB) = {len(genes)}", flush=True)
    gm.to_csv(OUT / "gene_bridge.csv", index=False)

    # ---- anatomy (hand-drawn GeoJSON, never seen by Tangram) -------------
    calyx = np.zeros(xen.n_obs, bool)
    for f in CALYX_FLAGS:
        calyx |= xen.obs[f].to_numpy(bool)
    optic = np.zeros(xen.n_obs, bool)
    for f in OPTIC_FLAGS:
        optic |= xen.obs[f].to_numpy(bool)
    sel = calyx ^ optic                    # exactly one compartment
    idx = np.flatnonzero(sel)
    print(f"  anatomy: optic {optic.sum():,}, calyx {calyx.sum():,}, "
          f"both {(calyx & optic).sum():,}; scored cells (exactly one) "
          f"{idx.size:,}", flush=True)

    # ---- Xenium expression: area-normalised raw counts, SELECTED CELLS ---
    # Xlog is never built -- this test scores area-normalised counts only.
    raw = xen.raw.to_adata() if xen.raw is not None else xen
    raw = raw[:, xen.var_names]
    Xr = dense(raw[idx][:, sp_cols].X).astype(np.float32)
    assert not is_log_scale(Xr), "Xenium raw.X is not integer counts"
    area = xen.obs["cell_area"].to_numpy(np.float32)[idx]
    med_area = float(np.median(area[area > 0]))
    Xa = (Xr / np.clip(area[:, None], 1e-6, None) * med_area).astype(np.float32)
    del Xr, raw
    print(f"  Xenium area-normalised (median cell_area {med_area:.1f} um2), "
          f"matrix {Xa.shape}", flush=True)

    xmeta = pd.DataFrame({
        "brain": xen.obs["brain"].astype(str).values[idx],
        "slice_name": xen.obs["slice_name"].astype(str).values[idx],
        "in_optic": optic[idx],
    })
    del xen

    # ---- reference expression on the shared gene space -------------------
    # normalise on the FULL transcriptome, THEN subset (CP10k over 100 genes
    # is a different quantity and silently changes every mean).
    ol = prep(ol, "snRNA OL")
    cb = prep(cb, "snRNA CB")
    E_ol = dense(ol[:, genes].X).astype(np.float32)
    E_cb = dense(cb[:, genes].X).astype(np.float32)
    ol_major = ol.obs["major_cell_type"].astype(str).values
    cb_major = cb.obs["major_cell_type"].astype(str).values
    del ol, cb

    return dict(genes=genes, Xa=Xa, xmeta=xmeta,
                E_ol=E_ol, ol_major=ol_major, E_cb=E_cb, cb_major=cb_major,
                med_area=med_area, ol_comp=ol_comp)


# ═══════════════════════════════════════════════ matched-null scoring ═══
def matched_null(Zpack, y, genes, mcols, n_draws, rng, tag):
    """A1's abundance-matched gene-set null, with the short-draw bug fixed."""
    abund = Zpack["abund"]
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
            # widen to the nearest deciles rather than silently drawing fewer
            # genes than the marker set has (A1's bug).
            print(f"    WARNING [{tag}] decile {d} is marker-saturated "
                  f"({len(p)} non-marker genes for {k} slots) -- widening to "
                  f"nearest deciles", flush=True)
            # The widened pool must be strictly LARGER than k, or every draw
            # returns the same k genes and that decile contributes zero
            # variance to the null.
            order_d = np.argsort(np.abs(decile - d)
                                 + 1e-6 * np.arange(len(genes)), kind="stable")
            cand = [i for i in order_d if not_marker[i]]
            p = np.array(cand[:min(len(cand), max(3 * k, k + 5))])
            print(f"      widened pool for decile {d}: {len(p)} genes "
                  f"for {k} slots", flush=True)
        assert len(p) >= k, f"[{tag}] decile {d}: pool {len(p)} < {k}"
        pools[d] = p

    print(f"    [{tag}] {n_draws} abundance-matched random gene sets "
          f"(decile profile {want}) ...", flush=True)
    Zm = Zpack["Z"]
    nulls = np.empty(n_draws)
    with threadpool_limits(1):
        for i in range(n_draws):
            cols = []
            for d, k in want.items():
                cols.extend(rng.choice(pools[d], size=k, replace=False))
            nulls[i] = roc_auc_score(y, Zm[:, list(cols)].mean(1))
    return nulls[np.isfinite(nulls)], want


def run_arm(S, arm, auc_ref, ref_desc, Zpack, y, brain, sect, rows, null_rows):
    genes = S["genes"]
    mask, markers, fallback = pick_markers(auc_ref, genes)
    mcols = [genes.index(g) for g in markers]
    print(f"\n  [{arm}] {len(markers)} markers "
          f"(reference one-vs-rest AUROC >= {auc_ref[mask].min():.3f})"
          + ("  [TOP-10 FALLBACK]" if fallback else ""), flush=True)
    print(f"    definition: {ref_desc}", flush=True)
    print(f"    markers: {', '.join(markers)}", flush=True)

    Zm = Zpack["Z"]

    def set_auroc(cols, m=None):
        s = Zm[:, list(cols)].mean(1)
        yy, ss = (y, s) if m is None else (y[m], s[m])
        if len(np.unique(yy)) < 2:
            return np.nan
        return float(roc_auc_score(yy, ss))

    per_sec: list[float] = []
    n_sec_total = len(np.unique(sect))
    with threadpool_limits(1):
        auroc_set = set_auroc(mcols)
        auroc_pergene = float(np.mean([set_auroc([c]) for c in mcols]))
        print(f"    SET-LEVEL AUROC (mean z of the {len(markers)}-gene score) "
              f"= {auroc_set:.4f}", flush=True)
        print(f"    PER-MARKER MEAN AUROC = {auroc_pergene:.4f}", flush=True)

        rows.append(dict(arm=arm, split="all", n=len(y), auroc_set=auroc_set,
                         auroc_pergene_mean=auroc_pergene))
        for b in np.unique(brain):
            m = brain == b
            a = set_auroc(mcols, m)
            rows.append(dict(arm=arm, split=f"brain:{b}", n=int(m.sum()),
                             auroc_set=a,
                             auroc_pergene_mean=float(np.mean(
                                 [set_auroc([c], m) for c in mcols]))))
            print(f"    brain {b:7s} n={m.sum():>8,}  set-level AUROC "
                  f"{a:.4f}   (independent animal)", flush=True)
        for s in np.unique(sect):
            m = sect == s
            if m.sum() < MIN_SECTION_CELLS:
                continue
            if len(np.unique(y[m])) < 2:
                continue          # section carries only one compartment
            a = set_auroc(mcols, m)
            if np.isfinite(a):
                per_sec.append(a)
                rows.append(dict(arm=arm, split=f"section:{s}", n=int(m.sum()),
                                 auroc_set=a, auroc_pergene_mean=np.nan))
    per_sec = np.array(per_sec)
    if per_sec.size:
        print(f"    per-section: {per_sec.size} of {n_sec_total} sections carry "
              f"BOTH compartments with >= {MIN_SECTION_CELLS} cells; "
              f"median {np.median(per_sec):.4f}, range "
              f"[{per_sec.min():.4f}, {per_sec.max():.4f}]", flush=True)

    nulls, _ = matched_null(Zpack, y, genes, mcols, N_NULL_GENESETS, rng, arm)
    null_mean = float(nulls.mean())
    emp_p = float((np.sum(nulls >= auroc_set) + 1) / (len(nulls) + 1))
    print(f"    MATCHED-EXPRESSION NULL: mean {null_mean:.4f}, "
          f"95th pct {np.percentile(nulls, 95):.4f}, max {nulls.max():.4f}; "
          f"empirical p = {emp_p:.4f}  ({len(nulls)} draws)", flush=True)
    print(f"    >>> INCREMENT OVER NULL = {auroc_set - null_mean:+.4f} "
          f"(this, not the raw AUROC, is the interpretable quantity)",
          flush=True)
    null_rows.append(pd.DataFrame({"arm": arm, "null_auroc": nulls}))

    record(arm, "set-level AUROC (all cells)", auroc_set, null_mean,
           f"{len(nulls)} abundance-matched random {len(markers)}-gene sets "
           f"(mean); empirical p={emp_p:.4f}", "NOT circular",
           f"increment {auroc_set - null_mean:+.4f}")
    record(arm, "per-marker mean AUROC", auroc_pergene, null_mean,
           "same matched gene-set null (set-level scale, approximate)",
           "NOT circular", "reported for parity with Test A1")
    for r in rows:
        if r["arm"] == arm and r["split"].startswith("brain:"):
            record(arm, f"set-level AUROC, {r['split']}", r["auroc_set"],
                   null_mean, "abundance-matched random gene sets (all-cell null)",
                   "NOT circular", "independent animal = biological replicate")
    if per_sec.size:
        record(arm, "set-level AUROC, per-section median",
               float(np.median(per_sec)), null_mean,
               "abundance-matched random gene sets (all-cell null)",
               "NOT circular",
               f"{per_sec.size} sections carrying both compartments")
    return dict(markers=markers, mask=mask, auroc_set=auroc_set,
                null_mean=null_mean, emp_p=emp_p, per_sec=per_sec)


def main():
    S = build_substrate()
    genes = S["genes"]

    # ---------- reference-side marker definitions ------------------------
    print("\n" + "=" * 78, flush=True)
    print("MARKER DEFINITION -- inside the snRNA reference only", flush=True)
    print("=" * 78, flush=True)

    y_ol_within = (S["ol_major"] == "Optic lobe neurons").astype(int)
    print(f"  PRIMARY  (within-OL): {y_ol_within.sum():,} optic-lobe neurons "
          f"vs {len(y_ol_within) - y_ol_within.sum():,} other SN_OL nuclei",
          flush=True)
    auc_within = per_gene_auroc(S["E_ol"], y_ol_within)

    E_both = np.vstack([S["E_ol"], S["E_cb"]])
    y_both = np.concatenate([y_ol_within, np.zeros(S["E_cb"].shape[0], int)])
    print(f"  SENSITIVITY (OL-vs-CB): {y_both.sum():,} optic-lobe neurons vs "
          f"{len(y_both) - y_both.sum():,} nuclei (rest of SN_OL + all SN_CB)",
          flush=True)
    auc_olcb = per_gene_auroc(E_both, y_both)
    del E_both

    # SYMMETRIC CONTROL: Test A1's own Kenyon-cell markers, defined by A1's
    # rule inside SN_CB. Scored here with CALYX as the positive class, so the
    # optic result can be read against the published direction measured on the
    # identical substrate rather than against a number from another script.
    y_kc_cb = (S["cb_major"] == "Kenyon cells").astype(int)
    print(f"  CONTROL  (KC-in-CB, = Test A1's definition): {y_kc_cb.sum():,} "
          f"Kenyon nuclei vs {len(y_kc_cb) - y_kc_cb.sum():,} other SN_CB "
          f"nuclei", flush=True)
    auc_kc = per_gene_auroc(S["E_cb"], y_kc_cb)

    # ---------- the pan-neuronal discriminating check --------------------
    print("\n" + "=" * 78, flush=True)
    print("REFERENCE-SIDE CHECK -- are these markers optic, or pan-neuronal?",
          flush=True)
    print("=" * 78, flush=True)
    print("  Scoring each marker set on SN_OL optic-lobe neurons vs SN_CB "
          "Kenyon-cell nuclei.\n  If the reference itself cannot separate "
          "them, the markers are pan-neuronal\n  and a weak spatial number is "
          "uninformative rather than damning.", flush=True)
    kc_mask = S["cb_major"] == "Kenyon cells"
    E_chk = np.vstack([S["E_ol"][y_ol_within.astype(bool)], S["E_cb"][kc_mask]])
    y_chk = np.concatenate([np.ones(int(y_ol_within.sum()), int),
                            np.zeros(int(kc_mask.sum()), int)])
    Zc = (E_chk - E_chk.mean(0)) / np.clip(E_chk.std(0), 1e-9, None)
    print(f"  {y_chk.sum():,} optic-lobe neurons vs {(1 - y_chk).sum():,} "
          f"KC nuclei", flush=True)

    chk_rows = []
    with threadpool_limits(1):
        for arm, auc in (("within-OL", auc_within), ("OL-vs-CB", auc_olcb)):
            _, markers, _ = pick_markers(auc, genes)
            cols = [genes.index(g) for g in markers]
            a = float(roc_auc_score(y_chk, Zc[:, cols].mean(1)))
            print(f"  [{arm}] reference-side OL-neuron vs KC-nucleus "
                  f"set-level AUROC = {a:.4f}", flush=True)
            chk_rows.append(dict(arm=arm, n_markers=len(markers),
                                 ref_ol_vs_kc_auroc=a,
                                 markers=";".join(markers)))
            record(arm, "REFERENCE-SIDE OL-neuron vs KC-nucleus AUROC", a, 0.5,
                   "chance (both classes are reference nuclei; no matched null "
                   "needed -- this is a marker-quality diagnostic, not a result)",
                   "reference-internal diagnostic",
                   "if this is near chance the markers are pan-neuronal and the "
                   "spatial arm is uninformative")
    pd.DataFrame(chk_rows).to_csv(OUT / "reference_check.csv", index=False)
    del E_chk, Zc

    # ---------- spatial scoring ------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("SPATIAL TEST -- reference optic markers -> hand-drawn optic anatomy",
          flush=True)
    print("=" * 78, flush=True)
    print("CIRCULARITY: NOT circular. The reference contributes a GENE LIST "
          "derived from\nits own labels; the Xenium side contributes measured "
          "area-normalised expression\nand hand-drawn GeoJSON anatomy. No "
          "Tangram output is read anywhere in this\nscript, and the "
          "anatomy-guided cluster vote's output is never touched.", flush=True)

    Xa, m = S["Xa"], S["xmeta"]
    y = m.in_optic.values.astype(int)          # 1 = optic, 0 = Kenyon compartment
    brain = m.brain.values
    sect = m.slice_name.values
    print(f"  {len(y):,} cells: optic {y.sum():,}, Kenyon compartment "
          f"{(1 - y).sum():,}", flush=True)

    tot_ratio = float(Xa[y == 1].sum(1).mean() / Xa[y == 0].sum(1).mean())
    print(f"  CONFOUND (direction REVERSED vs Test A1): mean area-normalised "
          f"total counts optic/calyx = {tot_ratio:.2f}x. Kenyon soma is the "
          f"dense side, so with optic as the POSITIVE class the "
          f"abundance-matched null sits BELOW 0.5, not above it.", flush=True)

    # TWO SUBSTRATES.
    #   area  -- area-normalised counts, exactly Test A1's substrate. This is
    #            the literal mirror, and it inherits A1's density confound with
    #            the sign flipped.
    #   comp  -- within-cell composition: each cell's panel counts divided by
    #            that cell's own panel total. Density cancels at the source,
    #            so the question becomes "does this cell's transcript mix look
    #            optic", not "how much does it express". A1's abundance-matched
    #            null cannot fully absorb the density gap; this substrate
    #            removes it instead of correcting for it, and is reported
    #            beside the mirror rather than in place of it.
    Z_area = (Xa - Xa.mean(0)) / np.clip(Xa.std(0), 1e-9, None)
    tot = Xa.sum(1, keepdims=True)
    Xc = Xa / np.clip(tot, 1e-9, None)
    Xc[tot[:, 0] <= 0] = 0.0
    Z_comp = (Xc - Xc.mean(0)) / np.clip(Xc.std(0), 1e-9, None)
    n_zero = int((tot[:, 0] <= 0).sum())
    print(f"  substrates: 'area' (Test A1's) and 'comp' (within-cell "
          f"composition; {n_zero:,} cells have zero panel counts and score 0)",
          flush=True)
    packs = {"area": dict(Z=Z_area, abund=Xa.mean(0)),
             "comp": dict(Z=Z_comp, abund=Xa.mean(0))}
    del Xc

    y_calyx = 1 - y
    # (marker set, reference AUROC, positive class, description)
    ARMS = [
        ("within-OL", auc_within, y,
         "major_cell_type == 'Optic lobe neurons' vs rest of the SN_OL atlas "
         "(literal mirror of Test A1); positive class = optic anatomy"),
        ("OL-vs-CB", auc_olcb, y,
         "major_cell_type == 'Optic lobe neurons' vs rest of SN_OL + all "
         "SN_CB nuclei (broader contrast); positive class = optic anatomy"),
        ("KC-CONTROL", auc_kc, y_calyx,
         "Test A1's own definition: major_cell_type == 'Kenyon cells' vs rest "
         "of SN_CB; positive class = Kenyon anatomy. Reproduces the published "
         "direction on this exact substrate so the optic arms have a "
         "same-machinery comparator"),
    ]

    rows: list[dict] = []
    null_rows: list[pd.DataFrame] = []
    res = {}
    for norm, Zpack in packs.items():
        print(f"\n{'-' * 78}\nSUBSTRATE = {norm}\n{'-' * 78}", flush=True)
        for name, auc_ref, yy, desc in ARMS:
            res[f"{name}|{norm}"] = run_arm(
                S, f"{name}|{norm}", auc_ref, desc,
                Zpack, yy, brain, sect, rows, null_rows)

    # ---------- outputs ---------------------------------------------------
    pd.DataFrame(rows).to_csv(OUT / "markerscore.csv", index=False)
    pd.concat(null_rows).to_csv(OUT / "null_draws.csv", index=False)
    pd.DataFrame({
        "v43": genes,
        "auroc_within_OL": auc_within,
        "auroc_OL_vs_CB": auc_olcb,
        "auroc_KC_in_CB": auc_kc,
        "is_marker_within_OL": pick_markers(auc_within, genes)[0],
        "is_marker_OL_vs_CB": pick_markers(auc_olcb, genes)[0],
        "is_marker_KC_in_CB": pick_markers(auc_kc, genes)[0],
    }).to_csv(OUT / "markers.csv", index=False)
    pd.DataFrame(SUMMARY).to_csv(OUT / "summary.csv", index=False)

    print("\n" + "=" * 78, flush=True)
    print("SUMMARY  (raw AUROC is the discriminating quantity here, not p --"
          "\n          see the READ THE RAW AUROC note in the header)",
          flush=True)
    print("=" * 78, flush=True)
    print(f"  {'arm':22s} {'AUROC':>7s} {'null':>7s} {'incr':>7s} {'p':>7s}  "
          f"{'nmark':>5s}", flush=True)
    for k, r in res.items():
        print(f"  {k:22s} {r['auroc_set']:7.4f} {r['null_mean']:7.4f} "
              f"{r['auroc_set'] - r['null_mean']:+7.4f} {r['emp_p']:7.4f}  "
              f"{len(r['markers']):5d}", flush=True)
    print(f"\n  wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()


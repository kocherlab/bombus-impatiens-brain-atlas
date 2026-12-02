"""Where the lateral-projection-neuron (LPN) labels sit, and what the lamina and
lobula cells are.

1. LPN against the section edge: a per-crop tissue mask (10 um raster, 30 um
   closing, holes filled), the distance of each cell to the mask edge, and the share of
   cells in detached fragments (a connected component under 5% of the section's
   largest). Counts, area and edge distance of LPN against all cells, against
   perineurial glia (the surface control) and at matched edge distance; the
   enrichment of the 100 panel genes in LPN against the snRNA LPN profile; the LPN
   share among rim cells by caste.
2. Per-cell labels, vote and marker detection of the cells inside the lamina,
   medulla and lobula outlines (VAChT, VGlut, repo and other neuronal/glial markers).

Labels: the canonical ten-seed ensemble (``paths.CANONICAL_LABELS``): the cluster
vote, and for "per-cell" the ensemble per-cell label, never a single seed. Raw
per-crop coordinates, joined on (slice_name, cell_id). Nothing here is stochastic.

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/identity/lpn_optic_glia_diagnostic.py

Writes small CSV/JSON summaries to results/handoff/explain_1121/ (summary.json,
lpn_edge_groups.csv, optic_markers.csv, ...) that the numbers registry reads.
"""

from __future__ import annotations

import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from regions.region_composition import load_obs
from scipy import ndimage as ndi

from bimp_st.paths import CANONICAL_LABELS, CANONICAL_TANGRAM, REPO, SN_CB

OUT = REPO / "results/handoff/explain_1121"
OUT.mkdir(parents=True, exist_ok=True)
CROP_DIRS = {
    "queen": REPO / "pipelines/wholebrain/queen/data",
    "worker": REPO / "pipelines/wholebrain/worker/data",
}
BIN = 10.0  # um raster for the tissue mask
CLOSE_R = 3  # bins (30 um) closing radius
EDGE_BAND_UM = 50  # the rim band quoted in the text
DETACHED_FRAC = 0.05  # component / largest component below which a cell is detached
S = {"edge_band_um": EDGE_BAND_UM, "detached_frac": DETACHED_FRAC}


def disk(r):
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r


# ---- obs with region + vote, exactly as region_composition.py ----
obs, region, label = load_obs()
obs = obs.reset_index(drop=True)
obs["region7"] = pd.Series(region, dtype=object).values
obs["vote"] = label
a = ad.read_h5ad(CANONICAL_TANGRAM, backed="r")
full = a.obs.reset_index(drop=True)
assert (full["cell_id"].astype(str).values == obs["cell_id"].astype(str).values).all()
for c in [
    "total_counts",
    "n_genes",
    "cell_area",
    "nucleus_area",
    "nucleus_count",
    "control_probe_counts",
    "control_codeword_counts",
    "in_lamina",
    "in_lobula",
    "in_medulla",
    "z_level",
    "tangram_confidence",
]:
    obs[c] = full[c].values
lab = pd.read_parquet(CANONICAL_LABELS / "cell_labels.parquet")
assert (lab["cell_id"].astype(str).values == obs["cell_id"].astype(str).values).all()
obs["percell17"] = lab["tangram_canonical17"].astype(str).values
obs["vote17"] = lab["cluster_vote"].astype(str).values
n = len(obs)
S["n_cells"] = n
print("vote labels:", obs["vote"].value_counts().to_dict(), flush=True)

# ---- raw per-crop coordinates ----
xy = np.full((n, 2), np.nan)
for (b, sl), idx in obs.groupby(["brain", "slice_name"], observed=True).indices.items():
    with h5py.File(CROP_DIRS[b] / f"{sl}.h5ad", "r") as h:
        cid = np.asarray(read_elem(h["obs"]["cell_id"])).astype(str)
        raw = h["obsm/spatial"][:].astype(float)
    pos = pd.Series(np.arange(len(cid)), index=cid)
    assert pos.index.is_unique
    ids = obs["cell_id"].values[idx].astype(str)
    ok = pd.Index(ids).isin(pos.index)
    xy[idx[ok]] = raw[pos[ids[ok]].values]
S["n_no_raw_xy"] = int(np.isnan(xy[:, 0]).sum())

# ---- per-crop tissue mask, edge distance, detached components ----
edge = np.full(n, np.nan)
detached = np.zeros(n, bool)
comp_frac = np.full(n, np.nan)
for idx in obs.groupby("slice_name", observed=True).indices.values():
    p = xy[idx]
    good = np.isfinite(p[:, 0])
    idx, p = idx[good], p[good]
    mn = p.min(0) - 5 * BIN
    ij = np.floor((p - mn) / BIN).astype(int)
    shape = ij.max(0) + 6
    m = np.zeros(shape, bool)
    m[ij[:, 0], ij[:, 1]] = True
    m = ndi.binary_closing(m, structure=disk(CLOSE_R))
    m = ndi.binary_fill_holes(m)
    lab_cc, ncc = ndi.label(m)
    sizes = ndi.sum(m, lab_cc, index=np.arange(1, ncc + 1))
    big = sizes.max()
    cc = lab_cc[ij[:, 0], ij[:, 1]]
    # cells whose bin was not kept (should not happen after closing) -> 0
    cf = np.where(cc > 0, sizes[np.maximum(cc, 1) - 1] / big, 0.0)
    dt = ndi.distance_transform_edt(m) * BIN
    edge[idx] = dt[ij[:, 0], ij[:, 1]]
    comp_frac[idx] = cf
    detached[idx] = cf < DETACHED_FRAC
obs["edge_um"] = edge
obs["detached"] = detached

lpn = obs["vote"].values == "Lateral projection neurons"
peri = obs["vote"].values == "Perineurial glia"
S["n_lpn"] = int(lpn.sum())
rows = []
for name, msk in [
    ("all", np.ones(n, bool)),
    ("LPN", lpn),
    ("Perineurial glia", peri),
    ("non-LPN", ~lpn),
] + [(f"vote:{v}", obs["vote"].values == v) for v in obs["vote"].unique()]:
    e = obs["edge_um"].values[msk]
    r = dict(group=name, n=int(msk.sum()))
    for t in (20, 30, EDGE_BAND_UM, 100):
        r[f"pct_edge_lt{t}"] = 100 * np.nanmean(e < t)
    r["median_edge_um"] = float(np.nanmedian(e))
    r["pct_detached"] = 100 * obs["detached"].values[msk].mean()
    for q in ("total_counts", "n_genes", "cell_area", "nucleus_area"):
        r["median_" + q] = float(np.nanmedian(obs[q].values[msk]))
    r["pct_no_nucleus"] = 100 * np.mean(obs["nucleus_count"].values[msk] == 0)
    rows.append(r)
G = pd.DataFrame(rows)
G.to_csv(OUT / "lpn_edge_groups.csv", index=False)
print(G.round(2).to_string(index=False), flush=True)

# by leiden cluster within LPN
rows = []
for cl, msk in obs[lpn].groupby("leiden", observed=True).indices.items():
    sub = obs[lpn].iloc[msk]
    rows.append(
        dict(
            leiden=cl,
            n=len(sub),
            pct_edge_lt50=100 * np.nanmean(sub.edge_um < EDGE_BAND_UM),
            pct_detached=100 * sub.detached.mean(),
            median_counts=sub.total_counts.median(),
            pct_in_lamina=100 * np.nanmean(sub.in_lamina.astype(float)),
            pct_percell_lpn=100
            * np.mean(sub.percell17 == "Lateral projection neurons"),
            queen_share=np.mean(sub.brain == "queen"),
        )
    )
pd.DataFrame(rows).to_csv(OUT / "lpn_by_leiden.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False), flush=True)

# edge-matched artifact comparison: within edge bins, LPN vs non-LPN counts
bins = [0, 20, 50, 100, 200, 1e9]
eb = pd.cut(obs["edge_um"], bins, right=False)
rows = []
for b_, msk in obs.groupby(eb, observed=True).indices.items():
    sub = obs.iloc[msk]
    L = sub.vote == "Lateral projection neurons"
    rows.append(
        dict(
            edge_bin=str(b_),
            n=len(sub),
            pct_lpn=100 * L.mean(),
            med_counts_lpn=sub.total_counts[L].median(),
            med_counts_other=sub.total_counts[~L].median(),
            med_area_lpn=sub.cell_area[L].median(),
            med_area_other=sub.cell_area[~L].median(),
            med_ngenes_lpn=sub.n_genes[L].median(),
            med_ngenes_other=sub.n_genes[~L].median(),
            pct_nonuc_lpn=100 * (sub.nucleus_count[L] == 0).mean(),
            pct_nonuc_other=100 * (sub.nucleus_count[~L] == 0).mean(),
        )
    )
E = pd.DataFrame(rows)
E.to_csv(OUT / "lpn_edge_matched.csv", index=False)
print(E.round(2).to_string(index=False), flush=True)

# per-section LPN share vs rim-cell fraction
rows = []
for sl, msk in obs.groupby("slice_name", observed=True).indices.items():
    sub = obs.iloc[msk]
    rows.append(
        dict(
            slice_name=sl,
            brain=sub.brain.iloc[0],
            n=len(sub),
            lpn_share=(sub.vote == "Lateral projection neurons").mean(),
            rim50_share=np.nanmean(sub.edge_um < EDGE_BAND_UM),
            lamina_share=np.nanmean(sub.in_lamina.astype(float)),
        )
    )
PS = pd.DataFrame(rows)
PS.to_csv(OUT / "lpn_per_section.csv", index=False)
from scipy.stats import spearmanr  # noqa: E402

S["rho_lpn_rim_sections"] = float(spearmanr(PS.lpn_share, PS.rim50_share).statistic)
S["rho_lpn_lamina_sections"] = float(
    spearmanr(PS.lpn_share, PS.lamina_share, nan_policy="omit").statistic
)
for b in ("queen", "worker"):
    s = PS[PS.brain == b]
    S[f"mean_lpn_share_{b}"] = float(s.lpn_share.mean())
    S[f"mean_rim50_share_{b}"] = float(s.rim50_share.mean())
# LPN among rim cells only, by caste
rim = obs.edge_um < EDGE_BAND_UM
for b in ("queen", "worker"):
    mb = obs.brain == b
    S[f"lpn_share_rim50_{b}"] = float(lpn[rim & mb].mean())
    S[f"lpn_share_interior_{b}"] = float(lpn[~rim & mb].mean())

# where do LPN sit: regions (7 + flags)
r7 = obs["region7"].fillna("none/untraced")
S["lpn_region7"] = (r7[lpn].value_counts(normalize=True) * 100).round(2).to_dict()
for f in ("in_lamina", "in_medulla", "in_lobula"):
    v = obs[f]
    tr = v.notna()
    S[f"lpn_pct_{f}_traced"] = float(100 * v[tr & lpn].astype(bool).mean())
    S[f"all_pct_{f}_traced"] = float(100 * v[tr].astype(bool).mean())

# ---- item 1b: identity check against the snRNA LPN profile ----
X = a.X[:] if not hasattr(a.X, "to_memory") else a.X.to_memory()
X = np.asarray(X)
var = [v.lower() for v in a.var_names]
det = X > 0
fx_l = det[lpn].mean(0)
fx_o = det[~lpn].mean(0)
sn = ad.read_h5ad(SN_CB, backed="r")
snv = pd.Index([v.lower() for v in sn.var_names])
gi = snv.get_indexer(var)
ok = gi >= 0
print("panel genes found in sn:", ok.sum(), flush=True)
ct = sn.obs["cell_type"].astype(str).values
print(pd.Series(ct).value_counts().to_string(), flush=True)
cols = np.sort(gi[ok])
M = sn.layers["counts"] if "counts" in sn.layers else sn.X
Msub = M[:, cols]
Msub = Msub.toarray() if hasattr(Msub, "toarray") else np.asarray(Msub)
order = pd.Index(cols).get_indexer(gi[ok])
dsn = Msub[:, order] > 0
lpn_sn = np.array(["lateral" in c.lower() and "projection" in c.lower() for c in ct])
fs_l = dsn[lpn_sn].mean(0)
fs_o = dsn[~lpn_sn].mean(0)
eps = 0.005
lfx = np.log2((fx_l[ok] + eps) / (fx_o[ok] + eps))
lfs = np.log2((fs_l + eps) / (fs_o + eps))
S["n_sn_lpn"] = int(lpn_sn.sum())
S["rho_lpn_enrichment_xenium_vs_sn"] = float(spearmanr(lfx, lfs).statistic)
# same for perineurial glia and astrocyte-like glia as yardsticks
for vx, key in [
    ("Perineurial glia", "perineurial"),
    ("Astrocyte-like glia", "astrocyte"),
]:
    mx = obs["vote"].values == vx
    ms = np.array([key in c.lower() for c in ct])
    if ms.sum() and mx.sum():
        a1 = np.log2((det[mx].mean(0)[ok] + eps) / (det[~mx].mean(0)[ok] + eps))
        a2 = np.log2((dsn[ms].mean(0) + eps) / (dsn[~ms].mean(0) + eps))
        S[f"rho_enrichment_{key}"] = float(spearmanr(a1, a2).statistic)
gn = pd.read_csv(REPO / "data/panel/bimp_v43_gene_names.csv")
sym = dict(
    zip(gn.bimp_id.str.lower(), gn.bee_symbol.fillna(gn.dmel_symbol), strict=True)
)
T = pd.DataFrame(
    dict(
        gene=np.array(var)[ok],
        sym=[sym.get(v, "") for v in np.array(var)[ok]],
        xen_lpn=fx_l[ok],
        xen_other=fx_o[ok],
        lfc_xen=lfx,
        sn_lpn=fs_l,
        sn_other=fs_o,
        lfc_sn=lfs,
    )
).sort_values("lfc_xen", ascending=False)
T.to_csv(OUT / "lpn_marker_compare.csv", index=False)
print(T.head(12).round(3).to_string(index=False), flush=True)
print(T.sort_values("lfc_sn", ascending=False).head(12).round(3).to_string(index=False))

# ---- item 4: optic neuropil outlines ----
rows = []
for reg in ("lamina", "medulla", "lobula", "al"):
    mr = (obs["region7"] == reg).values
    for b in ("queen", "worker"):
        mb = mr & (obs.brain == b).values
        sub = obs[mb]
        r = dict(region=reg, brain=b, n=int(mb.sum()))
        for v, pct in (sub.vote.value_counts(normalize=True) * 100).items():
            r["vote:" + v] = pct
        for v, pct in (
            (sub.percell17.value_counts(normalize=True) * 100).head(6).items()
        ):
            r["percell:" + v] = pct
        r["median_counts"] = sub.total_counts.median()
        r["median_edge_um"] = sub.edge_um.median()
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(OUT / "optic_region_labels.csv", index=False)
print(R.round(2).T.to_string(), flush=True)
# percell-vs-vote among astrocyte-voted cells inside lamina / lobula
rows = []
for reg in ("lamina", "lobula", "medulla"):
    mr = (obs["region7"] == reg).values & (obs.vote.values == "Astrocyte-like glia")
    pc = obs.percell17[mr].value_counts(normalize=True) * 100
    lc = obs.leiden[mr].value_counts(normalize=True) * 100
    rows.append(
        dict(
            region=reg,
            n_astro_vote=int(mr.sum()),
            percell_top=pc.head(5).round(2).to_dict(),
            leiden_top=lc.head(5).round(2).to_dict(),
        )
    )
for r in rows:
    print(r, flush=True)
json.dump(rows, open(OUT / "optic_astro_breakdown.json", "w"), indent=1, default=str)
# per-cell label share of all cells in region (both castes pooled)
for reg in ("lamina", "lobula", "medulla"):
    mr = (obs["region7"] == reg).values
    S[f"{reg}_pct_vote_astro"] = float(
        100 * (obs.vote.values[mr] == "Astrocyte-like glia").mean()
    )
    S[f"{reg}_pct_percell_astro"] = float(
        100 * (obs.percell17.values[mr] == "Astrocyte-like glia").mean()
    )
    S[f"{reg}_pct_percell_glia_any"] = float(
        100
        * pd.Series(obs.percell17.values[mr]).str.contains("glia", case=False).mean()
    )
    S[f"{reg}_pct_percell_optic"] = float(
        100 * (obs.percell17.values[mr] == "Optic lobe").mean()
    )
# where do the astrocyte-voted leiden clusters live: share inside optic neuropils
astro_cl = sorted(obs.leiden[obs.vote == "Astrocyte-like glia"].unique())
rows = []
r7v = obs["region7"].values
for cl in astro_cl:
    m = (obs.leiden == cl).values
    rr = pd.Series(r7v[m]).fillna("none").value_counts(normalize=True) * 100
    rows.append(
        dict(leiden=cl, n=int(m.sum()), **{k: round(v, 2) for k, v in rr.items()})
    )
C = pd.DataFrame(rows).fillna(0)
C.to_csv(OUT / "astro_clusters_regions.csv", index=False)
print(C.to_string(index=False), flush=True)
# glial vs neuronal markers among lamina cells vs medulla optic-voted cells
mark = {}
for g in (
    "repo",
    "Gs2",
    "Eaat1",
    "Gat",
    "nrv2",
    "moody",
    "alrm",
    "wrapper",
    "brp",
    "nSyb",
    "elav",
    "Syt1",
    "VAChT",
    "ChAT",
    "Gad1",
    "VGlut",
    "ort",
    "Hdc",
    "cpo",
    "ninaE",
):
    hits = [i for i, v in enumerate(var) if str(sym.get(v, "")).lower() == g.lower()]
    for i in hits:
        mark[f"{g}:{var[i]}"] = i
rows = []
for name, m in [
    ("lamina", (obs.region7 == "lamina").values),
    ("lobula", (obs.region7 == "lobula").values),
    (
        "medulla_optic_vote",
        ((obs.region7 == "medulla") & (obs.vote == "Optic lobe")).values,
    ),
    (
        "medulla_astro_vote",
        ((obs.region7 == "medulla") & (obs.vote == "Astrocyte-like glia")).values,
    ),
    (
        "astro_vote_outside_optic",
        (
            (obs.vote == "Astrocyte-like glia")
            & ~obs.region7.isin(["lamina", "medulla", "lobula"])
        ).values,
    ),
    ("optic_vote_all", (obs.vote == "Optic lobe").values),
    ("KC_vote", (obs.vote == "Kenyon cells").values),
]:
    r = dict(
        group=name,
        n=int(m.sum()),
        med_counts=float(np.median(obs.total_counts.values[m])),
    )
    for k, i in mark.items():
        r[k] = round(100 * det[m, i].mean(), 1)
    rows.append(r)
MK = pd.DataFrame(rows)
MK.to_csv(OUT / "optic_markers.csv", index=False)
print(MK.T.to_string(), flush=True)

(OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
print(json.dumps(S, indent=1, default=float))

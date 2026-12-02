#!/usr/bin/env python3
"""Supplementary figure: Subcellular transcript proximity analysis.

Analyses within-cell mRNA co-localization for five focal genes
(Vg, VgR, apolpp, Kr-h1, Met) using two complementary spatial approaches:

  Panel A: Per-gene nucleus distance distributions
  Panel B: Within-cell Spearman correlation of nuclear localization
  Panel C: Cross-Ripley's K — bivariate co-localization across distance scales
  Panel D: Example cell — transcript positions colored by gene + nucleus distance

Data: transcripts.parquet from central slices of queen and worker brains
(Region 4, Slide 1 from each).

    Output: results/figures/si/<OUT_TAG>.png (OUT_TAG below; the default tag
does not overwrite a registered figure).

    PYTHONPATH=src:scripts .venv/bin/python scripts/subcellular/si_subcellular_proximity.py

Reads two transcripts.parquet tables (about 28 M rows each, filtered at read);
run it through SLURM (`bash config/sbatch.sh`), not on the login node.
"""

from itertools import combinations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from scipy.stats import false_discovery_control, spearmanr

from bimp_st import site
from bimp_st.si_common import (
    LABEL_SIZE,
    LEGEND_SIZE,
    OUTPUT_DIR,
    TICK_SIZE,
    add_panel_headers,
    save,
    set_style,
)
from bimp_st.utils.spatial_stats import cross_k_one_cell as _cross_k_one_cell

# =============================================================================
# CONFIG
# =============================================================================

DATA_ROOT = site.get("data_repo") / "data"  # site key data_repo (default: this checkout)

PARQUET_FILES = {
    "queen": DATA_ROOT / "20251204__194847___20251204" / "output-XETG00151__0040240__Region_4__20251204__195015" / "transcripts.parquet",
    "worker": DATA_ROOT / "20260115__193720__20260115" / "output-XETG00151__0068401__Region_4__20260115__193900" / "transcripts.parquet",
}

GENES = {
    "Vg":     "BIMP_vNP3.1_05833|MGEN_v3.1_05823",
    "VgR":    "BIMP_vNP3.1_05619|MGEN_v3.1_05904",
    "apolpp": "BIMP_vNP3.1_08000|MGEN_v3.1_00894",
    "Kr-h1":  "BIMP_vNP3.1_01378|MGEN_v3.1_01406",
    "Met":    "BIMP_vNP3.1_03664|MGEN_v3.1_02984",
}
GENE_LABELS = {
    "Vg": "Vitellogenin", "VgR": "Vg receptor", "apolpp": "Apolipophorin",
    "Kr-h1": "Krüppel-h1", "Met": "Met/GCE",
}
GENE_ORDER = ["Vg", "VgR", "apolpp", "Kr-h1", "Met"]
PAIRS = list(combinations(GENE_ORDER, 2))

GENE_COLORS = {
    "Vg": "#e41a1c", "VgR": "#ff7f00", "apolpp": "#377eb8",
    "Kr-h1": "#4daf4a", "Met": "#984ea3",
}
GENE_MARKERS = {"Vg": "o", "VgR": "s", "apolpp": "D", "Kr-h1": "^", "Met": "v"}

N_PERM = 200
MAX_CELLS_RIPLEY = 2000
MIN_QV = 20
COORD_COLS = ["x_location", "y_location", "z_location"]
SEED = 42
RNG = np.random.default_rng(SEED)
OUT_TAG = "fig_s_subcellular_proximity_rerun"  # not the registered figure's name
RADII = np.array([0.5, 1.0, 2.0, 3.0, 5.0])

# =============================================================================
# LOAD DATA
# =============================================================================


def load_data():
    """Load focal gene transcripts from both central slices."""
    print("  Loading transcripts...", flush=True)
    focal_gene_ids = list(GENES.values())
    filters = [
        ("feature_name", "in", focal_gene_ids),
        ("cell_id", "!=", "UNASSIGNED"),
        ("is_gene", "=", True),
        ("qv", ">=", MIN_QV),
    ]
    read_cols = ["cell_id", "feature_name"] + COORD_COLS + ["nucleus_distance"]

    dfs = []
    for brain, pf_path in PARQUET_FILES.items():
        chunk = pq.read_table(pf_path, columns=read_cols, filters=filters).to_pandas()
        chunk["cell_id"] = brain + ":" + chunk["cell_id"]
        dfs.append(chunk)
        print(f"    {brain}: {len(chunk):,} transcripts", flush=True)

    df = pd.concat(dfs, ignore_index=True)
    del dfs

    id_to_name = {v: k for k, v in GENES.items()}
    for gid, count in df["feature_name"].value_counts().items():
        print(f"    {id_to_name.get(gid, gid):6s}: {count:>8,}", flush=True)

    # Pre-group: single groupby on (gene, cell), then split arrays
    print("  Pre-grouping by gene × cell...", flush=True)
    grouped = {gid: {} for gid in GENES.values()}
    grouped_ndist = {gid: {} for gid in GENES.values()}

    for (gid, cid), idx in df.groupby(["feature_name", "cell_id"]).groups.items():
        sub = df.iloc[idx]
        grouped[gid][cid] = sub[COORD_COLS].values
        grouped_ndist[gid][cid] = sub["nucleus_distance"].values

    del df
    return grouped, grouped_ndist


# =============================================================================
# ANALYSIS 1: Nucleus distance
# =============================================================================


def analyze_nucleus_distance(grouped_ndist):
    """Per-gene distributions + pairwise within-cell correlations."""
    print("  Nucleus distance analysis...", flush=True)

    # Per-gene stats
    gene_stats = {}
    for name in GENE_ORDER:
        gid = GENES[name]
        all_d = np.concatenate(list(grouped_ndist[gid].values()))
        gene_stats[name] = {
            "median": np.median(all_d),
            "mean": np.mean(all_d),
            "frac_nuclear": (all_d == 0).mean(),
            "n": len(all_d),
            "all_dists": all_d,
        }
        print(f"    {name:6s}: median={gene_stats[name]['median']:.2f} µm  "
              f"nuclear={gene_stats[name]['frac_nuclear']:.1%}  "
              f"n={len(all_d):,}", flush=True)

    # Per-cell median nucleus_distance per gene → DataFrame for fast pairwise
    print("  Computing per-cell median nucleus_distance...", flush=True)
    all_cells = set()
    for gid in GENES.values():
        all_cells.update(grouped_ndist[gid].keys())

    # Build as dict of {gene_name: {cell: median}} then convert to DataFrame
    gene_medians = {}
    for name in GENE_ORDER:
        gid = GENES[name]
        gene_medians[name] = {
            cid: np.median(ndists)
            for cid, ndists in grouped_ndist[gid].items()
            if len(ndists) >= 2
        }

    ndist_df = pd.DataFrame(gene_medians)  # cells × genes, NaN where missing

    # Pairwise Spearman on the DataFrame (drops NaN pairs automatically)
    corr_results = {}
    for name_a, name_b in PAIRS:
        valid = ndist_df[[name_a, name_b]].dropna()
        n = len(valid)
        if n >= 20:
            rho, p = spearmanr(valid[name_a], valid[name_b])
        else:
            rho, p = np.nan, np.nan
        corr_results[(name_a, name_b)] = {"rho": rho, "p": p, "n": n}

    # FDR
    testable = [(k, r) for k, r in corr_results.items() if not np.isnan(r["p"])]
    if testable:
        fdr = false_discovery_control([r["p"] for _, r in testable], method="bh")
        for (k, _), q in zip(testable, fdr, strict=True):
            corr_results[k]["q"] = q
    for k in corr_results:
        corr_results[k].setdefault("q", np.nan)

    return gene_stats, corr_results


# =============================================================================
# ANALYSIS 2: Cross-Ripley's K
# =============================================================================


def analyze_cross_ripley(grouped):
    """Cross-Ripley's K with permutation null for each gene pair.

    Optimized: pre-pools and caches coords per cell, builds KDTree only
    once per permutation instead of rebuilding per-radius.
    """
    print("  Cross-Ripley's K analysis...", flush=True)
    nr = len(RADII)

    results = {}
    for name_a, name_b in PAIRS:
        gid_a, gid_b = GENES[name_a], GENES[name_b]
        cells_both = list(
            set(grouped[gid_a].keys()) & set(grouped[gid_b].keys())
        )
        label = f"{name_a}↔{name_b}"

        if len(cells_both) < 20:
            print(f"    {label}: SKIP ({len(cells_both)} cells)", flush=True)
            results[(name_a, name_b)] = None
            continue

        if len(cells_both) > MAX_CELLS_RIPLEY:
            test_cells = list(RNG.choice(cells_both, MAX_CELLS_RIPLEY, replace=False))
        else:
            test_cells = cells_both

        ca, cb = grouped[gid_a], grouped[gid_b]

        # Pre-cache pooled coords and split sizes per cell (avoid repeated vstack)
        cell_data = []
        for c in test_cells:
            a, b = ca[c], cb[c]
            cell_data.append((np.vstack([a, b]), len(a), len(a) + len(b)))

        # Observed cross-K
        obs_per_cell = np.empty((len(test_cells), nr))
        for i, (pool, na, _ntot) in enumerate(cell_data):
            obs_per_cell[i] = _cross_k_one_cell(pool[:na], pool[na:], RADII)
        obs_mean = np.nanmean(obs_per_cell, axis=0)

        # Permutation null — shuffle indices, reuse pooled array
        null_means = np.empty((N_PERM, nr))
        for p in range(N_PERM):
            perm_k = np.empty((len(test_cells), nr))
            for i, (pool, na, ntot) in enumerate(cell_data):
                idx = RNG.permutation(ntot)
                perm_k[i] = _cross_k_one_cell(pool[idx[:na]], pool[idx[na:]], RADII)
            null_means[p] = np.nanmean(perm_k, axis=0)

        null_mu = null_means.mean(axis=0)
        null_sd = null_means.std(axis=0)
        z_scores = np.where(null_sd > 0, (obs_mean - null_mu) / null_sd, 0)

        p_vals = np.array([
            min(2 * min(
                (np.sum(null_means[:, ri] <= obs_mean[ri]) + 1) / (N_PERM + 1),
                (np.sum(null_means[:, ri] >= obs_mean[ri]) + 1) / (N_PERM + 1),
            ), 1.0)
            for ri in range(nr)
        ])

        results[(name_a, name_b)] = {
            "n": len(test_cells), "obs": obs_mean, "null_mu": null_mu,
            "null_sd": null_sd, "z": z_scores, "p": p_vals,
        }
        print(f"    {label}: n={len(test_cells):,}  "
              f"z@1µm={z_scores[1]:+.1f}  z@3µm={z_scores[3]:+.1f}", flush=True)

    return results


# =============================================================================
# PLOTTING
# =============================================================================


def plot_figure(gene_stats, corr_results, ripley_results, grouped,
                grouped_ndist, output_dir):
    """Create the composite SI figure."""
    print("  Plotting...", flush=True)
    ng = len(GENE_ORDER)

    fig = plt.figure(figsize=(14.5, 11.6))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.30, wspace=0.28,
                           height_ratios=[1, 1.05, 1.0])

    # ── Panel A: Nucleus distance distributions ──────────────────────────

    ax = fig.add_subplot(gs[0, 0])
    positions = range(ng)
    bp_data = [gene_stats[g]["all_dists"] for g in GENE_ORDER]

    # Clip for visualization (long tails)
    clip_max = 8
    bp_clipped = [np.clip(d, 0, clip_max) for d in bp_data]
    parts = ax.violinplot(bp_clipped, positions=positions, showmedians=False,
                          widths=0.7)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(GENE_COLORS[GENE_ORDER[i]])
        pc.set_alpha(0.6)
        pc.set_edgecolor(GENE_COLORS[GENE_ORDER[i]])
    for key in ["cmins", "cmaxes", "cbars"]:
        parts[key].set_visible(False)

    # Add median + IQR as box overlay
    for i, name in enumerate(GENE_ORDER):
        d = gene_stats[name]["all_dists"]
        q25, med, q75 = np.percentile(d, [25, 50, 75])
        ax.plot([i, i], [q25, q75], color="k", lw=2, solid_capstyle="round")
        ax.plot(i, med, "o", color="white", markersize=5, zorder=5,
                markeredgecolor="k", markeredgewidth=1)

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{g}\n({gene_stats[g]['frac_nuclear']:.0%} nuc.)"
                         for g in GENE_ORDER], fontsize=TICK_SIZE)
    ax.set_ylabel("Distance from nucleus (µm)")
    # No title: caption (A) already reads "Nucleus-distance distributions
    # per gene."
    ax.set_ylim(-0.3, clip_max + 0.5)
    ax.axhline(0, color="k", lw=0.5, ls="--", alpha=0.3)

    headers = [(ax, "A", "Nucleus distance")]

    # ── Panel B: Correlation heatmap ─────────────────────────────────────

    ax = fig.add_subplot(gs[0, 1])
    rho_mat = np.full((ng, ng), np.nan)
    q_mat = np.full((ng, ng), np.nan)
    np.fill_diagonal(rho_mat, 1.0)

    for (na, nb), r in corr_results.items():
        i, j = GENE_ORDER.index(na), GENE_ORDER.index(nb)
        rho_mat[i, j] = rho_mat[j, i] = r["rho"]
        q_mat[i, j] = q_mat[j, i] = r["q"]

    mask = np.eye(ng, dtype=bool)
    finite = rho_mat[~mask & np.isfinite(rho_mat)]
    vmax = max(abs(finite.min()), abs(finite.max())) if len(finite) else 0.5
    im = ax.imshow(rho_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(ng))
    ax.set_yticks(range(ng))
    ax.set_xticklabels(GENE_ORDER, rotation=45, ha="right")
    ax.set_yticklabels(GENE_ORDER)

    for i in range(ng):
        for j in range(ng):
            if i == j:
                continue
            val = rho_mat[i, j]
            if np.isnan(val):
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=TICK_SIZE, color="gray")
                continue
            qv = q_mat[i, j]
            sig = "***" if qv < 0.001 else "**" if qv < 0.01 else "*" if qv < 0.05 else ""
            txt = f"{val:+.2f}\n{sig}" if sig else f"{val:+.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if abs(val) > 0.35 else "black")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Spearman ρ", fontsize=LABEL_SIZE)
    # No title: caption (B) already reads "Within-cell Spearman correlation
    # of per-cell median nucleus distance across gene pairs."

    headers.append((ax, "B", "Distance correlation"))

    # ── Panel C: Cross-Ripley's K curves ─────────────────────────────────

    gs_inner = gs[1, :].subgridspec(2, 5, hspace=0.4, wspace=0.35)
    plot_idx = 0
    ripley_axes = []
    for name_a, name_b in PAIRS:
        r = ripley_results[(name_a, name_b)]
        ax = fig.add_subplot(gs_inner[plot_idx // 5, plot_idx % 5])
        ripley_axes.append(ax)

        if r is None:
            ax.text(0.5, 0.5, "insufficient\ndata", ha="center", va="center",
                    transform=ax.transAxes, fontsize=TICK_SIZE, color="gray")
            ax.set_title(f"{name_a}↔{name_b}", fontsize=8, fontweight="bold")
            plot_idx += 1
            continue

        # Null band
        ax.fill_between(RADII, r["null_mu"] - 2 * r["null_sd"],
                         r["null_mu"] + 2 * r["null_sd"],
                         alpha=0.15, color="#555", label="null ±2σ")
        ax.plot(RADII, r["null_mu"], "--", color="#888", lw=0.8)

        # Observed
        ax.plot(RADII, r["obs"], "o-", color=GENE_COLORS[name_a],
                lw=1.5, markersize=4, zorder=5, label="observed")

        # Stars
        for ri, pv in enumerate(r["p"]):
            if pv < 0.05:
                ypos = max(r["obs"][ri], r["null_mu"][ri] + 2 * r["null_sd"][ri])
                direction = "+" if r["obs"][ri] > r["null_mu"][ri] else "−"
                color = "#c00" if direction == "+" else "#00c"
                ax.annotate(direction, (RADII[ri], ypos),
                            fontsize=8, fontweight="bold", color=color,
                            ha="center", va="bottom")

        ax.set_title(f"{name_a}↔{name_b}", fontsize=8, fontweight="bold")
        if plot_idx >= 5:
            ax.set_xlabel("r (µm)", fontsize=TICK_SIZE)
        if plot_idx % 5 == 0:
            ax.set_ylabel("mean B\nwithin r of A", fontsize=TICK_SIZE)
        ax.tick_params(labelsize=6)
        plot_idx += 1

    # Legend for the Ripley block. Note: not ``fig.axes[2]``, which is panel
    # B's colorbar.
    first_ripley = ripley_axes[0]
    leg_elements = [
        Line2D([0], [0], color="#888", ls="--", lw=0.8, label="null mean"),
        plt.Rectangle((0, 0), 1, 1, fc="#555", alpha=0.15, label="null ±2σ"),
        Line2D([0], [0], color="k", marker="o", markersize=4, lw=1.5,
               label="observed"),
    ]
    first_ripley.legend(handles=leg_elements, fontsize=6, loc="upper left",
                        framealpha=0.85, edgecolor="none", handlelength=1.4,
                        borderpad=0.3, labelspacing=0.3)

    # Panel label for C block
    headers.append((first_ripley, "C", "Cross-Ripley K"))

    # ── Panel D: Example cell ────────────────────────────────────────────

    # Find cell expressing all 5 genes with most transcripts
    all_cell_sets = [set(grouped[GENES[g]].keys()) for g in GENE_ORDER]
    cells_all5 = sorted(set.intersection(*all_cell_sets))  # PYTHONHASHSEED-proof ties

    if cells_all5:
        best_cell = max(cells_all5,
                        key=lambda c: sum(len(grouped[GENES[g]].get(c, []))
                                          for g in GENE_ORDER))

        # Left: colored by gene
        ax_left = fig.add_subplot(gs[2, 0])
        for gene in GENE_ORDER:
            coords = grouped[GENES[gene]].get(best_cell)
            if coords is not None:
                ax_left.scatter(coords[:, 0], coords[:, 1], s=35, alpha=0.75,
                                label=f"{gene} (n={len(coords)})",
                                color=GENE_COLORS[gene],
                                marker=GENE_MARKERS[gene],
                                edgecolors="k", linewidths=0.3,
                                rasterized=True)
        ax_left.set_xlabel("x (µm)")
        ax_left.set_ylabel("y (µm)")
        # No title: caption (D) already reads "Example cell expressing all
        # five genes, transcripts colored by gene."
        ax_left.set_aspect("equal")
        # Legend below the axes so it never sits on top of the transcripts.
        ax_left.legend(fontsize=LEGEND_SIZE, loc="upper center",
                       bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False,
                       markerscale=1.1, columnspacing=1.0, handletextpad=0.3)
        headers.append((ax_left, "D", "Example cell"))

        # Right: colored by nucleus distance
        ax_right = fig.add_subplot(gs[2, 1])
        for gene in GENE_ORDER:
            coords = grouped[GENES[gene]].get(best_cell)
            ndists = grouped_ndist[GENES[gene]].get(best_cell)
            if coords is not None and ndists is not None:
                sc = ax_right.scatter(
                    coords[:, 0], coords[:, 1], s=35, alpha=0.75,
                    c=ndists, cmap="coolwarm_r", vmin=0, vmax=5,
                    marker=GENE_MARKERS[gene],
                    edgecolors="k", linewidths=0.3,
                    label=gene, rasterized=True,
                )
        ax_right.set_xlabel("x (µm)")
        ax_right.set_ylabel("y (µm)")
        # No title: caption (E) already reads "Same cell colored by nucleus
        # distance."
        ax_right.set_aspect("equal")
        cbar = plt.colorbar(sc, ax=ax_right, shrink=0.8)
        cbar.set_label("Nucleus distance (µm)", fontsize=LABEL_SIZE)
        ax_right.legend(fontsize=LEGEND_SIZE, loc="upper center",
                        bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False,
                        markerscale=1.1, columnspacing=1.0, handletextpad=0.3)
        headers.append((ax_right, "E", "Nucleus distance in cell"))

    # C's first axes carries a pair sub-header, so its letter+tag is lifted.
    add_panel_headers(fig, [h for h in headers if h[1] != "C"],
                      width_frac=1.0)
    add_panel_headers(fig, [h for h in headers if h[1] == "C"],
                      width_frac=1.0, dy_pts=15)
    save(fig, output_dir, OUT_TAG)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    set_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    grouped, grouped_ndist = load_data()
    gene_stats, corr_results = analyze_nucleus_distance(grouped_ndist)
    ripley_results = analyze_cross_ripley(grouped)
    plot_figure(gene_stats, corr_results, ripley_results,
                grouped, grouped_ndist, OUTPUT_DIR)

    print(f"\nDone. Output in {OUTPUT_DIR}/", flush=True)

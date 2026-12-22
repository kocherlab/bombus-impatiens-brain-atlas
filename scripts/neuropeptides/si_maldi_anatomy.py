"""
SI figure: MALDI anatomy of sNPF and the tachykinins in single sections.

One figure per brain (queen, worker): four sections, rostral to caudal, each with
a whole-section view and a window on the signal foci. Rows A-C are sNPF v1
amide and two tachykinin families (viridis, light-blue panels, one scale per
peptide and brain); row D overlays tachykinins (red) and sNPF (cyan), white
where they coincide, with a lipid ion (not a peptide) for tissue context.

Input: pipelines/maldi/raw_extraction/ion_out/family/family_<id>.parquet
(extract_family.py, from the raw imzML) and the aligned panel (section order and
the slide -> aligned rigid transform). Every parameter is in
``bimp_st.maldi_family`` and is the same one the printed note and caption read.
MALDI is qualitative: location only.

Output: results/figures/si/figS_maldi_anatomy_<caste>.{png,pdf} and
figS_maldi_anatomy_<caste>_caption.txt
"""

import sys as _sys  # noqa: E402
import textwrap
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(
    0, str(_Path(__file__).resolve().parents[1])
)  # scripts/, for topic-package imports

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage

from bimp_st import maldi
from bimp_st import maldi_family as MF
from bimp_st.paths import REPO
from bimp_st.print_scale import install as _install_print_scale  # noqa: E402
from bimp_st.style import set_pub_style  # noqa: E402

set_pub_style()
_install_print_scale()

SEED = MF.SEED
ION = REPO / "pipelines/maldi/raw_extraction/ion_out"
OUT = REPO / "results/figures/si"
BLUE = np.array([0.82, 0.92, 0.97])  # panel background of the viridis rows
CASTE_COL = {"worker": "#4A90D9", "queen": "#DAA520"}
TISSUE_DARK = np.array([0.05, 0.05, 0.06])
cmap = plt.get_cmap("viridis")


# --------------------------------------------------------------------------
# geometry: slide pixels -> display frame, from the pinned aligned panel
# --------------------------------------------------------------------------
def section_geometry(sample):
    """{section: (z, 2x2 matrix slide px -> aligned frame)}, lstsq on aligned pixels."""
    a = ad.read_h5ad(ION / f"aligned_panel_princeton_{sample}.h5ad")
    ao = a.obs.reset_index(drop=True)
    sp = np.asarray(a.obsm["spatial"], float)
    out = {}
    for name, idx in ao.groupby(ao["region"].astype(str)).indices.items():
        P = ao.loc[idx, ["px", "py"]].to_numpy(float)
        A = np.c_[P, np.ones(len(P))]
        coef, *_ = np.linalg.lstsq(A, sp[idx], rcond=None)
        out[name] = (int(ao.loc[idx, "z_slice"].iloc[0]), coef[:2].T)
    return out


def _rot(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, s], [-s, c]])  # scipy.ndimage.rotate's matrix


def display_matrix(caste, M):
    """Index-space matrix K with native_idx = K @ display_idx (+ offset)."""
    Mi = np.array([[M[1, 1], M[1, 0]], [M[0, 1], M[0, 0]]])  # (row, col) order
    assert not maldi.WORKER_FLIP
    R = _rot(maldi.DISPLAY_ROT_DEG)
    if caste == "worker":
        R = _rot(maldi.WORKER_ANGLE_DEG) @ R
    return Mi.T @ R


def lattice(g, col, b):
    x = (g["px"] - g["px"].min()).to_numpy(int) // b
    y = (g["py"] - g["py"].min()).to_numpy(int) // b
    s = np.zeros((y.max() + 1, x.max() + 1))
    n = np.zeros_like(s)
    np.add.at(s, (y, x), g[col].to_numpy(float))
    np.add.at(n, (y, x), 1)
    return s / np.maximum(n, 1), n


def to_display(im, keep, K, sigma):
    H, W = im.shape
    side = int(np.ceil(np.hypot(H, W))) + 4
    off = np.array([(H - 1) / 2, (W - 1) / 2]) - K @ np.array([(side - 1) / 2] * 2)
    a = ndimage.affine_transform(np.where(keep, im, 0.0), K, off, (side, side), order=1)
    m = ndimage.affine_transform(keep.astype(float), K, off, (side, side), order=1)
    out = np.where(m > maldi.DISPLAY_KEEP, a / np.maximum(m, 1e-9), np.nan)
    return maldi.smooth_nan(out, sigma) if sigma else out


def section_maps(g, caste, M, cols, um, sigma):
    """{col: display image} cropped to the section; NaN off tissue."""
    b = int(um // maldi.UM_PER_PX)
    K = display_matrix(caste, M)
    out = {}
    for c in cols:
        im, n = lattice(g, c, b)
        out[c] = to_display(im, n >= (MF.MIN_BIN_FILL_40 if b == 2 else 1), K, sigma)
    ok = np.isfinite(out[cols[0]])
    r, c_ = np.where(ok)
    sl = (slice(r.min(), r.max() + 1), slice(c_.min(), c_.max() + 1))
    return {c: v[sl] for c, v in out.items()}


def unit(m, lim, gamma):
    a, b = lim
    return np.clip((np.nan_to_num(m, nan=a) - a) / (b - a), 0, 1) ** gamma


def zoom_window(m2, cols, um):
    """top-left corner of a um-wide window on the combined foci that stays on tissue."""
    ok = np.isfinite(m2[cols[0]])
    sc = sum(
        np.nan_to_num((m2[c] - np.nanmedian(m2[c])) / (np.nanstd(m2[c]) + 1e-9))
        for c in cols
    )
    r0, c0 = (
        int(np.median(v))
        for v in np.where(sc >= np.percentile(sc[ok], MF.FOCUS_PCT_ZOOM))
    )
    w = um // 20
    best = None
    s = MF.ZOOM_SEARCH
    for dr in range(-s, s + 1):
        for dc in range(-s, s + 1):
            p, q = r0 + dr - w // 2, c0 + dc - w // 2
            if p < 0 or q < 0 or p + w > ok.shape[0] or q + w > ok.shape[1]:
                continue
            cost = (1 - ok[p : p + w, q : q + w].mean()) * 100 + np.hypot(dr, dc) * 0.2
            if best is None or cost < best[0]:
                best = (cost, p, q)
    return best[1], best[2], w


def pooled_limits(df, cols, lo, hi):
    lim = {}
    for c in cols:
        v = df[c].to_numpy(float)
        v = v[v > 0]
        lim[c] = (np.percentile(v, lo), np.percentile(v, hi))
    return lim


def overlay_frame(df):
    """core minus the flank background for the peptides; lipid as is (clipped at 0)."""
    d = df[["px", "py", "region_name"]].copy()
    for core, flank, *_ in MF.OVERLAY_CHANNELS:
        v = df[core].to_numpy(float)
        if flank:
            v = v - MF.OVERLAY["flank_scale"] * df[flank].to_numpy(float)
        d[core] = np.clip(v, 0, None)
    return d


def render_overlay(m, ok, lim):
    out = np.broadcast_to(TISSUE_DARK, ok.shape + (3,)).copy()
    for core, _, _, rgb in MF.OVERLAY_CHANNELS:
        out = out + unit(m[core], lim[core], MF.OVERLAY["gamma"])[
            ..., None
        ] * np.asarray(rgb)
    return np.where(ok[..., None], np.clip(out, 0, 1), 0.0)


def render_viridis(m, ok, lim):
    return np.where(
        ok[..., None], cmap(unit(m, lim, MF.VIRIDIS["gamma"]))[..., :3], BLUE
    )


def note(caste):
    v, o = MF.VIRIDIS, MF.OVERLAY
    return (
        f"Single sections of the {caste} brain, native {MF.UM_NATIVE} µm pixels; each "
        f"peptide is the sum of {2 * MF.CORE_HALF + 1}-node ({MF.GRID_PPM:g} ppm) "
        f"windows at the measured apex over its [M+H]+, +O, +2O, +Na, +K forms and "
        f"M+1; no total-ion-count normalisation. A-C: no background subtraction; "
        f"Gaussian σ {v['sigma40']:g} bin ({MF.UM_BINNED} µm bins) and "
        f"{v['sigma20']:g} px (zoom); colour {v['lo']:g}th-{v['hi']:g}th percentile "
        f"of tissue pixels, gamma {v['gamma']:g}; pixels drawn unsmoothed. D: "
        f"flank background subtracted; σ {o['sigma40']:g} bin and {o['sigma20']:g} px; "
        f"{o['lo']:g}th-{o['hi']:g}th percentile, gamma {o['gamma']:g}; "
        f"{o['interpolation']} display. Sections chosen for clear foci. Location only."
    )


def build(caste):
    sample = maldi.SAMPLES[caste]
    geo = section_geometry(sample)
    df = pd.read_parquet(ION / f"family/family_{sample}.parquet")
    secs = sorted(MF.SECTIONS[caste], key=lambda s: geo[s][0])
    pn = [c for c, _ in MF.BLOCKS]
    v, o = MF.VIRIDIS, MF.OVERLAY
    lim_v = pooled_limits(df, pn, v["lo"], v["hi"])
    dfo = overlay_frame(df)
    ochan = [c[0] for c in MF.OVERLAY_CHANNELS]
    lim_o = pooled_limits(dfo, ochan, o["lo"], o["hi"])

    rows = {c: [] for c in pn + ["overlay"]}
    for sec in secs:
        M = geo[sec][1]
        g, go = df[df.region_name == sec], dfo[dfo.region_name == sec]
        m_v = section_maps(g, caste, M, pn, MF.UM_BINNED, v["sigma40"])
        m_v20 = section_maps(g, caste, M, pn, MF.UM_NATIVE, v["sigma20"])
        m_o = section_maps(go, caste, M, ochan, MF.UM_BINNED, o["sigma40"])
        m_o20 = section_maps(go, caste, M, ochan, MF.UM_NATIVE, o["sigma20"])
        ok_v, ok_v20 = np.isfinite(m_v[pn[0]]), np.isfinite(m_v20[pn[0]])
        ok_o, ok_o20 = np.isfinite(m_o[ochan[0]]), np.isfinite(m_o20[ochan[0]])
        r, c_ = np.where(ok_v)
        crop = (
            slice(max(r.min() - 2, 0), r.max() + 3),
            slice(max(c_.min() - 2, 0), c_.max() + 3),
        )
        r, c_ = np.where(ok_o)
        crop_o = (
            slice(max(r.min() - 2, 0), r.max() + 3),
            slice(max(c_.min() - 2, 0), c_.max() + 3),
        )
        p, q, w = zoom_window(m_v20, pn, MF.ZOOM_UM)
        for c in pn:
            rows[c].append(
                (
                    render_viridis(m_v[c], ok_v, lim_v[c])[crop],
                    render_viridis(m_v20[c], ok_v20, lim_v[c])[p : p + w, q : q + w],
                )
            )
        po, qo, wo = zoom_window(m_o20, ochan[:2], MF.ZOOM_UM)
        rows["overlay"].append(
            (
                render_overlay(m_o, ok_o, lim_o)[crop_o],
                render_overlay(m_o20, ok_o20, lim_o)[po : po + wo, qo : qo + wo],
            )
        )
    return rows, secs


def draw(caste, rows, secs):
    H = max(i[0].shape[0] for k in rows for i in rows[k])
    W = max(i[0].shape[1] for k in rows for i in rows[k])

    def pad(i, fill):
        out = np.empty((H, W, 3))
        out[...] = fill
        r, c = (H - i.shape[0]) // 2, (W - i.shape[1]) // 2
        out[r : r + i.shape[0], c : c + i.shape[1]] = i
        return out

    keys = [c for c, _ in MF.BLOCKS] + ["overlay"]
    titles = [t for _, t in MF.BLOCKS] + [
        "tachykinins (red) + sNPF (cyan) overlay; lipid m/z 725 (yellow, not a peptide)"
    ]
    nb = len(keys)
    fig = plt.figure(figsize=(8.4, 3.6 * nb + 1.2), facecolor="white")
    gs = fig.add_gridspec(
        4 * nb,
        4,
        height_ratios=[0.30, 1, 0.14, 1] * nb,
        hspace=0.05,
        wspace=0.03,
        left=0.03,
        right=0.975,
        top=0.985,
        bottom=0.95 / (3.6 * nb + 1.2),
    )
    for bi, (k, name) in enumerate(zip(keys, titles, strict=True)):
        base = 4 * bi
        ax = fig.add_subplot(gs[base, :])
        ax.axis("off")
        ax.text(
            0.0,
            0.3,
            "ABCD"[bi],
            fontsize=12,
            fontweight="bold",
            color="#1b75bb",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.3,
            f"MALDI imaging of {name}, {caste} brain",
            fontsize=8.5,
            fontweight="bold",
            color="#1b5e8c",
            ha="center",
            transform=ax.transAxes,
        )
        dark = k == "overlay"
        for j in range(4):
            a1 = fig.add_subplot(gs[base + 1, j])
            a1.imshow(
                pad(rows[k][j][0], 0.0 if dark else BLUE),
                interpolation=MF.OVERLAY["interpolation"] if dark else "nearest",
            )
            a1.axis("off")
            a1.text(
                0.03,
                0.97,
                secs[j],
                transform=a1.transAxes,
                fontsize=6,
                va="top",
                color="w" if dark else "k",
            )
            a2 = fig.add_subplot(gs[base + 3, j])
            a2.imshow(
                rows[k][j][1],
                interpolation=MF.OVERLAY["interpolation"] if dark else "nearest",
            )
            a2.axis("off")
            if j == 0 and bi == 0:
                a1.plot([2, 2 + 1000 / MF.UM_BINNED], [H - 3] * 2, "k", lw=2)
                a1.text(2, H - 5, "1 mm", fontsize=7)
                a2.plot(
                    [2, 2 + 200 / MF.UM_NATIVE],
                    [rows[k][j][1].shape[0] - 3] * 2,
                    "w",
                    lw=2,
                )
                a2.text(2, rows[k][j][1].shape[0] - 5, "200 µm", fontsize=7, color="w")
        ax = fig.add_subplot(gs[base + 2, :])
        ax.axis("off")
        ax.text(
            0.0,
            0.1,
            "Rostral front → Caudal back",
            fontsize=6.5,
            color="#1b5e8c",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.1,
            "Zoomed in region of the signal foci",
            fontsize=6.5,
            color="#1b5e8c",
            ha="center",
            transform=ax.transAxes,
        )
    fig.text(
        0.995,
        0.55,
        caste.capitalize(),
        rotation=90,
        fontsize=11,
        fontweight="bold",
        color=CASTE_COL[caste],
        va="center",
        ha="right",
    )
    # legends: viridis ramp, one ramp per overlay channel (two-line labels)
    y0 = 0.62 / (3.6 * nb + 1.2)
    cax = fig.add_axes([0.04, y0, 0.14, 0.004])
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto")
    cax.axis("off")
    fig.text(
        0.04,
        y0 + 0.007,
        "A-C: low → high (one scale per peptide)",
        fontsize=6,
        va="bottom",
    )
    for n, (_, _, label, rgb) in enumerate(MF.OVERLAY_CHANNELS):
        x0 = 0.30 + 0.23 * n
        cax = fig.add_axes([x0, y0, 0.13, 0.004])
        cax.imshow(
            np.linspace(0, 1, 128)[None, :, None] * np.asarray(rgb)[None, None, :],
            aspect="auto",
        )
        cax.axis("off")
        fig.text(
            x0, y0 + 0.007, "\n".join(textwrap.wrap(label, 26)), fontsize=6, va="bottom"
        )
    fig.text(
        0.03,
        0.004,
        "\n".join(textwrap.wrap(note(caste), 175)),
        fontsize=5.2,
        ha="left",
        va="bottom",
        color="#333333",
    )
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for caste in ("worker", "queen"):
        rows, secs = build(caste)
        fig = draw(caste, rows, secs)
        stem = OUT / f"figS_maldi_anatomy_{caste}"
        fig.savefig(f"{stem}.png", dpi=300, facecolor="white")
        fig.savefig(f"{stem}.pdf", facecolor="white", metadata={"CreationDate": None})
        plt.close(fig)
        _Path(f"{stem}_caption.txt").write_text(MF.caption(caste) + "\n")
        print("wrote", stem, flush=True)


if __name__ == "__main__":
    main()

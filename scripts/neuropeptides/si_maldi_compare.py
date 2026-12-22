"""
SI figure: queen and worker MALDI maps side by side, same slices.

Tachykinins (red) and sNPF (cyan), overlaid and alone, in the same four slice
numbers of each brain (slices 19, 29, 38 and 40 of 40, counted from 1), beside the
frontal brain schematic with the mushroom-body calyces filled. Each section is
rotated (never mirrored) so the principal axis of its two signal foci is vertical
with the foci to the left of the tissue, the way the calyces sit in the schematic
turned dorsal-left; a section with one dominant focus falls back to pointing the
tissue-centre-to-foci direction left. Sections are placed by their foci centroid, so
the foci share one horizontal line across a row. One physical scale for both brains.

Each brain and peptide has its own intensity range because the two brains are
separate MALDI runs: brightness is not comparable between them, location is. The
same slice number is the same position in each brain's stack of 40 sections, not
the same anatomical depth. MALDI is qualitative and the schematic is not
registered to the sections.

Input: pipelines/maldi/raw_extraction/ion_out/family/family_<id>.parquet
(extract_family.py) and the aligned panel (section order and the slide -> aligned
rigid transform); parameters in ``bimp_st.maldi_family``.

Output: results/figures/si/figS_maldi_anatomy_compare.{png,pdf}
"""

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(
    0, str(_Path(__file__).resolve().parents[1])
)  # scripts/, for topic-package imports

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from neuropeptides import si_maldi_anatomy as A  # noqa: E402
from scipy import ndimage  # noqa: E402

from bimp_st import maldi, svg_schematic  # noqa: E402
from bimp_st import maldi_family as MF  # noqa: E402
from bimp_st.print_scale import install as _install_print_scale  # noqa: E402
from bimp_st.style import set_pub_style  # noqa: E402

set_pub_style()
_install_print_scale()

SEED = MF.SEED
OUT = A.OUT
SIG, LO, HI, GAM = 0.8, 30.0, 99.7, 0.8  # smoothing (px), percentile floor/cap, gamma
US = 4  # upsampling for display
CASTES = ["queen", "worker"]
ZSEL = (18, 28, 37, 39)  # same slice positions in both brains (0-based)
ECC_MIN = 1.6  # foci eccentricity below which one dominant focus is assumed
CH = [c for c in MF.OVERLAY_CHANNELS if c[1]][:2]
chan = [c[0] for c in CH]
rgbs = {c[0]: np.asarray(c[3]) for c in CH}
NAMES = {chan[0]: "Tachykinins", chan[1]: "sNPF"}
TISSUE = np.array([0.07, 0.07, 0.09])
CASTECOL = {"queen": "#C9921A", "worker": "#3E7FC1"}

dfs = {
    c: A.overlay_frame(
        pd.read_parquet(A.ION / f"family/family_{maldi.SAMPLES[c]}.parquet")
    )
    for c in CASTES
}
# separate MALDI runs: each brain and peptide on its own range
limc = {c: A.pooled_limits(dfs[c][chan], chan, LO, HI) for c in CASTES}
GEO = {c: A.section_geometry(maldi.SAMPLES[c]) for c in CASTES}
N_SLICES = len(GEO["queen"])
assert N_SLICES == len(GEO["worker"])


ECC_MIN = 1.6


def pca_axis(t):
    """(tilt of principal axis from vertical in degrees, sqrt eigenvalue ratio)"""
    y, x = np.nonzero(t)
    w, v = np.linalg.eigh(np.cov(np.vstack([x, y])))
    ax = v[:, 1]
    return float(np.degrees(np.arctan2(abs(ax[0]), abs(ax[1])))), float(
        np.sqrt(w[1] / max(w[0], 1e-9))
    )


def section(caste, sec):
    g = dfs[caste][dfs[caste].region_name == sec]
    m = A.section_maps(g, caste, GEO[caste][sec][1], chan, MF.UM_NATIVE, SIG)
    ok = np.isfinite(m[chan[0]])
    sc = sum(A.unit(m[c], limc[caste][c], GAM) for c in chan)
    sc = ndimage.gaussian_filter(np.where(ok, sc, 0.0), 2.0)
    # rule: principal axis of the foci pixels (top 3% of the score) vertical, foci
    # left of the tissue centroid; fallback (one dominant focus / near-isotropic
    # foci): centroid -> foci direction left
    t0 = (sc > np.percentile(sc[ok], 97)) & ok
    ecc0 = pca_axis(t0)[1]
    rule = "pca-vertical" if ecc0 >= ECC_MIN else "fallback centroid-left"
    best = None
    for phi in range(-180, 180):
        r = ndimage.rotate(sc, phi, reshape=True, order=1)
        o_ = ndimage.rotate(ok.astype(float), phi, reshape=True, order=1) > 0.5
        t = (r > np.percentile(r[o_], 97)) & o_
        if t.sum() < 20:
            continue
        fy, fx = np.nonzero(t)
        ty, tx = np.nonzero(o_)
        dx, dy = tx.mean() - fx.mean(), ty.mean() - fy.mean()
        lef = dx / (np.hypot(dx, dy) + 1e-9)  # 1 = foci exactly left of tissue centre
        if rule == "pca-vertical":
            if dx <= 0:
                continue
            q = -pca_axis(t)[0]  # minimise the tilt from vertical
        else:
            q = lef
        if best is None or q > best[0]:
            best = (q, phi)
    phi = best[1]
    print(f"  {caste} {sec}: {rule} (foci eccentricity {ecc0:.2f}), rotated {phi} deg")
    okr = ndimage.rotate(ok.astype(float), phi, reshape=True, order=1) > 0.5
    m = {
        k: np.where(
            okr, ndimage.rotate(np.nan_to_num(m[k]), phi, reshape=True, order=1), np.nan
        )
        for k in chan
    }
    ok = okr
    mask = ok
    lab, n = ndimage.label(mask)
    if n > 1:
        mask = lab == 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    yy, xx = np.mgrid[-4:5, -4:5]
    disk = (yy**2 + xx**2) <= 16
    mask = ndimage.binary_fill_holes(
        ndimage.binary_closing(mask, structure=disk, iterations=2)
    )
    mask = ndimage.binary_opening(mask, structure=disk, iterations=2)
    lb, nb = ndimage.label(mask)
    if nb > 1:
        mask = lb == 1 + int(np.argmax(ndimage.sum(mask, lb, range(1, nb + 1))))
    r, c = np.where(mask)
    sl = (
        slice(max(r.min() - 3, 0), r.max() + 4),
        slice(max(c.min() - 3, 0), c.max() + 4),
    )
    return {k: m[k][sl] for k in chan}, mask[sl], GEO[caste][sec][0]


def compose(mm, mask, chans, caste):
    """dark tissue + additive peptide colours, antialiased onto white at the edge"""
    out = np.broadcast_to(TISSUE, mask.shape + (3,)).copy()
    for c in chans:
        out = out + A.unit(mm[c], limc[caste][c], GAM)[..., None] * rgbs[c]
    out = np.clip(out, 0, 1)
    idx = ndimage.distance_transform_edt(
        ~mask, return_distances=False, return_indices=True
    )
    out = out[idx[0], idx[1]]
    pad = 4
    out = np.pad(out, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    mp = np.pad(mask, pad)
    up = np.stack([ndimage.zoom(out[..., k], US, order=3) for k in range(3)], -1)
    msk = ndimage.gaussian_filter(ndimage.zoom(mp.astype(float), US, order=1), 0.9 * US)
    al = np.clip((msk - 0.5) / 0.12 + 0.5, 0, 1)[..., None]
    return np.clip(al * up + (1 - al), 0, 1)


def trim(img):
    """crop the white canvas around a composed section"""
    nz = (img < 0.98).any(-1)
    r, c = np.where(nz)
    return slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1)


PALL = {}
for caste in CASTES:
    secs = sorted(
        (r for r, v in GEO[caste].items() if v[0] in ZSEL),
        key=lambda r: GEO[caste][r][0],
    )
    assert len(secs) == len(ZSEL)
    PALL[caste] = {s: section(caste, s) for s in secs}

ROWCOL = {"Overlay": "#333333", NAMES[chan[0]]: "#d12b2b", NAMES[chan[1]]: "#139ab8"}
rows = [("Overlay", chan), (NAMES[chan[0]], [chan[0]]), (NAMES[chan[1]], [chan[1]])]
IMG = {
    c: {
        (s, r[0]): compose(P[0], P[1], r[1], c)
        for s, P in PALL[c].items()
        for r in rows
    }
    for c in CASTES
}


HMAX = max(i.shape[0] for c in CASTES for i in IMG[c].values())
DPI = 200

# schematic, rotated 90 deg counter-clockwise (dorsal up -> dorsal left); rotation only
vb, items = svg_schematic.load("brain-schematic.svg")
lab, regions = svg_schematic.enclosed_regions(vb, items)
calyces = [k for k, area, x, y in regions[:2]]  # the two largest closed regions
assert len(calyces) == 2 and all(r[3] < vb[1] + vb[3] / 2 for r in regions[:2])
fill = np.zeros(lab.shape + (4,))
for kk in calyces:
    fill[lab == kk] = (0.94, 0.70, 0.16, 0.95)
fill_r = np.rot90(fill, 1)
rpaths = []
for p, a in items:
    v = p.vertices
    rpaths.append(
        (MPath(np.column_stack([v[:, 1] - vb[1], vb[0] + vb[2] - v[:, 0]]), p.codes), a)
    )
allv = np.vstack([p.vertices for p, _ in rpaths])
bx0, by0 = allv.min(0) - 3
bx1, by1 = allv.max(0) + 3
SCH_ASPECT = (bx1 - bx0) / (by1 - by0)  # width / height after rotation

S = 1.30 / HMAX  # compact: ONE physical scale for both brains, row height ~1.3 in
BLK = {}
for caste in CASTES:
    P = PALL[caste]
    secs = list(P)
    cells = {}
    FOC = {}
    for s in secs:
        sl = trim(IMG[caste][(s, "Overlay")])
        for r in rows:
            cells[(s, r[0])] = IMG[caste][(s, r[0])][sl]
        mm, mk = P[s][0], P[s][1]
        sc = sum(A.unit(mm[c], limc[caste][c], GAM) for c in chan)
        sc = ndimage.gaussian_filter(np.where(mk, np.nan_to_num(sc), 0.0), 2.0)
        ft = (sc >= np.percentile(sc[mk], 97)) & mk
        fy, fx = np.nonzero(ft)
        full = IMG[caste][(s, "Overlay")].shape
        ny, nx = mk.shape[0] + 8, mk.shape[1] + 8
        FOC[s] = (
            (fy.mean() + 4) * (full[0] - 1) / (ny - 1) - sl[0].start,
            (fx.mean() + 4) * (full[1] - 1) / (nx - 1) - sl[1].start,
        )
    BLK[caste] = (secs, cells, FOC, P)
UP = int(np.ceil(max(f[0] for c in CASTES for f in BLK[c][2].values())))
DN = int(
    np.ceil(
        max(
            BLK[c][1][(s, "Overlay")].shape[0] - BLK[c][2][s][0]
            for c in CASTES
            for s in BLK[c][0]
        )
    )
)
LF = int(np.ceil(max(f[1] for c in CASTES for f in BLK[c][2].values())))
MINW = int(0.95 / S)
h = UP + DN
WS = {
    c: [
        max(
            LF + int(np.ceil(BLK[c][1][(s, "Overlay")].shape[1] - BLK[c][2][s][1])),
            MINW,
        )
        for s in BLK[c][0]
    ]
    for c in CASTES
}
GAPX, GAPY, BGAP = 0.10, 0.05, 0.50
ML, MR, LABW = 0.08, 0.08, 1.30
HEAD, BAR, PADC = 0.75, 0.30, 0.06
gridh = 3 * h * S + 2 * GAPY
bw = {c: sum(WS[c]) * S + GAPX * (len(WS[c]) - 1) for c in CASTES}
sch_h = 0.62 * gridh
sch_w = sch_h * SCH_ASPECT
SBW = max(sch_w, 2.2)  # room for the schematic's own labels
FW = ML + SBW + LABW + bw["queen"] + BGAP + bw["worker"] + MR
CAPH = 0.0
FH = HEAD + gridh + BAR + PADC
fig = plt.figure(figsize=(FW, FH), facecolor="white")
gy0 = PADC + CAPH + BAR
gx0 = ML + SBW + LABW
texts = []
axes_boxes = []
CASTECOL = {"queen": "#C9921A", "worker": "#3E7FC1"}
xs = {"queen": gx0, "worker": gx0 + bw["queen"] + BGAP}
for caste in CASTES:
    secs, cells, FOC, P = BLK[caste]
    x = xs[caste]
    texts.append(
        fig.text(
            (x + bw[caste] / 2) / FW,
            (gy0 + gridh + 0.50) / FH,
            caste.capitalize(),
            fontsize=14,
            fontweight="bold",
            color=CASTECOL[caste],
            ha="center",
            va="bottom",
        )
    )
    fig.add_artist(
        Line2D(
            [x / FW, (x + bw[caste]) / FW],
            [(gy0 + gridh + 0.46) / FH] * 2,
            color=CASTECOL[caste],
            lw=2.0,
        )
    )
    for ci, s in enumerate(secs):
        for ri, (rn, _cc) in enumerate(rows):
            img = cells[(s, rn)]
            o = np.ones((h, WS[caste][ci], 3))
            r0, c0 = UP - int(round(FOC[s][0])), LF - int(round(FOC[s][1]))
            o[r0 : r0 + img.shape[0], c0 : c0 + img.shape[1]] = img
            y = gy0 + (2 - ri) * (h * S + GAPY)
            ax = fig.add_axes([x / FW, y / FH, WS[caste][ci] * S / FW, h * S / FH])
            ax.imshow(o, interpolation="antialiased", aspect="auto")
            ax.axis("off")
            axes_boxes.append(ax)
            if ri == 0:
                texts.append(
                    fig.text(
                        (x + WS[caste][ci] * S / 2) / FW,
                        (gy0 + gridh + 0.05) / FH,
                        f"slice {P[s][2] + 1}/{N_SLICES}",
                        fontsize=9.5,
                        color="#333333",
                        ha="center",
                        va="bottom",
                        linespacing=1.15,
                    )
                )
            if caste == "queen" and ci == 0:
                texts.append(
                    fig.text(
                        (gx0 - 0.10) / FW,
                        (y + h * S / 2) / FH,
                        rn,
                        ha="right",
                        va="center",
                        fontsize=12,
                        fontweight="bold",
                        color=ROWCOL[rn],
                    )
                )
        x += WS[caste][ci] * S + GAPX
L = 1000 / MF.UM_NATIVE * US * S
yb = gy0 - 0.10
fig.add_artist(
    Line2D(
        [gx0 / FW, (gx0 + L) / FW],
        [yb / FH] * 2,
        color="k",
        lw=2,
        solid_capstyle="butt",
    )
)
texts.append(
    fig.text(
        (gx0 + L + 0.06) / FW,
        yb / FH,
        "1 mm",
        fontsize=9,
        color="k",
        ha="left",
        va="center",
    )
)
sy0 = gy0 + (gridh - sch_h) / 2
axs = fig.add_axes([(ML + (SBW - sch_w) / 2) / FW, sy0 / FH, sch_w / FW, sch_h / FH])
axs.imshow(
    fill_r,
    extent=(0, vb[3], vb[2], 0),
    zorder=0,
    interpolation="nearest",
    aspect="auto",
)
for p, a in rpaths:
    axs.add_patch(
        PathPatch(
            p,
            facecolor="#2a2a2a" if a.get("fill", "x") != "none" else "none",
            edgecolor="none",
            lw=0.4,
            zorder=2,
        )
    )
axs.set_xlim(bx0, bx1)
axs.set_ylim(by1, by0)
axs.axis("off")
cx = (ML + SBW / 2) / FW
texts.append(
    fig.text(
        cx,
        (sy0 + sch_h + 0.30) / FH,
        "Frontal brain schematic",
        fontsize=10,
        color="#333333",
        ha="center",
        va="bottom",
    )
)
ya = (sy0 + sch_h + 0.13) / FH
fig.add_artist(
    matplotlib.patches.FancyArrowPatch(
        ((ML + SBW / 2 + 0.05) / FW, ya),
        ((ML + SBW / 2 - 0.45) / FW, ya),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=9,
        lw=1.0,
        color="#555555",
    )
)
texts.append(
    fig.text(
        (ML + SBW / 2 + 0.10) / FW,
        ya,
        "dorsal",
        fontsize=9,
        color="#555555",
        ha="left",
        va="center",
    )
)
tl = fig.text(
    cx + 0.07 / FW,
    (sy0 - 0.10) / FH,
    "mushroom-body calyces",
    fontsize=9,
    color="#a8760a",
    ha="center",
    va="top",
)
texts.append(tl)
fig.canvas.draw()
eb = tl.get_window_extent()
sq = 0.09
fig.add_artist(
    matplotlib.patches.Rectangle(
        (
            eb.x0 / fig.dpi / FW - (sq + 0.05) / FW,
            (eb.y0 + eb.y1) / 2 / fig.dpi / FH - sq / 2 / FH,
        ),
        sq / FW,
        sq / FH,
        transform=fig.transFigure,
        facecolor=(0.94, 0.70, 0.16),
        edgecolor="#2a2a2a",
        lw=0.6,
    )
)
fig.canvas.draw()
W_, H_ = fig.bbox.width, fig.bbox.height
bad = 0
tb = [t.get_window_extent() for t in texts]
ab = [a.get_window_extent() for a in axes_boxes + [axs]]
for t, b in zip(texts, tb, strict=True):
    if b.x0 < 0 or b.y0 < 0 or b.x1 > W_ or b.y1 > H_:
        bad += 1
        print("  OUTSIDE FIGURE:", t.get_text()[:40])
    for a in ab:
        if b.overlaps(a):
            bad += 1
            print("  TEXT OVER AXES:", t.get_text()[:40])
for i in range(len(tb)):
    for j in range(i + 1, len(tb)):
        if tb[i].overlaps(tb[j]):
            bad += 1
            print(
                "  TEXT OVER TEXT:",
                texts[i].get_text()[:30],
                "|",
                texts[j].get_text()[:30],
            )
print(f"figure {FW:.2f} x {FH:.2f} in, layout problems {bad}")
fig.savefig(OUT / "figS_maldi_anatomy_compare.png", dpi=DPI, facecolor="white")
fig.savefig(
    OUT / "figS_maldi_anatomy_compare.pdf",
    facecolor="white",
    metadata={"CreationDate": None},
)
print("wrote compare")

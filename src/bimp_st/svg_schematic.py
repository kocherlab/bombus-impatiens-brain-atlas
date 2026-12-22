"""Minimal SVG path reader for the viewer's brain schematic, for matplotlib figures.

Reads the ``M/L/H/V/C/Z`` path commands (absolute and relative) that
``viewer/assets/brain-schematic.svg`` uses and returns matplotlib paths. The
schematic is a line drawing: ``enclosed_regions`` rasterises it and labels the
closed regions, so a figure can fill them (e.g. the mushroom-body calyces).
"""

import re

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from scipy import ndimage

from bimp_st.paths import REPO

ASSETS = REPO / "viewer" / "assets"


def parse_d(d):
    """Parse one SVG path ``d`` string into a matplotlib Path."""
    toks = re.findall(r"[A-Za-z]|-?\d*\.?\d+(?:e-?\d+)?", d)
    i, cmd = 0, None
    cur, start = np.zeros(2), np.zeros(2)
    verts, codes = [], []
    while i < len(toks):
        if re.match(r"[A-Za-z]", toks[i]):
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                verts.append(start.copy())
                codes.append(MPath.CLOSEPOLY)
                cur = start.copy()
            continue
        rel = cmd.islower()
        c = cmd.upper()
        off = cur if rel else 0
        if c == "M":
            p = np.array([float(toks[i]), float(toks[i + 1])]) + off
            i += 2
            verts.append(p)
            codes.append(MPath.MOVETO)
            cur = start = p
            cmd = "l" if rel else "L"
        elif c == "L":
            p = np.array([float(toks[i]), float(toks[i + 1])]) + off
            i += 2
            verts.append(p)
            codes.append(MPath.LINETO)
            cur = p
        elif c == "H":
            p = np.array([float(toks[i]) + (cur[0] if rel else 0), cur[1]])
            i += 1
            verts.append(p)
            codes.append(MPath.LINETO)
            cur = p
        elif c == "V":
            p = np.array([cur[0], float(toks[i]) + (cur[1] if rel else 0)])
            i += 1
            verts.append(p)
            codes.append(MPath.LINETO)
            cur = p
        elif c == "C":
            pts = [
                np.array([float(toks[i + 2 * k]), float(toks[i + 2 * k + 1])]) + off
                for k in range(3)
            ]
            i += 6
            verts += pts
            codes += [MPath.CURVE4] * 3
            cur = pts[-1]
        else:
            raise ValueError(f"unsupported SVG path command {cmd!r}")
    return MPath(np.array(verts), codes)


def load(name="brain-schematic.svg"):
    """(viewBox [x, y, w, h], [(Path, attrs), ...]) of a viewer asset."""
    s = (ASSETS / name).read_text()
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', s).group(1).split()]
    items = []
    for m in re.finditer(r"<path\b([^>]*)>", s):
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(1)))
        if "d" in attrs:
            items.append((parse_d(attrs["d"]), attrs))
    return vb, items


def enclosed_regions(vb, items, px_per_unit=8, min_area=5.0):
    """Label the closed regions of the line drawing.

    Returns (label image, [(label, area in svg units^2, x, y)] of the regions that
    do not touch the border, largest first); the label image is ``px_per_unit``
    pixels per svg unit over the viewBox, y down.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w, h = int(vb[2] * px_per_unit), int(vb[3] * px_per_unit)
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    for p, _ in items:
        ax.add_patch(PathPatch(p, facecolor="k", edgecolor="k", lw=0.5))
    ax.set_xlim(vb[0], vb[0] + vb[2])
    ax.set_ylim(vb[1] + vb[3], vb[1])
    ax.axis("off")
    fig.canvas.draw()
    ink = np.asarray(fig.canvas.buffer_rgba())[..., 0] < 128
    plt.close(fig)
    lab, n = ndimage.label(~ink)
    hh, ww = ink.shape
    regions = []
    for k in range(1, n + 1):
        r, c = np.nonzero(lab == k)
        if r.min() == 0 or c.min() == 0 or r.max() == hh - 1 or c.max() == ww - 1:
            continue
        area = r.size / px_per_unit**2
        if area > min_area:
            regions.append(
                (
                    k,
                    area,
                    c.mean() / px_per_unit + vb[0],
                    r.mean() / px_per_unit + vb[1],
                )
            )
    return lab.astype(np.int32), sorted(regions, key=lambda t: -t[1])

"""MALDI-MSI peptide maps: the one loader every MALDI panel reads.

Pipeline: the
Princeton extraction takes the most intense centroided peak within +/-15 ppm of
each readout mass per pixel and divides by the pixel's total ion count; PASTE3
aligns each brain's sections into ``aligned_panel_princeton_<sample>.h5ad``
(``pipelines/maldi/raw_extraction``). Here the aligned pixels of all sections
are averaged in 40 um bins (the per-pixel mean), bins holding fewer than
``MIN_BIN_PIXELS`` pixels are left out, the worker brain is placed on the queen
frame by a pinned rigid transform, each map is divided by its median over
tissue, rotated upright for display and smoothed with a one-bin Gaussian.

Readouts are the single-peak columns the figures use: ``Tk2`` (mature amidated
tachykinin, [M+H]+ m/z 993.4757) and ``sNPF_v1`` ([M+H]+ m/z 974.5891).
The export has no ion-mobility dimension: a readout is the signal in its m/z
window and can include isobaric ions.

MALDI is qualitative here: these maps show where a peptide is, not how
much of it a caste has.

Mean and sum. The pixels binned here are not every acquired pixel:
``make_slices.py`` kept a random ``SECTION_SUBSAMPLE`` pixels of each section
(the canonical ``ion_out`` was built with that cap), so the sampling fraction
differs between sections, and the number of sampled pixels in a 40 um bin
follows how many of the stacked sections overlap it. The figures draw the
per-pixel mean (``mean=True``, the default), which does not depend on that
count. The sum of the pixels in each bin (``mean=False``, or
``BIMP_MALDI_MAP=sum`` in the environment of a figure generator) scales with
the count and is kept for audits only.

Minimum-pixel rule. A bin mean built from few pixels is noisy, and such bins
sit at the tissue edge. A mean map keeps a bin only if it holds at least
``MIN_BIN_PIXELS`` pixels; the other bins are missing (NaN), are not smoothed
into their neighbours and are drawn as background. The same threshold applies
to both peptides and both brains.
"""

from __future__ import annotations

import os

import numpy as np

from bimp_st.paths import REPO

PRINCETON_DIR = REPO / "pipelines/maldi/raw_extraction/ion_out"
SAMPLES = {"queen": "80524", "worker": "80642"}

#: Readout column of the aligned panel for each peptide, and its [M+H]+ mass.
PEPTIDE_COLUMN = {"Tk": "Tk2", "sNPF": "sNPF_v1"}
PEPTIDE_MZ = {"Tk2": 993.4757, "sNPF_v1": 974.5891}

#: Pixels kept per section when ``ion_out`` was built (``make_slices.py``'s
#: optional sixth argument, ``MAX_SPOTS``; its default is no cap, so a rebuild
#: must pass this value to reproduce ``ion_out.md5``). Documentation only: the
#: loader reads the already-subsampled panels and does not use it.
SECTION_SUBSAMPLE = 4000

#: Which map the figures draw when a caller does not say: ``mean`` (per-pixel
#: mean with the minimum-pixel rule) or ``sum`` (audit only).
DISPLAY_MAP = os.environ.get("BIMP_MALDI_MAP", "mean")
if DISPLAY_MAP not in ("mean", "sum"):
    raise ValueError(f"BIMP_MALDI_MAP must be 'mean' or 'sum', not {DISPLAY_MAP!r}")

#: Largest relative standard error of a bin mean that a mean map draws.
MAX_RELATIVE_SE = 0.5

#: Minimum-pixel rule of the mean maps: a 40 um bin is drawn only if it holds
#: at least this many sampled pixels. The relative standard error of the mean
#: of n pixels is CV / sqrt(n), with CV the within-bin coefficient of variation
#: of the pixel intensities (the median over well-populated bins); this is the
#: smallest n at which it is at most ``MAX_RELATIVE_SE`` for the noisiest of
#: the four maps (two peptides, two brains).
#: ``scripts/neuropeptides/maldi_bin_pixel_noise.py`` recomputes it from the
#: aligned panels and fails if it no longer matches.
MIN_BIN_PIXELS = 5

UM_PER_PX = 20.0  # acquisition pitch
BIN_PX = 2.0  # display bins of 2 x 2 pixels = 40 um

# Worker -> queen rigid placement. Thaw-mounted sections are not mirrored, so the
# worker map is only rotated (then shifted by phase correlation, as before).
# The angle is the best unmirrored silhouette overlap; registration_search()
# re-runs that search and princeton_maps() asserts it still lands here.
WORKER_FLIP = False
WORKER_ANGLE_DEG = 33
ANGLE_STEP_DEG = 3  # search grid of the assertion

DISPLAY_ROT_DEG = 250.0  # upright display, matching the Xenium panels

# Mask thresholds, all on 0-1 smoothed occupancy maps of the 40 um grid.
OCC_SIGMA = 1.0  # Gaussian (bins) applied to the binary pixel occupancy
IOU_LEVEL = 0.2  # occupancy level defining a silhouette for the overlap score
WARP_KEEP = 0.3  # keep a warped worker bin if its tissue weight is above this
TISSUE_CORE = 0.45  # occupancy level for the median-normalization tissue mask
DISPLAY_KEEP = 0.5  # keep a display-rotated bin if its mask weight is above this
SMOOTH_SUPPORT = 0.05  # NaN-aware smoothing keeps bins with this much support

_CACHE: dict = {}


def load_panel(sample_key: str):
    """(centred pixel coordinates, obs) of one brain's aligned panel."""
    import anndata as ad

    path = PRINCETON_DIR / f"aligned_panel_princeton_{SAMPLES[sample_key]}.h5ad"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: ion_out/ is gitignored; link it from the main "
            "checkout (pipelines/maldi/raw_extraction/README.md; "
            "md5s in ion_out.md5)"
        )
    a = ad.read_h5ad(path)
    c = np.asarray(a.obsm["spatial"])
    return c - c.mean(0), a.obs


def smooth_nan(im, sigma):
    """Gaussian smoothing that ignores NaN (off-tissue) bins."""
    from scipy import ndimage

    m = np.isfinite(im)
    sm = ndimage.gaussian_filter(m.astype(float), sigma)
    out = np.where(
        sm > SMOOTH_SUPPORT,
        ndimage.gaussian_filter(np.where(m, im, 0.0), sigma) / np.maximum(sm, 1e-9),
        np.nan,
    )
    out[~m] = np.nan
    return out


def _grids():
    """Shared 40 um grid, per-brain pixel coordinates and smoothed occupancy."""
    from scipy import ndimage

    if "grid" in _CACHE:
        return _CACHE["grid"]
    coords, obs = {}, {}
    for key in SAMPLES:
        coords[key], obs[key] = load_panel(key)
    R = np.abs(np.concatenate(list(coords.values()))).max() * 1.1
    edges = np.arange(-R, R + BIN_PX, BIN_PX)

    def occ(c):
        hist = np.histogram2d(c[:, 0], c[:, 1], bins=[edges, edges])[0].T > 0
        return ndimage.gaussian_filter(hist.astype(float), OCC_SIGMA)

    occs = {k: occ(c) for k, c in coords.items()}
    _CACHE["grid"] = (edges, coords, obs, occs)
    return _CACHE["grid"]


def _place(oq, ow, flip, ang):
    """Rotate (and optionally mirror) the worker occupancy, shift it onto the
    queen's by phase correlation; returns (iou, shift)."""
    from scipy import ndimage
    from skimage.registration import phase_cross_correlation

    ow0 = ow[:, ::-1] if flip else ow
    owr = ndimage.rotate(ow0, ang, reshape=False, order=1)
    sh, _, _ = phase_cross_correlation(oq, owr, upsample_factor=4)
    ows = ndimage.shift(owr, sh, order=1)
    a, b = oq > IOU_LEVEL, ows > IOU_LEVEL
    return (a & b).sum() / max((a | b).sum(), 1), sh


def registration_search():
    """Silhouette IoU of every (flip, angle) on the ANGLE_STEP_DEG grid, best
    first: [(iou, flip, angle), ...]."""
    _, _, _, occs = _grids()
    res = [
        (float(_place(occs["queen"], occs["worker"], flip, ang)[0]), flip, ang)
        for flip in (False, True)
        for ang in range(0, 360, ANGLE_STEP_DEG)
    ]
    return sorted(res, key=lambda r: -r[0])


def check_registration():
    """Assert the pinned worker angle is still the best unmirrored placement,
    and print the mirrored runner-up (a near tie, so it is reported, not
    enforced)."""
    res = registration_search()
    unflipped = [r for r in res if not r[1]]
    mirrored = [r for r in res if r[1]]
    best = unflipped[0]
    print(
        f"  MALDI worker->queen: pinned {WORKER_ANGLE_DEG} deg (no mirror); "
        f"best unmirrored {best[2]} deg IoU {best[0]:.3f}; "
        f"best mirrored {mirrored[0][2]} deg IoU {mirrored[0][0]:.3f}",
        flush=True,
    )
    assert best[2] == WORKER_ANGLE_DEG and not WORKER_FLIP, (
        f"pinned worker registration ({WORKER_ANGLE_DEG} deg) is no longer the "
        f"best unmirrored placement ({best[2]} deg); re-check before re-pinning"
    )


def princeton_maps(column: str, mean: bool | None = None, min_pixels=None):
    """Upright, median-normalized maps of one readout column for both brains.

    Returns (queen_map, worker_map, vmax, extent_um): NaN off tissue and in
    bins the minimum-pixel rule leaves out, the worker placed on the queen
    frame, vmax the 99th percentile over both, extent (0, width, 0, height) in
    micrometres. Cached per (column, mean, min_pixels).

    ``mean=True`` (the figures' map; the default unless ``DISPLAY_MAP`` is
    ``sum``) divides the summed intensity of each 40 um bin by its pixel count
    and keeps only bins with at least ``min_pixels`` pixels (default
    ``MIN_BIN_PIXELS``; an empty bin is always missing). ``mean=False`` sums the
    pixels of each bin, so brightness follows how many sampled pixels overlap
    it (see the module docstring); it keeps every tissue bin unless
    ``min_pixels`` is given.
    """
    from scipy import ndimage

    if mean is None:
        mean = DISPLAY_MAP == "mean"
    if min_pixels is None:
        min_pixels = MIN_BIN_PIXELS if mean else 0
    if mean:
        min_pixels = max(int(min_pixels), 1)
    key = (column, bool(mean), int(min_pixels))
    if key in _CACHE:
        return _CACHE[key]
    if "checked" not in _CACHE:
        check_registration()
        _CACHE["checked"] = True
    edges, coords, obs, occs = _grids()

    def rast(c, v):
        return np.histogram2d(c[:, 0], c[:, 1], bins=[edges, edges], weights=v)[0].T

    def binned(k):
        total = rast(coords[k], obs[k][column].to_numpy(float))
        count = rast(coords[k], np.ones(len(coords[k])))
        if mean:
            total = total / np.maximum(count, 1)
        return total, count >= min_pixels

    (qi, vq), (wi, vw) = binned("queen"), binned("worker")
    oq, ow = occs["queen"], occs["worker"]
    _, sh = _place(oq, ow, WORKER_FLIP, WORKER_ANGLE_DEG)

    def _xf(a):
        a = a[:, ::-1] if WORKER_FLIP else a
        rotated = ndimage.rotate(a, WORKER_ANGLE_DEG, reshape=False, order=1)
        return ndimage.shift(rotated, sh, order=1)

    # Kept bins carry weight 1 through each interpolation and the result is
    # divided by the interpolated weight, so a bin left out by the rule
    # contributes nothing to its neighbours.
    wk0 = (ow > IOU_LEVEL).astype(float) * vw
    wk0r = _xf(wk0)
    wi = np.where(
        wk0r > WARP_KEEP, _xf(np.nan_to_num(wi) * wk0) / np.maximum(wk0r, 1e-9), np.nan
    )
    qi = np.where(vq, qi, np.nan)
    ow = _xf(ow)
    mq = ndimage.binary_erosion(oq > TISSUE_CORE, iterations=1)
    mw = ndimage.binary_erosion(ow > TISSUE_CORE, iterations=1)

    def upright(mask):
        return ndimage.rotate(
            mask.astype(float), DISPLAY_ROT_DEG, reshape=True, order=1
        )

    def disp(im, mask):
        kept = mask & np.isfinite(im)
        ar = ndimage.rotate(
            np.nan_to_num(im) * kept, DISPLAY_ROT_DEG, reshape=True, order=1
        )
        mr = upright(kept)
        return smooth_nan(
            np.where(mr > DISPLAY_KEEP, ar / np.maximum(mr, 1e-9), np.nan), 1.0
        )

    qd = disp(qi / np.median(qi[mq & np.isfinite(qi)]), mq)
    wd = disp(wi / np.median(wi[mw & np.isfinite(wi)]), mw)
    vmax = np.nanpercentile(
        np.concatenate([qd[np.isfinite(qd)], wd[np.isfinite(wd)]]), 99
    )
    H, W = qd.shape
    um = BIN_PX * UM_PER_PX
    ext = (0.0, W * um, 0.0, H * um)
    _CACHE["footprint"] = (upright(mq) > DISPLAY_KEEP, upright(mw) > DISPLAY_KEEP, ext)
    _CACHE[key] = (qd, wd, float(vmax), ext)
    return _CACHE[key]


def tissue_footprints():
    """(queen, worker, extent_um): the tissue bins of the upright display frame,
    before the minimum-pixel rule. Panels are framed on these, so the frame
    does not depend on which bins a map leaves out."""
    if "footprint" not in _CACHE:
        princeton_maps(next(iter(PEPTIDE_MZ)))
    return _CACHE["footprint"]


def peptide_map(sample_key: str, peptide: str, mean: bool | None = None):
    """(map, extent_um, column) of one brain for 'Tk' or 'sNPF'.

    ``mean`` as in ``princeton_maps``: the per-pixel mean with the
    minimum-pixel rule unless told otherwise."""
    column = PEPTIDE_COLUMN[peptide]
    qd, wd, _, ext = princeton_maps(column, mean=mean)
    return (qd if sample_key == "queen" else wd), ext, column

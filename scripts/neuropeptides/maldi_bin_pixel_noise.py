"""Noise of the per-pixel mean of a MALDI display bin against its pixel count.

Derives ``bimp_st.maldi.MIN_BIN_PIXELS``, the minimum-pixel rule of the MALDI
maps, and asserts the pinned value is still what the data give.

For each brain and each peptide readout, every 40 um bin of the unrotated
frame holding at least ``REFERENCE_MIN_PIXELS`` sampled pixels gives one
within-bin coefficient of variation (sample standard deviation over mean of its
pixels). The map's CV is the median over those bins, and the relative standard
error of a bin mean built from n pixels is CV / sqrt(n). The rule keeps a bin
when that relative standard error is at most ``maldi.MAX_RELATIVE_SE``; the
threshold is the smallest such n for the noisiest of the four maps.

A resampling check draws n pixels without replacement from each reference bin
(seeded) and measures the spread of the n-pixel mean about the bin mean; it is
plotted beside the CV / sqrt(n) curve.

Writes ``bin_pixel_noise.csv`` (one row per map and n), ``bin_pixel_counts.csv``
(bins below the threshold, per brain) and ``bin_pixel_noise.png`` into the
directory given as the first argument (a scratch directory: the Methods quote the
constant, not these files).

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/neuropeptides/maldi_bin_pixel_noise.py <out_dir>
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bimp_st import maldi

SEED = 0
REFERENCE_MIN_PIXELS = 30  # bins with enough pixels to estimate a within-bin CV
N_MAX = 20  # largest pixel count on the curve
N_DRAWS = 200  # resampling draws per bin and n


def bin_index(c, edges):
    """Flat 40 um bin index of each pixel on the loader's grid."""
    ix = np.searchsorted(edges, c[:, 0], side="right") - 1
    iy = np.searchsorted(edges, c[:, 1], side="right") - 1
    return iy * (len(edges) - 1) + ix


def within_bin_cv(values, idx):
    """(CV, n) of every bin with at least REFERENCE_MIN_PIXELS pixels and a
    positive mean."""
    g = pd.Series(values).groupby(idx)
    n, mean, sd = g.size(), g.mean(), g.std(ddof=1)
    keep = (n >= REFERENCE_MIN_PIXELS) & (mean > 0)
    return (sd[keep] / mean[keep]).to_numpy(), n[keep].to_numpy()


def resampled_relative_se(values, idx, rng):
    """Median over reference bins of the relative spread of an n-pixel mean
    about the bin mean, for n = 1..N_MAX (draws without replacement, with the
    finite-population correction removed so the curve is comparable with
    CV / sqrt(n))."""
    order = np.argsort(idx, kind="stable")
    v, i = values[order], idx[order]
    starts = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    stops = np.r_[starts[1:], len(i)]
    out = np.full((N_MAX, 0), np.nan).tolist()
    for a, b in zip(starts, stops, strict=True):
        x = v[a:b]
        N = len(x)
        if N < REFERENCE_MIN_PIXELS or x.mean() <= 0:
            continue
        perm = np.argsort(rng.random((N_DRAWS, N)), axis=1)
        cum = np.cumsum(x[perm], axis=1)
        for n in range(1, N_MAX + 1):
            m = cum[:, n - 1] / n
            fpc = (N - n) / (N - 1)
            spread = np.sqrt(np.mean((m - x.mean()) ** 2) / fpc) / x.mean()
            out[n - 1].append(spread)
    return np.array([np.median(o) for o in out])


def main(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    edges, coords, obs, _ = maldi._grids()
    ns = np.arange(1, N_MAX + 1)
    rows, cvs = [], {}
    for brain in maldi.SAMPLES:
        idx = bin_index(coords[brain], edges)
        for peptide, column in maldi.PEPTIDE_COLUMN.items():
            values = obs[brain][column].to_numpy(float)
            cv, _ = within_bin_cv(values, idx)
            cvs[brain, peptide] = float(np.median(cv))
            emp = resampled_relative_se(values, idx, rng)
            for n, e in zip(ns, emp, strict=True):
                rows.append(
                    dict(
                        brain=brain,
                        peptide=peptide,
                        n_pixels=int(n),
                        reference_bins=len(cv),
                        zero_pixel_fraction=float(np.mean(values == 0)),
                        cv_median=cvs[brain, peptide],
                        relative_se=cvs[brain, peptide] / math.sqrt(n),
                        relative_se_resampled=float(e),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "bin_pixel_noise.csv", index=False)

    worst = max(cvs.values())
    threshold = math.ceil((worst / maldi.MAX_RELATIVE_SE) ** 2)
    print(f"within-bin CV per map: {cvs}")
    print(
        f"noisiest map CV {worst:.3f}; relative SE <= {maldi.MAX_RELATIVE_SE} "
        f"needs n >= {threshold}; pinned MIN_BIN_PIXELS = {maldi.MIN_BIN_PIXELS}"
    )

    count_rows = []
    for brain in maldi.SAMPLES:
        n = np.bincount(bin_index(coords[brain], edges))
        n = n[n > 0]
        count_rows.append(
            dict(
                brain=brain,
                bins_with_pixels=len(n),
                median_pixels_per_bin=float(np.median(n)),
                bins_below_threshold=int((n < threshold).sum()),
                fraction_below_threshold=float((n < threshold).mean()),
                pixels_in_bins_below_threshold=int(n[n < threshold].sum()),
                pixel_fraction_below_threshold=float(n[n < threshold].sum() / n.sum()),
            )
        )
    counts = pd.DataFrame(count_rows)
    counts.to_csv(out_dir / "bin_pixel_counts.csv", index=False)
    print(counts.to_string(index=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (brain, peptide), g in table.groupby(["brain", "peptide"]):
        (line,) = ax.plot(
            g.n_pixels, g.relative_se, lw=1.2, label=f"{brain} {peptide}"
        )
        ax.plot(
            g.n_pixels,
            g.relative_se_resampled,
            ls="none",
            marker="o",
            ms=2.5,
            color=line.get_color(),
        )
    ax.axhline(maldi.MAX_RELATIVE_SE, color="0.4", lw=0.8, ls="--")
    ax.axvline(threshold, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("pixels in a 40 µm bin")
    ax.set_ylabel("relative standard error of the bin mean")
    ax.set_ylim(0, 1.6)
    ax.legend(frameon=False, fontsize=7, title="line CV/√n, dots resampled")
    fig.tight_layout()
    fig.savefig(out_dir / "bin_pixel_noise.png", dpi=200)

    assert threshold == maldi.MIN_BIN_PIXELS, (
        f"the data give a minimum of {threshold} pixels per bin; "
        f"maldi.MIN_BIN_PIXELS is {maldi.MIN_BIN_PIXELS}"
    )


if __name__ == "__main__":
    main(sys.argv[1])

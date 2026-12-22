"""Per-pixel family sums for the MALDI anatomy SI figure, straight from the imzML .ibd.

    python extract_family.py <sample: 80524|80642> [--out DIR] [--workers N] [--stage DIR]

Inputs (all pinned, see ../README.md "Family extraction"):
  * the raw .ibd: site key ``maldi_raw`` / Princeton_imzmls/princeton_<id>.ibd
  * cache/offsets_<id>.parquet            (build_cache.py: where each pixel's peaks sit)
  * ion_out/regions/pixel_regions_princeton_<id>.parquet   (seg_grid.py + import_regions.py)
  * ion_out/aligned_panel_princeton_<id>.h5ad   (section order z_slice only)
Output (default ion_out/family/): family_<id>.parquet (per tissue pixel: px, py,
region_id, region_name, and the readouts of ``bimp_st.maldi_family.FAMILY_COLUMNS``)
and family_<id>.json (members and apexes kept, grid phase, counts).

Every parameter is in ``bimp_st.maldi_family``. The run is deterministic: fixed
pixel blocks, ordered reduction, a seeded phase draw, no threads in the
reductions; running it twice gives byte-identical files.

Method. Each centroid is assigned to its node on an exact 5 ppm geometric grid.
A family (``sNPF``, ``Tk993``, ``Tk1002``, ``Tk1061``) is the set of members
[M+H]+, +O, +2O, +Na, +O+Na, +2O+Na, +K, +O+K, each with its monoisotopic and
M+1 peak. A member is kept, with its own apex (+-2 nodes), only if its
focus-minus-tissue excess is clear, judged on the even-z sections alone (focus
pixels = the top (100 - FOCUS_PCT) percent of each section's smoothed sNPF + Tk993 signal). Per pixel
the readout is the summed intensity of the 3 nodes at each kept apex ("core")
and, as a matched background, the nodes 4..9 from the apex rescaled to the
core width ("flank"). No normalisation, no subtraction here.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from bimp_st import maldi_family as MF
from bimp_st import site

HERE = Path(__file__).resolve().parent
ION = HERE / "ion_out"

# set in main() before the pool forks
G = {}


def node_of(mz, phase):
    return int(np.rint(np.log(mz / MF.GRID_MZ0) / MF.GRID_R - phase))


def channels(phase):
    """[(name, node)] for every member peak plus the context ion."""
    out = []
    for fam, m0 in MF.GROUPS.items():
        for lab, d, q in MF.group_members(fam):
            out.append((f"{fam}{lab}|{q}", node_of(m0 + d + q * MF.ISOTOPE_DA, phase)))
    for name, m in MF.CONTEXT.items():
        out.append((f"{name}|0", node_of(m, phase)))
    return out


def work(rng_):
    a, b = rng_
    d = G
    f = open(d["ibd"], "rb")
    cn = d["cn"]
    P = [[] for _ in cn]
    K = [[] for _ in cn]
    I = [[] for _ in cn]  # noqa: E741
    for j in range(a, b):
        i = d["tis"][j]
        f.seek(int(d["mo"][i]))
        mz = np.frombuffer(f.read(int(d["ml"][i]) * 8), "<f8")
        f.seek(int(d["io"][i]))
        it = np.frombuffer(f.read(int(d["il"][i]) * 4), "<f4")
        k = np.rint(np.log(mz / MF.GRID_MZ0) / MF.GRID_R - d["phase"]).astype(np.int64)
        lw = np.searchsorted(k, cn - MF.HALF, "left")
        hg = np.searchsorted(k, cn + MF.HALF, "right")
        for c in range(len(cn)):
            n = hg[c] - lw[c]
            if n > 0:
                s = slice(lw[c], hg[c])
                P[c].append(np.full(n, j, np.int32))
                K[c].append((k[s] - cn[c]).astype(np.int8))
                I[c].append(it[s].copy())
    cat = lambda L, t: np.concatenate(L) if L else np.zeros(0, t)  # noqa: E731
    return [
        (cat(P[c], np.int32), cat(K[c], np.int8), cat(I[c], np.float32))
        for c in range(len(cn))
    ]


def window(pix, kk, ii, a, n):
    """Core (apex +- CORE_HALF) and rescaled flank sums per pixel."""
    w = MF.CORE_HALF
    d = np.abs(kk.astype(int) - a)
    s = d <= w
    core = np.bincount(pix[s], weights=ii[s], minlength=n)
    lo, hi = w + MF.FLANK_GAP, w + MF.FLANK_SPAN
    fl = (d >= lo) & (d <= hi) & (np.abs(kk) <= MF.HALF)
    nfl = sum(1 for x in range(-MF.HALF, MF.HALF + 1) if lo <= abs(x - a) <= hi)
    flank = np.bincount(pix[fl], weights=ii[fl], minlength=n) * (2 * w + 1.0) / nfl
    return core, flank


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["80524", "80642"])
    ap.add_argument("--out", default=str(ION / "family"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--stage", default=None, help="node-local dir to copy the .ibd to first"
    )
    ap.add_argument(
        "--sections",
        default=None,
        help="comma list of section names (r2c9,...): a quick subset run for "
        "testing; its output is never pinned",
    )
    args = ap.parse_args()
    S = args.sample
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    src = Path(site.get("maldi_raw")) / "Princeton_imzmls" / f"princeton_{S}.ibd"
    ibd = src
    if args.stage:
        Path(args.stage).mkdir(parents=True, exist_ok=True)
        ibd = Path(args.stage) / src.name
        if not ibd.exists() or ibd.stat().st_size != src.stat().st_size:
            shutil.copy(src, ibd)
    size = ibd.stat().st_size

    df = pd.read_parquet(HERE / f"cache/offsets_{S}.parquet")
    pr = pd.read_parquet(ION / f"regions/pixel_regions_princeton_{S}.parquet")
    df = df.merge(
        pr[["px", "py", "region_id", "region_name"]],
        on=["px", "py"],
        how="left",
        validate="1:1",
    )
    df["region_id"] = df["region_id"].fillna(0).astype(int)
    df["region_name"] = df["region_name"].fillna("off")
    mo, ml = df.mz_off.to_numpy(np.int64), df.mz_len.to_numpy(np.int64)
    reach = (mo + ml * 8 <= size) & (ml > 0)
    keep = (df.region_id.to_numpy() != 0) & reach
    if args.sections:
        keep &= df.region_name.isin(args.sections.split(",")).to_numpy()
    tis = np.nonzero(keep)[0]
    N = len(tis)
    tab = df.iloc[tis][["px", "py", "region_id", "region_name"]].reset_index(drop=True)
    print(S, "tissue pixels", N, "of", len(df), flush=True)

    # grid phase from a seeded draw of tissue spectra
    rng = np.random.default_rng(MF.PHASE_SEED)
    fr = []
    with open(ibd, "rb") as f:
        for i in rng.choice(tis, MF.PHASE_SPECTRA, replace=False):
            f.seek(int(mo[i]))
            mz = np.frombuffer(f.read(int(ml[i]) * 8), "<f8")
            x = np.log(mz / MF.GRID_MZ0) / MF.GRID_R
            fr.append(x - np.floor(x))
    fr = np.concatenate(fr)
    phase = float(np.angle(np.exp(2j * np.pi * fr).mean()) / (2 * np.pi)) % 1.0
    ch = channels(phase)
    names = [n for n, _ in ch]
    cn = np.array([c for _, c in ch], np.int64)
    G.update(
        ibd=str(ibd),
        tis=tis,
        mo=mo,
        ml=ml,
        io=df.int_off.to_numpy(np.int64),
        il=df.int_len.to_numpy(np.int64),
        phase=phase,
        cn=cn,
    )

    blocks = [(a, min(a + MF.BLOCK, N)) for a in range(0, N, MF.BLOCK)]
    parts = [[] for _ in ch]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for res in pool.imap(work, blocks):  # ordered
            for c in range(len(ch)):
                parts[c].append(res[c])
    pts = {}
    for c, n in enumerate(names):
        pts[n] = tuple(np.concatenate([p[x] for p in parts[c]]) for x in range(3))
    del parts
    print("points collected", f"{time.time() - t0:.0f}s", flush=True)

    # sections, z order, train half
    import anndata as ad

    ao = ad.read_h5ad(ION / f"aligned_panel_princeton_{S}.h5ad", backed="r").obs
    z_of = ao.groupby(ao["region"].astype(str))["z_slice"].first()
    secname = tab.region_name.to_numpy()
    counts = tab.groupby("region_name").size()
    secs = sorted(
        [s for s in counts.index if counts[s] >= MF.MIN_SECTION_PX and s in z_of.index],
        key=lambda s: (z_of[s], s),
    )
    train = secs[:: MF.TRAIN_STEP]
    if not train:
        raise SystemExit(f"no train sections (sections found: {sorted(counts.index)})")
    is_tr = np.isin(secname, train)

    # focus class (selection only): top (100 - FOCUS_PCT) percent of smoothed sNPF + Tk993 per section
    fsum = {}
    for n in ("sNPF|0", "Tk993|0"):
        p, k, it = pts[n]
        s = np.abs(k) <= MF.FOCUS_NODES
        fsum[n] = np.bincount(p[s], weights=it[s], minlength=N)
    cls = np.ones(N, np.int8)
    for _sec, g in tab.groupby("region_name"):
        idx = g.index.to_numpy()
        x = (g.px - g.px.min()).to_numpy(int)
        y = (g.py - g.py.min()).to_numpy(int)
        sc = np.zeros((y.max() + 1, x.max() + 1))
        for n in ("sNPF|0", "Tk993|0"):
            im = np.zeros_like(sc)
            im[y, x] = fsum[n][idx]
            im = ndimage.gaussian_filter(im, MF.FOCUS_SIGMA)
            sc += im / max(np.percentile(im[y, x], MF.FOCUS_NORM_PCT), 1e-12)
        v = sc[y, x]
        cls[idx[v >= np.percentile(v, MF.FOCUS_PCT)]] = 2

    def select(fam):
        """members kept for a family: [(channel name, apex offset a)]."""
        used, mem, kept = [], set(), []
        for lab, _, q in MF.group_members(fam):
            n = f"{fam}{lab}|{q}"
            p, k, it = pts[n]
            tr = is_tr[p]
            prof = np.zeros((3, 2 * MF.HALF + 1))
            for c in (1, 2):
                sel = tr & (cls[p] == c) & (np.abs(k) <= MF.HALF)
                npx = max(int((is_tr & (cls == c)).sum()), 1)
                prof[c] = (
                    np.bincount(
                        k[sel].astype(int) + MF.HALF,
                        weights=it[sel],
                        minlength=2 * MF.HALF + 1,
                    )[: 2 * MF.HALF + 1]
                    / npx
                )
            box = np.convolve(prof[2] - prof[1], np.ones(3), "same")
            lo, hi = MF.HALF - MF.APEX_SEARCH, MF.HALF + MF.APEX_SEARCH + 1
            a = int(np.argmax(box[lo:hi])) - MF.APEX_SEARCH
            ex = box[a + MF.HALF]
            tissue = np.convolve(prof[1], np.ones(3), "same")[a + MF.HALF]
            absn = int(cn[names.index(n)]) + a
            ok = (
                ex > MF.EXCESS_MIN
                and ex / max(tissue, 1e-9) > MF.EXCESS_RATIO
                and all(abs(absn - u) > MF.DUP_NODES for u in used)
            )
            if q > 0 and f"{fam}{lab}|0" not in mem:
                ok = False
            if ok:
                used.append(absn)
                mem.add(n)
                kept.append((n, a))
        return kept

    cols, meta = (
        {},
        {
            "sample": S,
            "phase": phase,
            "n_tissue_pixels": int(N),
            "train_sections": train,
            "families": {},
        },
    )
    for fam in MF.GROUPS:
        core, flank = np.zeros(N), np.zeros(N)
        kept = select(fam)
        for n, a in kept:
            p, k, it = pts[n]
            c_, f_ = window(p, k, it, a, N)
            core += c_
            flank += f_
        cols[f"{fam}_core"], cols[f"{fam}_flank"] = core, flank
        meta["families"][fam] = [{"member": n, "apex_offset": a} for n, a in kept]
        print(fam, len(kept), "members", flush=True)
    cols["Tk_all_core"] = cols["Tk993_core"] + cols["Tk1061_core"] + cols["Tk1002_core"]
    cols["Tk_all_flank"] = (
        cols["Tk993_flank"] + cols["Tk1061_flank"] + cols["Tk1002_flank"]
    )
    for name in MF.CONTEXT:
        p, k, it = pts[f"{name}|0"]
        cols[name] = window(p, k, it, 0, N)[0]
    res = tab.copy()
    for c in MF.FAMILY_COLUMNS:
        res[c] = cols[c].astype(np.float32)
    f_out = out / f"family_{S}.parquet"
    res.to_parquet(f_out, index=False, compression="zstd", engine="pyarrow")
    (out / f"family_{S}.json").write_text(
        json.dumps(meta, indent=1, sort_keys=True) + "\n"
    )
    print(S, "wrote", f_out, md5(f_out), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())

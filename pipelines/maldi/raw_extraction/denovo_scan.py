"""Untargeted foci-vs-rest scan of the raw MALDI spectra (every m/z grid node).

    python denovo_scan.py <sample: 80524|80642> [--out DIR]

Foci are the top (100 - SCAN_FOCI_PCT) percent of tissue pixels by the tachykinin
(Tk_all_core) or sNPF (sNPF_core) family sums of extract_family.py; "rest" is
tissue pixels below the SCAN_REST_PCT percentile of both. SCAN_NSAMPLE pixels
are drawn (seeded) from each class and their raw centroids are binned on the same
5 ppm grid the extraction uses, with no targets involved, so a peak that is
enriched at the foci appears whatever it is. Outputs (default ion_out/family/):

  denovo_<id>.tsv          every node with a centroid in > SCAN_MIN_OCC of the foci
                           spectra: mean intensity and occupancy in foci / rest,
                           enrichment and log2 enrichment (3-node box), sorted
  denovo_targets_<id>.tsv  for each target of bimp_st.maldi_family.SCAN_TARGETS,
                           the best node within SCAN_MATCH_DA: its enrichment and its
                           rank among all nodes, and whether it is focal
                           (log2 enrichment >= SCAN_FOCAL_LFC)

This is the data behind "SIFamide and allatostatin show no focal peak". All
parameters are in ``bimp_st.maldi_family``; the run is deterministic (seeded
draw, fixed order of accumulation), so a second run is byte-identical.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bimp_st import maldi_family as MF
from bimp_st import site

HERE = Path(__file__).resolve().parent
ION = HERE / "ion_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["80524", "80642"])
    ap.add_argument("--out", default=str(ION / "family"))
    args = ap.parse_args()
    S = args.sample
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ibd = Path(site.get("maldi_raw")) / "Princeton_imzmls" / f"princeton_{S}.ibd"
    off = pd.read_parquet(HERE / f"cache/offsets_{S}.parquet")
    fam = pd.read_parquet(
        out / f"family_{S}.parquet",
        columns=["px", "py", "Tk_all_core", "sNPF_core"],
    )
    phase = json.loads((out / f"family_{S}.json").read_text())["phase"]
    # family rows are the tissue pixels in offsets order: join back to the offsets
    j = fam.merge(
        off.reset_index().rename(columns={"index": "row"}),
        on=["px", "py"],
        how="left",
        validate="1:1",
    )
    tk, sn = j.Tk_all_core.to_numpy(float), j.sNPF_core.to_numpy(float)
    qt = np.percentile(tk, [MF.SCAN_FOCI_PCT, MF.SCAN_REST_PCT])
    qs = np.percentile(sn, [MF.SCAN_FOCI_PCT, MF.SCAN_REST_PCT])
    foc = (tk >= qt[0]) | (sn >= qs[0])
    rest = (tk < qt[1]) & (sn < qs[1])
    rng = np.random.default_rng(MF.SCAN_SEED)
    fi = rng.choice(np.where(foc)[0], min(MF.SCAN_NSAMPLE, int(foc.sum())), False)
    ri = rng.choice(np.where(rest)[0], min(MF.SCAN_NSAMPLE, int(rest.sum())), False)
    mo, ml = j.mz_off.to_numpy(np.int64), j.mz_len.to_numpy(np.int64)
    io, il = j.int_off.to_numpy(np.int64), j.int_len.to_numpy(np.int64)
    nn = int(np.rint(np.log(2000.0 / MF.GRID_MZ0) / MF.GRID_R - phase)) + 5

    def accumulate(idx):
        s, c = np.zeros(nn), np.zeros(nn)
        with open(ibd, "rb") as f:
            for i in idx:  # fixed order
                f.seek(int(mo[i]))
                mz = np.frombuffer(f.read(int(ml[i]) * 8), "<f8")
                f.seek(int(io[i]))
                it = np.frombuffer(f.read(int(il[i]) * 4), "<f4").astype(float)
                k = np.rint(np.log(mz / MF.GRID_MZ0) / MF.GRID_R - phase)
                k = k.astype(np.int64)
                ok = (k >= 0) & (k < nn)
                np.add.at(s, k[ok], it[ok])
                np.add.at(c, k[ok], 1)
        return s / len(idx), c / len(idx)

    def box(a):  # a peak is +-1 node wide on the 5 ppm grid
        return a + np.r_[a[1:], 0] + np.r_[0, a[:-1]]

    sf, cf = accumulate(fi)
    sr, cr = accumulate(ri)
    mzn = MF.GRID_MZ0 * np.exp((np.arange(nn) + phase) * MF.GRID_R)
    df = pd.DataFrame(
        {
            "mz": mzn,
            "mean_foci": box(sf),
            "mean_rest": box(sr),
            "occ_foci": box(cf),
            "occ_rest": box(cr),
        }
    )
    df["enrich"] = (df.mean_foci + 1.0) / (df.mean_rest + 1.0)
    df["lfc"] = np.log2(df.enrich)
    df = df[df.occ_foci > MF.SCAN_MIN_OCC]
    df = df.sort_values(["lfc", "mz"], ascending=[False, True]).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    fmt = "%.6g"
    df.to_csv(out / f"denovo_{S}.tsv", sep="\t", index=False, float_format=fmt)

    rows = []
    for name, m in MF.SCAN_TARGETS.items():
        w = df[(df.mz - m).abs() <= MF.SCAN_MATCH_DA].head(1)  # best-ranked match
        if len(w):
            r = w.iloc[0]
            rows.append(
                dict(target=name, mz=m, node_mz=r.mz, enrich=r.enrich, lfc=r.lfc,
                     occ_foci=r.occ_foci, rank=int(r["rank"]), n_nodes=len(df),
                     focal=bool(r.lfc >= MF.SCAN_FOCAL_LFC))
            )  # fmt: skip
        else:
            rows.append(
                dict(target=name, mz=m, node_mz=np.nan, enrich=np.nan, lfc=np.nan,
                     occ_foci=np.nan, rank=-1, n_nodes=len(df), focal=False)
            )  # fmt: skip
    pd.DataFrame(rows).to_csv(
        out / f"denovo_targets_{S}.tsv", sep="\t", index=False, float_format=fmt
    )
    print(S, "foci px", int(foc.sum()), "rest px", int(rest.sum()), flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

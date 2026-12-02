"""Consensus rigid transforms from the seed-ensemble PASTE3 fits (light).

Reads the per-seed rows written by ``robust_paste3_fit.py`` and builds, per
brain, one rigid transform per section:

1. Reflected plans are dropped. A plan whose unconstrained Procrustes
   solution has det -1 maps the section onto its mirror image (the brain is
   bilaterally symmetric and the Gromov-Wasserstein term cannot tell a
   section from its mirror image). Its determinant-corrected rotation is the
   proper rotation nearest a reflection, which carries no information about
   the mount angle, so it is excluded rather than corrected.
2. Per pair, the relative rotation is the circular median of the proper
   seeds' angles over the base seed set; if fewer than ``MIN_PROPER`` base
   seeds are proper, extension seeds are added in order until there are
   ``MIN_PROPER`` or the extension set runs out. Fewer than ``MIN_PROPER`` in
   all: no rotation (translation only), flagged ``no_consensus``.
3. Translation: each section is centred on its all-cell centroid, the
   noise-free limit of the subsample centroid that the plan's balanced
   marginals give (that centroid is the only translation the plan sets).
4. Composition: section 0 keeps its mount angle; section k + 1 gets
   abs[k] + phi[k]. The align rule's range check is applied to that absolute
   angle (|theta| <= 20 deg, or 70-110 deg where the brain allows a 90-degree
   mount); outside it the section keeps its mount angle, as in the align rule.

Two independent seed sets give two stacks: ``robust_s0-9`` (base 0-9,
extension 100-109) and the replicate ``robust_s10-19`` (base 10-19, extension
110-119); their difference measures the method's own seed reproducibility.
For comparison, the single-seed align rule (one seed, det-corrected angle,
range check) is replayed for every fitted seed 0-19 (``rule_seed<k>``).

Writes ``results/registration_robust/robust_s0-9/{transforms,pairs}.csv``.
Each transform maps raw crop microns to the stack frame:
``aligned = (raw - c) @ R(theta).T``.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/atlas/robust_paste3_stack.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bimp_st.paths import RESULTS
from bimp_st.robust_align import (
    align_settings,
    chain,
    consensus,
)

FITS = RESULTS / "registration_robust" / "fits"
OUT = RESULTS / "registration_robust" / "robust_s0-9"
SETTINGS = {b: align_settings(b) for b in ("queen", "worker")}  # config.yaml
SEED_SETS = {
    "robust_s0-9": (range(0, 10), range(100, 110)),
    "robust_s10-19": (range(10, 20), range(110, 120)),
}
RULE_SEEDS = range(0, 20)


def load_fits(fits_dir: Path, init: str) -> pd.DataFrame:
    rows = []
    for f in sorted(fits_dir.glob(f"*_{init}.jsonl")):
        rows += [json.loads(line) for line in f.open()]
    if not rows:
        raise SystemExit(f"no *_{init}.jsonl fits in {fits_dir}")
    return pd.DataFrame(rows)


def sections_of(g: pd.DataFrame) -> tuple[list[str], dict]:
    first = g.sort_values("pair").groupby("pair").first()
    names = [first.src.iloc[0]] + first.tgt.tolist()
    cents = {first.src.iloc[0]: first.src_full_centroid_um.iloc[0]}
    cents.update(dict(zip(first.tgt, first.tgt_full_centroid_um, strict=True)))
    if list(first.index) != list(range(len(first))):
        raise SystemExit("missing pairs: " + str(sorted(set(range(len(first))))))
    return names, cents


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fits", type=Path, default=FITS)
    ap.add_argument("--init", default="uniform")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    d = load_fits(args.fits, args.init)
    args.out.mkdir(parents=True, exist_ok=True)

    trows, prows = [], []
    for brain, g in d.groupby("brain"):
        names, cents = sections_of(g)
        npair = len(names) - 1
        methods = {}
        for tag, (base, ext) in SEED_SETS.items():
            cons = [consensus(g[g.pair == p], base, ext) for p in range(npair)]
            theta, kept = chain(
                [c["phi_deg"] for c in cons],
                SETTINGS[brain]["max_rotation"],
                SETTINGS[brain]["allow_90"],
            )
            methods[tag] = theta
            for p, (c, k) in enumerate(zip(cons, kept, strict=True)):
                prows.append(
                    {
                        "brain": brain,
                        "method": tag,
                        "pair": p,
                        "src": names[p],
                        "tgt": names[p + 1],
                        **{kk: v for kk, v in c.items() if kk != "seeds_used"},
                        "seeds_used": " ".join(map(str, c["seeds_used"])),
                        "theta_tgt_deg": theta[p + 1],
                        "rotation_kept": k,
                    }
                )
        for s in RULE_SEEDS:
            gs = g[g.seed == s].set_index("pair").sort_index()
            if len(gs) != npair:
                continue
            theta, kept = chain(
                gs.phi_proper_deg.to_numpy(float),
                SETTINGS[brain]["max_rotation"],
                SETTINGS[brain]["allow_90"],
            )
            methods[f"rule_seed{s}"] = theta
            for p in range(npair):
                prows.append(
                    {
                        "brain": brain,
                        "method": f"rule_seed{s}",
                        "pair": p,
                        "src": names[p],
                        "tgt": names[p + 1],
                        "phi_deg": gs.phi_proper_deg.iloc[p],
                        "proper_plan": bool(gs.proper.iloc[p]),
                        "theta_tgt_deg": theta[p + 1],
                        "rotation_kept": kept[p],
                    }
                )
        methods["centroid"] = [0.0] * len(names)
        for tag, theta in methods.items():
            for k, nm in enumerate(names):
                trows.append(
                    {
                        "brain": brain,
                        "method": tag,
                        "section_index": k,
                        "section": nm,
                        "theta_deg": theta[k],
                        "cx_um": cents[nm][0],
                        "cy_um": cents[nm][1],
                    }
                )
    pd.DataFrame(trows).to_csv(args.out / "transforms.csv", index=False)
    pairs = pd.DataFrame(prows)
    pairs.to_csv(args.out / "pairs.csv", index=False)

    for (brain, tag), g in pairs[pairs.method.str.startswith("robust")].groupby(
        ["brain", "method"]
    ):
        print(
            f"{brain:6s} {tag:14s} pairs {len(g)}  no-consensus "
            f"{int(g.no_consensus.sum())}  rotation dropped by range check "
            f"{int((~g.rotation_kept & ~g.no_consensus).sum())}  base proper "
            f"median {g.n_proper_base.median():.0f}/10  seed spread (MAD) "
            f"median {g.phi_mad_deg.median():.2f} deg"
        )
    print(f"wrote {args.out}/transforms.csv, pairs.csv")


if __name__ == "__main__":
    main()

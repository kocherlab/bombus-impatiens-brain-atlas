#!/usr/bin/env python
"""Recompute the masses of the MALDI target table from its sequences.

Reads ``data/panel/_superseded/Bombus_MALDI_targets.tsv`` (the table the
committed ``channel_spec.json`` was built from) and the precursor table
``data/panel/BIMPv4.3_neuropeptides_MALDI.tsv``; writes
``data/panel/Bombus_MALDI_targets.tsv`` with the same rows and columns.

Monoisotopic masses come from the fragment sequence and its PTMs:

- C-terminal amidation is -0.984016 Da against the free acid (the fragment is
  listed without the glycine that donates the amide);
- a fragment followed in its precursor by Gly and two basic residues is
  amidated (the context every amidated row of the table has);
- pyroglutamate is -18.010565 (Glu) or -17.026549 (Gln), a disulfide -2.015650;
- [M+H]+ = M + 1.007276, [M+Na]+ = M + 22.989218, [M+K]+ = M + 38.963158.

The fragment list itself is unchanged: it cuts each precursor at every Lys and
Arg, so a mature peptide with an internal basic residue (short neuropeptide F,
SPSLRLRF-amide) is absent. See ``data/panel/_superseded/README.md``. That
folder is not part of the public
repository, so this script is kept there as a record.

    PYTHONPATH=src .venv/bin/python pipelines/maldi/raw_extraction/fix_target_masses.py
"""

import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
PANEL = REPO / "data/panel"
OLD = PANEL / "_superseded/Bombus_MALDI_targets.tsv"
PRECURSORS = PANEL / "BIMPv4.3_neuropeptides_MALDI.tsv"
OUT = PANEL / "Bombus_MALDI_targets.tsv"

RESIDUE = {
    "G": 57.021464,
    "A": 71.037114,
    "S": 87.032028,
    "P": 97.052764,
    "V": 99.068414,
    "T": 101.047679,
    "C": 103.009185,
    "L": 113.084064,
    "I": 113.084064,
    "N": 114.042927,
    "D": 115.026943,
    "Q": 128.058578,
    "K": 128.094963,
    "E": 129.042593,
    "M": 131.040485,
    "H": 137.058912,
    "F": 147.068414,
    "R": 156.101111,
    "Y": 163.063329,
    "W": 186.079313,
}
WATER = 18.010565
AMIDE = -0.984016
PYRO = {"pyroGlu(E)": -18.010565, "pyroGlu(Q)": -17.026549}
DISULFIDE = -2.015650
ADDUCT = {"[M+H]+": 1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158}
AMIDATION_SITE = re.compile(r"G[KR][KR]")


def monoisotopic(fragment: str, ptms: str) -> float:
    mass = sum(RESIDUE[a] for a in fragment) + WATER
    for ptm in filter(None, (p.strip() for p in ptms.split(";"))):
        if ptm == "amidated":
            mass += AMIDE
        elif ptm in PYRO:
            mass += PYRO[ptm]
        elif ptm.endswith("disulfide"):
            mass += int(ptm.split()[0]) * DISULFIDE
        else:
            raise ValueError(f"unknown PTM {ptm!r}")
    return mass


def followed_by_amidation_site(fragment: str, precursor: str) -> bool:
    starts = (m.start() for m in re.finditer(f"(?={fragment})", precursor))
    ends = [s + len(fragment) for s in starts]
    return bool(ends) and all(AMIDATION_SITE.match(precursor, e) for e in ends)


def main():
    t = pd.read_csv(OLD, sep="\t", dtype={"PTMs": str}, keep_default_na=False)
    precursor = pd.read_csv(PRECURSORS, sep="\t").set_index("gene_id")[
        "mature_sequence"
    ]
    old_amidated = t["PTMs"].str.contains("amidated")
    newly = [
        not a and followed_by_amidation_site(f, precursor[g])
        for a, f, g in zip(old_amidated, t["fragment"], t["gene_id"], strict=True)
    ]
    t.loc[newly, "PTMs"] = [
        f"{p}; amidated" if p else "amidated" for p in t.loc[newly, "PTMs"]
    ]
    mono = pd.Series(
        [monoisotopic(f, p) for f, p in zip(t["fragment"], t["PTMs"], strict=True)],
        index=t.index,
    )
    # The table's neutral masses were right wherever no amide is involved.
    untouched = ~t["PTMs"].str.contains("amidated")
    worst = (mono - t["monoisotopic_mass"].astype(float))[untouched].abs().max()
    assert worst < 5e-4, worst
    t["monoisotopic_mass"] = mono.round(4)
    for col, shift in ADDUCT.items():
        t[col] = (mono + shift).round(4)
    t.to_csv(OUT, sep="\t", index=False, lineterminator="\n")
    print(
        f"wrote {OUT.relative_to(REPO)}: {len(t)} rows; amidated before "
        f"{int(old_amidated.sum())}, added {int(sum(newly))}"
    )


if __name__ == "__main__":
    main()

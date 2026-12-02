"""What the exported MALDI imzML files record about the acquisition.

Streams the XML of the two SCiLS exports (site key ``maldi_raw``,
``Princeton_imzmls/princeton_<run>.imzML``) and counts, per brain: the spectra,
the scan-polarity tags (MS:1000129 negative scan, MS:1000130 positive scan),
the lowest and highest observed m/z over all spectra (MS:1000528, MS:1000527),
the pixel size, and the lines that mention MALDI-2 or ion mobility. The Methods
quote the m/z span from this table (numbers registry, ``_maldi_header``).

Writes results/handoff/audit_counts/maldi_imzml_header_summary.csv.

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/neuropeptides/maldi_imzml_header_summary.py
"""

import re

import pandas as pd

from bimp_st.paths import RESULTS
from bimp_st.site import get as site_path

RUNS = {"queen": "80524", "worker": "80642"}
OUT = RESULTS / "handoff" / "audit_counts" / "maldi_imzml_header_summary.csv"

PARAM = re.compile(rb'<cvParam[^>]*?accession="((?:MS|IMS):\d+)"[^>]*>')
VALUE = re.compile(rb'value="([^"]*)"')
NEGATIVE, POSITIVE = b"MS:1000129", b"MS:1000130"
LOWEST, HIGHEST = b"MS:1000528", b"MS:1000527"
PIXEL_X = b"IMS:1000046"
KEYWORDS = (b"maldi-2", b"maldi2", b"mobility")


def summarise(path):
    n = {NEGATIVE: 0, POSITIVE: 0, LOWEST: 0}
    lo, hi, pixel, keyword_lines = float("inf"), float("-inf"), None, 0
    with open(path, "rb") as f:
        for line in f:
            if any(k in line.lower() for k in KEYWORDS):
                keyword_lines += 1
            for m in PARAM.finditer(line):
                acc = m.group(1)
                if acc in (NEGATIVE, POSITIVE):
                    n[acc] += 1
                elif acc in (LOWEST, HIGHEST, PIXEL_X):
                    val = float(VALUE.search(m.group(0)).group(1))
                    if acc == LOWEST:
                        n[LOWEST] += 1
                        lo = min(lo, val)
                    elif acc == HIGHEST:
                        hi = max(hi, val)
                    else:
                        pixel = val
    return dict(
        n_spectra=n[LOWEST],
        n_negative_scan=n[NEGATIVE],
        n_positive_scan=n[POSITIVE],
        lowest_observed_mz=lo,
        highest_observed_mz=hi,
        pixel_size_um=pixel,
        lines_naming_maldi2_or_mobility=keyword_lines,
    )


def main():
    raw = site_path("maldi_raw") / "Princeton_imzmls"
    rows = []
    for brain, run in RUNS.items():
        f = raw / f"princeton_{run}.imzML"
        rows.append(dict(brain=brain, run=run, **summarise(f)))
        print(rows[-1], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

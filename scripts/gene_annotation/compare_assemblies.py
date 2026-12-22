#!/usr/bin/env python
"""Contiguity of BIMP_genome_v4 next to the earlier B. impatiens assemblies.

Ours is measured from the FASTA (its gaps are all 100 bp, so any gap rule
gives the same contigs). The earlier assemblies are quoted from NCBI's own
assembly reports, saved as ncbi_<accession>.json in results/handoff/genome_stats:

    curl https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/<acc>/dataset_report

Their completeness comes from BUSCO 6.1.0 (genome mode, hymenoptera_odb12, the
run_genome_busco.sh command on each NCBI FASTA), short summaries saved as
busco_<name>.json in the same directory.

Writes results/handoff/genome_stats/assembly_compare.json.
"""

from __future__ import annotations

import gzip
import json
import re
import sys

from bimp_st import site
from bimp_st.paths import REPO

OUT = REPO / "results" / "handoff" / "genome_stats"
OLD = {"BIMP_3.0": "GCA_043295415.1", "BIMP_2.2": "GCF_000188095.3"}


def read_fasta(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    parts = []
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if parts:
                    yield "".join(parts)
                parts = []
            else:
                parts.append(line.strip().upper())
    yield "".join(parts)


def n50(lengths):
    total, running = sum(lengths), 0
    for length in sorted(lengths, reverse=True):
        running += length
        if running >= total / 2:
            return length


def measure(path):
    seqs = list(read_fasta(path))
    contigs = [len(c) for s in seqs for c in re.split("N+", s) if c]
    return {
        "sequences": len(seqs),
        "total_bp": sum(len(s) for s in seqs),
        "contigs": len(contigs),
        "contig_n50": n50(contigs),
        "gaps": len(contigs) - len(seqs),
    }


def from_report(accession):
    with open(OUT / f"ncbi_{accession}.json") as fh:
        report = json.load(fh)["reports"][0]
    assert report["accession"] == accession
    s = report["assembly_stats"]
    seqs, contigs = int(s["number_of_scaffolds"]), int(s["number_of_contigs"])
    return {
        "accession": accession,
        "sequences": seqs,
        "total_bp": int(s["total_sequence_length"]),
        "contigs": contigs,
        "contig_n50": int(s["contig_n50"]),
        "gaps": contigs - seqs,
    }


def main(fasta):
    result = {"BIMP_v4": measure(fasta)}
    for name, acc in OLD.items():
        with open(OUT / f"busco_{name}.json") as fh:
            busco = json.load(fh)["results"]
        result[name] = from_report(acc)
        result[name]["busco_complete_pct"] = busco["Complete percentage"]
    with open(OUT / "assembly_compare.json", "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    default = site.get("genome_dir") / "genome" / "BIMP_genome_v4.fasta"
    main(sys.argv[1] if len(sys.argv) > 1 else default)

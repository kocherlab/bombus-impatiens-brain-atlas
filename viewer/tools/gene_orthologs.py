"""Genome-wide Drosophila orthologs + search names for every BIMP_v4.3 gene.

Writes data/panel/bimp_v43_gene_names.csv, which export_data.py (via gene_names.py)
folds into the web atlas manifest so genes are findable by bee name, fly ortholog
symbol, fly synonyms and common names (mblk-1, Met/gce, ...).

Same method as scripts/gene_annotation/panel_orthologs.py, extended from the 100 panel
genes to the whole OGS, and keyed directly on BIMP_v4.3 proteins rather than the NCBI
BIMP_2.2 LOC proteome:

  * B. impatiens: BIMP_OGS_v4.3 CDS translated with gffread from the reference GTF +
    genome (the Cell Ranger reference, <genome_dir>/genome/, site key genome_dir).
    Internal stops -> X.
  * D. melanogaster: UniProt proteome UP000000803, headers ACC|FBgn|GeneID (the
    handoff cache's dmel.fa), plus a UniProt TSV with gene_primary, gene_synonym,
    protein_name, xref_flybase, reviewed for names.
  * DIAMOND v2.2.8 blastp --sensitive -e 1e-5 -k 25, both directions.

Per bee gene (best over isoform pairs, by bitscore):
  rbh                      forward best fly gene's reverse best is this gene
  rbh_one_to_many          rbh, and further fly genes' reverse best is also this gene
                           (e.g. Met + gce for the single bee Met)
  best_hit_not_reciprocal  NOT an ortholog call; recorded, not used for aliases
  none                     no hit at e <= 1e-10
confidence: high (>= 40% id over >= 50% of the bee protein), moderate (>= 30% coverage),
"domain only" (< 30%: a short conserved domain, e.g. Mblk-1/E93's 69-aa Pipsqueak motif
at 91% id; DIAMOND reports one HSP per pair, so coverage is a lower bound).

Rebuild (inputs live outside the repo; see data/panel/README_gene_names.md):
  diamond blastp -q bimp.fa -d dmel -o fwd.tsv --sensitive -e 1e-5 -k 25 \
      --outfmt 6 qseqid sseqid pident length qlen slen evalue bitscore qcovhsp scovhsp
  diamond blastp -q dmel.fa -d bimp -o rev.tsv  (same options)
  python3 viewer/tools/gene_orthologs.py --gtf BIMP_OGS_v4.3.gtf \
      --lookup BIMP_lookup.csv --fwd fwd.tsv --rev rev.tsv --dmel-fa dmel.fa \
      --dmel-names dmel_pn.tsv
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data/panel/bimp_v43_gene_names.csv"
EMAX = 1e-10
MIN_COV = 30.0
NEAR_TIE = 0.9
MAX_SYN = 8

# Names people search by that neither the bee annotation nor fly orthology supplies.
# Keyed by v4.3 id; "common" is |-separated. "symbol"/"desc" override the bee annotation
# (which is kept as an alias).
CURATED = {
    # NCBI calls this "circadian locomoter output cycles protein kaput", but it is the
    # reciprocal best hit of fly gce (268 bits, 41% id) and Met's own best bee hit
    # (207 bits); fly Clk's reciprocal partner is 002563 (488 bits, 43% id). The bee
    # has the single pre-duplication Met/gce gene: the JH receptor.
    "BIMP_v4.3_002131": dict(
        symbol="Met",
        desc="Methoprene-tolerant, the juvenile hormone receptor (fly Met/gce "
        "ortholog; "
        "NCBI mislabels it circadian locomoter output cycles protein kaput)",
        common="Met|gce|Met/gce|JH receptor|juvenile hormone receptor|"
        "methoprene-tolerant|germ cell-expressed|kaput",
    ),
    "BIMP_v4.3_002563": dict(symbol="Clk", common="CLOCK"),
    # honeybee Mblk-1 (mushroom body large-type Kenyon cell-specific protein 1) is E93
    "BIMP_v4.3_008845": dict(
        symbol="Mblk-1",
        common="mblk-1|mblk1|Mblk|E93|Eip93F|"
        "mushroom body large-type Kenyon cell-specific protein 1",
    ),
    "BIMP_v4.3_005433": dict(
        common="Kr-h1|Krh1|krueppel homolog 1|kruppel homolog 1|Krüppel homolog 1"
    ),
    "BIMP_v4.3_005319": dict(symbol="Jhamt", common="Jhamt|JH acid methyltransferase"),
    "BIMP_v4.3_002440": dict(symbol="Jhe", common="Jhe|juvenile hormone esterase"),
    "BIMP_v4.3_003656": dict(symbol="Jhe", common="Jhe|juvenile hormone esterase"),
    "BIMP_v4.3_009948": dict(symbol="Jhe", common="Jhe|juvenile hormone esterase"),
    # RBH is fly Jheh2; Jheh1 and Jheh3 (a fly tandem triplication) are co-orthologs
    "BIMP_v4.3_002733": dict(
        symbol="Jheh",
        common="Jheh|Jheh1|Jheh2|Jheh3|juvenile hormone epoxide hydrolase",
    ),
    "BIMP_v4.3_002958": dict(common="InR|InR1|insulin receptor"),
    "BIMP_v4.3_001273": dict(common="InR|InR2|insulin receptor"),
    "BIMP_v4.3_002771": dict(common="Jhbp|takeout|to|JH binding protein"),
    "BIMP_v4.3_002610": dict(common="Jhbp|takeout|to|JH binding protein"),
    "BIMP_v4.3_000471": dict(symbol="Ats", common="Ats|AT|allatotropin"),
    "BIMP_v4.3_009248": dict(
        symbol="AstA", common="AstA|Ast-A|Ast|allatostatin A|allatostatin"
    ),
    "BIMP_v4.3_009257": dict(common="Tk|tachykinin|tachykinins"),
    "BIMP_v4.3_005730": dict(common="sNPF|short neuropeptide F"),
    "BIMP_v4.3_007673": dict(common="Hr38|hormone receptor 38"),
    # Vitellogenin: four BIMP_v4.3 genes carry a vitellogenin
    # annotation, three described as vitellogenin and 001668 as vitellogenin-4.
    # 005500 (Vgn) is the 1:1 ortholog of Apis mellifera Vgn (GeneID 406088) and is
    # not on the Xenium panel; 001050 (Vg-like) and 001051 are short paralogs keeping
    # only the N-terminal lipid-binding domain. The panel targets Vg-like and 001668.
    "BIMP_v4.3_005500": dict(
        symbol="Vgn",
        desc="Vitellogenin, 1:1 ortholog of Apis mellifera Vgn; not on the panel",
        common="Vgn|Vg|vitellogenin",
    ),
    "BIMP_v4.3_001050": dict(
        symbol="Vg-like",
        desc="Vitellogenin-like: short paralog of Vgn (N-terminal lipid-binding domain "
        "only); on the Xenium panel",
        common="Vg-like|Vg|vitellogenin|vitellogenin-like",
    ),
    "BIMP_v4.3_001051": dict(
        desc="Short vitellogenin paralog (N-terminal lipid-binding domain only); "
        "not on the Xenium panel",
        common="Vg|vitellogenin",
    ),
    # the fly hit (cv-d, 28% identity) is weak; labelled vitellogenin-4 here
    "BIMP_v4.3_001668": dict(
        symbol="vitellogenin-4",
        desc="Vitellogenin-4; on the Xenium panel",
        common="vitellogenin-4|Vg|vitellogenin",
    ),
    "BIMP_v4.3_010935": dict(
        symbol="Vgr", common="Vgr|yl|yolkless|vitellogenin receptor"
    ),
    # Methyl farnesoate epoxidase, the last step of JH III synthesis; short name
    # "mfe". Best bee P450 hit to cockroach CYP15A1 (UniProt Q6R7M4: 47.8% identity
    # over the aligned region, 81% coverage) and 86.7% identical to Apis mellifera
    # NP_001314895.1 "methyl farnesoate epoxidase". Flies have no CYP15, so the fly
    # best hit (Cyp303a1) is not an ortholog call. NOT Mfe2 (BIMP_v4.3_003127,
    # peroxisomal multifunctional enzyme type 2), an unrelated gene.
    "BIMP_v4.3_000654": dict(
        symbol="mfe",
        desc="Methyl farnesoate epoxidase (CYP15A1 family), the last step of "
        "juvenile hormone III synthesis",
        common="mfe|Mfe|Cyp15a1|CYP15A1|methyl farnesoate epoxidase|JH epoxidase",
    ),
    # Panel names for genes whose bee and fly labels differ: 004045 is the panel's
    # acetylcholinesterase (the reciprocal best hit of fly Ace is 010173, AChE-2, a
    # different gene); 009611 is "oct-beta1R (009611)"; 006835 is the panel's elongation
    # factor 1-alpha.
    "BIMP_v4.3_004045": dict(
        symbol="AChE",
        desc="Acetylcholinesterase (the panel's AChE); fly Ace's reciprocal best hit "
        "is BIMP_v4.3_010173 (AChE-2)",
        common="AChE|Ace|acetylcholinesterase",
    ),
    "BIMP_v4.3_009611": dict(
        symbol="oct-β1R", common="oct-β1R|Octbeta1R|octopamine receptor beta-1R"
    ),
    "BIMP_v4.3_006835": dict(
        symbol="eEF-1α", common="eEF-1α|eEF1alpha|elongation factor 1-alpha"
    ),
    # panel "syntaxin" = fly Syx1A's reciprocal best hit (77.7% id); 004590, the other
    # gene the bee annotation calls syntaxin-1A, is not (it is the weaker hit)
    "BIMP_v4.3_003375": dict(
        symbol="syntaxin 1A", common="syntaxin 1A|syntaxin-1A|Syx1A"
    ),
    # 004590 is also annotated syntaxin-1A but is a 129-aa fragment and the weaker
    # fly Syx1A hit (30.9% identity, best hit not reciprocal): not the panel's gene
    "BIMP_v4.3_004590": dict(
        symbol="syntaxin 1A-like",
        desc="Short syntaxin-1A annotation (129 aa); the panel's syntaxin 1A is "
        "BIMP_v4.3_003375",
        common="syntaxin-1A-like",
    ),
    "BIMP_v4.3_009153": dict(common="apolpp|apolipophorin|apolipophorins"),
    # the panel gene NCBI calls "heat shock protein 83" and the panel calls HSP90
    # (src/bimp_st/genes.py); 001975, also fly Hsp83's reciprocal best hit, is a
    # separate gene and keeps its own Hsp83 label
    "BIMP_v4.3_004137": dict(
        common="Hsp90|HSP90|Hsp83|heat shock protein 90|heat shock protein 83"
    ),
}

_JUNK = re.compile(
    r"^(CG\d|CR\d|FBgn|anon|l\(|BcDNA|EG:|Dmel|lincRNA|GH\d|EP\d|BG:|DS\d|DmelCG)", re.I
)


def clean_syns(raw: str, primary: str) -> list[str]:
    out, seen = [], {primary.lower()}
    for s in raw.split():
        if len(s) < 2 or len(s) > 12 or _JUNK.match(s) or any(c in s for c in ":\\/;"):
            continue
        if re.fullmatch(r"[A-Za-z]?\d+[A-Za-z]?", s) or re.fullmatch(r"Dm[A-Z].*", s):
            continue
        if s.lower() in seen:
            continue
        seen.add(s.lower())
        out.append(s)
        if len(out) >= MAX_SYN:
            break
    return out


def protein_name(pn: str) -> str:
    s = re.sub(r"\s*\(.*$", "", pn)  # first clause only
    s = re.sub(r",?\s*isoform\b.*$", "", s)
    return s.strip()


def strip_isoform(s: str) -> str:
    return re.sub(r"\s*isoform\s+[\w-]+$", "", s).strip()


def load_dmel(names_tsv, dmel_fa):
    """FBgn -> (symbol, protein name, [synonyms]), preferring reviewed entries.

    Joined on the UniProt accession in dmel.fa's ACC|FBgn headers, not on UniProt's own
    FlyBase xref: some FBgns in the cached proteome have since been merged or lack the
    xref (e.g. Jheh1, A1ZBF2), and keying on the xref silently drops their names."""
    acc_fb = {}
    for line in open(dmel_fa):
        if line[0] == ">":
            acc, fb = line[1:].split("|")[:2]
            acc_fb[acc] = fb
    best = {}
    for r in csv.DictReader(open(names_tsv), delimiter="\t"):
        fb = acc_fb.get(r["Entry"])
        sym = r["Gene Names (primary)"].strip().replace("Dmel\\", "")
        if not fb or not sym:
            continue
        rank = r["Reviewed"] == "reviewed"
        if fb in best and best[fb][0] >= rank:
            continue
        best[fb] = (
            rank,
            sym,
            protein_name(r["Protein names"]),
            clean_syns(r["Gene Names (synonym)"], sym),
        )
    return {fb: v[1:] for fb, v in best.items()}


def gene_hits(path, qgene, sgene):
    """query gene -> subject gene -> best pair stats (bits, pident, qcov, evalue)."""
    hits = defaultdict(dict)
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        q, s = qgene(f[0]), sgene(f[1])
        bits, ev = float(f[7]), float(f[6])
        if bits > hits[q].get(s, (0.0,))[0]:
            hits[q][s] = (bits, float(f[2]), float(f[8]), ev)
    return hits


def main():
    ap = argparse.ArgumentParser()
    for a in ("gtf", "lookup", "fwd", "rev", "dmel_names", "dmel_fa"):
        ap.add_argument("--" + a.replace("_", "-"), required=True, type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    bee = {}
    for r in csv.DictReader(open(a.lookup), delimiter="\t"):
        bee[r["gene_id"]] = dict(
            symbol=r["gene"].strip(),
            desc=r["description"].strip().strip('"'),
            biotype=r["gene_biotype"],
        )
    for line in open(a.gtf):  # GTF product where the lookup has no description
        f = line.split("\t")
        if len(f) == 9 and f[2] in ("CDS", "transcript"):  # transcript: lncRNA products
            gid = re.search(r'gene_id "([^"]+)"', f[8]).group(1)
            m = re.search(r'product "([^"]+)"', f[8])
            bt = re.search(r'transcript_biotype "([^"]+)"', f[8])
            b = bee.setdefault(gid, dict(symbol="", desc="", biotype=""))
            b["biotype"] = b["biotype"] or (
                "protein_coding" if f[2] == "CDS" else bt.group(1) if bt else ""
            )
            if m and not b["desc"]:
                b["desc"] = strip_isoform(
                    re.sub(r", transcript variant \w+$", "", m.group(1))
                )
    dmel = load_dmel(a.dmel_names, a.dmel_fa)
    fwd = gene_hits(a.fwd, lambda x: x.split("|")[1], lambda x: x.split("|")[1])
    rev = gene_hits(a.rev, lambda x: x.split("|")[1], lambda x: x.split("|")[1])

    def ok(h):
        return h[3] <= EMAX

    rev_best = {}
    for fb, hs in rev.items():
        good = {g: h for g, h in hs.items() if h[3] <= EMAX}
        if good:
            rev_best[fb] = max(good, key=lambda g: good[g][0])

    rows = []
    for gid in sorted(bee):
        b, cur = bee[gid], CURATED.get(gid, {})
        hs = {fb: h for fb, h in fwd.get(gid, {}).items() if ok(h)}
        method, fb, h, co, note = "none", "", None, [], ""
        if hs:
            ranked = sorted(hs, key=lambda x: -hs[x][0])
            fb, h = ranked[0], hs[ranked[0]]
            if rev_best.get(fb) == gid:
                co = [x for x in ranked[1:] if rev_best.get(x) == gid]
                method = "rbh_one_to_many" if co else "rbh"
            else:
                method = "best_hit_not_reciprocal"
                rb = rev_best.get(fb)
                note = f"fly gene's best bee hit is {rb}" if rb else ""
            if (
                len(ranked) > 1
                and hs[ranked[1]][0] >= NEAR_TIE * h[0]
                and ranked[1] not in co
            ):
                note = "; ".join(
                    x
                    for x in (
                        note,
                        f"near tie with {dmel.get(ranked[1], (ranked[1],))[0]}",
                    )
                    if x
                )
        orth = method.startswith("rbh")
        if orth:
            conf = (
                "high"
                if h[1] >= 40 and h[2] >= 50
                else "moderate"
                if h[2] >= MIN_COV
                else "domain only"
            )
        else:
            conf = "low" if h else ""
        sym_d, pname, syns = dmel.get(fb, ("", "", []))
        co_syms = [dmel.get(x, (x,))[0] for x in co]

        aliases = []
        if orth:
            aliases += [sym_d] + co_syms + syns + [pname] + [fb] + co
            for x in co:
                aliases += dmel.get(x, ("", "", []))[2] + [dmel.get(x, ("", "", []))[1]]
        common = cur.get("common", "")
        if b["symbol"]:
            aliases.append(b["symbol"])
        if (
            cur.get("symbol")
            and b["desc"]
            and not b["desc"].lower().startswith("uncharacterized")
        ):
            aliases.append(b["desc"])  # the overridden annotation stays searchable
        seen, al = set(), []
        for x in aliases:
            if x and x.lower() not in seen:
                seen.add(x.lower())
                al.append(x)
        rows.append(
            {
                "bimp_id": gid,
                "bee_symbol": b["symbol"],
                "bee_desc": b["desc"],
                "biotype": b["biotype"],
                "symbol": cur.get("symbol", ""),
                "desc": cur.get("desc", ""),
                "dmel_symbol": sym_d if fb else "",
                "dmel_fbgn": fb,
                "dmel_name": pname,
                "dmel_coorthologs": ";".join(co_syms),
                "method": method,
                "confidence": conf,
                "pident": f"{h[1]:.1f}" if h else "",
                "qcov": f"{h[2]:.1f}" if h else "",
                "evalue": f"{h[3]:.1e}" if h else "",
                "bitscore": f"{h[0]:.0f}" if h else "",
                "note": note,
                "common_names": common,
                "aliases": "|".join(al),
            }
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter

    c = Counter(r["method"] for r in rows if r["biotype"] == "protein_coding")
    print(f"wrote {a.out} ({len(rows)} genes); protein-coding methods: {dict(c)}")


if __name__ == "__main__":
    main()

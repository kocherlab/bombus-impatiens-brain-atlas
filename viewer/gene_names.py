"""Bee names, fly orthologs and search aliases for the atlas's gene list.

Reads data/panel/bimp_v43_gene_names.csv (built by tools/gene_orthologs.py) and fills
each manifest gene's `symbol`, `desc`, `aliases` (search text only) and `fly` (the fly
ortholog symbol(s), when there is a reciprocal-best-hit call). export_data.py calls
annotate() on every export; run this file directly to patch an already-exported
pages/data/manifest.json (and its inferred_meta.json sidecar) in place:

    python3 viewer/gene_names.py [pages/data]
    python3 viewer/gene_names.py --check Met gce mblk-1 ...   # resolve a gene list

Labels: a curated name wins (BIMP_v4.3_002131 is Met/gce, which NCBI labels CLOCK).
Otherwise measured (panel) genes keep the export's label and description, which the
figure scripts share. Inferred genes, which the export leaves unnamed, take the bee
annotation's symbol, else the reciprocal-best-hit fly symbol, else the shortened bee
description; a gene the bee annotation leaves unnamed says it is labelled by its fly
ortholog.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "data/panel/bimp_v43_gene_names.csv"
_JUNK_SYM = re.compile(r"^(BcDNA|anon|l\(|EG:)")  # fly symbols too opaque for a label
_UNNAMED = re.compile(r"^(uncharacterized|putative uncharacterized|hypothetical)", re.I)


def _short(s: str) -> str:
    s = re.sub(r"\s*isoform\s+[\w-]+$", "", s)
    s = re.sub(r"\s*[_,]\s*$", "", s).strip()
    return s[:25].rstrip() + "…" if len(s) > 26 else s


def load(path: Path = CSV) -> dict:
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {r["bimp_id"].lower(): r for r in csv.DictReader(fh)}


_MT = {
    "nd": "NADH dehydrogenase subunit ",
    "cox": "cytochrome c oxidase subunit ",
    "atp": "ATP synthase subunit ",
    "cytb": "cytochrome b",
    "rrns": "12S ribosomal RNA",
    "rrnl": "16S ribosomal RNA",
}


def _mito(g: dict) -> None:
    """Mitochondrial genome genes (mt-nd3, mt-trna-met2, ...): the OGS has no
    product."""
    part = g["id"].lower()[3:]
    if part.startswith("trna-"):
        aa = part[5:].capitalize()
        g["symbol"], g["desc"] = f"mt-tRNA-{aa}", f"mitochondrial tRNA-{aa}"
        return
    m = re.match(r"(nd|cox|atp|cytb|rrns|rrnl)(\w*)$", part)
    if m:
        g["symbol"] = "mt-" + part.upper()
        g["desc"] = "mitochondrial " + _MT[m.group(1)] + m.group(2).upper()
        g["aliases"] = ["mt:" + part.upper(), "mitochondrial"]


def annotate(genes: list[dict], table: dict | None = None) -> list[dict]:
    """Fill symbol/desc/aliases/fly on manifest gene dicts, in place. Idempotent."""
    table = load() if table is None else table
    for g in genes:
        if g["id"].lower().startswith("mt-"):
            _mito(g)
            continue
        r = table.get(g["id"].lower())
        if not r:
            continue
        orth = r["method"].startswith("rbh")
        fly = (
            "/".join(
                x for x in [r["dmel_symbol"]] + r["dmel_coorthologs"].split(";") if x
            )
            if orth
            else ""
        )
        bee_desc = (
            r["bee_desc"] if r["bee_desc"] and not _UNNAMED.match(r["bee_desc"]) else ""
        )
        fly_label = (
            r["dmel_symbol"] if orth and not _JUNK_SYM.match(r["dmel_symbol"]) else ""
        )
        # closest fly gene when it is not an ortholog call: said in the description only
        near = (
            f"closest fly gene {r['dmel_symbol']} (not "
            f"reciprocal, {float(r['pident']):.0f}% identity)"
            if r["method"] == "best_hit_not_reciprocal" and r["dmel_symbol"]
            else ""
        )
        if r["symbol"]:
            g["symbol"] = r["symbol"]
        elif g.get("kind") == "inferred" and not g.get("symbol"):
            # last resorts are what the annotation says it is ("uncharacterized lncRNA",
            # "pseudogene"), so no row is a bare id; the id is shown beneath every name
            g["symbol"] = (
                r["bee_symbol"]
                or fly_label
                or (_short(bee_desc) if bee_desc else "")
                or _short(r["bee_desc"])
                or r["biotype"].replace("_", " ")
            ) or None
        if r["desc"]:
            g["desc"] = r["desc"]
        elif g.get("kind") == "inferred" and not g.get("desc"):
            if bee_desc:
                g["desc"] = bee_desc
            elif orth:
                g["desc"] = f"unnamed in the bee annotation; fly ortholog {fly}" + (
                    f" ({r['dmel_name']})" if r["dmel_name"] else ""
                )
            else:
                g["desc"] = "; ".join(x for x in (r["bee_desc"], near) if x) or None
        al = [x for x in r["common_names"].split("|") + r["aliases"].split("|") if x]
        seen = {(g.get("symbol") or "").lower()}
        g["aliases"] = [x for x in al if not (x.lower() in seen or seen.add(x.lower()))]
        if fly:
            g["fly"] = fly
        else:
            g.pop("fly", None)
    return genes


def patch(data_dir: Path) -> None:
    table = load()
    assert table, f"no gene-name table at {CSV}"
    for name in ("manifest.json", "inferred_meta.json"):
        p = data_dir / name
        if not p.exists():
            continue
        obj = json.loads(p.read_text())
        genes = obj["genes"] if isinstance(obj, dict) else obj
        annotate(genes, table)
        p.write_text(json.dumps(obj))
        named = sum(1 for g in genes if g.get("symbol"))
        print(
            f"{p}: {len(genes)} genes, {named} named, "
            f"{sum(1 for g in genes if g.get('fly'))} with a fly "
            f"ortholog, {p.stat().st_size / 1e6:.2f} MB"
        )


# --- search: mirrors viewer/src/genesearch.js (tests/test_gene_search.py runs both)
_GREEK_ABC = "αβγδεζηθικλμνξοπρσςτυφχψω"
_LATIN = dict(zip(_GREEK_ABC, "abgdezetiklmnxoprsstufcpo", strict=True))
_WORDS = dict(
    zip(
        _GREEK_ABC,
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
        "omicron pi rho sigma sigma tau upsilon phi chi psi omega".split(),
        strict=True,
    )
)
_GREEK = re.compile("[α-ω]")


def _base(s) -> str:
    t = unicodedata.normalize("NFD", str(s or "").lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s)


def _spaced(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def fold(s) -> list[str]:
    """The two foldings of a string: Greek as Latin initials, Greek spelled out."""
    t = _base(s)
    return [
        _GREEK.sub(lambda m: _LATIN[m.group()], t),
        _GREEK.sub(lambda m: _WORDS[m.group()], t),
    ]


def query(raw: str) -> dict:
    a, b = fold(raw)
    return {"c": [_compact(a), _compact(b)], "s": [_spaced(a), _spaced(b)]}


def names_of(g: dict) -> list[str]:
    """What a gene is searched by, label first (as the viewer builds it)."""
    gid = g["id"]
    return [
        g.get("symbol") or gid.replace("bimp_v4.3_", "bimp·"),
        *g.get("aliases", []),
        *str(g.get("fly") or "").split("/"),
        gid,
        re.sub(r"^bimp_v[\d.]+_", "", gid, flags=re.I),
    ]


def hay_of(g: dict) -> str:
    """All the text a gene is searched in (names plus the description)."""
    nm = names_of(g)
    return " ".join(
        [nm[0], g.get("desc") or "", " ".join(g.get("aliases", [])), g.get("fly") or ""]
        + [g["id"], nm[-1]]
    )


def prepare(g: dict) -> dict:
    return {
        "nm": [[_compact(f) for f in fold(n)] for n in names_of(g)],
        "hs": [_spaced(f) for f in fold(hay_of(g))],
    }


def matches(p: dict, q: dict) -> bool:
    if not q["c"][0]:
        return True
    for f in (0, 1):
        if q["s"][f] and q["s"][f] in p["hs"][f]:
            return True
        if q["c"][f] and any(q["c"][f] in n[f] for n in p["nm"]):
            return True
    return False


def rank(p: dict, q: dict) -> int:
    """0 own label, 1 exact alias/fly/id, 2 name prefix, 3 word start, 4 substring."""
    best = 4
    for f in (0, 1):
        c = q["c"][f]
        if not c:
            continue
        if p["nm"][0][f] == c:
            r = 0
        elif any(n[f] == c for n in p["nm"]):
            r = 1
        elif any(n[f].startswith(c) for n in p["nm"]):
            r = 2
        elif (" " + q["s"][f]) in (" " + p["hs"][f]):
            r = 3
        else:
            r = 4
        best = min(best, r)
    return best


def search(
    genes: list[dict], text: str, prepared: list[dict] | None = None
) -> list[tuple[int, dict]]:
    """Genes matching `text`, best first, as the viewer's gene box orders them.
    `prepared` is [prepare(g) for g in genes], to reuse across queries."""
    q = query(text)
    out = []
    for i, g in enumerate(genes):
        p = prepared[i] if prepared else prepare(g)
        if matches(p, q):
            out.append((rank(p, q), len(names_of(g)[0]), i, g))
    out.sort(key=lambda x: x[:3])
    return [(r, g) for r, _, _, g in out]


def check(names: list[str]) -> int:
    """Print what the gene box finds for each name (best three, with rank); return
    the number of names that find nothing."""
    genes = annotate([{"id": k, "kind": "inferred"} for k in load()])
    miss = 0
    for n in names:
        hits = search(genes, n)
        miss += not hits
        top = "; ".join(
            f"[{r}] {g['id']} {g.get('symbol')} (fly {g.get('fly') or '-'})"
            for r, g in hits[:3]
        )
        more = f"; ... {len(hits)} hits" if len(hits) > 3 else ""
        print(f"{n:16s} " + ((top + more) or "NOT FOUND"))
    return miss


if __name__ == "__main__":
    # python3 gene_names.py [data_dir]          patch an exported manifest in place
    # python3 gene_names.py --check Met gce ... resolve names (e.g. a gene list) to
    # genes
    if sys.argv[1:2] == ["--check"]:
        sys.exit(check(sys.argv[2:]))
    patch(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "pages/data")

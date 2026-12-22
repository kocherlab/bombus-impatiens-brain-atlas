"""The 3D viewer's gene box: common gene names find the right gene first.

Genes are built as the exported manifest has them (panel genes carry the export's
symbol, the rest take the name table), then searched with viewer/gene_names.py, which
mirrors viewer/src/genesearch.js; a parity test runs the JS on the same genes."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "viewer"))
import gene_names as gn  # noqa: E402

from bimp_st.genes import GENE_SYMBOLS  # noqa: E402


def _short(s: str) -> str:
    s = re.sub(r"\s*isoform\s+[\w-]+$", "", s)
    s = re.sub(r"\s*[_,]\s*$", "", s).strip()
    return s[:25].rstrip() + "…" if len(s) > 26 else s


_PREP: dict = {}


def _search(genes, text):
    return gn.search(genes, text, _PREP[id(genes)])


@pytest.fixture(scope="module")
def genes():
    desc = {}
    with open(REPO / "data/panel/np31_to_v43_mapping.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            m = re.search(r"\[protein=(.*?)\]", r["description"])
            if m:
                desc[r["v43_id"].lower()] = m.group(1).strip()
    out = []
    for k in gn.load():
        if k in desc:
            out.append(
                {
                    "id": k,
                    "kind": "measured",
                    "symbol": GENE_SYMBOLS.get(k) or _short(desc[k]),
                    "desc": desc[k],
                }
            )
        else:
            out.append({"id": k, "kind": "inferred"})
    genes = gn.annotate(out)
    _PREP[id(genes)] = [gn.prepare(g) for g in genes]
    return genes


def top(genes, text, n=1):
    return [g["id"][-6:] for _, g in _search(genes, text)[:n]]


# common name (or spelling variant) -> the gene it must find first
FIRST = {
    "mfe": "000654",
    "Mfe": "000654",
    "CYP15A1": "000654",
    "methyl farnesoate epoxidase": "000654",
    "BIMP_v4.3_000654": "000654",
    "000654": "000654",
    "Mfe2": "003127",
    "Tk": "009257",
    "tachykinin": "009257",
    "sNPF": "005730",
    "short neuropeptide F": "005730",
    "Kr-h1": "005433",
    "krh1": "005433",
    "KR H1": "005433",
    "kr_h1": "005433",
    "Krüppel homolog 1": "005433",
    "kruppel homolog 1": "005433",
    "Vgn": "005500",
    "Vg-like": "001050",
    "vg like": "001050",
    "VgR": "010935",
    "yl": "010935",
    "Oamb": "009024",
    "AChE": "004045",
    "apolpp": "009153",
    "apolipophorin": "009153",
    "oct-β1R": "009611",
    "oct-b1R": "009611",
    "octbeta1R": "009611",
    "oct-β2R": "009307",
    "oct-b2R": "009307",
    "Octbeta2R": "009307",
    "oct-β3R-like": "009612",
    "Octalpha2R": "009005",
    "Octα2R": "009005",
    "eEF-1α": "006835",
    "eEF-1alpha": "006835",
    "syntaxin 1A": "003375",
    "syntaxin 1A-like": "004590",
    "vitellogenin-4": "001668",
    "Syx1A": "003375",
    "Hsp90": "004137",
    "HSP90": "004137",
    "Hsp83": "001975",
    "Met": "002131",
    "gce": "002131",
    "EcR": "009853",
    "usp": "003249",
    "Tai": "007006",
    "VGlut": "008776",
    "VAChT": "000756",
    "Wnt5": "003048",
    "spok": "006042",
    "shd": "008260",
    "sad": "004767",
    "Nmdar2": "003250",
    "Myc": "003941",
    "Jhbp3": "003175",
    "GAD1": "007290",
    "Crzr": "003963",
    "5-HT2A": "003007",
    "GlyRα1": "006191",
    "GlyRa1": "006191",
    "FTZ-F1β": "005257",
    "ERR1": "008309",
    "CaMKII": "005222",
}


@pytest.mark.parametrize("name,gid", sorted(FIRST.items()))
def test_manuscript_name_finds_its_gene_first(genes, name, gid):
    assert top(genes, name) == [gid]


def test_mfe_is_not_mfe2(genes):
    hits = _search(genes, "mfe")
    assert [g["id"][-6:] for _, g in hits[:2]] == ["000654", "003127"]
    assert [r for r, _ in hits[:2]] == [0, 2]  # own label, then a mere prefix
    by_id = {g["id"]: g for g in genes}
    assert by_id["bimp_v4.3_003127"]["symbol"] == "Mfe2"
    assert "multifunctional" in by_id["bimp_v4.3_003127"]["desc"].lower()
    assert by_id["bimp_v4.3_000654"]["symbol"] == "mfe"
    assert "juvenile hormone" in by_id["bimp_v4.3_000654"]["desc"]


def test_exact_symbol_beats_substring(genes):
    assert [r for r, _ in _search(genes, "Met")[:1]] == [0]
    assert top(genes, "Met") == ["002131"]  # not the many methyltransferases


def test_case_and_separators_are_equivalent(genes):
    base = [g["id"] for _, g in _search(genes, "Kr-h1")][:5]
    for v in ("kr-h1", "KR-H1", "krh1", "Kr h1", "KR H1", "kr_h1", "kr.h1"):
        assert [g["id"] for _, g in _search(genes, v)][:5] == base, v


def test_greek_and_latin_spellings_agree(genes):
    for v in ("oct-β2R", "oct-b2R", "octbeta2R", "Oct-Beta-2R", "OCT β2R"):
        assert top(genes, v) == ["009307"], v


def test_alias_lands_on_curated_gene(genes):
    assert top(genes, "JH receptor") == ["002131"]
    assert top(genes, "gce") == ["002131"]
    assert top(genes, "Cyp15a1") == ["000654"]


def test_unknown_name_finds_nothing(genes):
    assert _search(genes, "zzzqqq") == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_ranking_matches_python(genes, tmp_path):
    qs = [*FIRST, "mfe", "Met", "kr h1", "alpha", "octopamine receptor", "ace", "vg"]
    payload = {
        "genes": [{"names": gn.names_of(g), "hay": gn.hay_of(g)} for g in genes],
        "queries": qs,
    }
    f = tmp_path / "in.json"
    f.write_text(json.dumps(payload))
    js = (
        "const vm=require('vm');const c={module:{exports:{}}};vm.runInNewContext("
        "require('fs').readFileSync(process.argv[1],'utf8'),c);"
        "const GS=c.module.exports;const d=JSON.parse(require('fs').readFileSync("
        "process.argv[2],'utf8'));const P=d.genes.map(g=>GS.prepare(g.names,g.hay));"
        "const out={};for(const t of d.queries){const q=GS.query(t);const r=[];"
        "P.forEach((p,i)=>{if(GS.matches(p,q))r.push([i,GS.rank(p,q)])});out[t]=r}"
        "console.log(JSON.stringify(out))"
    )
    res = subprocess.run(
        ["node", "-e", js, str(REPO / "viewer/src/genesearch.js"), str(f)],
        capture_output=True,
        text=True,
        check=True,
    )
    got = json.loads(res.stdout)
    for t in qs:
        q = gn.query(t)
        want = [
            [i, gn.rank(p, q)]
            for i, p in enumerate(gn.prepare(g) for g in genes)
            if gn.matches(p, q)
        ]
        assert got[t] == want, t


def test_hsp83_reaches_the_panels_hsp90(genes):
    # 004137 is the panel's HSP90 (NCBI "heat shock protein 83"); 001975 is the
    # separate reciprocal-best-hit Hsp83. Each query lists its own gene first and the
    # other one second.
    assert top(genes, "Hsp83", 2) == ["001975", "004137"]
    assert top(genes, "HSP90", 1) == ["004137"]
    assert "004137" in top(genes, "heat shock protein 83", 5)

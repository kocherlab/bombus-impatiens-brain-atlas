#!/usr/bin/env python3
"""What a site build must keep from the deployed site: the gene entries and the tiles.

A gene file on the genes Worker is only valid with the ``hi`` scale of the
manifest entry that names it, and the Worker is not re-uploaded by a site
build. The inferred genes of the canonical mapping are served as
``genes/c<NNNN>.b4`` and the manifest says ``inferredMapping: canonical``; the
exporter's own names (``genes/i<NNNN>.b4``) are the files of the superseded
mapping, which the Worker still serves. A site built from a local
``pages/data`` therefore has to take its gene entries from the manifest that
is deployed, or it points back at the superseded files without any error.

    site_genes.py overlay <site>/data/manifest.json --from <deployed manifest.json>
        Replace the gene entries (file, scale, kind, order) with the deployed
        ones; names (symbol, desc, aliases, fly) stay as built. The two gene
        sets must be the same.
    site_genes.py relative-atlas <site>/data/histo/manifest.json
        Rewrite an absolute ``frame.atlas`` to its ``results/...`` part (the
        form tools/check_histology.py resolves under a checkout).
    site_genes.py check <site dir> [--deployed <deployed site dir>]
        Exit 1 unless the site keeps the canonical inferred genes, a remote
        gene host, the cell version its page was built for and no absolute
        path; with --deployed, also every gene entry and every section's
        tiles of the deployed site.

Standard library only. Used by deploy/gh-pages.sh, deploy/combine_site.py and
tests/test_viewer_site_genes.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

INFERRED_FILE = re.compile(r"genes/c\d{4}\.b4")
NAME_KEYS = ("symbol", "desc", "aliases", "fly")
ATLAS = re.compile(rb'("atlas":\s*")(/[^"]*)(")')
LITE_OF = re.compile(r'__BIMP_LITE_IDX__\s*=\s*\{[^}]*"of":"([^"]*)"')
ABSOLUTE = re.compile(r'"(/(?:[A-Za-z0-9._-]+/){2,}[^"]*)"')


def dump(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, separators=(",", ":")))


def overlay(site: dict, deployed: dict) -> dict:
    """``site`` with the gene entries of ``deployed`` (its order, files, scales
    and kinds) and its ``inferredMapping``; each gene keeps the names ``site``
    gives it. Raises when the two manifests do not list the same genes."""
    names = {g["id"]: g for g in site["genes"]}
    ids = [g["id"] for g in deployed["genes"]]
    if set(ids) != set(names) or len(ids) != len(site["genes"]):
        only_s = sorted(set(names) - set(ids))[:3]
        only_d = sorted(set(ids) - set(names))[:3]
        raise ValueError(
            f"gene sets differ: {len(names)} built, {len(ids)} deployed "
            f"(only built: {only_s}; only deployed: {only_d}); upload the new "
            "gene files and publish their manifest before building a site on them"
        )
    genes = []
    for d in deployed["genes"]:
        g = dict(d)
        for k in NAME_KEYS:
            if k in names[g["id"]]:
                g[k] = names[g["id"]][k]
            else:
                g.pop(k, None)
        genes.append(g)
    out = dict(site)
    out["genes"] = genes
    if "inferredMapping" in deployed:
        out["inferredMapping"] = deployed["inferredMapping"]
    else:
        out.pop("inferredMapping", None)
    return out


def relative_atlas(raw: bytes) -> bytes:
    """The histology manifest with an absolute ``frame.atlas`` cut to its
    ``results/...`` part (or its file name); other bytes untouched."""
    found = ATLAS.findall(raw)
    if not found:
        return raw
    if len(found) != 1:
        raise ValueError(f"{len(found)} absolute atlas paths, expected one")
    parts = found[0][1].decode().split("/")
    rel = "/".join(parts[parts.index("results") :]) if "results" in parts else parts[-1]
    return ATLAS.sub(lambda m: m.group(1) + rel.encode() + m.group(3), raw)


def gene_problems(m: dict) -> list[str]:
    out = []
    if m.get("inferredMapping") != "canonical":
        out.append(
            f"manifest inferredMapping is {m.get('inferredMapping')!r}, not 'canonical'"
        )
    inferred = [g for g in m["genes"] if g.get("kind") == "inferred"]
    bad = [g["file"] for g in inferred if not INFERRED_FILE.fullmatch(g["file"])]
    if bad:
        out.append(
            f"{len(bad)} of {len(inferred)} inferred genes are not genes/c<NNNN>.b4 "
            f"(first: {bad[0]}): these name the superseded mapping's files"
        )
    if not inferred:
        out.append("the manifest lists no inferred gene")
    if not str(m.get("genesBase", "")).startswith("https://"):
        out.append(f"genesBase is {m.get('genesBase')!r}, not the genes host")
    return out


def sections(h: dict) -> dict:
    return {
        (c, s["i"]): s for c, v in h.get("castes", {}).items() for s in v["sections"]
    }


def problems(site: Path, deployed: Path | None = None) -> list[str]:
    """Why ``site`` (a built site directory) must not be published; empty when
    it may. ``deployed`` is the site it would replace."""
    mp = site / "data" / "manifest.json"
    m = json.loads(mp.read_text())
    out = gene_problems(m)
    index = site / "index.html"
    if index.exists():
        of = LITE_OF.search(index.read_text())
        if of and of.group(1) != m.get("version"):
            out.append(
                f"index.html holds the lite index of version {of.group(1)!r}, the "
                f"manifest is {m.get('version')!r}: the 100,000-cell tier would lose "
                "its genes"
            )
    hp = site / "data" / "histo" / "manifest.json"
    for p in (mp, hp):
        if p.exists():
            hit = ABSOLUTE.search(p.read_text())
            if hit:
                out.append(
                    f"{p.relative_to(site)} holds an absolute path: {hit.group(1)}"
                )
    if deployed is None:
        return out
    d = json.loads((deployed / "data" / "manifest.json").read_text())
    keys = ("id", "file", "hi", "kind", "bits", "flat")
    if "inferredMapping" in d and gene_problems(d) == []:
        a = [[g.get(k) for k in keys] for g in m["genes"]]
        b = [[g.get(k) for k in keys] for g in d["genes"]]
        if a != b:
            n = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))  # noqa: B905
            out.append(
                f"{n} gene entries differ from the deployed manifest "
                "(file, scale or order)"
            )
    dh = deployed / "data" / "histo" / "manifest.json"
    if dh.exists():
        old = sections(json.loads(dh.read_text()))
        new = sections(json.loads(hp.read_text())) if hp.exists() else {}
        lost = [
            k
            for k, s in old.items()
            if s.get("tiles")
            and not (
                k in new
                and new[k].get("tiles")
                and set(s["tiles"].get("stains", []))
                <= set(new[k]["tiles"].get("stains", []))
                and str(new[k]["tiles"].get("path", "")).startswith("https://")
            )
        ]
        if lost:
            out.append(
                f"{len(lost)} of {len(old)} sections lose tiles the deployed site has "
                f"(first: {lost[0][0]} {lost[0][1]})"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overlay")
    o.add_argument("manifest", type=Path)
    o.add_argument("--from", dest="deployed", type=Path, required=True)
    r = sub.add_parser("relative-atlas")
    r.add_argument("manifest", type=Path)
    c = sub.add_parser("check")
    c.add_argument("site", type=Path)
    c.add_argument("--deployed", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "overlay":
        try:
            m = overlay(
                json.loads(a.manifest.read_text()), json.loads(a.deployed.read_text())
            )
        except ValueError as e:
            print(f"site_genes overlay: {e}", file=sys.stderr)
            return 1
        dump(m, a.manifest)
        n = sum(g.get("kind") == "inferred" for g in m["genes"])
        print(f"gene entries from {a.deployed}: {len(m['genes'])} genes, {n} inferred")
        return 0
    if a.cmd == "relative-atlas":
        raw = a.manifest.read_bytes()
        new = relative_atlas(raw)
        if new != raw:
            a.manifest.write_bytes(new)
        print("frame.atlas:", json.loads(new).get("frame", {}).get("atlas"))
        return 0
    bad = problems(a.site, a.deployed)
    for b in bad:
        print(f"site check FAIL: {b}", file=sys.stderr)
    if not bad:
        print(f"site check passed: {a.site}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Assemble a site candidate from a site that already exists, without a data rebuild.

    combine_site.py --site <site dir> --out <new dir>
        [--page <viewer/pages after build-pages.mjs>]
        [--genes <manifest.json naming the gene files the Worker serves>]
        [--inferred-meta <inferred_meta.json that goes with it>]

``--site`` is a complete site tree (a gh-pages checkout, or a candidate built
on one). It is copied to ``--out`` and then changed in at most four places:

* ``--page``: ``index.html`` and the hashed ``assets/atlas.<hash>.js`` come
  from a fresh page build. The build's ``base-hero.bin`` and ``base-lite.idx``
  must equal the site's, i.e. the page was built on the same cells.
* ``--genes``: the gene entries of ``data/manifest.json`` (file, scale, kind,
  order) and ``inferredMapping`` come from that manifest (site_genes.overlay).
  ``version`` is kept: it names the cells, and ``index.html`` holds the lite
  index of that version.
* ``--inferred-meta``: replaces ``data/inferred_meta.json``.
* ``data/histo/manifest.json``: an absolute ``frame.atlas`` is cut to its
  ``results/...`` part.

The result must pass ``site_genes.py check <out> --deployed <site>``: canonical
inferred genes, no absolute path, and no section loses tiles the input has.
Prints the files that differ from ``--site`` and writes ``<out>.md5`` (one line
per file, ``md5sum -c`` format) beside the candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_genes  # noqa: E402

ATLAS_JS = re.compile(r"assets/(atlas\.[0-9a-f]+\.js)")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def tree(root: Path) -> dict:
    return {
        str(p.relative_to(root)): md5(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def combine(
    site: Path,
    out: Path,
    page: Path | None = None,
    genes: Path | None = None,
    inferred_meta: Path | None = None,
) -> dict:
    """Build ``out``; returns {"changed": [...], "added": [...], "removed": [...]}."""
    if out.exists():
        raise SystemExit(f"{out} exists; remove it or name another --out")
    before = tree(site)
    shutil.copytree(site, out, symlinks=False)
    data = out / "data"

    if page is not None:
        for f in ("base-hero.bin", "base-lite.idx"):
            if (page / "data" / f).read_bytes() != (data / f).read_bytes():
                raise SystemExit(f"--page was built on other cells: data/{f} differs")
        raw = (page / "index.html").read_bytes()
        html = raw.decode()
        new_js = set(ATLAS_JS.findall(html))
        if len(new_js) != 1:
            raise SystemExit(f"index.html names {len(new_js)} atlas scripts")
        for old in (out / "assets").glob("atlas.*.js"):
            old.unlink()
        js = new_js.pop()
        shutil.copyfile(page / "assets" / js, out / "assets" / js)
        (out / "index.html").write_bytes(raw)

    mp = data / "manifest.json"
    if genes is not None:
        m = json.loads(mp.read_text())
        new = site_genes.overlay(m, json.loads(genes.read_text()))
        assert new["version"] == m["version"]
        site_genes.dump(new, mp)
    if inferred_meta is not None:
        shutil.copyfile(inferred_meta, data / "inferred_meta.json")
        meta = json.loads(inferred_meta.read_text())
        want = [
            g["file"]
            for g in json.loads(mp.read_text())["genes"]
            if g["kind"] == "inferred"
        ]
        if [g["file"] for g in meta["genes"]] != want:
            raise SystemExit(
                "--inferred-meta does not list the manifest's inferred files"
            )

    hp = data / "histo" / "manifest.json"
    if hp.exists():
        raw = hp.read_bytes()
        rel = site_genes.relative_atlas(raw)
        if rel != raw:
            hp.write_bytes(rel)

    bad = site_genes.problems(out, deployed=site)
    if bad:
        raise SystemExit("candidate fails the site check:\n  " + "\n  ".join(bad))
    after = tree(out)
    Path(str(out) + ".md5").write_text("".join(f"{h}  {f}\n" for f, h in after.items()))
    return {
        "changed": sorted(f for f in after if f in before and after[f] != before[f]),
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "files": len(after),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--page", type=Path, default=None)
    ap.add_argument("--genes", type=Path, default=None)
    ap.add_argument("--inferred-meta", type=Path, default=None)
    a = ap.parse_args(argv)
    d = combine(a.site, a.out, a.page, a.genes, a.inferred_meta)
    for k in ("changed", "added", "removed"):
        for f in d[k]:
            print(f"{k:8s} {f}")
    print(f"files: {d['files']}; md5 list: {a.out}.md5")
    return 0


if __name__ == "__main__":
    sys.exit(main())

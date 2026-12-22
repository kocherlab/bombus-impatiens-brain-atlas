#!/usr/bin/env python3
"""Merge per-stain native tile sets, check them, cut them into Worker-sized shards.

Each stain's native tiles are exported on their own
(``histology_slurm/05_tiles_native.sbatch`` with ``STAIN=<key>``), into a folder
that holds ``tiles.json`` and ``{caste}/{ii}/{key}/{l}/{tx}_{ty}.webp``. A
Cloudflare Worker holds at most 20,000 static files, and four stains at native
resolution are ~164,000, so the set is cut into shards: whole sections, the SAME
cut for every stain, one shard folder (= one Worker) per stain and cut::

    <out>/<key>-<n>/{caste}/{ii}/{key}/{l}/{tx}_{ty}.webp    (hard links)
    <out>/<key>-<n>/_headers, .assetsignore    (CORS; keeps wrangler's files out)

so one section path covers every stain (the viewer fills ``{key}`` in everywhere,
the host included)::

    https://bimp-st-tiles-all-{key}-<n>.kocherlab.workers.dev/{caste}/{ii}/...

    python3 viewer/tools/shard_stain_tiles.py --tiles dapi=<dir> \\
        --tiles boundary=<dir> --tiles rna18s=<dir> --tiles smavim=<dir> \\
        --out <shards dir> \\
        [--manifest <data>/histo/manifest.json --manifest-out <file>] [--dry-run]

``--tiles key=dir`` may be given per brain: ``key:queen=dir``, ``key:worker=dir``.

Checks (exit status 1 on any): every stain has the same levels and ``have`` masks
as the first one for every section; every tile the index names exists and is not
empty; no tile file is left out of the index. Writes ``<out>/shards.json`` (files,
bytes and sections per shard) and ``<out>/checks.tsv`` (the first and last tile of
every shard, for the upload checks). With ``--manifest``, each section's ``tiles``
there becomes ``{stains, levels, path}`` and the result is written to
``--manifest-out`` (default: in place); the section levels must equal the
manifest's own. ``--dry-run`` checks and prints the plan, and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--tiles", action="append", required=True, metavar="KEY[:CASTE]=DIR")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument(
    "--max-files", type=int, default=19000, help="per shard (Cloudflare: 20,000)"
)
ap.add_argument(
    "--host", default="https://bimp-st-tiles-all-{key}-%d.kocherlab.workers.dev/"
)
ap.add_argument("--manifest", type=Path, default=None)
ap.add_argument("--manifest-out", type=Path, default=None)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

TPL = "{caste}/{ii}/{key}/{l}/{tx}_{ty}.webp"
CASTES = ("queen", "worker")
src, stains = {}, []
for spec in a.tiles:
    left, d = spec.split("=", 1)
    key, _, caste = left.partition(":")
    if key not in stains:
        stains.append(key)
    for c in [caste] if caste else CASTES:
        src[(key, c)] = Path(d)
index = {kc: json.loads((p / "tiles.json").read_text()) for kc, p in src.items()}
problems = []


def tiles_of(caste, i, levels, key):
    for lv in levels:
        for j, ch in enumerate(lv["have"]):
            if ch == "1":
                yield (
                    f"{caste}/{int(i):02d}/{key}/{lv['l']}/"
                    f"{j % lv['nx']}_{j // lv['nx']}.webp"
                )


# ---- one index: every stain must give the first stain's levels for every section
sections = {}
for c in CASTES:
    ref = index[(stains[0], c)]["sections"][c]
    sections[c] = {}
    for i in sorted(ref, key=int):
        for k in stains:
            t = index[(k, c)]
            if (t["tiles"]["tile"], t["tiles"].get("overlap", 0)) != (512, 1):
                problems.append(f"{k} {c}: not 512 px tiles with 1 px overlap")
            e = t["sections"][c].get(i)
            if e is None:
                problems.append(f"{k} {c} {i}: no entry in tiles.json")
            elif k not in e["stains"] or e["levels"] != ref[i]["levels"]:
                problems.append(
                    f"{k} {c} {i}: stains or levels differ from {stains[0]}"
                )
        sections[c][i] = ref[i]["levels"]

# ---- every tile named exists and holds data; nothing on disk is left out
count, nbytes = {}, {}
for k in stains:
    for c in CASTES:
        root = src[(k, c)]
        exp = {f for i, lv in sections[c].items() for f in tiles_of(c, i, lv, k)}
        got = {p.relative_to(root).as_posix() for p in (root / c).rglob("*.webp")}
        if exp - got:
            problems.append(
                f"{k} {c}: {len(exp - got)} missing: {sorted(exp - got)[:3]}"
            )
        if got - exp:
            problems.append(
                f"{k} {c}: {len(got - exp)} unlisted: {sorted(got - exp)[:3]}"
            )
        for f in exp & got:
            s = (root / f).stat().st_size
            if s < 30:
                problems.append(f"{k} {f}: {s} bytes")
            nbytes[k] = nbytes.get(k, 0) + s
        count[k] = count.get(k, 0) + len(exp & got)

# ---- the cut: whole sections, queen then worker, the same for every stain
cut, cur, n = [], [], 0
for c in CASTES:
    for i, lv in sections[c].items():
        m = sum(x["have"].count("1") for x in lv)
        if cur and n + m > a.max_files:
            cut.append(cur)
            cur, n = [], 0
        cur.append((c, i, lv, m))
        n += m
cut.append(cur)
plan = {}
for sn, shard in enumerate(cut, 1):
    for k in stains:
        plan[f"{k}-{sn}"] = dict(
            files=sum(x[3] for x in shard),
            sections=f"{shard[0][0]} {shard[0][1]} .. {shard[-1][0]} {shard[-1][1]}",
            n_sections=len(shard),
        )
        print(f"{k}-{sn}: {plan[f'{k}-{sn}']}")
print(
    f"{len(stains)} stains, {len(cut)} cut(s), {len(plan)} shards; files "
    f"{count} ({sum(count.values()):,}); MB "
    f"{ {k: round(v / 1e6) for k, v in nbytes.items()} }"
)
for p in problems:
    print("PROBLEM", p)
if a.dry_run or problems:
    sys.exit(1 if problems else 0)

if a.out.exists():
    shutil.rmtree(a.out)
checks = []
for sn, shard in enumerate(cut, 1):
    for k in stains:
        d0, size, files = a.out / f"{k}-{sn}", 0, []
        for c, i, lv, _ in shard:
            for f in tiles_of(c, i, lv, k):
                s, d = src[(k, c)] / f, d0 / f
                d.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(s, d)
                except OSError:
                    shutil.copy2(s, d)
                size += d.stat().st_size
                files.append(f)
        (d0 / "_headers").write_text(
            "/*\n  Access-Control-Allow-Origin: *\n"
            "  Cache-Control: public, max-age=604800\n"
        )
        (d0 / ".assetsignore").write_text(".wrangler\n.assetsignore\n")
        plan[f"{k}-{sn}"]["mb"] = round(size / 1e6, 1)
        files.sort()
        checks += [f"{k}-{sn}\t{files[0]}", f"{k}-{sn}\t{files[-1]}"]
(a.out / "shards.json").write_text(json.dumps(plan, indent=1))
(a.out / "checks.tsv").write_text("\n".join(checks) + "\n")

if a.manifest:
    man = json.loads(a.manifest.read_text())
    for sn, shard in enumerate(cut, 1):
        for c, i, lv, _ in shard:
            s = next(x for x in man["castes"][c]["sections"] if x["i"] == int(i))
            if "tiles" in s and s["tiles"]["levels"] != lv:
                sys.exit(f"{c} {i}: levels differ from the manifest's: re-export first")
            s["tiles"] = dict(stains=stains, levels=lv, path=a.host % sn + TPL)
    man.setdefault("tiles", {"tile": 512, "overlap": 1})
    (a.manifest_out or a.manifest).write_text(
        json.dumps(man, separators=(",", ":"), ensure_ascii=False)
    )
    print(f"wrote {a.manifest_out or a.manifest}")

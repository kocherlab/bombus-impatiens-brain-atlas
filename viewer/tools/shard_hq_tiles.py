#!/usr/bin/env python3
"""Split a high-resolution tile set into Cloudflare-sized shards and point the
manifest at them.

A free Cloudflare Worker holds at most 20,000 static files, so a tile set bigger
than that is cut into whole sections, one Worker per shard (`bimp-st-tiles-hq1`,
`-hq2`, ...). Run after
`export_tiles.py --stains dapi --upscale 8 --url-dir histo_tiles_hq \
    --out .../histo_tiles_hq`
and after `histology_slurm/merge_manifest.py` (stdlib only, safe to re-run):

    python3 viewer/tools/shard_hq_tiles.py [viewer/pages/data] \
        [--max-files 19000] \
        [--host 'https://bimp-st-tiles-hq{n}.kocherlab.workers.dev/']

Writes, next to histo_tiles_hq/:
  * histo_tiles_hq_shards/hq{n}/{caste}/{ii}/{stain}/{level}/{tx}_{ty}.webp
    (hard links; copied when the filesystem refuses), the folder
    `cloudflare.sh tiles-hq` uploads, one Worker each;
  * in histo/manifest.json, per section that has HQ tiles, `tiles` = the HQ entry
    plus a `path` template on that section's shard host. The viewer prefers a
    section's own `path` over the manifest-wide one; stains missing from an HQ
    section are simply not tiled there (the overview still shows them).
Checks that every tile the manifest names for an HQ section exists in its shard.

The native set (`histology_slurm/05_tiles_native.sbatch`) uses the same script:

    python3 viewer/tools/shard_hq_tiles.py [data] --tiles-dir histo_tiles_native \
        --prefix native [--dry-run]

(shards `histo_tiles_native_shards/native{n}/`, hosts `bimp-st-tiles-native{n}`).
`--dry-run` prints the shard plan and checks every tile exists; it writes nothing.
`--manifest` names another manifest to rewrite (default `<data>/histo/manifest.json`).
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("data", nargs="?", type=Path, default=Path("viewer/pages/data"))
ap.add_argument(
    "--max-files",
    type=int,
    default=19000,
    help="per shard (Cloudflare free plan: 20,000)",
)
ap.add_argument("--tiles-dir", default="histo_tiles_hq", help="tile set under data/")
ap.add_argument("--prefix", default="hq", help="shard folder / Worker suffix")
ap.add_argument(
    "--host",
    default=None,
    help="default https://bimp-st-tiles-{prefix}{n}.kocherlab.workers.dev/",
)
ap.add_argument("--manifest", type=Path, default=None)
ap.add_argument("--dry-run", action="store_true", help="plan and check only")
a = ap.parse_args()
a.host = a.host or f"https://bimp-st-tiles-{a.prefix}" + "{n}.kocherlab.workers.dev/"

src = a.data / a.tiles_dir
ti = json.loads((src / "tiles.json").read_text())
tpl = ti["tiles"]["path"].split("{caste}", 1)[1]  # /{ii}/{key}/{l}/{tx}_{ty}.webp


def tiles_of(caste, i, e):
    ii = f"{int(i):02d}"
    for lv in e["levels"]:
        for j, ch in enumerate(lv["have"]):
            if ch == "1":
                for k in lv.get("stains", e["stains"]):
                    yield (
                        f"{caste}/{ii}/{k}/{lv['l']}/{j % lv['nx']}_"
                        f"{j // lv['nx']}.webp"
                    )


# whole sections per shard, in queen-then-worker order, each shard under the file cap
shards, cur, n = [], [], 0
for caste in ("queen", "worker"):
    for i, e in sorted(
        ti["sections"].get(caste, {}).items(), key=lambda kv: int(kv[0])
    ):
        files = list(tiles_of(caste, i, e))
        if len(files) > a.max_files:
            sys.exit(
                f"{caste} section {i} alone has {len(files)} tiles (> {a.max_files})"
            )
        if n + len(files) > a.max_files:
            shards.append(cur)
            cur, n = [], 0
        cur.append((caste, i, e, files))
        n += len(files)
if cur:
    shards.append(cur)

out = a.data / f"{a.tiles_dir}_shards"
man_p = a.manifest or a.data / "histo" / "manifest.json"
if not a.dry_run:
    man = json.loads(man_p.read_text())
    by = {c: {s["i"]: s for s in v["sections"]} for c, v in man["castes"].items()}
    if out.exists():
        shutil.rmtree(out)
missing, empty = 0, 0
for sn, shard in enumerate(shards, 1):
    host = a.host.format(n=sn)
    nbytes = 0
    for caste, i, e, files in shard:
        for f in files:
            s, d = src / f, out / f"{a.prefix}{sn}" / f
            if not s.exists():
                missing += 1
                continue
            size = s.stat().st_size
            nbytes += size
            empty += size == 0
            if a.dry_run:
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)
        if not a.dry_run:
            by[caste][int(i)]["tiles"] = dict(e, path=host + "{caste}" + tpl)
    secs = [f"{c[0]}{i}" for c, i, _, _ in shard]
    print(
        f"{a.prefix}{sn}: {sum(len(x[3]) for x in shard):,} files, "
        f"{nbytes / 1e6:.0f} MB, {len(shard)} sections ({secs[0]}-{secs[-1]}) "
        f"-> {host}"
    )
if a.dry_run:
    print(f"dry run: {len(shards)} shard(s); missing tiles {missing}, empty {empty}")
    sys.exit(1 if missing or empty else 0)

if "tiles" not in man:  # the viewer needs the global block
    man["tiles"] = {k: v for k, v in ti["tiles"].items() if k != "path"}
    man["tiles"]["path"] = a.host.format(n=1) + "{caste}" + tpl
tmp = man_p.with_suffix(".json.tmp")
tmp.write_text(json.dumps(man, indent=1, ensure_ascii=False))
tmp.replace(man_p)
print(f"{len(shards)} shard(s); missing tiles {missing}")
sys.exit(1 if missing else 0)

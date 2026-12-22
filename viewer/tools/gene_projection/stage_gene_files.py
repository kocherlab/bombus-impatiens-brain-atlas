#!/usr/bin/env python3
"""Check a fresh inferred-gene export against the deployed gene set, then stage
the genes Worker and the site's gene manifest.

    stage_gene_files.py --export <pages/data of the fresh export>
        --live-manifest <the deployed data/manifest.json>
        --live-genes <dir holding genes/ as the Worker serves it>
        --object <imputed h5ad the export was made from> --out <dir>
        [--old-object <imputed h5ad behind the deployed files>] [--prefix c]

A gene file is cached for a week and is only valid with the ``hi`` scale of
the manifest entry naming it, so new inferred files never overwrite the served
ones: they get new names, ``genes/<prefix><NNNN>.b4`` with the number of the
file they replace, and the manifest moves to them in a later site publish.

Checks (the run stops on a failed assertion; the rest is reported):
  measured  the export's decoded values and scales against the deployed ones
  inferred  every new file decodes to the quantised column of ``--object``
            (first 100,000 cells); with ``--old-object``, the deployed files
            against that object, and how far the 4-bit levels move

Writes under ``--out``:
  stage_genes/            every deployed file (hard links) + the new files,
                          ``_headers`` and ``.assetsignore``: the Worker bundle
  stage_genes_new_files.md5
  site_fragment/data/     manifest.json = the deployed manifest with only the
                          inferred entries' file/hi/flat/bits and
                          ``inferredMapping`` changed (``version`` is kept: it
                          names the cells and the page's lite index);
                          inferred_meta.json = {identity, genes}. Site files
                          only: never copy inferred_meta.json back into a
                          local pages/data as an exporter cache.
  gene_patch.json         id -> file, hi (a record, not a site file)
  files.json, files_new_vs_live.csv   the report

Needs h5py and numpy; about 8 GB and half an hour for 9,610 genes. Run it
through Slurm.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np

HEAD = 100_000  # cells compared against the object, per gene
HEADERS = (
    "/*\n  Access-Control-Allow-Origin: *\n  Cache-Control: public, max-age=604800\n"
)


def unpack4(b: bytes, n: int) -> np.ndarray:
    a = np.frombuffer(gzip.decompress(b), np.uint8)
    out = np.empty(a.size * 2, np.uint8)
    out[0::2], out[1::2] = a >> 4, a & 15
    return out[:n]


def quantise(col: np.ndarray, hi: float) -> np.ndarray:
    return np.clip(np.round(col / hi * 15), 0, 15).astype(np.uint8)


def pcts(x) -> list[float]:
    return [float(v) for v in np.nanpercentile(x, [0, 5, 25, 50, 75, 95, 100])]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--live-manifest", type=Path, required=True)
    ap.add_argument("--live-genes", type=Path, required=True)
    ap.add_argument("--object", type=Path, required=True)
    ap.add_argument("--old-object", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="c")
    a = ap.parse_args(argv)
    exp, live_genes, out = a.export, a.live_genes, a.out
    out.mkdir(parents=True, exist_ok=True)
    res = {}

    new = json.loads((exp / "manifest.json").read_text())
    live = json.loads(a.live_manifest.read_text())
    meta = json.loads((exp / "inferred_meta.json").read_text())
    n_cells = new["n"]
    ng, lg = new["genes"], live["genes"]
    lid = {g["id"]: g for g in lg}
    inferred = [g for g in ng if g["kind"] == "inferred"]
    res["export"] = dict(
        version=new["version"],
        n_genes=len(ng),
        n_measured=len(ng) - len(inferred),
        n_inferred=len(inferred),
        inferredMapping=new.get("inferredMapping"),
        identity=meta["identity"],
        sidecar_genes=len(meta["genes"]),
        n_flat=sum(bool(g.get("flat")) for g in ng),
        gene_order_equals_live=[g["id"] for g in ng] == [g["id"] for g in lg],
        kinds_equal_live=[g["kind"] for g in ng] == [g["kind"] for g in lg],
    )
    assert new.get("inferredMapping") == "canonical", new.get("inferredMapping")
    assert {g["id"] for g in ng} == set(lid), (
        "the export and the deployed gene sets differ"
    )
    his = np.array([g["hi"] for g in inferred])
    live_his = [g["hi"] for g in lg if g["kind"] == "inferred"]
    res["inferred_hi"] = dict(
        finite=bool(np.isfinite(his).all()),
        positive=bool((his > 0).all()),
        min=float(his.min()),
        median=float(np.median(his)),
        max=float(his.max()),
        n_equal_to_fallback_1=int((his == 1.0).sum()),
        live_median=float(np.median(live_his)),
    )
    assert res["inferred_hi"]["finite"] and res["inferred_hi"]["positive"]

    # ---- measured: the export's files against the deployed ones, matched by gene id
    m_raw = m_dec = m_hi = m_mtime_only = n_meas = 0
    for g in ng:
        if g["kind"] != "measured":
            continue
        n_meas += 1
        x = (exp / g["file"]).read_bytes()
        y = (live_genes / lid[g["id"]]["file"]).read_bytes()
        m_raw += x == y
        m_mtime_only += x[:4] == y[:4] and x[8:] == y[8:]
        dx, dy = gzip.decompress(x), gzip.decompress(y)
        assert len(dx) == n_cells
        m_dec += dx == dy
        m_hi += g["hi"] == lid[g["id"]]["hi"]
    res["measured_vs_live"] = dict(
        n=n_meas,
        raw_bytes_identical=int(m_raw),
        identical_except_gzip_mtime_bytes_4_8=int(m_mtime_only),
        decoded_identical=int(m_dec),
        hi_identical=int(m_hi),
    )
    print(res["measured_vs_live"], flush=True)

    # ---- inferred: new files against the object; deployed files against the old one
    with h5py.File(a.object, "r") as f:
        ids = [x.decode() for x in f["var/_index"][:]]
        x_new = f["X"][:HEAD]
    x_old = None
    if a.old_object is not None:
        with h5py.File(a.old_object, "r") as f:
            assert [x.decode() for x in f["var/_index"][:]] == ids
            x_old = f["X"][:HEAD]
    vp = {g: i for i, g in enumerate(ids)}
    rows, broken_live = [], []
    tot_new = tot_old = 0
    n_file_eq = n_dec_eq = n_new_obj = n_live_old_obj = n_new_old_obj = 0
    for g in inferred:
        lgm = lid[g["id"]]
        x = (exp / g["file"]).read_bytes()
        y = (live_genes / lgm["file"]).read_bytes()
        tot_new += len(x)
        tot_old += len(y)
        n_file_eq += x == y
        qa = unpack4(x, n_cells)
        col = x_new[:, vp[g["id"]]]
        n_new_obj += bool((qa[:HEAD] == quantise(col, g["hi"])).all())
        try:
            qb = unpack4(y, n_cells)
        except (EOFError, OSError):
            broken_live.append(
                dict(
                    id=g["id"],
                    symbol=g.get("symbol"),
                    live_file=lgm["file"],
                    bytes=len(y),
                    md5=hashlib.md5(y).hexdigest(),
                )
            )
            continue
        n_dec_eq += bool((qa == qb).all())
        if x_old is not None:
            old = x_old[:, vp[g["id"]]]
            n_live_old_obj += bool((qb[:HEAD] == quantise(old, lgm["hi"])).all())
            n_new_old_obj += bool((qa[:HEAD] == quantise(old, g["hi"])).all())
        d = qa.astype(np.int8) - qb.astype(np.int8)
        rows.append(
            (
                g["id"],
                g["file"],
                lgm["file"],
                g["hi"],
                lgm["hi"],
                float((d != 0).mean()),
                float((np.abs(d) >= 2).mean()),
                float(np.corrcoef(qa, qb)[0, 1])
                if qa.std() and qb.std()
                else float("nan"),
                len(x),
                len(y),
            )
        )
        if len(rows) % 1000 == 0:
            print(len(rows), flush=True)
    with open(out / "files_new_vs_live.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            "id new_file live_file hi_new hi_live share_levels_changed "
            "share_changed_ge2 level_pearson bytes_new bytes_live".split()
        )
        w.writerows(rows)
    ch = np.array([r[5] for r in rows])
    lp = np.array([r[7] for r in rows])
    res["inferred_vs_live"] = dict(
        n=len(rows),
        live_files_not_valid_gzip=broken_live,
        raw_bytes_identical=int(n_file_eq),
        decoded_identical=int(n_dec_eq),
        new_files_equal_object_head=int(n_new_obj),
        live_files_equal_old_object_head=int(n_live_old_obj),
        new_files_equal_old_object_head=int(n_new_old_obj),
        share_levels_changed_pcts_0_5_25_50_75_95_100=pcts(ch),
        share_changed_ge2_pcts=pcts(np.array([r[6] for r in rows])),
        level_pearson_pcts=pcts(lp),
        n_genes_over_25pct_cells_changed=int((ch > 0.25).sum()),
        n_genes_over_50pct_cells_changed=int((ch > 0.50).sum()),
        n_genes_level_pearson_below_0p5=int((lp < 0.5).sum()),
        mb_new=tot_new / 1e6,
        mb_live=tot_old / 1e6,
    )
    assert n_new_obj == len(inferred), (
        f"{len(inferred) - n_new_obj} new files do not decode to the object"
    )

    # ---- the Worker bundle: the deployed set (unchanged bytes) + the new files
    st = out / "stage_genes"
    shutil.rmtree(st, ignore_errors=True)
    (st / "genes").mkdir(parents=True)
    (st / "_headers").write_text(HEADERS)
    (st / ".assetsignore").write_text(".wrangler\n.assetsignore\n")
    n_live = 0
    for fn in sorted(os.listdir(live_genes / "genes")):
        os.link(live_genes / "genes" / fn, st / "genes" / fn)
        n_live += 1
    patch, md5 = {}, []
    for g in inferred:
        number = g["file"].split("/i", 1)[1]  # genes/i0100.b4 -> 0100.b4
        newfile = f"genes/{a.prefix}{number}"
        assert not (st / newfile).exists(), newfile
        os.link(exp / g["file"], st / newfile)
        md5.append(
            hashlib.md5((st / newfile).read_bytes()).hexdigest() + "  " + newfile
        )
        patch[g["id"]] = dict(file=newfile, hi=g["hi"], flat=g["flat"], bits=g["bits"])
    (out / "stage_genes_new_files.md5").write_text("\n".join(md5) + "\n")
    names = os.listdir(st / "genes")
    sizes = [(st / p["file"]).stat().st_size for p in patch.values()]
    res["worker_delta"] = dict(
        live_files_kept=n_live,
        new_files=len(patch),
        stage_files_total=len(names),
        under_20000_limit=len(names) < 20000,
        new_mb=sum(sizes) / 1e6,
        largest_new_file_mb=max(sizes) / 1e6,
        smallest_new_file_bytes=min(sizes),
        stage_total_mb=sum((st / "genes" / f).stat().st_size for f in names) / 1e6,
    )

    # ---- the site's two gene files
    fr = out / "site_fragment" / "data"
    shutil.rmtree(out / "site_fragment", ignore_errors=True)
    fr.mkdir(parents=True)
    (out / "gene_patch.json").write_text(
        json.dumps(
            dict(
                inferredMapping="canonical",
                identity=meta["identity"],
                n_inferred=len(patch),
                genes=patch,
            ),
            separators=(",", ":"),
        )
    )
    cand = json.loads(json.dumps(live))
    for g in cand["genes"]:
        if g["kind"] == "inferred":
            g.update(patch[g["id"]])
    cand["inferredMapping"] = "canonical"
    (fr / "manifest.json").write_text(json.dumps(cand, separators=(",", ":")))
    side = dict(
        identity=meta["identity"],
        genes=[g for g in cand["genes"] if g["kind"] == "inferred"],
    )
    (fr / "inferred_meta.json").write_text(json.dumps(side, separators=(",", ":")))
    ent = [
        sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
        for x, y in zip(live["genes"], cand["genes"], strict=True)
    ]
    res["site_fragment"] = dict(
        inferred_entries_changed=len(patch),
        measured_entries_changed=sum(
            bool(e)
            for x, e in zip(live["genes"], ent, strict=True)
            if x["kind"] == "measured"
        ),
        entry_keys_changed=sorted({k for e in ent for k in e}),
        top_level_keys_changed=sorted(
            k
            for k in set(live) | set(cand)
            if k != "genes" and live.get(k) != cand.get(k)
        ),
        version=cand["version"],
        all_manifest_files_in_stage=all(
            (st / g["file"]).stat().st_size > 0 for g in cand["genes"]
        ),
    )
    (out / "files.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

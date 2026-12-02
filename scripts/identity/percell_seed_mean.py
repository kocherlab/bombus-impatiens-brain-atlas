"""Average a per-cell-label analysis over its single-seed runs.

Per-cell fine labels come from single-seed Tangram fits (paths.percell_tangram);
each analysis that reads them runs once per seed with BIMP_PERCELL_SEED set and
writes ``<out>__s<seed>`` (paths.percell_out). This writes ``<out>__tenseed``
(paths.percell_mean) next to it, with the same layout:

* CSV: rows matched by their non-numeric columns (or by position when the
  tables have the same shape and the same non-numeric values); every numeric
  column is the mean over the seeds that have the row, and a sibling
  ``<name>__sd.csv`` holds the SD (ddof 1) and ``<name>__n.csv`` the number of
  seeds.
* JSON: numeric leaves present in every seed are averaged (``<name>__sd.json``
  holds their SD); other leaves are taken from the first seed. A list of
  records is matched by its label field (record_key), not by position, and
  the run stops when a list of records has no such field.
* Anything else is copied from the first seed.

    PYTHONPATH=src:scripts .venv/bin/python scripts/identity/percell_seed_mean.py \\
        results/reframe/region_prediction_v3 [more outputs ...]

Refuses to run unless every seed of paths.PERCELL_SEEDS has its output.
"""

from __future__ import annotations

import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bimp_st.paths import PERCELL_SEEDS, REPO, percell_mean


def seed_path(base: Path, seed: int) -> Path:
    return base.with_name(f"{base.stem}__s{seed}{base.suffix}")


def mean_csv(paths: list[Path], out: Path) -> None:
    ds = [pd.read_csv(p) for p in paths]
    cols = list(ds[0].columns)
    # rows keyed by a unique first column (a gene, a type) but sorted by a value
    # that differs between seeds: put every seed in the first seed's row order
    k0 = cols[0]
    if all(list(d.columns) == cols for d in ds) and all(
        d[k0].is_unique and set(d[k0]) == set(ds[0][k0]) for d in ds
    ):
        order = ds[0][k0].tolist()
        ds = [d.set_index(k0).loc[order].reset_index() for d in ds]
    if any(list(d.columns) != cols for d in ds):
        # a matrix whose columns are labels (a type absent at some seed): match
        # rows on the first column and columns by name; mean over the seeds
        # that have the cell
        k = cols[0]
        if not all(d.columns[0] == k for d in ds):
            raise SystemExit(f"{out}: columns differ between seeds")
        cat = pd.concat([d.set_index(k) for d in ds], keys=range(len(ds)))
        g = cat.groupby(level=1, sort=False)
        num = cat.select_dtypes("number").columns
        order = list(dict.fromkeys(c for d in ds for c in d.columns[1:]))
        g[num].mean().reindex(columns=[c for c in order if c in num]).to_csv(out)
        g[num].std(ddof=1).to_csv(out.with_name(f"{out.stem}__sd.csv"))
        g[num].count().to_csv(out.with_name(f"{out.stem}__n.csv"))
        return
    num = [c for c in cols if all(pd.api.types.is_numeric_dtype(d[c]) for d in ds)]
    key = [c for c in cols if c not in num]
    same = [
        c for c in key if all(d[c].astype(str).equals(ds[0][c].astype(str)) for d in ds)
    ]
    mixed = [c for c in key if c not in same]
    if mixed and same and len({len(d) for d in ds}) == 1:
        # a quantity/value table whose value column mixes numbers and flags:
        # cell-wise mean where every seed has a number, else the first seed's.
        # Rows are matched by position, which names the same row only when
        # the columns every seed shares identify each row.
        if ds[0][same].astype(str).duplicated().any():
            raise ValueError(
                f"{out}: rows are not identified by the columns every seed "
                f"shares ({same}); they cannot be matched between seeds"
            )
        m = ds[0].copy()
        sd = ds[0][same].copy()
        for c in num + mixed:
            v = np.stack(
                [pd.to_numeric(d[c], errors="coerce").to_numpy(float) for d in ds]
            )
            ok = ~np.isnan(v).any(0)
            m[c] = [
                float(np.mean(v[:, i])) if ok[i] else ds[0][c].iloc[i]
                for i in range(v.shape[1])
            ]
            sd[c] = np.where(ok, np.nanstd(v, axis=0, ddof=1), np.nan)
        n = ds[0][same].copy()
        n["n_seeds"] = len(ds)
        m.to_csv(out, index=False)
        sd.to_csv(out.with_name(f"{out.stem}__sd.csv"), index=False)
        n.to_csv(out.with_name(f"{out.stem}__n.csv"), index=False)
        return
    same_shape = len({len(d) for d in ds}) == 1 and all(
        d[key].astype(str).equals(ds[0][key].astype(str)) for d in ds
    )
    if same_shape:
        arr = np.stack([d[num].to_numpy(float) for d in ds])
        m = ds[0].copy()
        m[num] = np.nanmean(arr, axis=0)
        sd = ds[0][key].copy()
        for i, c in enumerate(num):
            sd[c] = np.nanstd(arr[:, :, i], axis=0, ddof=1)
        n = ds[0][key].copy()
        n["n_seeds"] = len(ds)
    else:
        if not key:
            raise SystemExit(f"{out}: shapes differ and there is no key column")
        cat = pd.concat([d.assign(_seed=i) for i, d in enumerate(ds)])
        cat[key] = cat[key].astype(str)
        g = cat.groupby(key, sort=False, dropna=False)
        m = g[num].mean().reset_index()
        sd = g[num].std(ddof=1).reset_index()
        n = g["_seed"].nunique().rename("n_seeds").reset_index()
        m = m[cols]
    m.to_csv(out, index=False)
    sd.to_csv(out.with_name(f"{out.stem}__sd.csv"), index=False)
    n.to_csv(out.with_name(f"{out.stem}__n.csv"), index=False)


def record_key(lists: list[list[dict]], where: str = "") -> tuple[str, ...]:
    """The string fields that name each record of a list of records the same
    way in every seed.

    A list of records (a ranking, a per-label summary) is usually sorted by a
    value that changes between seeds, so its positions do not name the same
    record. The key is the first field, or the smallest combination of up to
    three fields (in record order), that is a string in every record, unique
    within each seed and gives the same set of records in every seed. Raises
    ValueError when no such key exists: such a list cannot be averaged.
    """
    recs = [r for lst in lists for r in lst]
    fields = [k for k in lists[0][0] if all(isinstance(r.get(k), str) for r in recs)]
    for size in range(1, min(3, len(fields)) + 1):
        for combo in itertools.combinations(fields, size):
            keys = [[tuple(r[k] for k in combo) for r in lst] for lst in lists]
            if all(len(set(k)) == len(k) for k in keys) and all(
                set(k) == set(keys[0]) for k in keys
            ):
                return combo
    raise ValueError(
        f"{where or 'list'}: a list of records with no field naming the same "
        "records in every seed; it cannot be averaged by label"
    )


def _mean_tree(objs, where: str = ""):
    first = objs[0]
    if isinstance(first, dict):
        keys = [k for k in first if all(isinstance(o, dict) and k in o for o in objs)]
        pairs = {k: _mean_tree([o[k] for o in objs], f"{where}/{k}") for k in keys}
        return {k: v[0] for k, v in pairs.items()}, {
            k: v[1] for k, v in pairs.items() if v[1] is not None
        }
    if all(isinstance(o, (int, float)) and not isinstance(o, bool) for o in objs):
        a = np.asarray(objs, float)
        return float(np.nanmean(a)), float(np.nanstd(a, ddof=1))
    if not isinstance(first, list) or not all(isinstance(o, list) for o in objs):
        return first, None
    if first and all(isinstance(r, dict) for o in objs for r in o):
        # records: match them by label, never by position
        key = record_key(objs, where)
        order = [tuple(r[k] for k in key) for r in first]
        objs = [{tuple(r[k] for k in key): r for r in o} for o in objs]
        pairs = [
            _mean_tree([o[k] for o in objs], f"{where}[{'/'.join(k)}]") for k in order
        ]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    if any(isinstance(e, dict) for o in objs for e in o):
        raise ValueError(f"{where}: a list mixing records and other values")
    if all(len(o) == len(first) for o in objs):
        if any(isinstance(e, str) for e in first):
            if any(o != first for o in objs):
                print(f"  {where}: string list differs between seeds; first seed's")
            return first, None
        # a vector (bin edges, a curve): positions are the same quantity
        pairs = [
            _mean_tree([o[i] for o in objs], f"{where}[{i}]") for i in range(len(first))
        ]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    print(f"  {where}: list length differs between seeds; first seed's")
    return first, None


def mean_json(paths: list[Path], out: Path) -> None:
    objs = [json.loads(p.read_text()) for p in paths]
    m, sd = _mean_tree(objs)
    if isinstance(m, dict):
        m = {"n_seeds": len(objs), **m} if "n_seeds" not in m else m
    out.write_text(json.dumps(m, indent=2, default=str))
    out.with_name(f"{out.stem}__sd.json").write_text(
        json.dumps(sd, indent=2, default=str)
    )


def aggregate(base: Path) -> None:
    seeds = [seed_path(base, s) for s in PERCELL_SEEDS]
    missing = [str(p) for p in seeds if not p.exists()]
    if missing:
        raise SystemExit(f"missing seed outputs: {missing}")
    out = percell_mean(base)
    if seeds[0].is_dir():
        out.mkdir(parents=True, exist_ok=True)
        files = sorted(
            p.relative_to(seeds[0]) for p in seeds[0].rglob("*") if p.is_file()
        )
    else:
        files = [Path("")]
    for rel in files:
        src = [s / rel if str(rel) else s for s in seeds]
        dst = out / rel if str(rel) else out
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not all(p.exists() for p in src):
            print(f"  {rel}: not in every seed; copied from seed {PERCELL_SEEDS[0]}")
            shutil.copy2(src[0], dst)
            continue
        if dst.suffix == ".csv" and not dst.stem.endswith(("__sd", "__n")):
            try:
                mean_csv(src, dst)
                continue
            except (SystemExit, ValueError, TypeError) as e:
                print(
                    f"  {rel}: not averaged ({e}); copied from seed {PERCELL_SEEDS[0]}"
                )
        elif dst.suffix == ".json":
            mean_json(src, dst)
            continue
        shutil.copy2(src[0], dst)
    print(f"wrote {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        p = Path(a)
        aggregate(p if p.is_absolute() else REPO / p)

#!/usr/bin/env python3
"""Gate the viewer's histology layer before it is published. Read-only.

    python3 viewer/tools/check_histology.py [--data viewer/pages/data] [--json]
        [--atlas <atlas.h5ad> | --no-bounds]

Reads ``histo/manifest.json``, ``histo/registration.json`` (when present) and
``histo_stains/stains_check.json`` under ``--data`` and fails (exit status 1)
when any section the layer serves fails one of:

dapi_r    the crop's own DAPI, resampled onto the section, correlates with the
          served DAPI image below ``MIN_DAPI_R`` (or the value is missing);
shift     the residual DAPI shift ``|dapi_shift_um|`` exceeds ``MAX_DAPI_SHIFT_UM``;
bounds    at least ``FAIL_OUT_OF_BOUNDS`` of the atlas cells at the section's z
          level lie outside the section's image ``bounds`` (viewer coordinates);
coverage  a section in the manifest has no ``stains_check.json`` row.

A section with more than ``WARN_OUT_OF_BOUNDS`` (but under the failing fraction)
of its cells outside its bounds is reported as a warning: the overview canvas
can clip a strip of tissue at a section edge without any misregistration.

The bounds check reads ``obsm/spatial_aligned``, ``obs/brain`` and
``obs/z_level`` of the atlas (h5py + numpy): ``--atlas``, else the manifest's
``frame.atlas`` (an absolute path as recorded, or its ``results/...`` part under
this checkout or the ``data_repo`` site checkout). It never substitutes another
atlas: when the recorded one is not found, or none is recorded, the check fails
and asks for ``--atlas``; ``--no-bounds`` skips it on purpose, and the report
says so. Without ``histo/manifest.json`` there is no histology layer and the
gate passes. The deploy scripts pass extra arguments through
``HISTOLOGY_CHECK_ARGS``.

``--json`` prints the report as JSON instead of text.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

MIN_DAPI_R = 0.5
MAX_DAPI_SHIFT_UM = 10.0
# fractions of a section's atlas cells outside its image bounds
WARN_OUT_OF_BOUNDS = 0.005
FAIL_OUT_OF_BOUNDS = 0.05

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "viewer" / "pages" / "data"
OVERRIDE_HINT = (
    "Fix the layer (viewer/tools/histology_slurm: re-export histo/ and "
    "histo_stains/), or, deliberately, pass arguments to the gate through "
    "HISTOLOGY_CHECK_ARGS (--atlas <h5ad>, --no-bounds) or change its threshold "
    "constants in viewer/tools/check_histology.py."
)


def _load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _bad_number(v) -> bool:
    return not isinstance(v, (int, float)) or math.isnan(v)


def stains_failures(manifest: dict, stains: dict | None) -> list[dict]:
    """``dapi_r`` / ``shift`` / ``coverage`` failures of every manifest section."""
    out = []
    stains = stains or {}
    for caste, block in manifest.get("castes", {}).items():
        rows = {r["i"]: r for r in stains.get(caste, [])}
        for s in block.get("sections", []):
            i = s["i"]
            r = rows.get(i)
            where = {"caste": caste, "i": i}
            if r is None:
                out.append(where | {"check": "coverage", "value": None, "limit": None})
                continue
            where["slice_name"] = r.get("slice_name")
            dr = r.get("dapi_r")
            if _bad_number(dr) or dr < MIN_DAPI_R:
                out.append(
                    where | {"check": "dapi_r", "value": dr, "limit": MIN_DAPI_R}
                )
            sh = r.get("dapi_shift_um")
            if _bad_number(sh) or abs(sh) > MAX_DAPI_SHIFT_UM:
                out.append(
                    where | {"check": "shift", "value": sh, "limit": MAX_DAPI_SHIFT_UM}
                )
    return out


def out_of_bounds_fractions(manifest: dict, cells: dict) -> dict:
    """{(caste, i): fraction of the section's atlas cells outside its bounds}.

    ``cells[caste]`` is ``(x_um, y_um, z_level)`` (numpy arrays) of that brain's
    atlas cells in the aligned frame. A section takes the cells of the atlas z
    level nearest its viewer ``z`` (``z * scale_um + z_mid_um``).
    """
    import numpy as np

    fr = manifest["frame"]
    scale, zmid = fr["scale_um"], fr["z_mid_um"]
    out = {}
    for caste, block in manifest.get("castes", {}).items():
        if caste not in cells:
            continue
        x, y, z = (np.asarray(a, dtype=float) for a in cells[caste])
        cx, cy = fr["center_um"][caste]
        levels = np.unique(z)
        for s in block.get("sections", []):
            zl = levels[np.argmin(np.abs(levels - (s["z"] * scale + zmid)))]
            m = z == zl
            vx, vy = (x[m] - cx) / scale, (y[m] - cy) / scale
            x0, y0, x1, y1 = s["bounds"]
            outside = (vx < x0) | (vx > x1) | (vy < y0) | (vy > y1)
            out[(caste, s["i"])] = float(outside.mean()) if m.any() else 1.0
    return out


def bounds_checks(manifest: dict, cells: dict) -> tuple[list[dict], list[dict]]:
    """(failures at ``FAIL_OUT_OF_BOUNDS`` or above, warnings above
    ``WARN_OUT_OF_BOUNDS``)."""
    fails, warns = [], []
    for (c, i), f in out_of_bounds_fractions(manifest, cells).items():
        row = {"caste": c, "i": i, "check": "bounds", "value": round(f, 5)}
        if f >= FAIL_OUT_OF_BOUNDS:
            fails.append(row | {"limit": FAIL_OUT_OF_BOUNDS})
        elif f > WARN_OUT_OF_BOUNDS:
            warns.append(row | {"limit": WARN_OUT_OF_BOUNDS})
    return fails, warns


def _data_repo() -> Path | None:
    try:
        sys.path.insert(0, str(REPO / "src"))
        from bimp_st.site import get as site_path

        return Path(site_path("data_repo"))
    except Exception:  # noqa: BLE001 - no package or no site key on this machine
        return None


def atlas_candidates(manifest: dict, explicit: Path | None) -> list[Path]:
    """Where the atlas the manifest records may be: the path as recorded (if
    absolute), then its ``results/...`` part under this checkout and the
    ``data_repo`` checkout. Every candidate names the same file; none is a
    substitute atlas. Empty when the manifest records none."""
    if explicit is not None:
        return [explicit]
    rec = manifest.get("frame", {}).get("atlas")
    if not rec:
        return []
    p = Path(rec)
    out = [p] if p.is_absolute() else []
    parts = p.parts
    rel = Path(*parts[parts.index("results") :]) if "results" in parts else p
    for root in (REPO, _data_repo()):
        if root is not None and not rel.is_absolute():
            out.append(root / rel)
    return list(dict.fromkeys(out))


def read_atlas_cells(path: Path, pixel_um: float) -> dict:
    """{caste: (x_um, y_um, z_level)} from an atlas h5ad (three fields only)."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as f:
        xy = f["obsm/spatial_aligned"][:].astype(np.float64) * pixel_um
        b = f["obs/brain"]
        codes, cats = b["codes"][:], [c.decode() if isinstance(c, bytes) else c
                                      for c in b["categories"][:]]  # fmt: skip
        z = f["obs/z_level"][:].astype(np.float64)
    return {
        str(name).lower(): (xy[codes == k, 0], xy[codes == k, 1], z[codes == k])
        for k, name in enumerate(cats)
    }


def run(data: Path, atlas: Path | None = None, no_bounds: bool = False) -> dict:
    manifest = _load(data / "histo" / "manifest.json")
    report = {
        "data": str(data),
        "thresholds": {
            "min_dapi_r": MIN_DAPI_R,
            "max_dapi_shift_um": MAX_DAPI_SHIFT_UM,
            "warn_out_of_bounds": WARN_OUT_OF_BOUNDS,
            "fail_out_of_bounds": FAIL_OUT_OF_BOUNDS,
        },
        "failures": [],
        "warnings": [],
        "errors": [],
    }
    if manifest is None:
        report.update(histology=False, bounds="no histology layer", ok=True)
        return report
    report["histology"] = True
    report["sections"] = {
        c: len(b.get("sections", [])) for c, b in manifest.get("castes", {}).items()
    }
    reg = _load(data / "histo" / "registration.json")
    if reg is not None:
        report["registration_model"] = {
            c: sorted({s.get("model", "one_shift") for s in r.get("sections", [])})
            for c, r in reg.items()
            if isinstance(r, dict)
        }
    stains = _load(data / "histo_stains" / "stains_check.json")
    if stains is None:
        report["errors"].append(
            f"{data / 'histo_stains' / 'stains_check.json'} is missing: the DAPI "
            "layer has no independent registration check"
        )
    report["failures"] += stains_failures(manifest, stains)
    if no_bounds:
        report["bounds"] = "skipped (--no-bounds)"
    else:
        cand = atlas_candidates(manifest, atlas)
        path = next((p for p in cand if p.is_file()), None)
        if path is None:
            report["bounds"] = "not checked"
            rec = manifest.get("frame", {}).get("atlas")
            what = (
                f"the atlas the manifest records ({rec}) was not found (tried "
                f"{[str(p) for p in cand]})"
                if cand
                else "the manifest records no atlas"
            )
            report["errors"].append(
                f"bounds check: {what}; no other atlas is substituted. Pass "
                "--atlas <the h5ad the layer was exported from>, or --no-bounds "
                "to skip the check on purpose"
            )
        else:
            try:
                pixel_um = manifest["frame"].get("pixel_um", 0.2125)
                cells = read_atlas_cells(path, pixel_um)
            except Exception as e:  # noqa: BLE001 - reported, and fails the gate
                report["bounds"] = "not checked"
                report["errors"].append(f"cannot read {path} for the bounds check: {e}")
            else:
                report["bounds"] = f"checked against {path.name}"
                fails, warns = bounds_checks(manifest, cells)
                report["failures"] += fails
                report["warnings"] += warns
    report["ok"] = not report["failures"] and not report["errors"]
    if not report["ok"]:
        report["hint"] = OVERRIDE_HINT
    return report


def format_text(report: dict) -> str:
    t = report["thresholds"]
    lines = [f"histology gate: {report['data']}"]
    if not report["histology"]:
        return lines[0] + "\nPASS  no histo/manifest.json: no histology layer"
    lines.append(
        f"sections {report['sections']}; bounds: {report['bounds']}; limits: "
        f"dapi_r >= {t['min_dapi_r']}, |shift| <= {t['max_dapi_shift_um']} um, "
        f"out of bounds < {t['fail_out_of_bounds']:.0%} "
        f"(warn above {t['warn_out_of_bounds']})"
    )
    for e in report["errors"]:
        lines.append(f"ERROR {e}")
    for tag, rows in (("WARN ", report["warnings"]), ("FAIL ", report["failures"])):
        by_check: dict[str, list] = {}
        for f in rows:
            by_check.setdefault(f["check"], []).append(f)
        for check, fs in by_check.items():
            lines.append(f"{tag} {check}: {len(fs)} section(s)")
            for f in fs[:40]:
                name = f"  {f['slice_name']}" if f.get("slice_name") else ""
                lines.append(
                    f"      {f['caste']} {f['i']:>2}  value {f['value']}  "
                    f"limit {f['limit']}{name}"
                )
            if len(fs) > 40:
                lines.append(f"      ... and {len(fs) - 40} more")
    if report["ok"]:
        lines.append("PASS" + (" (with warnings)" if report["warnings"] else ""))
    else:
        lines.append(f"FAIL  histology gate: do not publish. {OVERRIDE_HINT}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--atlas", type=Path, default=None)
    ap.add_argument("--no-bounds", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    report = run(a.data, a.atlas, a.no_bounds)
    print(json.dumps(report, indent=1) if a.json else format_text(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Move the legacy Tangram objects to ``results/tangram/_superseded/`` with a README.

The ``g2_R2_*`` runs (the earlier canonical configuration, its seed replicates and
the entry-removed reruns) are replaced by the rebuilt ``canon2_sq_*`` family once
``bimp_st.paths.CANONICAL_TANGRAM_SOURCE`` is ``"rebuilt"``. Superseded data is
moved, never deleted: this script renames each file into
``paths.SUPERSEDED_DIR`` (same file system, so nothing is copied) and writes the
README that says why. ``paths.load_tangram`` already refuses these names while the
switch reads ``"rebuilt"``, whether or not they have been moved.

    PYTHONPATH=src .venv/bin/python scripts/identity/supersede_legacy_tangram.py
    PYTHONPATH=src .venv/bin/python scripts/identity/supersede_legacy_tangram.py --apply

Refuses to run unless the rebuilt object exists, and refuses to overwrite a file
already in ``_superseded/``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from bimp_st import paths

README = """\
# Superseded Tangram objects (g2_R2_*), moved {day}

These files come from the earlier canonical Tangram configuration (tag
`{legacy}`, plus its seed replicates and the entry-removed reruns, `{prefixes}`).
They were fitted on a multiply normalized spatial matrix with the count-based
density prior, and their cell-type labels are replaced by the rebuilt run:

    {rebuilt}   (ten-seed ensemble; sqrt input, uniform prior)
    labels: results/labels/{rebuilt_tag}/

Do not read them for cell-type identity. `bimp_st.paths.load_tangram` and
`keyed_obs_column` raise on these names; pass `allow_superseded=True` only to
compare against them. They are kept so the comparison stays possible.
"""


def legacy_files() -> list[Path]:
    out: list[Path] = []
    for pre in paths.LEGACY_TANGRAM_PREFIXES:
        out += sorted(paths.TANGRAM_DIR.glob(f"combined_clustered_{pre}*"))
    return [p for p in out if p.is_file()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--apply", action="store_true", help="move the files (default: list)"
    )
    args = ap.parse_args(argv)

    if paths.CANONICAL_TANGRAM_SOURCE != "rebuilt":
        print("paths.CANONICAL_TANGRAM_SOURCE is not 'rebuilt': nothing is superseded")
        return 2
    if not paths.REBUILT_TANGRAM.exists():
        print(f"refusing: the replacement {paths.REBUILT_TANGRAM} does not exist")
        return 3
    files = legacy_files()
    dest = paths.SUPERSEDED_DIR
    clash = [p.name for p in files if (dest / p.name).exists()]
    if clash:
        print(f"refusing: already in {dest}: {clash}")
        return 4
    for p in files:
        print(f"{'mv' if args.apply else 'would mv'} {p.name} -> {dest}/")
    if not files:
        print("no legacy files in", paths.TANGRAM_DIR)
    if args.apply and files:
        dest.mkdir(parents=True, exist_ok=True)
        for p in files:
            p.rename(dest / p.name)
        readme = dest / "README_g2_R2.md"
        readme.write_text(
            README.format(
                day=date.today().isoformat(),
                legacy=paths.LEGACY_TANGRAM_TAG,
                prefixes=", ".join(f"{p}*" for p in paths.LEGACY_TANGRAM_PREFIXES),
                rebuilt=paths.REBUILT_TANGRAM.name,
                rebuilt_tag=paths.REBUILT_TANGRAM_TAG,
            )
        )
        print("wrote", readme)
    return 0


if __name__ == "__main__":
    sys.exit(main())

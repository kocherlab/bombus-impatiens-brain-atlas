"""What the public deposit holds, shared by the staging builder, the exporter and
the staging check. Stdlib only (plus ``bimp_st.paths`` / ``bimp_st.site``).

The staging tree is described in ``scripts/deposit/README.md`` (copied into the
staging root as ``README.md``).
"""

from __future__ import annotations

import re
from pathlib import Path

from bimp_st import paths
from bimp_st.site import get as site_path

#: Where export_public_objects.py writes, relative to the staging root.
PUBLIC_OUT = "zenodo/Z1_atlas/public"
PUBLIC_EXPORTER = "scripts/deposit/export_public_objects.py"
BRAINS = ("queen", "worker")

#: The files export_public_objects.py writes into PUBLIC_OUT (its OUTPUTS).
PUBLIC_EXPORTS = {
    "bimp_atlas_xenium_public.h5ad": (
        "Xenium atlas, both brains (every atlas cell x the panel genes): X = one "
        "normalize_total(1e4) + log1p pass from layers['counts']; canonical "
        "cell_type (hierarchical vote); eight region flags; spatial_aligned (robust "
        "PASTE3 frame, Xenium pixels) and spatial_um (raw section microns)"
    ),
    "tangram_labels_public.parquet": (
        "per-cell labels: canonical cell_type plus the Tangram labels of the "
        "canonical ensemble, two seed fits and the central / optic / stitched runs"
    ),
    **{
        f"{b}_atlas_9region_public.h5ad": (
            f"{b} per-brain atlas (own Leiden, UMAP): X rebuilt as one pass from "
            "layers['counts']; canonical cell_type; eight region flags; "
            "spatial_aligned and spatial_um as in the combined atlas"
        )
        for b in BRAINS
    },
    "EXPORT_REPORT.json": "counts and checks behind every exported file",
    "README_EXPRESSION.md": "what X, layers['counts'] and the coordinates hold",
}
#: Exported objects whose X is an expression matrix (checked single-pass).
EXPRESSION_OBJECTS = tuple(n for n in PUBLIC_EXPORTS if n.endswith(".h5ad"))
#: The per-cell label table among PUBLIC_EXPORTS.
LABEL_TABLE_EXPORT = "tangram_labels_public.parquet"
#: The canonical objects staged as they are (X is the Tangram input).
AS_IS_DIR = "zenodo/Z1_atlas/source_as_is"
#: Supplementary Data are staged at <SUPP_DATA_PARENT>/supplementary_data/<file>:
#: the keys of manuscript_figure_registry.SUPPLEMENTARY_DATA (paths relative
#: to the LaTeX sources) under SUPP_DATA_PARENT.
SUPP_DATA_PARENT = "zenodo/Z3_resources"

#: The promoted alignment (``scripts/atlas/promote_robust_alignment.py``,
#: ``METHOD``): the HDF5 root attribute ``alignment_method`` of every object whose
#: ``obsm['spatial_aligned']`` the deposit exports.
ALIGNMENT_METHOD = "robust_s0-9"

#: The per-brain eight-region atlas objects (X normalised more than once; the
#: export rebuilds it from counts).
NINE_REGION_ATLAS = paths.RESULTS / "nine_region" / "atlas"

#: Substrings that mark a superseded source; none may appear in a staged path or
#: source (the legacy Tangram configuration, the column-fix runs, quarantine dirs).
SUPERSEDED_MARKERS = (
    *paths.LEGACY_TANGRAM_PREFIXES,
    "_colfix",
    "/_superseded",
    "_stale_",
    paths.SUPERSEDED_SUFFIX,
)


#: Staging paths allowed to be absent, each with its reason (documented in
#: scripts/deposit/README.md, "Left out"). Every other planned item is required:
#: build_staging.py stops and check_staging.py fails when one is missing.
KNOWN_NOT_PRODUCED = {
    "zenodo/Z3_resources/webviz_bundle": (
        "the viewer export (viewer/pages/data) has not been re-run from the "
        "canonical object; whether it ships is an open decision"
    ),
}

#: Absolute paths that name a machine or a user. A staged text file carrying one
#: is copied with the path made repo-relative (``scrub_text``) and
#: check_staging.py fails on any left. Built from parts so this file does not
#: carry the literals tests/test_no_absolute_paths.py rejects.
ABSOLUTE_PATH = re.compile(
    r"(?<![\w.])(?:/(?:"
    + "|".join(["Geno" + "mics", "home", "Users", "scratch", "tigress", r"n/fs"])
    + r")/|~/)[^\s\"',;)\]}]*"
)
#: Staged files scanned and scrubbed: small text files.
TEXT_SUFFIXES = (".json", ".csv", ".tsv", ".txt", ".md", ".yaml", ".yml")
TEXT_SCAN_LIMIT = 5 * 1024**2
#: Repository directories a scrubbed path is cut back to (any other path keeps
#: only its file name, so an off-repo tree is not passed off as this repo).
_REPO_DIRS = ("results", "scripts")


def _relative(m: re.Match) -> str:
    path = m.group(0)
    parts = path.split("/")
    for i, part in enumerate(parts):
        if part in _REPO_DIRS and i > 0:
            return "/".join(parts[i:])
    return parts[-1] or path.rstrip("/").split("/")[-1]


def scrub_text(data: bytes) -> bytes:
    """``data`` with every :data:`ABSOLUTE_PATH` cut back to its repo-relative
    tail (``.../results/x`` -> ``results/x``), else to its file name."""
    text = data.decode("utf-8", errors="surrogateescape")
    return ABSOLUTE_PATH.sub(_relative, text).encode("utf-8", errors="surrogateescape")


def superseded_marker(text: str) -> str | None:
    """The first marker of :data:`SUPERSEDED_MARKERS` in ``text``, else None."""
    return next((m for m in SUPERSEDED_MARKERS if m in str(text)), None)


def data_path(rel: str) -> Path:
    """``rel`` under this checkout if it exists there, else under the ``data_repo``
    checkout (site key). Gitignored inputs (raw Xenium bundles, per-crop h5ads,
    MALDI, micro-CT, the viewer export) live in whichever checkout holds them;
    ``data_repo`` points at it (config/site.example.toml)."""
    here = paths.REPO / rel
    if here.exists():
        return here
    return site_path("data_repo") / rel

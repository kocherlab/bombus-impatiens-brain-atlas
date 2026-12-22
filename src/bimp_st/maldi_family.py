"""Single-section MALDI maps for the anatomy SI figure: parameters and caption.

Every value that changes a pixel of ``figS_maldi_anatomy_*`` lives in this module
and nowhere else: the extraction (``pipelines/maldi/raw_extraction/extract_family.py``),
the generator (``scripts/neuropeptides/si_maldi_anatomy.py``) and the caption
(:func:`caption`) all read it, so the printed processing note cannot drift from
the code.

Chain, raw file to figure (``pipelines/maldi/raw_extraction/README.md``):
imzML/ibd (site key ``maldi_raw``) -> ``build_cache.py`` offsets ->
``seg_grid.py`` + ``import_regions.py`` pixel regions -> ``make_slices.py`` +
``paste_align.py`` aligned panel (section order ``z_slice`` and the rigid
slide->aligned transform) -> ``extract_family.py`` per-pixel family sums
(``ion_out/family/family_<id>.parquet``) -> the generator.

MALDI is qualitative: the figure shows where each peptide is, not how much.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Extraction (extract_family.py)
# --------------------------------------------------------------------------
#: Exact geometric m/z node grid: node k holds m/z MZ0 * (1 + 5 ppm)^(k + phase).
GRID_PPM = 5.0
GRID_R = float(np.log1p(GRID_PPM * 1e-6))
GRID_MZ0 = 700.0
#: Spectra (seeded draw of tissue pixels) the grid phase is estimated from.
PHASE_SPECTRA = 200
PHASE_SEED = 0

#: Neutral-mass shifts of the adduct / oxidation forms summed into a family.
D_O = 15.99491
D_NA = 21.98194
D_K = 37.95588
ISOTOPE_DA = 1.00335
MODS = (
    ("", 0.0),
    ("+O", D_O),
    ("+2O", 2 * D_O),
    ("+Na", D_NA),
    ("+O+Na", D_O + D_NA),
    ("+2O+Na", 2 * D_O + D_NA),
    ("+K", D_K),
    ("+O+K", D_O + D_K),
)
#: Isotope peaks searched per member: 0 = monoisotopic, 1 = M+1.
ISOTOPES = (0, 1)
#: Family -> [M+H]+ of the unmodified peptide (readout masses of the panel).
FAMILIES = {
    "sNPF": 974.5894,
    "Tk993": 993.4757,
    "Tk1002": 1002.476,
    "Tk1061": 1061.5244,
}
#: Single-window context ion (a lipid, not a peptide): apex fixed at the node.
CONTEXT = {"lipid725": 725.5573}
#: Further focal ions, extracted like a one-member family ([M+H]+ only, apex
#: searched +-APEX_SEARCH nodes) but not plotted: m/z measured from the
#: untargeted scan (their identity is open). Add a name and mass here and re-run
#: extract_family.sh to get its ``<name>_core`` / ``<name>_flank`` columns; list
#: its column in BLOCKS (viridis row) or OVERLAY_CHANNELS to draw it.
SINGLE_IONS = {"ion996": 996.572, "ion1012": 1012.545}
#: Every extracted group; a family has all MODS x ISOTOPES members, a single
#: ion only its [M+H]+ monoisotopic peak.
GROUPS = {**FAMILIES, **SINGLE_IONS}


def group_members(name):
    """[(label, mass shift, isotope)] searched for one group."""
    if name in FAMILIES:
        return [(lab, d, q) for lab, d in MODS for q in ISOTOPES]
    return [("", 0.0, 0)]


#: Untargeted foci-vs-rest scan (denovo_scan.py): foci = top (100 - SCAN_FOCI_PCT)
#: percent of Tk_all_core or sNPF_core, rest = pixels below the SCAN_REST_PCT
#: percentile of both; SCAN_NSAMPLE pixels drawn (seeded) from each class.
SCAN_SEED = 20
SCAN_NSAMPLE = 6000
SCAN_FOCI_PCT = 99.0
SCAN_REST_PCT = 90.0
SCAN_MIN_OCC = 0.05  # a node needs a centroid in >5 % of foci spectra to be listed
SCAN_MATCH_DA = 0.02  # a target is matched to the best node within this mass
SCAN_FOCAL_LFC = 1.0  # focal = log2 foci/rest enrichment at or above this
#: Targets checked against the scan. SIFamide and allatostatin are the ones the
#: figure does not draw because they sit at background (their [M+H]+ masses).
SCAN_TARGETS = {
    **FAMILIES,
    **SINGLE_IONS,
    "AstA": 869.4628,
    "SIFamide1": 1395.7531,
    "SIFamide_1005": 1005.5516,
    "SIFamide_1324": 1324.7160,
}

#: Nodes read either side of each member's node (+-10 nodes = +-50 ppm).
HALF = 10
#: Core window = apex +- CORE_HALF nodes (3 nodes, ~15 ppm). Flank = nodes
#: CORE_HALF+FLANK_GAP .. CORE_HALF+FLANK_SPAN from the apex, rescaled to the
#: core width (a matched off-peak background).
CORE_HALF = 1
FLANK_GAP = 3
FLANK_SPAN = 8
#: Apex search either side of the nominal node (+-2 nodes = +-10 ppm).
APEX_SEARCH = 2
#: A member is kept when its focus-minus-tissue excess (summed intensity per
#: pixel, 3-node box) exceeds EXCESS_MIN and EXCESS_RATIO x the tissue level,
#: and its apex is more than DUP_NODES from every member already kept.
EXCESS_MIN = 8.0
EXCESS_RATIO = 0.5
DUP_NODES = 2
#: Focus pixels (used only to pick members and apexes): top 100-FOCUS_PCT %
#: of each section's smoothed sNPF + Tk993 signal (+-FOCUS_NODES nodes).
FOCUS_PCT = 98.5
FOCUS_NORM_PCT = 99.5
FOCUS_SIGMA = 1.5
FOCUS_NODES = 3
#: Members and apexes are chosen on the even-z "train" sections only
#: (every TRAIN_STEP-th section of those with >= MIN_SECTION_PX pixels, in z
#: order) and applied to every pixel, so selection never sees the odd sections.
TRAIN_STEP = 2
MIN_SECTION_PX = 6000
#: Pixels per work block (fixed, so the order of summation is fixed).
BLOCK = 600

# --------------------------------------------------------------------------
# Figure (si_maldi_anatomy.py)
# --------------------------------------------------------------------------
SEED = 0
UM_BINNED = 40  # whole-section view
UM_NATIVE = 20  # zoom view (acquisition pitch)
MIN_BIN_FILL_40 = 2  # of the 4 native pixels of a 40 um bin
ZOOM_UM = 800
FOCUS_PCT_ZOOM = 99.3  # zoom window centred on the combined sNPF + Tk foci
ZOOM_SEARCH = 14  # native pixels the window may move to stay on tissue

#: Sections shown, rostral to caudal (ordered by the aligned z at run time).
SECTIONS = {
    "worker": ("r2c9", "r3c10", "r4c4", "r4c10"),
    "queen": ("r1c7", "r1c9", "r4c10", "r4c11"),
}

#: Viridis blocks: readout column, panel title. Unsubtracted counts, light
#: smoothing, pixels drawn unsmoothed ("nearest").
BLOCKS = (
    ("sNPF_core", "sNPF v1 amide (m/z 974.589 family)"),
    ("Tk993_core", "Tachykinin (m/z 993.476 family)"),
    ("Tk1061_core", "Tachykinin (m/z 1061.524 family, candidate ARMGFHGMR-amide)"),
)
VIRIDIS = dict(lo=5.0, hi=99.0, gamma=0.6, sigma40=0.5, sigma20=0.7)

#: Overlay: (core column, flank column, label, RGB). The lipid is a context ion,
#: not a peptide, and is drawn without flank subtraction.
OVERLAY_CHANNELS = (
    (
        "Tk_all_core",
        "Tk_all_flank",
        "tachykinins (993 + 1002 + 1061 families)",
        (1.0, 0.10, 0.10),
    ),
    ("sNPF_core", "sNPF_flank", "sNPF v1 amide (974)", (0.10, 0.80, 1.0)),
    ("lipid725", None, "lipid m/z 725 (not a peptide)", (1.0, 0.85, 0.05)),
)
OVERLAY = dict(
    lo=30.0, hi=99.7, gamma=0.8, sigma40=1.2, sigma20=1.5, flank_scale=1.0,
    interpolation="bicubic",
)  # fmt: skip

#: Raw readouts the family parquet holds beside px, py, region_id, region_name.
FAMILY_COLUMNS = (
    *[f"{g}_{k}" for g in GROUPS for k in ("core", "flank")],
    "Tk_all_core",
    "Tk_all_flank",
    *CONTEXT,
)


def caption(caste: str) -> str:
    """Caption + processing note for one brain, assembled from the constants."""
    v, o = VIRIDIS, OVERLAY
    secs = ", ".join(SECTIONS[caste])
    return (
        f"MALDI imaging of single sections of the {caste} brain, rostral to caudal "
        f"({secs}). A-C, sNPF v1 amide ([M+H]+ 974.589) and two tachykinin "
        f"families (993.476; 1061.524, candidate ARMGFHGMR-amide), each drawn on "
        f"its own colour scale; below each row, a {ZOOM_UM} um window on the "
        f"compact signal foci. D, tachykinins (red) and sNPF (cyan) overlaid, "
        f"white where they coincide, with a lipid ion (m/z 725, yellow; not a "
        f"peptide) for tissue context. The foci are the putative mushroom-body "
        f"calyx region, by position and by comparison with the Xenium arm; MALDI "
        f"alone does not identify the structure. SIFamide and allatostatin have no "
        f"focal peak in an untargeted foci-versus-rest scan of the raw spectra "
        f"(both at background in both brains) and are not shown. Location only: no "
        f"amount and no caste comparison is drawn from these panels. "
        f"Processing: each peptide is the sum of {2 * CORE_HALF + 1}-node "
        f"({GRID_PPM:g} ppm nodes) windows at the measured apex over its "
        f"[M+H]+, +O, +2O, +Na, +K forms and M+1, in native {UM_NATIVE} um "
        f"pixels, with no total-ion-count normalisation. A-C: no background "
        f"subtraction; Gaussian sigma {v['sigma40']:g} bin ({UM_BINNED} um bins, "
        f"whole section) and {v['sigma20']:g} pixel (zoom); colour from the "
        f"{v['lo']:g}th to the {v['hi']:g}th percentile of tissue pixels per "
        f"peptide and brain, gamma {v['gamma']:g}; pixels drawn unsmoothed. "
        f"D: the flank background (a matched off-peak window) subtracted from "
        f"the tachykinin and sNPF windows; Gaussian sigma {o['sigma40']:g} bin "
        f"(whole section) and {o['sigma20']:g} pixel (zoom); colour from the "
        f"{o['lo']:g}th to the {o['hi']:g}th percentile, gamma {o['gamma']:g}; "
        f"{o['interpolation']} display interpolation. Sections were chosen for "
        f"clear foci."
    )

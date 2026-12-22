"""Figure artwork spells the five Kenyon populations with the atlas labels.

``bimp_st.nine_region_common.KC_POPULATION_DISPLAY`` is the one source; every
script that prints a population name takes it from there, never a short code
("KC-l", "Other KC", "Large-type KCs").
"""

import re

import pytest

from bimp_st.nine_region_common import KC_POPULATION_DISPLAY

FIVE = ["Large-type", "Middle-type", "Small-type", "Class II", "Other Kenyon cells"]
FULL = [
    "Large-type Kenyon cells",
    "Middle-type Kenyon cells",
    "Small-type Kenyon cells",
    "Class II Kenyon cells",
    "Other Kenyon cells",
]


def _flat(s):
    return re.sub(r"-?\s*\n\s*", lambda m: "-" if "-" in m.group() else " ", s)


def test_shared_source_is_the_five_labels():
    assert [KC_POPULATION_DISPLAY[f] for f in FULL] == FIVE


def test_kc_subtypes_data_short():
    m = pytest.importorskip("kenyon.kc_subtypes_data")
    assert [m.TYPE_SHORT[f] for f in FULL] == FIVE


def test_caste_de_names():
    m = pytest.importorskip("caste_de.fig_caste_de")
    assert [m.NAME[f] for f in FULL] == FIVE


def test_volcano_names():
    from bimp_st.paths import BIMP_GENE_LOOKUP

    if not BIMP_GENE_LOOKUP.exists():
        pytest.skip("needs the analysis results (gene lookup table)")
    m = pytest.importorskip("caste_de.si_caste_de_volcanoes")
    keys = ["KC-l", "KC-m", "KC-s", "KC-II", "KC-o"]
    assert [m.LAB[k] for k in keys] == FIVE
    assert [m.LABE[k] for k in keys] == FIVE
    assert [_flat(m.HEAD[k]) for k in keys] == [
        "Large-type",
        "Middle-type",
        "Small-type",
        "Class II",
        "Other Kenyon cells",
    ]


def test_projection_null_legend():
    m = pytest.importorskip("kenyon.si_kc_projection_null")
    assert [m.TLAB[t] for t in m.TYPES] == FIVE[:4]

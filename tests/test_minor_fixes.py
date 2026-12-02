"""Regression tests for the minor-fix batch (reference scale, RP filter)."""

import pandas as pd


def test_rp_pattern_new_nomenclature():
    from caste_de.cytoplasmic_axis_control import RP_PATTERN

    desc = pd.Series(
        [
            "ribosomal protein L7",
            "stubarista 40S ribosomal protein S3",
            "large ribosomal subunit protein eL34",
            "small ribosomal subunit protein uS8A",
            "large ribosomal subunit protein uL23-like",
            "small ribosomal subunit protein uS3m-like",
            "large ribosomal subunit protein mL62",
            "mitochondrial ribosomal protein L12",
            "ribosomal protein S6 kinase beta-1",
        ]
    )
    m = desc.str.match(RP_PATTERN) & ~desc.str.contains("kinase|mitochondrial")
    assert m.tolist() == [True, True, True, True, True, False, False, False, False]

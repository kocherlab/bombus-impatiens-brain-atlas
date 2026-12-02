"""'No Tangram label' must never collide with the renamed cluster's display name."""

import numpy as np
import pandas as pd

from bimp_st import cluster_labels as cl


def test_sentinel_is_not_the_renamed_cluster():
    name = cl.display_type(cl.UNRESOLVED_TYPE_KEY)
    assert name == "Unknown"
    assert cl.UNLABELED_SENTINEL != name
    printed = {cl.display_type(k) for k in cl.SNRNA_CLUSTER_INFO}
    assert cl.UNLABELED_SENTINEL not in printed
    ct = pd.Series(
        [name, cl.UNRESOLVED_TYPE_KEY, "Glia", cl.UNLABELED_SENTINEL, np.nan]
    )
    assert cl.unlabeled_mask(ct).tolist() == [False, False, False, True, True]


def test_legacy_unknown_only_where_requested():
    ct = pd.Series(["Unknown", "KC-l", np.nan])
    assert cl.unlabeled_mask(ct).tolist() == [False, False, True]
    assert cl.unlabeled_mask(ct, legacy_unknown=True).tolist() == [True, False, True]

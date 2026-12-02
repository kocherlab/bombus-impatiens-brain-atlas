"""Cell-type vote rules (bimp_st.cluster_labels)."""

import numpy as np
import pandas as pd
import pytest

from bimp_st import cluster_labels as cl


class Obs:
    """Minimal AnnData stand-in: the votes only touch .obs and .n_obs."""

    def __init__(self, obs: pd.DataFrame):
        self.obs = obs.copy()
        self.n_obs = len(obs)


def one_cluster(labels, **cols):
    return Obs(
        pd.DataFrame(
            {"leiden": ["0"] * len(labels), "tangram_cell_type": labels, **cols}
        )
    )


def test_hierarchical_vote_names_a_clear_fine_winner():
    a = one_cluster(["Perineurial glia"] * 7 + ["Hemocytes"] * 3)
    cl.hierarchical_vote(a, dst="v")
    assert a.obs.v.iloc[0] == "Perineurial glia"


def test_exact_tie_is_undecided_at_fine_level_and_order_invariant():
    labels = ["Perineurial glia", "Perineurial glia", "Hemocytes", "Hemocytes"]
    out = []
    for order in (labels, labels[::-1]):
        a = one_cluster(order)
        cl.hierarchical_vote(a, dst="v")
        out.append(a.obs.v.iloc[0])
    assert out[0] == out[1]
    assert out[0] not in ("Perineurial glia", "Hemocytes")


def test_kenyon_fine_types_are_capped_to_the_pooled_name():
    a = one_cluster(["Large-type Kenyon cells"] * 9 + ["Hemocytes"])
    cl.hierarchical_vote(a, dst="v")
    assert a.obs.v.iloc[0] == "Kenyon cells"


def test_missing_labels_never_win_a_vote():
    a = one_cluster([np.nan, np.nan, np.nan, "Hemocytes"])
    cl.cluster_vote(a, dst="v")
    assert a.obs.v.iloc[0] == "Hemocytes"


def test_cluster_vote_below_purity_is_mixed():
    a = one_cluster(["Hemocytes", "Photoreceptors", "Perineurial glia", "Optic lobe"])
    cl.cluster_vote(a, min_purity=0.5, dst="v")
    assert a.obs.v.iloc[0] == "Mixed"


def test_anatomy_vote_treats_untraced_flags_as_outside():
    flags = pd.array([True, None, None, False], dtype="boolean")
    a = one_cluster(["Hemocytes"] * 4, in_lamina=flags)
    cl.anatomy_guided_vote(a, dst="v")
    assert a.obs.v.iloc[0] != "Optic lobe"


@pytest.mark.parametrize("base", ["flat", "hierarchical"])
def test_anatomy_vote_overrides_inside_optic_anatomy(base):
    a = one_cluster(["Hemocytes"] * 4, in_lamina=pd.array([True] * 4, dtype="boolean"))
    cl.anatomy_guided_vote(a, dst="v", base=base)
    assert a.obs.v.iloc[0] == "Optic lobe"


def test_spatial_helpers_are_total():
    assert cl.get_spatial_short(3) == "S3"
    assert cl.get_spatial_short("Medulla") == "Medulla"
    assert cl.get_spatial_color("not a cluster") == "#999999"
    assert cl.get_spatial_color(0) == cl.get_spatial_color(cl.SPATIAL_N_CLUSTERS)


def test_canonical_palette_colours_are_unique():
    from bimp_st.cluster_labels import _CANONICAL_COLORS

    seen: dict[str, str] = {}
    for name, col in _CANONICAL_COLORS.items():
        assert col.lower() not in seen, f"{name} shares {col} with {seen[col.lower()]}"
        seen[col.lower()] = name


def test_lateral_pn_keeps_its_own_colour_in_pooled_figures():
    from bimp_st.cluster_labels import (
        get_canonical_color,
        get_pooled_color,
    )

    lat = "Lateral projection neurons"
    assert get_pooled_color(lat) == get_canonical_color(lat)
    assert get_pooled_color(lat) != get_pooled_color("Projection neurons")
    assert get_pooled_color(lat) != get_canonical_color(
        "Anterodorsal projection neurons"
    )


def test_glial_subtypes_have_distinct_pooled_colours():
    from bimp_st.cluster_labels import get_canonical_color, get_pooled_color

    subtypes = [
        "Astrocyte-like glia",
        "Cortex glia",
        "Perineurial glia",
        "Subperineurial glia",
        "Other glia",
    ]
    cols = [get_pooled_color(n).lower() for n in subtypes]
    assert len(set(cols)) == len(cols), dict(zip(subtypes, cols, strict=True))
    for n in subtypes:
        assert get_pooled_color(n) == get_canonical_color(n)
    assert get_pooled_color("Perineurial glia") == "#2E8B8B"


def test_renamed_reference_cluster_prints_one_name():
    """The renamed cluster keeps its data key and prints UNRESOLVED_TYPE_NAME
    everywhere, apart from the vote's undecided label."""
    from bimp_st import cluster_labels as cl

    key, name = cl.UNRESOLVED_TYPE_KEY, cl.UNRESOLVED_TYPE_NAME
    assert key in cl.CANONICAL_ORDER and cl.get_pooled(key) == key
    assert cl.get_pooled_short(key) == name
    assert cl.display_type(key) == name
    assert cl.display_type("Anterodorsal\n projection neurons") == (
        "Anterodorsal projection neurons"
    )
    assert cl.get_short(key) == name
    assert cl.get_pooled_display(key) == cl.get_canonical_display(key) == name
    assert cl.DISPLAY_NAME_OVERRIDES[key] == name
    assert cl.MIXED_DISPLAY != name
    assert not name.startswith("Other")  # beside Other glia / neurons / KC
    grey = {cl.get_pooled_color("Mixed"), cl.get_canonical_color("Other Kenyon cells")}
    assert cl.get_pooled_color(key) not in grey


# ── the unresolved cluster is its own pooled group ──────────────────────────

KEY = cl.UNRESOLVED_TYPE_KEY
ADPN = "Anterodorsal projection neurons"


def test_unresolved_cluster_is_its_own_pooled_group():
    assert cl.get_pooled(KEY) == KEY
    assert cl.POOL_MAP[KEY] == KEY
    # last, so the groups before it (and fits ordered by them) keep their order
    assert cl.POOLED_ORDER[-1] == KEY
    assert cl.POOLED_ORDER.count(KEY) == 1
    assert cl.get_pooled_color(KEY) == cl.UNRESOLVED_TYPE_COLOR
    assert cl.get_pooled_display(KEY) == cl.UNRESOLVED_TYPE_NAME
    # never the bare legacy sentinel, which unlabeled_mask strips
    assert KEY != cl._LEGACY_UNLABELED
    assert not cl.unlabeled_mask([KEY], legacy_unknown=True).any()


def test_projection_neurons_pool_only_anterodorsal():
    members = {k for k, g in cl.POOL_MAP.items() if g == "Projection neurons"}
    assert members == {ADPN}
    assert set(cl.POOL_MAP.values()) == set(cl.POOLED_ORDER)


def _three_clusters():
    """0: key by purity; 1: key by the lead rule; 2: split key / ADPN."""
    lab = (
        [KEY] * 7
        + ["Perineurial glia"] * 3
        + [KEY] * 9
        + [ADPN] * 6
        + ["Hemocytes"] * 5
        + ["Other neurons"] * 5
        + [KEY] * 3
        + [ADPN] * 3
        + ["Hemocytes"] * 2
        + ["Other neurons"] * 2
    )
    leiden = ["0"] * 10 + ["1"] * 25 + ["2"] * 10
    return Obs(pd.DataFrame({"leiden": leiden, "tangram_cell_type": lab}))


def test_hierarchical_vote_fine_labels_unchanged_pooled_fallback_renamed(
    monkeypatch,
):
    """Same fine labels as when the key pooled with PNs; only the pooled
    fallback of a key+ADPN cluster moves (it is no longer a PN majority)."""
    a = _three_clusters()
    new = cl.hierarchical_vote(a, dst="v")
    assert new.loc["0", "label"] == KEY and new.loc["0", "pooled_top"] == KEY
    assert new.loc["1", "label"] == KEY and new.loc["1", "why"].startswith("fine lead")
    assert new.loc["1", "pooled_top"] == KEY
    assert new.loc["2", "label"] == "Mixed"

    monkeypatch.setitem(cl.POOL_MAP, KEY, "Projection neurons")
    b = _three_clusters()
    old = cl.hierarchical_vote(b, dst="v")
    assert list(old.loc[["0", "1"], "label"]) == [KEY, KEY]
    assert (
        old.loc["0", "pooled_top"]
        == old.loc["1", "pooled_top"]
        == ("Projection neurons")
    )
    # the old pooled fallback: key + ADPN together were a PN majority
    assert old.loc["2", "label"] == "Projection neurons"
    assert old.loc["2", "why"].startswith("pooled purity")

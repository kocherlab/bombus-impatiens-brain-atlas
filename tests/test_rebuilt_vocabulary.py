"""Code that assumed the legacy 32-cluster vote (a Mixed block, no photoreceptor
or projection-neuron cluster) works on the rebuilt vote."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from bimp_st import paths

REPO = Path(__file__).resolve().parents[1]
REBUILT_VOTE = (
    REPO
    / "tests"
    / "data"
    / (f"canonical_cluster_vote_{paths.REBUILT_TANGRAM_TAG}.tsv")
)


def _list_literal(rel, name):
    """Value of a module-level list assignment, read without importing."""
    tree = ast.parse((REPO / rel).read_text())
    env = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
            if isinstance(node.value, ast.List):
                out = []
                for e in node.value.elts:
                    if isinstance(e, ast.Constant):
                        out.append(e.value)
                    elif isinstance(e, ast.Starred) and isinstance(e.value, ast.Name):
                        out.extend(env.get(e.value.id, []))
                    elif isinstance(e, ast.Name):
                        out.append(env.get(e.id, e.id))
                env[tgt] = out
            elif isinstance(node.value, ast.Constant):
                env[tgt] = node.value.value
    return env[name]


def _rebuilt_labels():
    return set(pd.read_csv(REBUILT_VOTE, sep="\t")["hier"].astype(str))


def test_every_rebuilt_vote_label_is_displayable():
    from bimp_st.cluster_labels import POOLED_ORDER

    labels = _rebuilt_labels()
    assert {"Lateral projection neurons", "Photoreceptors"} <= labels
    rel = "scripts/regions/caste_comparison_sccoda.py"
    display = set(POOLED_ORDER)
    display |= set(_list_literal(rel, "FINE_PN")) | set(_list_literal(rel, "FINE_GLIA"))
    display.add("Mixed")
    assert labels <= display, labels - display
    classes = set(
        _list_literal(
            "scripts/regions/fig_caste_comparison.py", "CLUSTER_VOTE_RESOLVED"
        )
    )
    assert labels <= classes, labels - classes


def test_vote_composition_checks_the_label_table_not_a_mixed_pin(tmp_path):
    import importlib

    t = importlib.import_module("regions.caste_comparison_tables")
    obs = pd.DataFrame({"slice_name": ["a", "a", "b"], "cell_id": ["1", "2", "1"]})
    table = tmp_path / "cell_labels.parquet"
    obs.assign(cluster_vote=["Kenyon cells", "Glia", "Optic lobe"]).to_parquet(table)
    t.check_against_label_table(obs, ["Kenyon cells", "Glia", "Optic lobe"], table)
    with pytest.raises(AssertionError, match="vote differently"):
        t.check_against_label_table(obs, ["Kenyon cells", "Mixed", "Optic lobe"], table)
    with pytest.raises(AssertionError, match="order differs"):
        t.check_against_label_table(obs.iloc[::-1], ["x"] * 3, table)
    src = (REPO / "scripts/regions/caste_comparison_tables.py").read_text()
    assert "MIXED_FRAC" not in src and "MIXED_TOL" not in src


def test_sankey_fine_caption_is_computed_from_its_tables():
    import importlib

    s = importlib.import_module("identity.celltype_anatomy_sankey")
    tab = pd.DataFrame(
        {"Lamina": [80, 20, 0], "Lobula": [10, 30, 60], "Medulla": [5, 5, 90]},
        index=["Subperineurial glia", "Astrocyte-like glia", "Optic lobe"],
    )
    dec = pd.DataFrame(
        {
            "leiden": ["0", "1"],
            "n": [100, 200],
            "fine_top": ["Optic lobe", "Astrocyte-like glia"],
            "fine_purity": [0.9, 0.45],
            "fine_runner": ["x", "Optic lobe"],
            "fine_runner_frac": [0.05, 0.15],
            "why": ["fine purity 0.900", "fine lead 3.00x"],
        }
    )
    cont = pd.DataFrame(
        {"Lamina": [10, 30], "Lobula": [0, 60]},
        index=pd.MultiIndex.from_tuples([("0", "a"), ("1", "b")]),
    )
    text = s.fine_panel_text(tab, dec, cont, 0.0, [])
    assert "Subperineurial glia are 80% of lamina cells" in text
    assert "Astrocyte-like glia are 60% of lobula cells" not in text
    assert "Optic lobe are 60% of lobula cells" in text
    assert "wins medulla" in text
    assert "90.0% under a flat 50% purity floor" in text
    assert "cluster 1 is Astrocyte-like glia" in text
    src = (REPO / "scripts/identity/celltype_anatomy_sankey.py").read_text()
    for stale in ("88% of lamina", "38.8%", "0.484"):
        assert stale not in src


def test_leiden_stability_reads_the_picked_resolution_and_keys_its_cache(
    tmp_path, monkeypatch
):
    import importlib

    m = importlib.import_module("atlas.si_leiden_stability")
    src = (REPO / "scripts/atlas/si_leiden_stability.py").read_text()
    assert "PICKED_RES = 2.8" not in src and '"r = 2.8' not in src
    if paths.SPATIAL_COMBINED.exists():
        assert m.picked() == (2.2, 30)  # the rebuilt object's uns['leiden_sweep']
    monkeypatch.setattr(m, "source_key", lambda: "aaa")
    d = tmp_path / "ref"
    d.mkdir()
    m.check_source(d)  # stamps an empty dir
    assert (d / "source_key.txt").read_text().strip() == "aaa"
    m.check_source(d)  # same object: fine
    monkeypatch.setattr(m, "source_key", lambda: "bbb")
    with pytest.raises(SystemExit, match="another object"):
        m.check_source(d)
    old = tmp_path / "old"
    old.mkdir()
    (old / "labels_r2.8.npy").write_bytes(b"")
    with pytest.raises(SystemExit, match="no source_key"):
        m.check_source(old)


def test_fig1_kc_box_is_tied_to_its_aligned_frame():
    import importlib
    import json

    pytest.importorskip("scanpy")
    m = importlib.import_module("atlas.fig_atlas_overview")
    spec = json.loads((REPO / "scripts/atlas/fig1_kc_box.json").read_text())
    q = spec["queen"]
    m.check_kc_box("queen", q["frame_key"], q["n_cells"], q["pct_in_kc_ic"], spec)
    with pytest.raises(SystemExit, match="another aligned frame"):
        m.check_kc_box("queen", "0" * 32, q["n_cells"], q["pct_in_kc_ic"], spec)
    with pytest.raises(SystemExit, match="holds"):
        m.check_kc_box("queen", q["frame_key"], q["n_cells"] * 2, 72, spec)
    with pytest.raises(SystemExit, match="in_kc_ic"):
        m.check_kc_box("queen", q["frame_key"], q["n_cells"], 50.0, spec)
    if paths.ALIGNED_QUEEN.exists():
        from bimp_st.robust_align import aligned_frame_key

        assert aligned_frame_key(paths.ALIGNED_QUEEN) == q["frame_key"]


def test_scCODA_display_vocabulary_has_no_duplicates():
    """The unresolved cluster is a POOLED_ORDER group; listing it in FINE_PN
    as well would give the scCODA table two columns of the same name."""
    from bimp_st.cluster_labels import POOLED_ORDER, UNRESOLVED_TYPE_KEY

    rel = "scripts/regions/caste_comparison_sccoda.py"
    fine = _list_literal(rel, "FINE_PN") + _list_literal(rel, "FINE_GLIA")
    assert UNRESOLVED_TYPE_KEY not in fine
    order = [*POOLED_ORDER, *fine, "Mixed"]
    assert len(order) == len(set(order))

"""Per-cell labels from single seeds: output naming and the across-seed mean."""

import importlib.util
import json

import pandas as pd
import pytest

from bimp_st import paths

REPO = paths.REPO


def _mod():
    spec = importlib.util.spec_from_file_location(
        "psm", REPO / "scripts/identity/percell_seed_mean.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_percell_mean_name(tmp_path):
    assert paths.percell_mean(tmp_path / "a.json").name == "a__tenseed.json"
    assert paths.percell_mean(tmp_path / "d").name == "d__tenseed"


def test_mean_csv_aligns_rows_by_key(tmp_path):
    m = _mod()
    a = pd.DataFrame({"gene": ["x", "y"], "v": [1.0, 3.0], "top": ["A", "B"]})
    b = pd.DataFrame({"gene": ["y", "x"], "v": [5.0, 2.0], "top": ["B", "C"]})
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    out = tmp_path / "o.csv"
    m.mean_csv([pa, pb], out)
    got = pd.read_csv(out).set_index("gene")
    assert got.loc["x", "v"] == 1.5 and got.loc["y", "v"] == 4.0
    assert got.loc["x", "top"] == "A"  # non-numeric: first seed's value


def test_mean_csv_quantity_value_table(tmp_path):
    m = _mod()
    a = pd.DataFrame({"quantity": ["n", "flag"], "value": ["10", "True"]})
    b = pd.DataFrame({"quantity": ["n", "flag"], "value": ["20", "True"]})
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    out = tmp_path / "o.csv"
    m.mean_csv([pa, pb], out)
    got = pd.read_csv(out).set_index("quantity")["value"]
    assert float(got["n"]) == 15.0 and str(got["flag"]) == "True"


def test_mean_json(tmp_path):
    m = _mod()
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps({"x": 1.0, "s": "keep", "d": {"y": 2}}))
    pb.write_text(json.dumps({"x": 3.0, "s": "other", "d": {"y": 4}}))
    out = tmp_path / "o.json"
    m.mean_json([pa, pb], out)
    got = json.loads(out.read_text())
    assert got["x"] == 2.0 and got["s"] == "keep" and got["d"]["y"] == 3.0


def test_mean_csv_refuses_unkeyed_positional_rows(tmp_path):
    # a constant leading column and a label column that reorders between
    # seeds: matching rows by position would mix the labels
    m = _mod()
    a = pd.DataFrame({"brain": ["q", "q"], "label": ["A", "B"], "v": [1.0, 2.0]})
    b = pd.DataFrame({"brain": ["q", "q"], "label": ["B", "A"], "v": [3.0, 4.0]})
    a["flag"] = ["1", "x"]
    b["flag"] = ["x", "1"]
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    with pytest.raises(ValueError, match="cannot be matched"):
        m.mean_csv([pa, pb], tmp_path / "o.csv")


def _write_seeds(tmp_path, objs):
    ps = []
    for i, o in enumerate(objs):
        p = tmp_path / f"s{i}.json"
        p.write_text(json.dumps(o))
        ps.append(p)
    return ps


def test_mean_json_matches_records_by_label_not_position(tmp_path):
    # a ranking sorted by a value that changes between seeds: averaging by
    # position would mix the labels
    m = _mod()
    s0 = {"ranking": [{"label": "A", "n": 10.0}, {"label": "B", "n": 1.0}]}
    s1 = {"ranking": [{"label": "B", "n": 3.0}, {"label": "A", "n": 20.0}]}
    s2 = {"ranking": [{"label": "A", "n": 30.0}, {"label": "B", "n": 5.0}]}
    out = tmp_path / "o.json"
    m.mean_json(_write_seeds(tmp_path, [s0, s1, s2]), out)
    got = {r["label"]: r["n"] for r in json.loads(out.read_text())["ranking"]}
    assert got == {"A": 20.0, "B": 3.0}
    sd = json.loads(out.with_name("o__sd.json").read_text())["ranking"]
    assert [r["n"] for r in sd] == [10.0, 2.0]  # first seed's order


def test_mean_json_record_key_skips_free_text(tmp_path):
    # 'test' repeats, 'note' changes between seeds: the key is (test, quantity)
    m = _mod()

    def recs(vals, notes):
        return [
            {"test": "D", "quantity": q, "value": v, "note": n}
            for q, v, n in zip(["x", "y"], vals, notes, strict=True)
        ]

    s0 = recs([1.0, 2.0], ["a", "b"])
    s1 = list(reversed(recs([3.0, 4.0], ["c", "d"])))
    out = tmp_path / "o.json"
    m.mean_json(_write_seeds(tmp_path, [s0, s1]), out)
    got = json.loads(out.read_text())
    assert [(r["quantity"], r["value"], r["note"]) for r in got] == [
        ("x", 2.0, "a"),
        ("y", 3.0, "b"),
    ]


def test_mean_json_unkeyable_records_fail(tmp_path):
    m = _mod()
    s0 = {"r": [{"label": "A", "n": 1.0}, {"label": "B", "n": 2.0}]}
    s1 = {"r": [{"label": "A", "n": 1.0}, {"label": "C", "n": 2.0}]}
    with pytest.raises(ValueError, match="cannot be averaged"):
        m.mean_json(_write_seeds(tmp_path, [s0, s1]), tmp_path / "o.json")
    s2 = {"r": [{"n": 1.0}, {"n": 2.0}]}
    with pytest.raises(ValueError, match="cannot be averaged"):
        m.mean_json(_write_seeds(tmp_path, [s2, s2]), tmp_path / "o.json")


def test_mean_json_numeric_vector_is_positional(tmp_path):
    m = _mod()
    out = tmp_path / "o.json"
    m.mean_json(_write_seeds(tmp_path, [{"v": [1.0, 2.0]}, {"v": [3.0, 6.0]}]), out)
    assert json.loads(out.read_text())["v"] == [2.0, 4.0]

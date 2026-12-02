"""The seed-consensus alignment (bimp_st.robust_align): pure-numpy parts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bimp_st import robust_align as ra


def rot(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def rows(pair, phis, proper=None):
    """Per-seed fit rows of one pair (seed = position, 0-based)."""
    proper = [True] * len(phis) if proper is None else proper
    return pd.DataFrame(
        {
            "pair": pair,
            "seed": range(len(phis)),
            "proper": proper,
            "phi_proper_deg": phis,
        }
    )


def test_wrap_and_circular_median_across_the_seam():
    assert ra.wrap(190.0) == pytest.approx(-170.0)
    assert ra.wrap(-180.0) == pytest.approx(-180.0)
    med = ra.circ_median([179.0, -179.0, 178.0, -178.0, 180.0])
    assert abs(ra.wrap(med - 180.0)) <= 2.0


def test_rule_range():
    assert ra.rule_ok(-20.0, 20.0, False)
    assert not ra.rule_ok(21.0, 20.0, False)
    assert not ra.rule_ok(90.0, 20.0, False)
    assert ra.rule_ok(-90.0, 20.0, True)
    assert not ra.rule_ok(60.0, 20.0, True)


def test_procrustes_recovers_rotation_and_flags_mirror_plans():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 2)) * [5.0, 2.0]
    a -= a.mean(0)
    n = len(a)
    pi = np.eye(n) / n
    xt = a @ rot(-17.0)  # (xt - ct) @ Q.T == a  with Q = R(-17)
    q, det, _, cs, ct = ra.procrustes(pi, a, xt + 40.0)
    assert det > 0
    assert np.degrees(np.arctan2(q[1, 0], q[0, 0])) == pytest.approx(-17.0)
    assert ct == pytest.approx([40.0, 40.0], abs=1e-9)
    mirrored = a * [1.0, -1.0]  # the plan pairs each cell with its mirror image
    q, det, _, _, _ = ra.procrustes(pi, a, mirrored)
    assert det < 0
    assert np.linalg.det(q) == pytest.approx(1.0)  # the corrected one is proper


def test_consensus_drops_mirror_plans_and_uses_the_median():
    phis = [10.0, 11.0, 9.0, 150.0, -40.0, 10.5, 9.5, 10.2, 8.0, 12.0]
    proper = [True, True, True, False, False, True, True, True, True, True]
    c = ra.consensus(rows(0, phis, proper), range(10), [])
    assert c["n_proper_base"] == 8
    assert not c["no_consensus"]
    assert c["phi_deg"] == pytest.approx(10.0, abs=0.6)
    assert c["phi_maxdev_deg"] < 3.0


def test_consensus_extension_seeds_only_when_base_is_short():
    phis = [5.0, 5.5] + [30.0] * 6 + [4.5, 5.2, 4.8]
    proper = [True, True] + [False] * 6 + [True, True, True]
    c = ra.consensus(rows(0, phis, proper), range(8), range(8, 11))
    assert c["seeds_used"] == [0, 1, 8]  # one extension seed reaches 3
    assert c["phi_deg"] == pytest.approx(5.0, abs=0.6)
    c = ra.consensus(rows(0, phis, [False] * 2 + [True] * 9), range(8), range(8, 11))
    assert c["seeds_used"][:3] == [2, 3, 4] and len(c["seeds_used"]) == 6


def test_consensus_without_enough_proper_plans_is_translation_only():
    c = ra.consensus(rows(0, [5.0] * 10, [True, True] + [False] * 8), range(10), [])
    assert c["no_consensus"] and np.isnan(c["phi_deg"])
    theta, kept = ra.chain([5.0, c["phi_deg"], 3.0], 20.0, False)
    assert theta == [0.0, 5.0, 0.0, 3.0]  # a gap resets the angle
    assert kept == [True, False, True]


def test_consensus_requires_every_base_seed_fitted():
    with pytest.raises(ValueError):
        ra.consensus(rows(0, [1.0, 2.0]), range(3), [])


def test_chain_composes_and_applies_the_range_rule_to_the_absolute_angle():
    theta, kept = ra.chain([8.0, 8.0, 8.0], 20.0, False)
    # 8, 16 are fine; 24 leaves the range, so that section keeps its mount angle
    assert theta == [0.0, 8.0, 16.0, 0.0]
    assert kept == [True, True, False]
    theta, kept = ra.chain([90.0, 3.0], 20.0, True)
    assert theta == [0.0, 90.0, 93.0] and all(kept)


def test_aligned_sections_coincide_for_a_synthetic_stack():
    """Known mount angles and centroids are recovered from per-pair fits."""
    rng = np.random.default_rng(1)
    base = rng.normal(size=(300, 2)) * [6.0, 3.0]
    base -= base.mean(0)
    true_theta = [0.0, 6.0, -4.0, 9.0]
    cents = [np.array([100.0 * k, -50.0 * k]) + 7 for k in range(4)]
    raw = [base @ rot(t) + c for t, c in zip(true_theta, cents, strict=True)]
    n = len(base)
    fits = []
    for p in range(3):
        for seed in range(10):
            q, det, _, _, _ = ra.procrustes(np.eye(n) / n, raw[p], raw[p + 1])
            fits.append(
                {
                    "pair": p,
                    "seed": seed,
                    "proper": det > 0,
                    "phi_proper_deg": float(np.degrees(np.arctan2(q[1, 0], q[0, 0]))),
                }
            )
    theta, cons = ra.stack_angles(pd.DataFrame(fits), 3, range(10), [], 20.0, False)
    assert theta == pytest.approx(true_theta)
    assert all(c["rotation_kept"] for c in cons)
    for k in range(4):
        out = ra.apply_transform(raw[k], raw[k].mean(0), theta[k])
        assert out == pytest.approx(base, abs=1e-9)


def test_replicate_deviation_wraps():
    d = ra.replicate_deviation([179.0, 0.0, 10.0], [-179.0, 1.5, 10.0])
    assert d == pytest.approx([2.0, 1.5, 0.0])


def test_parse_seeds():
    assert ra.parse_seeds("0-2,100-101,7") == [0, 1, 2, 100, 101, 7]


def test_align_settings_follow_the_brain_configs():
    q, w = ra.align_settings("queen"), ra.align_settings("worker")
    assert (q["subsample"], q["max_rotation"], q["allow_90"]) == (3000, 20.0, False)
    assert (w["subsample"], w["max_rotation"], w["allow_90"]) == (8000, 20.0, True)

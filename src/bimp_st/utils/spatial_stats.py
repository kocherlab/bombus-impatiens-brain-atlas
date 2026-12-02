"""Shared spatial-stats primitives (Ripley's K helpers, etc.).

Low-level building blocks used by the subcellular scripts, including
``scripts/subcellular/si_subcellular_proximity.py``; the higher-level pipelines
stay in those scripts because their data structures differ.
"""

from __future__ import annotations

import numpy as np


def cross_k_one_cell(coords_a, coords_b, radii):
    """Mean number of B neighbors within each radius of each A point.

    ``coords_a`` — (N, D) points (the A channel for one cell).
    ``coords_b`` — (M, D) points (the B channel for the same cell).
    ``radii`` — iterable of radii at which to count.

    Builds a ``scipy.spatial.KDTree`` on *coords_b* internally. Returns
    a 1D ``np.ndarray`` of length ``len(radii)`` with the mean
    (per-A-point) count of B points inside each radius. If the caller
    already has a cached tree, it should just call
    ``tree_b.query_ball_point(...)`` directly instead of this helper.
    """
    from scipy.spatial import KDTree  # lazy — scipy is a heavy import

    tree_b = KDTree(coords_b)
    return np.array(
        [tree_b.query_ball_point(coords_a, r, return_length=True).mean() for r in radii]
    )


__all__ = ["cross_k_one_cell"]

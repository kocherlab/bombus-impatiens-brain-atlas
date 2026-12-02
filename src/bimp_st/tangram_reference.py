"""Inputs of the restricted Tangram projections, on the pipeline's scale.

``pipelines/combined_atlas/tangram_mapping.py train`` feeds Tangram one depth
normalization (every cell scaled to the median total) and one transform
(``sqrt`` by default) on the spatial cells and the reference nuclei alike, with a
uniform spatial density prior and a within-block reference density. The Kenyon
projections (``scripts/kenyon/project_*.py``) map restricted queries onto
restricted references with the same recipe, so they build their inputs here, from
the same ``bimp_st.normalize`` helpers, instead of assuming a matrix scale:

* :func:`reference_input`: the snRNA reference from its counts (or, for an object
  that keeps only ``log1p(CP10k)``, from ``expm1`` of that, as the pipeline does);
* :func:`spatial_input`: the spatial object's ``X`` as the pipeline saved it
  (``uns['tangram_spatial_input']``), or rebuilt from counts; it refuses a matrix
  of unknown scale (an earlier object whose ``X`` is ``expm1`` of a log
  normalization, which is not this recipe's input);
* :func:`within_block_source_density`: the pipeline's ``cluster_density_within``.

The spatial prior is ``obs['uniform_density']`` (1 / n cells), which
``tangram2.mapping.pp_adatas`` writes; nothing here reads
``obs['rna_count_based_density']``.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import issparse

from bimp_st.normalize import (
    INPUT_TRANSFORMS,
    NormalizationError,
    counts_matrix,
    depth_normalize,
    transform_input,
)

#: The pipeline defaults (``tangram_mapping.py``: ``DEFAULT_INPUT``,
#: ``--density-prior``, ``--source-density``).
DEFAULT_INPUT = "sqrt"
DEFAULT_DENSITY_PRIOR = "uniform"
DEFAULT_SOURCE_DENSITY = "cluster_density_within"
#: ``obs`` column holding a reference nucleus's dissection (the density block).
BLOCK_COLUMN = "region"
SPATIAL_INPUT_KEY = "tangram_spatial_input"


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if issparse(x) else x)


def reference_input(adata, kind: str = DEFAULT_INPUT) -> None:
    """Set ``adata.X`` to the Tangram input of a reference, in place.

    Counts (``layers['counts']``) when present, else ``expm1`` of the stored
    ``log1p`` ``X``; one depth normalization to the median total over the genes
    held (``scanpy.pp.normalize_total``'s default, as the pipeline's reference
    side); then ``kind`` (``"sqrt"``) once.
    """
    if "counts" in adata.layers:
        x = _dense(adata.layers["counts"])
    else:
        x = np.expm1(_dense(adata.X))
    x, _, _ = depth_normalize(x)
    adata.X = transform_input(x, kind)


def spatial_input(adata, kind: str = DEFAULT_INPUT) -> None:
    """Set ``adata.X`` to the Tangram input of the spatial cells, in place.

    Call it on the WHOLE object before restricting to a query: the depth target
    is the median total over all cells, as in the pipeline, and a restricted
    query must not move it.

    ``X`` is kept when the object records that it already is ``kind``
    (``uns['tangram_spatial_input']``, written by ``tangram_mapping.py train`` and
    carried by the seed ensemble). Otherwise it is rebuilt from the counts
    (``layers['counts']``, ``.raw``, integer ``X``). An object with neither is
    refused: its ``X`` has an unknown scale.
    """
    if kind not in INPUT_TRANSFORMS:
        raise ValueError(f"kind must be one of {INPUT_TRANSFORMS}, got {kind!r}")
    have = adata.uns.get(SPATIAL_INPUT_KEY)
    if have is not None:
        if str(have) != kind:
            raise ValueError(
                f"the object's X is the {have!r} input, not {kind!r}; load it from "
                "counts instead of transforming it twice"
            )
        check_input_scale(adata.X, kind)
        return
    try:
        counts = counts_matrix(adata)
    except NormalizationError as err:
        raise ValueError(
            f"cannot tell the scale of this spatial matrix ({err}). The projections "
            "read the rebuilt Tangram object (bimp_st.paths.REBUILT_TANGRAM), whose "
            f"uns[{SPATIAL_INPUT_KEY!r}] records its input."
        ) from err
    x, _, _ = depth_normalize(_dense(counts))
    adata.X = transform_input(x, kind)


#: Relative spread allowed in the undone row totals of a Tangram input.
SCALE_RTOL = 1e-3


def check_input_scale(x, kind: str, n_rows: int = 20000) -> float:
    """Raise ``ValueError`` unless ``x`` looks like one depth normalization + ``kind``.

    Undoing ``kind`` (square for ``"sqrt"``, ``expm1`` for ``"log1p"``) must give
    rows that all sum to one target (the depth normalization); a stale
    ``uns['tangram_spatial_input']`` on another matrix fails here. Checks the
    first ``n_rows`` non-empty rows; returns that common total.
    """
    undo = {"sqrt": np.square, "log1p": np.expm1}
    if kind not in undo:
        raise ValueError(f"kind must be one of {tuple(undo)}, got {kind!r}")
    lin = undo[kind](_dense(x[:n_rows]).astype(np.float64))
    tot = lin.sum(axis=1)
    tot = tot[tot > 0]
    if tot.size == 0:
        raise ValueError("every checked row is empty")
    spread = float((tot.max() - tot.min()) / np.median(tot))
    if spread > SCALE_RTOL:
        raise ValueError(
            f"X is labelled {kind!r} but undoing it does not give one row total "
            f"(relative spread {spread:.3g}); it is not that input"
        )
    return float(np.median(tot))


def within_block_source_density(dens, order=None, block_of=None, block_mass=None):
    """The pipeline's ``cluster_density_within`` as a float64 vector summing to 1.

    ``dens`` is each cluster's density (share of the reference), in the order the
    mapper sees the clusters (``order``). ``block_of`` maps a cluster to its
    dissection block; clusters are then weighted within their block only, and a
    block's total mass is ``block_mass[block]`` (normalized) or, by default, the
    uniform prior's split ``n_clusters_in_block / n_clusters``. Without
    ``block_of`` there is one block and the result is ``dens`` renormalized.
    Mirrors ``_build_source_vector`` in ``tangram_mapping.py`` operation by
    operation.
    """
    d = np.asarray(dens, dtype="float64")
    d = d / d.sum()
    if block_of is None:
        return d
    if order is None:
        raise ValueError("block_of needs the cluster order of dens")
    blk = np.array([block_of[str(c)] for c in order])
    mass = None
    if block_mass:
        tot = sum(block_mass.values())
        mass = {k: v / tot for k, v in block_mass.items()}
    out = np.zeros_like(d)
    for b in np.unique(blk):
        m = blk == b
        share = mass[b] if mass else m.sum() / len(d)
        out[m] = d[m] / d[m].sum() * share
    return out / out.sum()


def reference_blocks(ref_obs, cluster_col: str):
    """Cluster -> dissection block (the block holding most of its nuclei), or
    ``None`` when the reference has no ``obs['region']``. As the pipeline."""
    if BLOCK_COLUMN not in ref_obs:
        return None
    m = ref_obs.groupby(cluster_col, observed=True)[BLOCK_COLUMN].agg(
        lambda s: s.astype(str).value_counts().index[0]
    )
    return {str(k): str(v) for k, v in m.items()}


def source_density(ref_sub, cluster_col: str, order, dens):
    """``cluster_density_within`` for a restricted reference, float32, in
    ``order`` (the row order of the cluster expression matrix)."""
    return within_block_source_density(
        dens, order, reference_blocks(ref_sub.obs, cluster_col)
    ).astype("float32")

"""Spatial neighbour graphs, built with squidpy's per-mode functions."""

from __future__ import annotations

import squidpy as sq
from anndata import AnnData


def spatial_graph(
    adata: AnnData,
    *,
    radius: float | None = None,
    n_neighs: int = 6,
    delaunay: bool = False,
    coord_type: str | None = "generic",
    **kwargs,
):
    """``adata``'s spatial neighbour graph, from ``cfg.dataset.spatial_neigbors_kwargs``.

    Picks the mode as the deprecated ``sq.gr.spatial_neighbors(coord_type="generic", ...)`` did, which squidpy
    1.9 removes: Delaunay if ``delaunay``, else every neighbour within ``radius`` if it is set (``n_neighs``
    is then ignored), else the ``n_neighs`` nearest. ``kwargs`` (``library_key``, ``copy``, ``percentile``,
    ...) go to squidpy.
    """
    check_coord_type(coord_type)
    if delaunay:
        return sq.gr.spatial_neighbors_delaunay(adata, radius=radius, **kwargs)
    if radius is not None:
        return sq.gr.spatial_neighbors_radius(adata, radius=radius, **kwargs)
    return sq.gr.spatial_neighbors_knn(adata, n_neighs=n_neighs, **kwargs)


def check_coord_type(coord_type: str | None) -> None:
    """Raise unless ``coord_type`` is generic: the only coordinates InterScale builds graphs on."""
    if coord_type not in (None, "generic"):
        raise ValueError(f"coord_type={coord_type!r}: only generic coordinates are supported.")

"""Spatial neighbour graphs, built with squidpy's per-mode functions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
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
    if coord_type not in (None, "generic"):
        raise ValueError(f"coord_type={coord_type!r}: only generic coordinates are supported.")
    if delaunay:
        return sq.gr.spatial_neighbors_delaunay(adata, radius=radius, **kwargs)
    if radius is not None:
        return sq.gr.spatial_neighbors_radius(adata, radius=radius, **kwargs)
    return sq.gr.spatial_neighbors_knn(adata, n_neighs=n_neighs, **kwargs)


def neighbors(spatial_key: str = "spatial", **kwargs) -> Callable[[AnnData], sp.csr_matrix]:
    """A function giving one part's :func:`spatial_graph` connectivities.

    For ``write_ordered(..., obsm=["obsm.spatial"], obsp={"spatial_connectivities": neighbors(radius=50)})``;
    the coordinates are read from the part's ``obsm[spatial_key]``, so list it in ``obsm``. ``kwargs`` are
    :func:`spatial_graph`'s (``radius``, ``n_neighs``, ``delaunay``, ...).
    """

    def connectivities(part: AnnData) -> sp.csr_matrix:
        if spatial_key not in part.obsm:
            raise KeyError(f"obsm[{spatial_key!r}] is missing: pass obsm=['obsm.{spatial_key}'] to write_ordered.")
        coords = AnnData(obsm={"spatial": np.asarray(part.obsm[spatial_key])})
        conn, _ = spatial_graph(coords, spatial_key="spatial", copy=True, **kwargs)
        return conn.tocsr().astype(np.float32)

    return connectivities

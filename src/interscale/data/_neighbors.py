"""Neighbour graphs computed per graph, for :func:`anndata_ooc.write_ordered`'s ``obsp`` (InterScale's stores)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import squidpy as sq
from anndata import AnnData


def neighbors(spatial_key: str = "spatial", **kwargs) -> Callable[[AnnData], sp.csr_matrix]:
    """A function giving one part's :func:`squidpy.gr.spatial_neighbors` connectivities.

    For ``write_ordered(..., obsm=["obsm.spatial"], obsp={"spatial_connectivities": neighbors(radius=50)})``;
    the coordinates are read from the part's ``obsm[spatial_key]``, so list it in ``obsm``. ``kwargs`` go to
    squidpy (``radius``, ``n_neighs``, ``coord_type``, ``delaunay``, ...).
    """

    def connectivities(part: AnnData) -> sp.csr_matrix:
        if spatial_key not in part.obsm:
            raise KeyError(f"obsm[{spatial_key!r}] is missing: pass obsm=['obsm.{spatial_key}'] to write_ordered.")
        coords = AnnData(obsm={"spatial": np.asarray(part.obsm[spatial_key])})
        conn, _ = sq.gr.spatial_neighbors(coords, spatial_key="spatial", copy=True, **kwargs)
        return conn.tocsr().astype(np.float32)

    return connectivities

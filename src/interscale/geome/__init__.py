"""Staging area for geome: one PyG graph per value of some ``obs`` columns of an AnnData or zarr store.

Kept inside InterScale until it moves to the geome package. It builds on :mod:`anndata_ooc` (the
out-of-core toolbox) and never imports the rest of InterScale.

- :class:`GraphDataset` -- one PyG graph per value of ``by``, read as one slice per array.
- :func:`graph_rows` -- the graphs' keys and rows, from ``obs``.
- :class:`GraphDataModule` -- Lightning loaders over PyG datasets, with an epoch-aware item transform.
- :func:`neighbors` -- per-part squidpy neighbours, for ``write_ordered(obsp=...)``.
- :func:`item_generator` -- reproducible per-item randomness.
"""

from .data import GraphDataset, graph_rows
from .datamodule import GraphDataModule, item_generator
from .neighbors import neighbors

__all__ = ["GraphDataModule", "GraphDataset", "graph_rows", "item_generator", "neighbors"]

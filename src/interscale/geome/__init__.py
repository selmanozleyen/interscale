"""Staging area for geome: graphs from the parts of a :class:`~anndata_ooc.Partition`.

Kept inside InterScale until it moves to the geome package. It builds on :mod:`anndata_ooc` (the
out-of-core toolbox) and never imports the rest of InterScale.

- :class:`GraphDataset` -- one PyG graph per part.
- :class:`GraphDataModule` -- Lightning loaders over PyG datasets, with an epoch-aware item transform.
- :func:`neighbors` -- per-part squidpy neighbours, for ``write_ordered(obsp=...)``.
- :func:`item_generator` -- reproducible per-item randomness.
"""

from .data import GraphDataset
from .datamodule import GraphDataModule, item_generator
from .neighbors import neighbors

__all__ = ["GraphDataModule", "GraphDataset", "item_generator", "neighbors"]

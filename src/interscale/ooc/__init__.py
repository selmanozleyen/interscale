"""Out-of-core tools for AnnData: partitions of the rows, ordered rewriting, and fast part-wise reads.

Staged in InterScale until it becomes its own package (a dependency of geome). It depends only on
anndata, zarr, h5py, numpy, scipy and pandas -- no torch -- which ``tests/test_ooc.py`` enforces.

- :class:`Partition` -- the rows of an AnnData split into disjoint parts (by ``obs`` columns, within
  train/val/test), read part by part; :class:`Layout` says whether that is out of core and fast.
- :func:`write_ordered` -- rewrite a source (AnnData or ``.h5ad``/``.zarr`` path, never loading its
  matrices) so that every part is one contiguous block.
- :func:`read_matrices_lazy` -- open a ``.zarr`` AnnData with only ``X``/``layers``/``obsp`` lazy.
- :class:`Prefetch` -- run any iterable (e.g. a DataLoader) a few items ahead on a thread.
"""

from ._fields import Field
from ._partition import Layout, Partition, read_matrices_lazy
from ._prefetch import Prefetch
from ._write import write_ordered

__all__ = ["Field", "Layout", "Partition", "Prefetch", "read_matrices_lazy", "write_ordered"]

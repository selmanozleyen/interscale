"""Staging area for geome: grouping, sorted AnnData I/O, a graph dataset and a DataModule over it.

Kept inside InterScale until it moves to the geome package (``geome.io`` / ``geome.data``); nothing
here depends on InterScale's config, models or masking. Importing it registers the ``adata.geome``
namespace (:class:`~interscale.geome._namespace.GeomeNamespace`).
"""

from . import _namespace
from .data import GroupDataset
from .datamodule import GroupDataModule, SetEpochCallback, item_generator
from .io import GroupedAnnData, Layout, groupby, layout, read_obs_eager_matrices_lazy, write_sorted

__all__ = [
    "GroupDataModule",
    "GroupDataset",
    "GroupedAnnData",
    "Layout",
    "SetEpochCallback",
    "groupby",
    "item_generator",
    "layout",
    "read_obs_eager_matrices_lazy",
    "write_sorted",
]

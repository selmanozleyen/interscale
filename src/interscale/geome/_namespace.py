"""``adata.geome``: the staged geome API as an AnnData namespace (:func:`anndata.register_anndata_namespace`)."""

from __future__ import annotations

import os

import anndata as ad

from interscale.geome._refs import Field


@ad.register_anndata_namespace("geome")
class GeomeNamespace:
    """Grouping, sorted writing and graph datasets for one AnnData: ``adata.geome.<method>``.

    Works on in-memory, backed and lazy AnnData alike; each method is a thin wrapper over the
    function of the same name in :mod:`interscale.geome`.
    """

    def __init__(self, adata: ad.AnnData):
        self._adata = adata

    def groupby(self, by: Field, split_key: Field | None = None):
        """``(split, group name, row positions)`` per group; see :func:`interscale.geome.io.groupby`."""
        from interscale.geome.io import groupby

        return groupby(self._adata, by, split_key)

    def write_sorted(self, out: str | os.PathLike, **kwargs):
        """Write this AnnData sorted by group; see :func:`interscale.geome.io.write_sorted`."""
        from interscale.geome.io import write_sorted

        return write_sorted(self._adata, out, **kwargs)

    def layout(self, by: Field | None = None, split_key: Field | None = None):
        """How the groups are laid out for reading graphs; see :func:`interscale.geome.io.layout`."""
        from interscale.geome.io import layout

        return layout(self._adata, by, split_key)

    def dataset(self, **kwargs):
        """One graph per group; see :class:`interscale.geome.data.GroupDataset`."""
        from interscale.geome.data import GroupDataset

        return GroupDataset(self._adata, **kwargs)

    def datamodule(self, **kwargs):
        """Train/val/test loaders over the groups; see :class:`interscale.geome.datamodule.GroupDataModule`."""
        from interscale.geome.datamodule import GroupDataModule

        return GroupDataModule(self._adata, **kwargs)

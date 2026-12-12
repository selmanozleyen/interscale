"""Deprecated module: the DataModule is :class:`interscale.data.GraphDataModule`."""

import warnings

from interscale.data import GraphDataModule


class GraphAnnDataModule(GraphDataModule):
    """Deprecated alias of :class:`interscale.data.GraphDataModule`."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "interscale.geome_dataloader.GraphAnnDataModule is deprecated; use interscale.data.GraphDataModule.",
            FutureWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


__all__ = ["GraphAnnDataModule"]

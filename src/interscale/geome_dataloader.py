"""Deprecated module: the DataModule is :class:`interscale.data.GraphDataModule`."""

import warnings

from interscale.data import GraphDataModule


class GraphAnnDataModule(GraphDataModule):
    """Deprecated alias of :class:`interscale.data.GraphDataModule`."""

    def __init__(
        self,
        datas,
        batch_size: int = 1,
        num_workers: int = 0,
        mask_percentage: float | None = None,
        mask_strategy: str | None = None,
        learning_type: str | None = None,
        **kwargs,
    ):
        warnings.warn(
            "interscale.geome_dataloader.GraphAnnDataModule is deprecated; use interscale.data.GraphDataModule.",
            FutureWarning,
            stacklevel=2,
        )
        if (mask_percentage, mask_strategy, learning_type) != (None, None, None):
            warnings.warn(
                "mask_percentage, mask_strategy and learning_type are ignored: the training plan draws the masks "
                "from cfg.dataset.",
                FutureWarning,
                stacklevel=2,
            )
        super().__init__(datas, batch_size, num_workers, **kwargs)


__all__ = ["GraphAnnDataModule"]

from __future__ import annotations

from collections.abc import Sequence

from geome import GraphDataModule as _GeomeDataModule
from yacs.config import CfgNode as CN


class GraphDataModule(_GeomeDataModule):
    """geome's DataModule over InterScale's ``[train, val(, test)]`` datasets.

    The batches carry no mask: :class:`~interscale.train._trainingplans.TrainingPlan` draws it on the
    device, from ``cfg.dataset.mask_strategy`` and ``mask_percentage``.

    Parameters
    ----------
    datas
        ``[train, val]`` or ``[train, val, test]`` datasets.
    batch_size
        Graphs per batch.
    num_workers
        DataLoader worker processes. 0, the default, loads batches on a prefetch thread instead, which
        measured faster.
    seed
        Seeds the per-epoch shuffle of train.
    """

    def __init__(self, datas: Sequence, batch_size: int = 1, num_workers: int = 0, seed: int = 0):
        if len(datas) not in (2, 3):
            raise ValueError("datas must hold a train and a validation set, and optionally a test set.")
        super().__init__(*datas, batch_size=batch_size, seed=seed, num_workers=num_workers)

    @classmethod
    def from_cfg(cls, datas: Sequence, cfg: CN, num_workers: int = 0) -> GraphDataModule:
        """The datamodule a training run with ``cfg`` uses."""
        return cls(datas, batch_size=int(cfg.dataset.batch_size), num_workers=num_workers, seed=cfg.optim.seed)

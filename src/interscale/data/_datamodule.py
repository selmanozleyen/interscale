from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from yacs.config import CfgNode as CN

from interscale.geome import GraphDataModule as _GeomeDataModule
from interscale.geome import item_generator
from interscale.tl.masking import MASK_STRATEGIES, sample_gene_mask, sample_node_mask


@dataclass
class Mask:
    """The reconstruction mask, drawn per graph as an ``item_transform``.

    Train masks depend on ``(seed, epoch, idx)``, so they change every epoch; val/test masks on
    ``(seed, idx)`` only, so monitored metrics stay comparable across epochs. A dataclass rather
    than a closure, so worker processes can unpickle it.

    Parameters
    ----------
    strategy
        ``"node"`` writes ``data.mask`` ``[N]``; ``"gene"`` writes ``data.gene_mask`` ``[N, G]`` and
        ``data.mask`` as its row-wise OR. See :mod:`interscale.tl.masking`.
    percentage
        Bernoulli rate, per cell under ``"node"`` and per entry under ``"gene"``.
    mask_eval
        Whether val/test are masked: yes for node-level learning (the masked nodes are the targets),
        no for graph-level learning (masking is train-time augmentation).
    seed
        Base seed of the per-item generators.
    """

    strategy: Literal["node", "gene"] = "node"
    percentage: float = 0.5
    mask_eval: bool = True
    seed: int = 0

    def __post_init__(self):
        if self.strategy not in MASK_STRATEGIES:
            raise ValueError(f"mask_strategy must be one of {MASK_STRATEGIES!r}.")

    def __call__(self, data, *, idx: int, epoch: int, split: str):
        data = copy.copy(data)  # in-memory datasets hand out their stored graph
        if split != "train" and not self.mask_eval:
            data.mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            return data
        generator = item_generator(self.seed, idx, epoch if split == "train" else None)
        if self.strategy == "gene":
            data.gene_mask = sample_gene_mask(data.num_nodes, data.x.shape[1], self.percentage, generator)
            data.mask = data.gene_mask.any(dim=1)
        else:
            data.mask = sample_node_mask(data.num_nodes, self.percentage, generator)
        return data


class GraphDataModule(_GeomeDataModule):
    """geome's DataModule over InterScale's ``[train, val(, test)]`` datasets, masked by :class:`Mask`.

    Parameters
    ----------
    datas
        ``[train, val]`` or ``[train, val, test]`` datasets.
    batch_size
        Graphs per batch.
    num_workers
        DataLoader worker processes. 0, the default, loads batches on a prefetch thread instead, which
        measured faster.
    mask_percentage, mask_strategy, seed
        See :class:`Mask`; ``seed`` also seeds the per-epoch shuffle of train.
    learning_type
        ``"node"`` masks every split; ``"graph"`` masks only train.
    """

    def __init__(
        self,
        datas: Sequence,
        batch_size: int = 1,
        num_workers: int = 0,
        mask_percentage: float = 0.5,
        mask_strategy: Literal["node", "gene"] = "node",
        learning_type: Literal["node", "graph"] = "node",
        seed: int = 0,
    ):
        if datas is None or len(datas) not in (2, 3):
            raise ValueError("datas must hold a train and a validation set, and optionally a test set.")
        if learning_type not in ("node", "graph"):
            raise ValueError(f"learning_type must be 'node' or 'graph', got {learning_type!r}.")
        mask = Mask(mask_strategy, mask_percentage, mask_eval=learning_type == "node", seed=seed)
        super().__init__(*datas, batch_size=batch_size, item_transform=mask, seed=seed, num_workers=num_workers)
        self.mask = mask
        self.train_data, self.val_data, *rest = datas
        self.test_data = rest[0] if rest else None

    @classmethod
    def from_cfg(cls, datas: Sequence, cfg: CN, num_workers: int = 0) -> GraphDataModule:
        """The datamodule a training run with ``cfg`` uses."""
        return cls(
            datas,
            batch_size=int(cfg.dataset.batch_size),
            num_workers=num_workers,
            mask_percentage=cfg.dataset.mask_percentage,
            mask_strategy=cfg.dataset.mask_strategy,
            learning_type=cfg.dataset.prediction_level,
            seed=cfg.optim.seed,
        )

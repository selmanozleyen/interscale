"""The data contract between InterScale's storage and its models.

A model needs exactly three things from its data, and all of them are on the dataset:

- ``num_node_features`` -- the width of ``data.x`` (the model's input and, for regression, output),
- ``class_names`` -- the column order of the one-hot ``data.y`` (classification only),
- ``label_counts(level)`` -- per-class counts of the training units, for ``WeightedCE``.

Everything else is an ordinary :class:`torch_geometric.data.Dataset`: ``len()`` graphs, and
``get(i)`` returning one :class:`~torch_geometric.data.Data` per sample/window with ``x [N, G]``,
``edge_index [2, E]`` and, for classification, a one-hot ``y [N, C]``. Any dataset that satisfies
this -- :class:`InMemoryGraphDataset`, or :class:`interscale.geome.GraphDataset` over an
:class:`anndata_ooc.Partition` -- can train any InterScale model, which never sees where the graphs came from.

Masking is not part of the contract: :class:`~interscale.data.Mask` draws it per item, as the datamodule's
``item_transform``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from torch_geometric.data import Data
from torch_geometric.data import Dataset as PygDataset


class GraphDataset(PygDataset):
    """Base class for the datasets InterScale models train on.

    Subclasses implement :meth:`len`, :meth:`get` and :meth:`_class_counts`.

    Parameters
    ----------
    var_names
        Names of the ``G`` columns of ``data.x``, in order. Saved with a checkpoint and checked
        against the dataset it is loaded with.
    class_names
        Names of the ``C`` columns of the one-hot ``data.y``, in order. ``None`` for regression.
    """

    def __init__(self, var_names: Sequence[str], class_names: Sequence[str] | None = None):
        super().__init__(root=None)
        self.var_names = [str(v) for v in var_names]
        self.class_names = None if class_names is None else [str(c) for c in class_names]

    # PyG's defaults read data to answer these: ``num_node_features`` loads ``self[0]`` and
    # ``num_classes`` loads *every* graph. Both are metadata here.
    @property
    def num_node_features(self) -> int:
        return len(self.var_names)

    @property
    def num_classes(self) -> int:
        return 0 if self.class_names is None else len(self.class_names)

    def _class_counts(self) -> np.ndarray:
        """Cells per class per graph, ``[len(self), num_classes]``."""
        raise NotImplementedError

    def label_counts(self, level: Literal["node", "graph"]) -> np.ndarray:
        """Per-class number of training units, ordered like :attr:`class_names`.

        Parameters
        ----------
        level
            ``"node"`` counts cells; ``"graph"`` counts graphs, each by its majority label.

        Returns
        -------
        np.ndarray
            Float64 array of shape ``[num_classes]``.
        """
        if self.class_names is None:
            raise ValueError("label_counts needs class_names; this is a regression dataset.")
        per_graph = np.asarray(self._class_counts(), dtype=np.float64).reshape(-1, self.num_classes)
        if level == "node":
            return per_graph.sum(axis=0)
        if level == "graph":
            return np.bincount(per_graph.argmax(axis=1), minlength=self.num_classes).astype(np.float64)
        raise ValueError(f"level must be 'node' or 'graph', got {level!r}")


class InMemoryGraphDataset(GraphDataset):
    """A contract dataset over a list of graphs held in memory.

    Parameters
    ----------
    data_list
        One :class:`~torch_geometric.data.Data` per graph. Never mutated.
    var_names
        See :class:`GraphDataset`.
    class_names
        See :class:`GraphDataset`.
    """

    def __init__(
        self,
        data_list: Sequence[Data],
        var_names: Sequence[str],
        class_names: Sequence[str] | None = None,
    ):
        super().__init__(var_names=var_names, class_names=class_names)
        self.data_list = list(data_list)
        for i, data in enumerate(self.data_list):
            if data.x.shape[1] != self.num_node_features:
                raise ValueError(
                    f"graph {i} has {data.x.shape[1]} features but {self.num_node_features} var_names were given"
                )
            y = data.y
            if self.class_names is not None and (y is None or y.dim() != 2 or y.shape[1] != self.num_classes):
                shape = None if y is None else tuple(y.shape)
                raise ValueError(
                    f"graph {i}: expected a one-hot y of shape [N, {self.num_classes}] matching class_names, got {shape}"
                )

    def len(self) -> int:
        return len(self.data_list)

    def get(self, idx: int) -> Data:
        return self.data_list[idx]

    def _class_counts(self) -> np.ndarray:
        return [data.y.sum(dim=0).double().numpy() for data in self.data_list]

"""One PyG graph per part of a :class:`~anndata_ooc.Partition`.

Staged in InterScale until it moves to geome.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import torch
from anndata_ooc import Field, Partition, obs_column, to_path
from torch_geometric.data import Data
from torch_geometric.data import Dataset as PygDataset
from torch_geometric.utils import from_scipy_sparse_matrix


def _dense(block) -> np.ndarray:
    return np.asarray(block.toarray() if sp.issparse(block) else block)


class GraphDataset(PygDataset):
    """The parts of a partition as graphs, one :class:`~torch_geometric.data.Data` per part.

    Each graph has ``x`` (``[N, G]`` float32), ``edge_index`` from the part's block of ``obsp[edges]``,
    ``source_row`` (the cells' rows in the file :func:`~anndata_ooc.write_ordered` read, else in the
    partitioned source), a one-hot ``y`` if ``y`` is given, and one attribute per ``extra`` entry.
    :meth:`__getitems__`, which a DataLoader calls per batch, reads every array once for the whole batch.

    Parameters
    ----------
    partition
        A :class:`~anndata_ooc.Partition`, or a path to a store written by
        :func:`~anndata_ooc.write_ordered`.
    x
        Node features: ``"X"``, ``A.layers["k"]``, ``"layers.k"`` or ``"layers/k"``.
    y
        Optional categorical ``obs`` column (bare name or field), one-hot over all of its categories, so
        every split has the same columns.
    extra
        ``{attribute: field}`` further per-cell arrays, e.g. ``{"emb": A.obsm["latent"]}``.
    split
        Keep only the parts whose ``split_key`` value is ``split`` (e.g. ``"train"``). None keeps all (inference).
    split_key
        The ``by`` column of the partition holding the split, e.g. ``Partition(adata, by=["split", "sample"])``.
    edges
        The ``obsp`` matrix holding the graph, e.g. as written by ``obsp={"spatial_connectivities":
        geome.neighbors(...)}``, or computed per part with ``sq.gr.spatial_neighbors(adata, library_key=by)``.
    """

    def __init__(
        self,
        partition: Partition | str | os.PathLike,
        *,
        x: Field = "X",
        y: Field | None = None,
        extra: Mapping[str, Field] | None = None,
        split: str | None = None,
        split_key: str = "split",
        edges: str = "spatial_connectivities",
    ):
        super().__init__(root=None)
        self.partition = partition if isinstance(partition, Partition) else Partition(partition)
        p = self.partition
        if split is not None and split_key not in p.by:
            raise ValueError(
                f"split needs a partition by {split_key!r} (e.g. by=[{split_key!r}, ...]); it is by {p.by}."
            )
        self.x_key, self.edges_key = to_path(x), f"obsp/{edges}"
        self.extra = {attr: to_path(f) for attr, f in (extra or {}).items()}
        for key in [self.x_key, self.edges_key, *self.extra.values()]:
            if not p.has(key):
                hint = (
                    " Compute it per part, e.g. write_ordered(obsp={...: geome.neighbors(...)}) or "
                    "sq.gr.spatial_neighbors(adata, library_key=...)."
                    if key == self.edges_key
                    else ""
                )
                raise KeyError(f"the partitioned source has no {key!r}.{hint}")
        self.part_ids = np.arange(len(p)) if split is None else np.flatnonzero(p.parts[split_key].to_numpy() == split)
        self.var_names = [str(v) for v in p.var_names]
        self.class_names = self._codes = None
        if y is not None:
            column = p.obs[obs_column(y)].astype("category")
            self.class_names = [str(c) for c in column.cat.categories]
            self._codes = column.cat.codes.to_numpy()
        self._source_row = p.obs["source_row"].to_numpy() if "source_row" in p.obs else np.arange(len(p.obs))

    def len(self) -> int:
        return len(self.part_ids)

    # PyG reads graphs to answer these; here they are metadata.
    @property
    def num_node_features(self) -> int:
        return len(self.var_names)

    @property
    def num_classes(self) -> int:
        return 0 if self.class_names is None else len(self.class_names)

    def get(self, idx: int) -> Data:
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices: Sequence[int]) -> list[Data]:
        parts = self.part_ids[np.asarray([self.indices()[i] for i in indices], dtype=np.int64)]
        order = np.argsort(parts, kind="stable")  # read in store order
        blocks = self.partition.read([self.x_key, self.edges_key, *self.extra.values()], parts[order])
        out = [None] * len(indices)
        for k, j in enumerate(order):
            rows = self.partition.rows(int(parts[j]))
            data = Data(
                x=torch.from_numpy(_dense(blocks[self.x_key][k]).astype(np.float32, copy=False)),
                edge_index=from_scipy_sparse_matrix(blocks[self.edges_key][k])[0],
                source_row=torch.from_numpy(self._source_row[rows].astype(np.int64)),
            )
            if self._codes is not None:
                codes = torch.from_numpy(self._codes[rows].astype(np.int64))
                data.y = torch.nn.functional.one_hot(codes, len(self.class_names)).float()
            for attr, key in self.extra.items():
                data[attr] = torch.from_numpy(_dense(blocks[key][k]))
            out[j] = data
        return out if self.transform is None else [self.transform(d) for d in out]

    def label_counts(self, level: str = "node") -> np.ndarray:
        """Per-category counts over this dataset's parts: cells (``"node"``) or parts by majority (``"graph"``)."""
        if level not in ("node", "graph"):
            raise ValueError(f"level must be 'node' or 'graph', got {level!r}.")
        if self._codes is None:
            raise ValueError("label_counts needs y.")
        c = len(self.class_names)
        per_part = np.stack([np.bincount(self._codes[self.partition.rows(int(p))], minlength=c) for p in self.part_ids])
        if level == "node":
            return per_part.sum(axis=0).astype(np.float64)
        return np.bincount(per_part.argmax(axis=1), minlength=c).astype(np.float64)

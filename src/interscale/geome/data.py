"""One PyG graph per value of some ``obs`` columns, read straight from an AnnData or a zarr store.

Staged in InterScale until it moves to geome.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import zarr
from anndata import AnnData
from anndata.io import read_elem, sparse_dataset
from anndata_ooc import Field, obs_column, to_path
from torch_geometric.data import Data
from torch_geometric.data import Dataset as PygDataset
from torch_geometric.utils import from_scipy_sparse_matrix


def _dense(block) -> np.ndarray:
    return np.asarray(block.toarray() if sp.issparse(block) else block)


def graph_rows(obs: pd.DataFrame, by: Sequence[str]) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """``(keys, rows)``: one graph per value (combination) of ``by``, in category order.

    ``keys`` has one row of ``by`` values per graph; ``rows[i]`` are graph ``i``'s ascending row positions.
    Rows with a missing ``by`` value are in no graph.
    """
    frame = pd.DataFrame({k: obs[k].astype("category") for k in by})
    groups = frame.groupby(list(by), observed=True, sort=True).indices
    keys = pd.DataFrame([k if isinstance(k, tuple) else (k,) for k in groups], columns=list(by))
    return keys, [np.asarray(r) for r in groups.values()]


class GraphDataset(PygDataset):
    """One :class:`~torch_geometric.data.Data` per value of the ``by`` columns of ``obs``.

    Each graph has ``x`` (``[N, G]`` float32), ``edge_index`` from the graph's block of ``obsp[edges]``,
    ``source_row`` (the cells' rows in the file :func:`~anndata_ooc.write_ordered` read, else in the
    source), a one-hot ``y`` if ``y`` is given, and one attribute per ``extra`` entry.

    Parameters
    ----------
    source
        An AnnData in memory, or the path of a zarr store in which every graph is one contiguous run of
        rows, as :func:`~anndata_ooc.write_ordered` writes it with the same ``by``. A graph is read as one
        slice per array.
    by
        ``obs`` column, or columns, whose values define the graphs.
    x
        Node features: ``"X"``, ``A.layers["k"]``, ``"layers.k"`` or ``"layers/k"``.
    y
        Optional categorical ``obs`` column (bare name or field), one-hot over all of its categories, so
        every split has the same columns.
    extra
        ``{attribute: field}`` further per-cell arrays, e.g. ``{"emb": A.obsm["latent"]}``.
    split
        Keep only the graphs whose ``split_key`` value is ``split`` (e.g. ``"train"``). None keeps all.
    split_key
        The ``by`` column holding the split, e.g. ``by=["split", "sample"]``.
    edges
        The ``obsp`` matrix holding the graph, built per graph, e.g. with
        ``sq.gr.spatial_neighbors(adata, library_key=...)``.
    """

    def __init__(
        self,
        source: AnnData | str | os.PathLike,
        *,
        by: str | Sequence[str],
        x: Field = "X",
        y: Field | None = None,
        extra: Mapping[str, Field] | None = None,
        split: str | None = None,
        split_key: str = "split",
        edges: str = "spatial_connectivities",
    ):
        super().__init__(root=None)
        by = [by] if isinstance(by, str) else list(by)
        if split is not None and split_key not in by:
            raise ValueError(
                f"split needs {split_key!r} among the by columns (e.g. by=[{split_key!r}, ...]); got {by}."
            )
        if isinstance(source, AnnData):
            self.adata, self.store = source, None
            obs, var_names = source.obs, source.var_names
            obs = obs.to_memory() if hasattr(obs, "to_memory") else obs  # anndata's read_lazy: xarray-backed obs
        else:
            self.adata, self.store = None, zarr.open_group(source, mode="r")
            obs, var_names = read_elem(self.store["obs"]), read_elem(self.store["var"]).index
        self.x_key, self.edges_key = to_path(x), f"obsp/{edges}"
        self.extra = {attr: to_path(f) for attr, f in (extra or {}).items()}
        self._elements = {key: self._element(key) for key in [self.x_key, self.edges_key, *self.extra.values()]}
        keys, rows = graph_rows(obs, by)
        keep = np.ones(len(rows), bool) if split is None else (keys[split_key].astype(str) == split).to_numpy()
        self._rows = [r for r, k in zip(rows, keep, strict=True) if k]
        if self.store is not None and any(len(r) and r[-1] - r[0] + 1 != len(r) for r in self._rows):
            raise ValueError(
                f"{source} is not ordered by {by}: a graph's rows are not contiguous, so it cannot be read as "
                "a slice. Write it with anndata_ooc.write_ordered(..., by=...) first."
            )
        self.var_names = [str(v) for v in var_names]
        self.class_names = self._codes = None
        if y is not None:
            column = obs[obs_column(y)].astype("category")
            self.class_names = [str(c) for c in column.cat.categories]
            self._codes = column.cat.codes.to_numpy()
        self._source_row = obs["source_row"].to_numpy() if "source_row" in obs else np.arange(len(obs))

    def _element(self, path: str):
        if self.store is None:
            slot, _, key = path.partition("/")
            elem = self.adata.X if path == "X" else getattr(self.adata, slot).get(key)
        else:
            elem = self.store[path] if path in self.store else None
            if elem is not None and elem.attrs.get("encoding-type") in ("csr_matrix", "csc_matrix"):
                elem = sparse_dataset(elem)
        if elem is None:
            hint = (
                " Build it per graph, e.g. sq.gr.spatial_neighbors(adata, library_key=...)." if "obsp/" in path else ""
            )
            raise KeyError(f"the source has no {path!r}.{hint}")
        return elem

    def _read(self, path: str, rows: np.ndarray):
        elem = self._elements[path]
        a, b = int(rows[0]), int(rows[-1]) + 1
        contiguous = b - a == len(rows)
        block = elem[a:b] if contiguous else elem[rows]
        block = block.compute() if hasattr(block, "compute") else block  # a lazy (dask) AnnData
        if path.startswith("obsp/"):
            block = sp.csr_matrix(block)
            return block[:, a:b] if contiguous else block[:, rows]
        return block

    def len(self) -> int:
        return len(self._rows)

    # PyG reads graphs to answer these; here they are metadata.
    @property
    def num_node_features(self) -> int:
        return len(self.var_names)

    @property
    def num_classes(self) -> int:
        return 0 if self.class_names is None else len(self.class_names)

    def get(self, idx: int) -> Data:
        rows = self._rows[idx]
        data = Data(
            x=torch.from_numpy(_dense(self._read(self.x_key, rows)).astype(np.float32, copy=False)),
            edge_index=from_scipy_sparse_matrix(self._read(self.edges_key, rows))[0],
            source_row=torch.from_numpy(self._source_row[rows].astype(np.int64)),
        )
        if self._codes is not None:
            codes = torch.from_numpy(self._codes[rows].astype(np.int64))
            data.y = torch.nn.functional.one_hot(codes, len(self.class_names)).float()
        for attr, key in self.extra.items():
            data[attr] = torch.from_numpy(_dense(self._read(key, rows)))
        return data

    def label_counts(self, level: str = "node") -> np.ndarray:
        """Per-category counts over this dataset's graphs: cells (``"node"``) or graphs by majority (``"graph"``)."""
        if level not in ("node", "graph"):
            raise ValueError(f"level must be 'node' or 'graph', got {level!r}.")
        if self._codes is None:
            raise ValueError("label_counts needs y.")
        c = len(self.class_names)
        per_graph = np.stack([np.bincount(self._codes[self._rows[i]], minlength=c) for i in self.indices()])
        if level == "node":
            return per_graph.sum(axis=0).astype(np.float64)
        return np.bincount(per_graph.argmax(axis=1), minlength=c).astype(np.float64)

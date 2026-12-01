"""The ``[train, val(, test)]`` datasets of a run: one graph per (sample key, split, sample).

Each key of ``cfg.dataset.sample_key`` gives one graph per value of ``[cfg.dataset.split_key, key]``
(:class:`geome.GraphDataset`); several keys give several sets of graphs, concatenated per split. Neighbours are
built per graph, on that graph's cells only. The data comes one of two ways, which share only :func:`_datasets`:

- **In memory** (``cfg.dataset.h5ad_data``): InterScale prepares the AnnData itself. :func:`load_training_adata`
  reads it, drops cells with no expression and applies segmentation noise; :func:`build_graph_datasets` adds
  each key's neighbours to ``obsp`` and wraps it.
- **Graph stores** (``cfg.dataset.graph_store``): prepared outside InterScale, by the preprocessing pipeline
  (``docs/preprocessing-spec.md``). :func:`open_graph_stores` only opens them.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from anndata.acc import A
from geome import GraphDataset, graph_rows
from torch.utils.data import ConcatDataset
from torch_geometric.data import Data
from yacs.config import CfgNode as CN

from ._neighbors import spatial_graph

#: The ``obsp`` matrix holding the graphs in a store.
EDGES = "spatial_connectivities"


def _neighbors_kwargs(cfg: CN) -> dict:
    return {k: v for k, v in dict(cfg.dataset.spatial_neigbors_kwargs).items() if k != "library_key"}


def _embeddings_key(cfg: CN) -> str | None:
    precomputed = cfg.model.global_component.get("parameters", CN()).get("type_gex_embedding") == "Precomputed"
    return cfg.model.global_component.get("latent_obsm_key") if precomputed else None


def _label_key(cfg: CN) -> str | None:
    return cfg.dataset.prediction_obs if "classification" in cfg.dataset.prediction_task else None


def _fields(cfg: CN) -> tuple:
    """``(x, extra)``: the node features and further per-cell arrays the model reads."""
    x = A.X if cfg.dataset.layer_key is None else A.layers[cfg.dataset.layer_key]
    embeddings = _embeddings_key(cfg)
    return x, {} if embeddings is None else {"embeddings": A.obsm[embeddings]}


def _datasets(sources: dict, cfg: CN, edges: dict[str, str]) -> list:
    """``[train, val(, test)]``: per split, the graphs of every sample key (``sources[key]``: AnnData or store)."""
    x, extra = _fields(cfg)
    split_key = cfg.dataset.split_key
    out = []
    for split in ["train", "val", "test"]:
        per_key = [
            GraphDataset(
                source, by=[split_key, key], x=x, y=_label_key(cfg), extra=extra,
                split=split, split_key=split_key, edges=edges[key],
            )
            for key, source in sources.items()
        ]  # fmt: skip
        if split == "test" and not any(len(d) for d in per_key):
            break
        out.append(per_key[0] if len(per_key) == 1 else ConcatGraphDataset(per_key))
    return out


class ConcatGraphDataset(ConcatDataset):
    """The graphs of several sample keys for one split, with the model-facing metadata of the first."""

    def __init__(self, datasets: list[GraphDataset]):
        super().__init__(datasets)
        first = datasets[0]
        self.var_names, self.class_names = first.var_names, first.class_names
        self.num_node_features, self.num_classes = first.num_node_features, first.num_classes

    def label_counts(self, level: str = "node") -> np.ndarray:
        return sum(d.label_counts(level) for d in self.datasets)


def load_training_adata(cfg: CN) -> AnnData:
    """Read ``cfg.dataset.h5ad_data``, drop cells with no expression and apply
    ``cfg.dataset.segmentation_robustness`` (``[node_fraction, overflow_fraction]``) if set.
    """
    import scanpy as sc

    from interscale.tl import remove_zero_expression_cells

    adata = sc.read_h5ad(cfg.dataset.h5ad_data)
    adata = remove_zero_expression_cells(adata)
    print(adata)
    if cfg.dataset.segmentation_robustness is not None:
        # Imported only when needed: importing interscale.pp currently fails, because its
        # __init__ imports modules (background, donor_scale) that are not in the repository.
        from interscale.pp.segmentation_noise import apply_segmentation_noise

        node_fraction, overflow_fraction = cfg.dataset.segmentation_robustness
        print(f"Applying segmentation noise: node fraction {node_fraction}, overflow fraction {overflow_fraction}")
        spatial_graph(adata, **cfg.dataset.spatial_neigbors_kwargs)
        adata = apply_segmentation_noise(adata, node_fraction, overflow_fraction)
    return adata


def _connectivities(adata: AnnData, groups: pd.Series, cfg: CN) -> sp.csr_matrix:
    """``n_obs x n_obs`` neighbours that never cross values of ``groups`` (one value per row of ``adata``).

    One squidpy call with the groups as libraries, the same graphs as building each group alone. Rows whose group
    is missing get no neighbours, and unused categories are ignored. ``adata`` is not changed.
    """
    keep = np.flatnonzero(groups.notna().to_numpy())
    libraries = pd.Categorical(groups.iloc[keep].astype(str))
    part = AnnData(obs=pd.DataFrame({"library": libraries}), obsm={"spatial": np.asarray(adata.obsm["spatial"])[keep]})
    conn = sp.coo_matrix(spatial_graph(part, library_key="library", copy=True, **_neighbors_kwargs(cfg))[0])
    n = adata.n_obs
    return sp.csr_matrix((conn.data, (keep[conn.row], keep[conn.col])), shape=(n, n))


def add_graphs(adata: AnnData, cfg: CN) -> None:
    """Add ``obsp[f"{key}_connectivities"]`` for each sample key, in place: neighbours within each
    ``[split_key, key]`` value, the same call as the pipeline's neighbour step.
    """
    split = adata.obs[cfg.dataset.split_key]
    for key in cfg.dataset.sample_key:
        sample = adata.obs[key]
        groups = (split.astype(str) + "/" + sample.astype(str)).where(split.notna() & sample.notna())
        adata.obsp[f"{key}_connectivities"] = _connectivities(adata, groups, cfg)


def build_graph_datasets(adata: AnnData, cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of an in-memory AnnData, after :func:`add_graphs` (in place)."""
    add_graphs(adata, cfg)
    keys = cfg.dataset.sample_key
    return _datasets(dict.fromkeys(keys, adata), cfg, {key: f"{key}_connectivities" for key in keys})


def inference_graphs(adata: AnnData, cfg: CN) -> list[tuple[np.ndarray, Data]]:
    """``(rows, graph)`` for every value of the first sample key, for ``get_model_output``.

    One graph per value of ``cfg.dataset.sample_key[0]`` over all of its cells, whatever their split, with
    neighbours built on that graph's cells; later sample keys are not used, since every cell gets one output.
    ``rows`` are the graph's cells as row positions in ``adata``; cells with no value are in no graph. Nothing
    is left in ``adata``.
    """
    key = cfg.dataset.sample_key[0]
    edges = f"_{key}_connectivities"
    adata.obsp[edges] = _connectivities(adata, adata.obs[key], cfg)
    try:
        x, extra = _fields(cfg)
        dataset = GraphDataset(adata, by=key, x=x, extra=extra, edges=edges)
        graphs = [dataset[i] for i in range(len(dataset))]
    finally:
        del adata.obsp[edges]
    rows = graph_rows(adata.obs, [key])[1]  # the order GraphDataset numbers its graphs in
    return list(zip(rows, graphs, strict=True))


def open_graph_stores(path: str | os.PathLike, cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of the stores in ``path``: one ``<sample key>.zarr`` per key.

    Each store holds every cell, ordered so each ``[split_key, key]`` value is one contiguous run of rows, with
    the graphs in ``obsp["spatial_connectivities"]``. geome raises if a store is not ordered or lacks the graphs.
    """
    path = Path(path)
    sources = {key: path / f"{key}.zarr" for key in cfg.dataset.sample_key}
    if missing := [str(p) for p in sources.values() if not p.exists()]:
        raise FileNotFoundError(f"no graph store {missing}: the preprocessing pipeline writes one per sample key.")
    return _datasets(sources, cfg, dict.fromkeys(sources, EDGES))


def load_graph_datasets(cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of a run: from ``cfg.dataset.graph_store`` if set, else in memory."""
    if cfg.dataset.graph_store is None:
        return build_graph_datasets(load_training_adata(cfg), cfg)
    if cfg.dataset.segmentation_robustness is not None:
        raise ValueError("segmentation_robustness needs the in-memory path: unset dataset.graph_store.")
    print(f"Reading graph stores {cfg.dataset.graph_store} (dataset.h5ad_data is not read)")
    return open_graph_stores(cfg.dataset.graph_store, cfg)

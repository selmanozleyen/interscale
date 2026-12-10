"""The ``[train, val(, test)]`` datasets of a run: one graph per (sample key, split, sample).

Each key of ``cfg.dataset.sample_key`` gives one graph per value of ``[cfg.dataset.split_key, key]``
(:class:`geome.GraphDataset`); several keys give several sets of graphs, concatenated per split. Neighbours are
built per graph, on that graph's cells only. Both ways the data comes are prepared by :func:`_chain`, annchain
steps of annchain-anndata (drop cells with no expression, neighbours, sort each graph into one run of rows):

- **In memory**: :func:`load_graph_datasets` runs it on ``cfg.dataset.h5ad_data``, :func:`build_graph_datasets`
  on a given AnnData.
- **Graph stores**: :func:`write_graph_stores` streams each key's sorted cells into ``<key>.zarr``
  (``anndata:write_sorted``); :func:`open_graph_stores` opens them, from ``cfg.dataset.graph_store``, or from
  ``cfg.dataset.spill_path`` when loading the data would take more than ``cfg.dataset.memory_limit`` GiB.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from annchain import InputPaths, Plan
from annchain_anndata import add_nonzero_mask, memory_size, select
from anndata import AnnData
from anndata.acc import A
from geome import GraphDataset, graph_rows
from torch.utils.data import ConcatDataset
from torch_geometric.data import Data
from yacs.config import CfgNode as CN

from ._neighbors import spatial_graph

#: The ``obsp`` matrix holding the graphs in a store.
EDGES = "spatial_connectivities"
#: The obs column marking cells with expression.
EXPRESSED = "interscale_expressed"
X = ("layers", None)
_DROP_EMPTY = {"step": "anndata:add_nonzero_mask", "inputs": {"adata": "adata"}, "use": X, "out": ["obs", EXPRESSED]}


def _edges(keys) -> dict[str, str]:
    """The ``obsp`` matrix of each sample key's graphs in memory, where one AnnData holds every key's."""
    return {key: f"{key}_connectivities" for key in keys}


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


def _source_steps(cfg: CN, backed: tuple = ()) -> list[dict]:
    """Read ``cfg.dataset.h5ad_data`` (``source``), every field; ``backed`` ones stay on disk."""
    return [{"step": "anndata:load", "inputs": {"source": "source"}, "backed": [list(f) for f in backed]}]


def _neighbors(cfg: CN) -> dict:
    """``cfg.dataset.spatial_neigbors_kwargs`` as ``squidpy:add_spatial_neighbors`` parameters."""
    kwargs = dict(cfg.dataset.spatial_neigbors_kwargs)
    if (coord_type := kwargs.pop("coord_type", None)) not in (None, "generic"):
        raise ValueError(f"coord_type={coord_type!r}: only generic coordinates are supported.")
    kwargs.pop("library_key", None)  # the libraries are the graphs
    if extra := sorted(set(kwargs) - {"radius", "n_neighs", "delaunay"}):
        raise ValueError(f"dataset.spatial_neigbors_kwargs {extra}: only radius, n_neighs and delaunay are supported.")
    return kwargs


def _chain(cfg: CN, key: str, target: Path | None = None, *, drop_empty: bool) -> list[dict]:
    """The annchain steps from an AnnData (``adata``) to sample key ``key``'s graphs, in memory or in ``target``.

    Neighbours are built within each ``[split_key, key]`` value (``obsp[f"{key}_connectivities"]`` in memory,
    ``obsp["spatial_connectivities"]`` in a store), then the cells are sorted so each value is one contiguous run of
    rows: in memory, or streamed into the zarr store ``target`` (``anndata:write_sorted``) and read back backed. With ``drop_empty`` the cells with no expression (the
    ``EXPRESSED`` column, from ``_DROP_EMPTY``) are in no graph and left out of the sorted cells.
    """
    by = [["obs", cfg.dataset.split_key], ["obs", key]]
    mask = ["obs", EXPRESSED] if drop_empty else None
    graph = key if target is None else "spatial"  # a store holds one key: obsp["spatial_connectivities"]
    neighbors = {"use": ["obsm", "spatial"], "key": graph, "library": by, "mask_obs": mask, **_neighbors(cfg)}
    sort = {"inputs": {"adata": "adata"}, "by": by, "mask": mask}
    if target is not None:
        sort |= {"step": "anndata:write_sorted", "target": {"path": str(target), "overwrite": True}}
    return [
        {"step": "squidpy:add_spatial_neighbors", "inputs": {"adata": "adata"}, **neighbors},
        {"step": "anndata:sort", **sort},
    ]


def load_training_adata(cfg: CN) -> AnnData:
    """Read ``cfg.dataset.h5ad_data`` into memory, drop cells with no expression and apply
    ``cfg.dataset.segmentation_robustness`` (``[node_fraction, overflow_fraction]``) if set.
    """
    import scanpy as sc

    adata = sc.read_h5ad(cfg.dataset.h5ad_data)
    add_nonzero_mask(adata, use=X, out=["obs", EXPRESSED])
    adata = select(adata, mask=["obs", EXPRESSED])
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


def build_graph_datasets(adata: AnnData, cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of an in-memory AnnData, every cell kept.

    Per sample key, :func:`_chain` adds that key's graphs to ``adata`` (``obsp[f"{key}_connectivities"]``) and
    sorts a copy of the cells.
    """
    return _sorted_datasets(adata, cfg, drop_empty=False)


def _sorted_datasets(adata: AnnData, cfg: CN, *, drop_empty: bool) -> list:
    keys = cfg.dataset.sample_key
    sources = {key: Plan({"adata": adata}, _chain(cfg, key, drop_empty=drop_empty)).run()["sorted"] for key in keys}
    return _datasets(sources, cfg, _edges(keys))


def write_graph_stores(source: AnnData | str | os.PathLike, cfg: CN, path: str | os.PathLike, **load) -> Path:
    """Write one ``<sample key>.zarr`` per key into ``path`` (replacing any there), for :func:`open_graph_stores`.

    ``source`` is an AnnData, every cell kept, or a stored one (a path), whose cells with no expression are dropped,
    as :func:`load_graph_datasets` drops them. ``load`` (``backed=[...]``) goes to ``anndata:load``; with a zarr
    source, a backed X or layer is never in memory whole. Each store is written by ``anndata:write_sorted``.
    """
    path = Path(path)
    stored = not isinstance(source, AnnData)
    for key in cfg.dataset.sample_key:  # each key's plan gets its own copy: every store's graphs are "spatial"
        steps = _chain(cfg, key, path / f"{key}.zarr", drop_empty=stored)
        if stored:
            Plan({"source": InputPaths(source)}, [*_source_steps(cfg, **load), _DROP_EMPTY, *steps]).run()
        else:
            Plan({"adata": source.copy()}, steps).run()
    return path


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

    Each store holds the cells ordered so each ``[split_key, key]`` value is one contiguous run of rows, with the
    graphs in ``obsp["spatial_connectivities"]`` (:func:`write_graph_stores`). geome raises if a store is not
    ordered or lacks the graphs.
    """
    path = Path(path)
    sources = {key: path / f"{key}.zarr" for key in cfg.dataset.sample_key}
    if missing := [str(p) for p in sources.values() if not p.exists()]:
        raise FileNotFoundError(f"no graph store {missing}: write_graph_stores writes one per sample key.")
    return _datasets(sources, cfg, dict.fromkeys(sources, EDGES))


def load_graph_datasets(cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of a run.

    From the stores in ``cfg.dataset.graph_store`` if set. Else ``cfg.dataset.h5ad_data`` is prepared in memory,
    unless loading it takes more than ``cfg.dataset.memory_limit`` GiB: then it is sorted into stores in
    ``cfg.dataset.spill_path`` (:func:`write_graph_stores`) and training reads them, or, with no ``spill_path``,
    it is loaded anyway, with a warning.
    """
    if cfg.dataset.graph_store is not None:
        if cfg.dataset.segmentation_robustness is not None:
            raise ValueError("segmentation_robustness needs the in-memory path: unset dataset.graph_store.")
        print(f"Reading graph stores {cfg.dataset.graph_store} (dataset.h5ad_data is not read)")
        return open_graph_stores(cfg.dataset.graph_store, cfg)
    if cfg.dataset.segmentation_robustness is not None:
        return build_graph_datasets(load_training_adata(cfg), cfg)
    source, limit = cfg.dataset.h5ad_data, cfg.dataset.memory_limit
    if (size := memory_size(source)) > limit * 2**30:
        if cfg.dataset.spill_path is not None:
            # From a zarr store, X (or the layer) is read a block of rows at a time; an .h5ad is read whole.
            backed = (
                ()
                if Path(source).suffix in (".h5ad", ".h5")
                else (X if cfg.dataset.layer_key is None else ("layers", cfg.dataset.layer_key),)
            )
            print(f"{source} needs {size / 2**30:.1f} GiB: sorting it into graph stores in {cfg.dataset.spill_path}")
            return open_graph_stores(write_graph_stores(source, cfg, cfg.dataset.spill_path, backed=backed), cfg)
        warnings.warn(
            f"{source} needs {size / 2**30:.1f} GiB in memory, above dataset.memory_limit ({limit} GiB); loading it "
            "anyway. Raise dataset.memory_limit to load it without this warning, or set dataset.spill_path to sort it "
            "into graph stores there and train from them.",
            UserWarning,
            stacklevel=2,
        )
    adata = Plan({"source": InputPaths(source)}, _source_steps(cfg)).run()["adata"]
    add_nonzero_mask(adata, use=X, out=["obs", EXPRESSED])
    return _sorted_datasets(adata, cfg, drop_empty=True)

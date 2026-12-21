"""The data of a run: one annchain plan from one AnnData to one geome data module.

Each key of ``cfg.dataset.sample_key`` gives one graph per value of ``[cfg.dataset.split_key, key]``
(:class:`geome.GraphDataset`); several keys give several sets of graphs, concatenated per split. Neighbours are
built per graph, on that graph's cells only. The plan (:func:`preparation`), per sample key: load, mark the cells with
expression (``interscale:expressed``), neighbours (``squidpy:spatial_neighbors_*``), sort each graph into one run of
rows (``anndata:sort``), the key's graphs per split (``geome:graph_datasets``); then one data module over every key's
graphs (``interscale:data_module``).

- **In memory**: :func:`load_data_module` runs it on ``cfg.dataset.h5ad_data``, :func:`build_data_module` on a given
  AnnData.
- **Graph stores**, out of core: with ``cfg.dataset.graph_store`` set, each key's sorted cells are streamed into
  ``<key>.zarr`` there (``anndata:sort`` with a ``target``), or the store already there is read as it is;
  :func:`write_graph_stores` writes them ahead, :func:`open_graph_stores` only opens them.
"""

from __future__ import annotations

import bisect
import os
from pathlib import Path

import numpy as np
from annchain_core import InputPaths, Plan
from anndata import AnnData
from anndata.acc import A
from geome import GraphDataset, graph_rows
from torch.utils.data import ConcatDataset
from torch_geometric.data import Data
from yacs.config import CfgNode as CN

#: The key of the graphs in a store: ``obsp["spatial_connectivities"]`` and ``["spatial_distances"]``.
STORE_KEY = "spatial"
#: The obs column marking cells with expression.
EXPRESSED = "interscale_expressed"
NOISE_KEY = "interscale_noise"
SPLITS = ("train", "val", "test")
_X_FIELD = ("layers", None)


def _x_field(cfg: CN) -> tuple:
    """The node features' field: X, or ``cfg.dataset.layer_key``."""
    return _X_FIELD if cfg.dataset.layer_key is None else ("layers", cfg.dataset.layer_key)


def _fields(cfg: CN) -> tuple[list, dict[str, list]]:
    """``(x, node_attrs)``: the node features and further per-cell arrays the model reads, as fields (``["obsm", k]``)."""
    x = list(_x_field(cfg))
    if cfg.model.global_component.get("parameters", CN()).get("type_gex_embedding") != "Precomputed":
        return x, {}
    return x, {"embeddings": ["obsm", cfg.model.global_component.get("latent_obsm_key")]}


def _graphs(cfg: CN, key: str, graph: str = STORE_KEY) -> dict:
    """The step from sample key ``key``'s sorted cells (``sorted_<key>``) to its graphs per split (``train_<key>``,
    ``val_<key>``, ``test_<key>``; None without test cells), with the edges ``obsp[f"{graph}_connectivities"]``.
    """
    x, node_attrs = _fields(cfg)
    y = ["obs", cfg.dataset.prediction_obs] if "classification" in cfg.dataset.prediction_task else None
    by, split_key = [["obs", key]], ["obs", cfg.dataset.split_key]
    edges = ["obsp", f"{graph}_connectivities"]
    return {"step": "geome:graph_datasets", "inputs": {"adata": f"sorted_{key}"},
            "outputs": {s: f"{s}_{key}" for s in SPLITS},
            "by": by, "split_key": split_key, "x": x, "edges": edges, "y": y, "node_attrs": node_attrs}  # fmt: skip


def _data_module(cfg: CN, num_workers: int = 0) -> dict:
    """The step from every sample key's graphs per split to one data module (``datamodule``)."""
    keys = cfg.dataset.sample_key
    return {"step": "interscale:data_module", "inputs": {s: {k: f"{s}_{k}" for k in keys} for s in SPLITS},
            "batch_size": int(cfg.dataset.batch_size), "seed": int(cfg.optim.seed), "num_workers": num_workers}  # fmt: skip


def _datasets(dm) -> list:
    """``[train, val(, test)]`` of a data module."""
    return [dm.datasets[s] for s in SPLITS if s in dm.datasets]


class ConcatGraphDataset(ConcatDataset):
    """The graphs of several sample keys for one split, with the model-facing metadata of the first."""

    def __init__(self, datasets: list[GraphDataset]):
        super().__init__(datasets)
        first = datasets[0]
        self.var_names, self.class_names = first.var_names, first.class_names
        self.num_node_features, self.num_classes = first.num_node_features, first.num_classes

    def label_counts(self, level: str = "node") -> np.ndarray:
        return sum(d.label_counts(level) for d in self.datasets)

    def __getitems__(self, indices: list[int]) -> list:
        """A batch, each key's graphs read with one call to its dataset (what a DataLoader asks for)."""
        out, per_key = [None] * len(indices), {}
        for k, i in enumerate(indices):
            d = bisect.bisect_right(self.cumulative_sizes, i)
            per_key.setdefault(d, []).append((k, i - (self.cumulative_sizes[d - 1] if d > 0 else 0)))
        for d, items in per_key.items():
            for (k, _), graph in zip(items, self.datasets[d].__getitems__([i for _, i in items]), strict=True):
                out[k] = graph
        return out


def _neighbors(cfg: CN) -> tuple[str, dict]:
    """The squidpy step for ``cfg.dataset.spatial_neigbors_kwargs`` and its parameters, the mode picked as the
    deprecated ``sq.gr.spatial_neighbors(coord_type="generic")`` picked it: Delaunay if ``delaunay``, else radius if
    ``radius`` is set (``n_neighs`` is then ignored), else kNN.
    """
    kwargs = dict(cfg.dataset.spatial_neigbors_kwargs)
    if (coord_type := kwargs.pop("coord_type", None)) not in (None, "generic"):
        raise ValueError(f"coord_type={coord_type!r}: only generic coordinates are supported.")
    kwargs.pop("library_key", None)  # the libraries are the graphs
    delaunay, radius, n_neighs = kwargs.pop("delaunay", False), kwargs.pop("radius", None), kwargs.pop("n_neighs", 6)
    if delaunay:
        return "squidpy:spatial_neighbors_delaunay", {"radius": radius, **kwargs}
    if radius is not None:
        return "squidpy:spatial_neighbors_radius", {"radius": radius, **kwargs}
    return "squidpy:spatial_neighbors_knn", {"n_neighs": n_neighs, **kwargs}


def _add_spatial_neighbors(adata: AnnData, cfg: CN, *, key: str = STORE_KEY, library: list | None = None) -> None:
    """Write ``obsp[f"{key}_connectivities"]`` and ``_distances`` (replacing any there): :func:`_neighbors`'s step,
    one graph per combination of the ``library`` obs columns (``[["obs", column], ...]``) or one over every cell.
    """
    kinds = ("connectivities", "distances")
    for kind in kinds:
        adata.obsp.pop(f"{key}_{kind}", None)
    step, params = _neighbors(cfg)
    neighbors = {"step": step, "inputs": {"adata": "adata"}, "use": ["obsm", "spatial"], "key": key,
                 "library": library or [], **params}  # fmt: skip
    returns = {"adata": [["obsp", f"{key}_{kind}"] for kind in kinds]}
    built = Plan({"adata": adata}, [neighbors], returns=returns).run()["adata"]
    for kind in kinds:
        adata.obsp[f"{key}_{kind}"] = built.obsp[f"{key}_{kind}"]


def _chain(
    cfg: CN,
    key: str,
    target: Path | None = None,
    *,
    expressed_only: bool,
    graph: str = STORE_KEY,
    overwrite: bool = False,
    adata: str = "adata",
) -> list[dict]:
    """The steps from the AnnData named ``adata`` in the plan to sample key ``key``'s sorted cells (``sorted_<key>``),
    in memory or in ``target``.

    Neighbours are built within each ``[split_key, key]`` value (``obsp[f"{graph}_connectivities"]``), then the cells
    are sorted so each value is one contiguous run of rows: in memory, or streamed into the zarr store ``target``
    (replacing one there only with ``overwrite``) and read back backed. With ``expressed_only`` the cells with no
    expression (``EXPRESSED`` false) are in no graph and left out.
    """
    by = [["obs", cfg.dataset.split_key], ["obs", key]]
    mask = ["obs", EXPRESSED] if expressed_only else None
    step, params = _neighbors(cfg)
    neighbors = {"use": ["obsm", "spatial"], "key": graph, "library": by, "mask_obs": mask, **params}
    sort = {"inputs": {"adata": adata}, "outputs": {"sorted": f"sorted_{key}"}, "by": by, "mask": mask}
    if target is not None:
        sort["target"] = {"path": str(target), "overwrite": overwrite}
    return [
        {"step": step, "inputs": {"adata": adata}, **neighbors},
        {"step": "anndata:sort", **sort},
    ]


def load_training_adata(cfg: CN) -> AnnData:
    """Read ``cfg.dataset.h5ad_data`` into memory, drop cells with no expression and apply
    ``cfg.dataset.segmentation_robustness`` (``[node_fraction, overflow_fraction]``) if set.
    """
    import scanpy as sc

    from interscale._steps import expressed_rows

    adata = sc.read_h5ad(cfg.dataset.h5ad_data)
    adata.obs[EXPRESSED] = expressed_rows(adata.X)
    adata = adata[adata.obs[EXPRESSED].to_numpy()].copy()
    if cfg.dataset.segmentation_robustness is not None:
        from interscale.pp.segmentation_noise import apply_segmentation_noise

        node_fraction, overflow_fraction = cfg.dataset.segmentation_robustness
        print(f"Applying segmentation noise: node fraction {node_fraction}, overflow fraction {overflow_fraction}")
        _add_spatial_neighbors(adata, cfg)
        adata = apply_segmentation_noise(adata, node_fraction, overflow_fraction)
    return adata


def build_data_module(adata: AnnData, cfg: CN, num_workers: int = 0):
    """The data module of an in-memory AnnData, every cell kept; ``adata`` is left as it was.

    One plan: per sample key, :func:`_chain` builds that key's graphs (``obsp[f"{key}_connectivities"]``) and sorts a
    copy of the cells (1 + n_keys copies at the peak), then :func:`_graphs`; then :func:`_data_module`.
    """
    steps = []
    for key in cfg.dataset.sample_key:
        steps += [*_chain(cfg, key, expressed_only=False, graph=key), _graphs(cfg, key, graph=key)]
    plan = Plan({"adata": adata}, [*steps, _data_module(cfg, num_workers)], returns={"datamodule": None})
    return plan.run()["datamodule"]


def build_graph_datasets(adata: AnnData, cfg: CN) -> list:
    """``[train, val(, test)]`` of :func:`build_data_module`."""
    return _datasets(build_data_module(adata, cfg))


def _prepare(source: str | os.PathLike, cfg: CN, key: str, store: Path | None = None, **kw) -> list[dict]:
    """Preprocessing, the steps from a stored AnnData (``source``) to sample key ``key``'s sorted cells: load, mark the
    cells with expression, :func:`_chain` (neighbours, sort; the cells with no expression dropped), in memory or into
    ``store``. Into a store, a zarr source's features are streamed a block of rows at a time, never read whole.
    """
    noise = cfg.dataset.segmentation_robustness
    streamed = store is not None and Path(source).is_dir() and noise is None  # noise changes X in memory
    backed = [list(f) for f in dict.fromkeys([_X_FIELD, _x_field(cfg)])] if streamed else []
    adata = f"adata_{key}"
    steps = [
        {"step": "anndata:load", "inputs": {"source": "source"}, "outputs": {"adata": adata}, "backed": backed},
        {"step": "interscale:expressed", "inputs": {"adata": adata}, "use": _X_FIELD, "out": ["obs", EXPRESSED]},
    ]
    if noise is not None:  # over the expressed cells, with one graph over all of them, as load_training_adata
        step, params = _neighbors(cfg)
        selected, noisy = f"selected_{key}", f"noisy_{key}"
        node_fraction, overflow_fraction = noise
        steps += [
            {"step": "anndata:select", "inputs": {"adata": adata}, "outputs": {"selected": selected},
             "mask": ["obs", EXPRESSED]},
            {"step": step, "inputs": {"adata": selected}, "use": ["obsm", "spatial"], "key": NOISE_KEY, **params},
            {"step": "interscale:segmentation_noise", "inputs": {"adata": selected}, "outputs": {"noisy": noisy},
             "node_fraction": node_fraction, "overflow_fraction": overflow_fraction,
             "graph": ["obsp", f"{NOISE_KEY}_connectivities"]},
        ]  # fmt: skip
        adata = noisy
    return [*steps, *_chain(cfg, key, store, expressed_only=True, adata=adata, **kw)]


def _load_store(cfg: CN, key: str) -> dict:
    """The step reading sample key ``key``'s graph store (the input ``store_<key>``) as :func:`_prepare` leaves it
    (``sorted_<key>``): obs, and the arrays the graphs read, backed.
    """
    x, node_attrs = _fields(cfg)
    arrays = [x, ["obsp", f"{STORE_KEY}_connectivities"], *node_attrs.values()]
    load = {"step": "anndata:load", "inputs": {"source": f"store_{key}"}, "outputs": {"adata": f"sorted_{key}"}}
    return {**load, "fields": [["obs"], *arrays], "backed": arrays}


def write_graph_stores(
    source: AnnData | str | os.PathLike,
    cfg: CN,
    path: str | os.PathLike,
    *,
    overwrite: bool = False,
) -> Path:
    """Write one ``<sample key>.zarr`` per key into ``path``, for :func:`open_graph_stores`. A store already there is
    replaced only with ``overwrite``; without it the plan refuses before writing.

    ``source`` is an AnnData, every cell kept and left as it was, or a stored one (a path, read once per key), whose
    cells with no expression are dropped, as :func:`load_graph_datasets` drops them (:func:`_prepare`). Each store is
    written by ``anndata:sort`` with a ``target``, with its graphs as ``obsp["spatial_connectivities"]``: one plan per
    key, since every store's graphs have that one name.
    """
    path = Path(path)
    for key in cfg.dataset.sample_key:
        target = path / f"{key}.zarr"
        if isinstance(source, AnnData):  # graphs of its own under the store's name are left out of the store
            own = [["obsp", k] for k in (f"{STORE_KEY}_connectivities", f"{STORE_KEY}_distances") if k in source.obsp]
            drop = [{"step": "anndata:select_fields", "inputs": {"adata": "adata"}, "drop": own}] if own else []
            chain = _chain(
                cfg, key, target, expressed_only=False, overwrite=overwrite, adata="selected" if own else "adata"
            )
            Plan({"adata": source}, [*drop, *chain]).run()
        else:
            Plan({"source": InputPaths(source)}, _prepare(source, cfg, key, target, overwrite=overwrite)).run()
    return path


def inference_graphs(adata: AnnData, cfg: CN) -> list[tuple[np.ndarray, Data]]:
    """``(rows, graph)`` for every value of the first sample key, for ``get_model_output``.

    One graph per value of ``cfg.dataset.sample_key[0]`` over all of its cells, whatever their split, with
    neighbours built on that graph's cells; later sample keys are not used, since every cell gets one output.
    ``rows`` are the graph's cells as row positions in ``adata``; cells with no value are in no graph. Nothing
    is left in ``adata``.
    """
    key = cfg.dataset.sample_key[0]
    try:
        _add_spatial_neighbors(adata, cfg, key=f"_{key}", library=[["obs", key]])
        x, node_attrs = _fields(cfg)
        node_attrs = {attr: A.from_json(f) for attr, f in node_attrs.items()}
        dataset = GraphDataset(adata, by=key, x=A.from_json(x), node_attrs=node_attrs, edges=f"_{key}_connectivities")
        graphs = [dataset[i] for i in range(len(dataset))]
    finally:
        for kind in ("connectivities", "distances"):
            adata.obsp.pop(f"_{key}_{kind}", None)
    rows = graph_rows(adata.obs, [key])[1]  # the order GraphDataset numbers its graphs in
    return list(zip(rows, graphs, strict=True))


def open_graph_stores(path: str | os.PathLike, cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of the stores in ``path``: one ``<sample key>.zarr`` per key.

    Each store holds the cells ordered so each ``[split_key, key]`` value is one contiguous run of rows, with the
    graphs in ``obsp["spatial_connectivities"]`` (:func:`write_graph_stores`). geome raises if a store is not
    ordered or lacks the graphs.
    """
    path, keys = Path(path), cfg.dataset.sample_key
    if missing := [str(path / f"{key}.zarr") for key in keys if not (path / f"{key}.zarr").exists()]:
        raise FileNotFoundError(f"no graph store {missing}: write_graph_stores writes one per sample key.")
    inputs = {f"store_{key}": InputPaths(path / f"{key}.zarr") for key in keys}
    steps = [step for key in keys for step in (_load_store(cfg, key), _graphs(cfg, key))]
    plan = Plan(inputs, [*steps, _data_module(cfg)], returns={"datamodule": None})
    return _datasets(plan.run()["datamodule"])


def preparation(cfg: CN, num_workers: int = 0) -> Plan:
    """The data preparation of a run as one annchain plan, from ``cfg.dataset.h5ad_data`` (``source``) to one data
    module (``datamodule``, :func:`_data_module`). ``plan.to_yaml(path)`` writes it as a chain file of its steps.

    The dataset's config says which steps, per sample key:

    - ``cfg.dataset.graph_store`` unset: :func:`_prepare` in memory;
    - set, out of core: :func:`_prepare` into ``<key>.zarr`` there, or, if that store is already there (``store_<key>``),
      :func:`_load_store`, which reads it as it is.

    then the key's graphs (:func:`_graphs`, geome's ``geome:graph_datasets``).
    """
    inputs, steps = {}, []
    for key in cfg.dataset.sample_key:
        store = None if cfg.dataset.graph_store is None else Path(cfg.dataset.graph_store) / f"{key}.zarr"
        if store is not None and store.exists():
            print(f"Reading {store} as it is (delete it to write it again)")
            inputs[f"store_{key}"] = InputPaths(store)
            steps.append(_load_store(cfg, key))
        else:
            inputs["source"] = InputPaths(cfg.dataset.h5ad_data)
            steps += _prepare(cfg.dataset.h5ad_data, cfg, key, store)
        steps.append(_graphs(cfg, key))
    return Plan(inputs, [*steps, _data_module(cfg, num_workers)], returns={"datamodule": None})


def load_data_module(cfg: CN, num_workers: int = 0):
    """The data module of a run: :func:`preparation`'s plan, run."""
    return preparation(cfg, num_workers).run()["datamodule"]


def load_graph_datasets(cfg: CN) -> list:
    """``[train, val(, test)]`` of :func:`load_data_module`."""
    return _datasets(load_data_module(cfg))

"""The ``[train, val(, test)]`` datasets of a run: one graph per (sample key, split, sample).

Each key of ``cfg.dataset.sample_key`` gives one graph per value of ``[cfg.dataset.split_key, key]``
(:class:`geome.GraphDataset`); several keys give several sets of graphs, concatenated per split. Neighbours are
built per graph, on that graph's cells only. Both ways the data comes are prepared by :func:`_chain`, annchain
steps of annchain-anndata (drop cells with no expression, neighbours, sort each graph into one run of rows):

- **In memory**: :func:`load_graph_datasets` runs it on ``cfg.dataset.h5ad_data``, :func:`build_graph_datasets`
  on a given AnnData.
- **Graph stores**: :func:`write_graph_stores` streams each key's sorted cells into ``<key>.zarr``
  (``anndata:sort`` with a ``target``); :func:`open_graph_stores` opens them, from ``cfg.dataset.graph_store``, or from
  ``cfg.dataset.spill_path`` when preparing the data in memory would take more than ``cfg.dataset.budget_before_spill``.
"""

from __future__ import annotations

import bisect
import os
import warnings
from pathlib import Path

import annchain_anndata
import numpy as np
import pint
from annchain import InputPaths, Plan
from annchain_anndata import add_mask, memory_size, select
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
_X_FIELD = ("layers", None)


def _x_field(cfg: CN) -> tuple:
    """The node features' field: X, or ``cfg.dataset.layer_key``."""
    return _X_FIELD if cfg.dataset.layer_key is None else ("layers", cfg.dataset.layer_key)


def _fields(cfg: CN) -> tuple[list, dict[str, list]]:
    """``(x, extra)``: the node features and further per-cell arrays the model reads, as fields (``["obsm", k]``)."""
    x = list(_x_field(cfg))
    if cfg.model.global_component.get("parameters", CN()).get("type_gex_embedding") != "Precomputed":
        return x, {}
    return x, {"embeddings": ["obsm", cfg.model.global_component.get("latent_obsm_key")]}


def _graphs(cfg: CN, key: str, graph: str = STORE_KEY) -> dict:
    """The step from sample key ``key``'s sorted cells (``sorted``) to its graphs: ``train``, ``val`` and ``test``
    (None without test cells), geome datasets with the edges ``obsp[f"{graph}_connectivities"]``.
    """
    x, extra = _fields(cfg)
    y = ["obs", cfg.dataset.prediction_obs] if "classification" in cfg.dataset.prediction_task else None
    by, split_key = [["obs", key]], ["obs", cfg.dataset.split_key]
    edges = ["obsp", f"{graph}_connectivities"]
    return {"step": "geome:graph_datasets", "inputs": {"adata": "sorted"}, "by": by, "split_key": split_key,
            "x": x, "edges": edges, "y": y, "extra": extra}  # fmt: skip


def _per_split(outs: list[dict]) -> list:
    """``[train, val(, test)]`` of :func:`_graphs`' outputs for every sample key, each split's concatenated."""
    datasets = []
    for split in ("train", "val", "test"):
        per_key = [out[split] for out in outs if out[split] is not None]
        if split == "test" and len(per_key) == 0:
            break
        datasets.append(per_key[0] if len(per_key) == 1 else ConcatGraphDataset(per_key))
    return datasets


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
        return "squidpy:add_spatial_neighbors_delaunay", {"radius": radius, **kwargs}
    if radius is not None:
        return "squidpy:add_spatial_neighbors_radius", {"radius": radius, **kwargs}
    return "squidpy:add_spatial_neighbors_knn", {"n_neighs": n_neighs, **kwargs}


def _add_spatial_neighbors(adata: AnnData, cfg: CN, *, key: str = STORE_KEY, library: list | None = None) -> None:
    """Write ``obsp[f"{key}_connectivities"]`` and ``_distances`` (replacing any there): :func:`_neighbors`'s step,
    one graph per combination of the ``library`` obs columns (``[["obs", column], ...]``) or one over every cell.
    """
    for kind in ("connectivities", "distances"):
        adata.obsp.pop(f"{key}_{kind}", None)
    step, params = _neighbors(cfg)
    builder = getattr(annchain_anndata, step.removeprefix("squidpy:"))
    builder(adata, use=["obsm", "spatial"], key=key, library=library or [], mask_obs=None, **params)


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
    """The annchain steps from the AnnData named ``adata`` in the plan to sample key ``key``'s graphs, in memory or in ``target``.

    Neighbours are built within each ``[split_key, key]`` value (``obsp[f"{graph}_connectivities"]``), then the cells
    are sorted so each value is one contiguous run of rows: in memory, or streamed into the zarr store ``target``
    (replacing one there only with ``overwrite``) and read back backed. With ``expressed_only`` the cells with no expression (``EXPRESSED`` false) are in no graph and left out.
    """
    by = [["obs", cfg.dataset.split_key], ["obs", key]]
    mask = ["obs", EXPRESSED] if expressed_only else None
    step, params = _neighbors(cfg)
    neighbors = {"use": ["obsm", "spatial"], "key": graph, "library": by, "mask_obs": mask, **params}
    sort = {"inputs": {"adata": adata}, "by": by, "mask": mask}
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

    adata = sc.read_h5ad(cfg.dataset.h5ad_data)
    add_mask(adata, use=_X_FIELD, out=["obs", EXPRESSED])
    adata = select(adata, mask=["obs", EXPRESSED])
    if cfg.dataset.segmentation_robustness is not None:
        from interscale.pp.segmentation_noise import apply_segmentation_noise

        node_fraction, overflow_fraction = cfg.dataset.segmentation_robustness
        print(f"Applying segmentation noise: node fraction {node_fraction}, overflow fraction {overflow_fraction}")
        _add_spatial_neighbors(adata, cfg)
        adata = apply_segmentation_noise(adata, node_fraction, overflow_fraction)
    return adata


def build_graph_datasets(adata: AnnData, cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of an in-memory AnnData, every cell kept.

    Per sample key, :func:`_chain` adds that key's graphs to ``adata`` (``obsp[f"{key}_connectivities"]`` and
    ``_distances``, replacing any there) and sorts a copy of the cells: 1 + n_keys copies at the peak.
    """
    outs = []
    for key in cfg.dataset.sample_key:
        for kind in ("connectivities", "distances"):  # annchain refuses to overwrite; rebuilding replaces them
            adata.obsp.pop(f"{key}_{kind}", None)
        steps = [*_chain(cfg, key, expressed_only=False, graph=key), _graphs(cfg, key, graph=key)]
        outs.append(Plan({"adata": adata}, steps).run())
    return _per_split(outs)


def _prepare(source: str | os.PathLike, cfg: CN, key: str, store: Path | None = None, **kw) -> list[dict]:
    """Preprocessing, the steps from a stored AnnData to sample key ``key``'s graphs: load, mark the cells with
    expression, :func:`_chain` (neighbours, sort; the cells with no expression dropped), in memory or into ``store``.
    Into a store, a zarr source's features are streamed a block of rows at a time, never read whole.
    """
    noise = cfg.dataset.segmentation_robustness
    streamed = store is not None and Path(source).is_dir() and noise is None  # noise changes X in memory
    backed = [list(f) for f in dict.fromkeys([_X_FIELD, _x_field(cfg)])] if streamed else []
    steps = [
        {"step": "anndata:load", "inputs": {"source": "source"}, "backed": backed},
        {"step": "anndata:add_mask", "inputs": {"adata": "adata"}, "use": _X_FIELD, "out": ["obs", EXPRESSED]},
    ]
    if noise is not None:  # over the expressed cells, with one graph over all of them, as load_training_adata
        step, params = _neighbors(cfg)
        neighbors = {"use": ["obsm", "spatial"], "key": NOISE_KEY, **params}
        node_fraction, overflow_fraction = noise
        steps += [
            {"step": "anndata:select", "inputs": {"adata": "adata"}, "mask": ["obs", EXPRESSED]},
            {"step": step, "inputs": {"adata": "selected"}, **neighbors},
            {"step": "interscale:segmentation_noise", "inputs": {"adata": "selected"},
             "node_fraction": node_fraction, "overflow_fraction": overflow_fraction,
             "graph": ["obsp", f"{NOISE_KEY}_connectivities"]},
        ]  # fmt: skip
    return [*steps, *_chain(cfg, key, store, expressed_only=True, adata="adata" if noise is None else "noisy", **kw)]


def _load_store(cfg: CN) -> dict:
    """The step reading a graph store as :func:`_prepare` leaves it (``sorted``): obs, and the arrays the graphs read,
    backed.
    """
    x, extra = _fields(cfg)
    arrays = [x, ["obsp", f"{STORE_KEY}_connectivities"], *extra.values()]
    load = {"step": "anndata:load", "inputs": {"source": "source"}, "outputs": {"adata": "sorted"}}
    return {**load, "fields": [["obs"], *arrays], "backed": arrays}


def _run(source: str | os.PathLike, steps: list[dict]) -> dict:
    """The outputs of the last of ``steps``, run on the stored AnnData ``source``."""
    return Plan({"source": InputPaths(source)}, steps).run()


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
    written by ``anndata:sort`` with a ``target``.
    """
    path, keys = Path(path), cfg.dataset.sample_key
    if not isinstance(source, AnnData):
        for key in keys:
            _run(source, _prepare(source, cfg, key, path / f"{key}.zarr", overwrite=overwrite))
        return path
    # every store's graphs are STORE_KEY's of ``source``: its own are set aside while each key's are built
    graphs = [f"{STORE_KEY}_connectivities", f"{STORE_KEY}_distances"]
    saved = {k: source.obsp.pop(k) for k in graphs if k in source.obsp}
    try:
        for key in keys:
            for k in graphs:
                source.obsp.pop(k, None)
            steps = _chain(cfg, key, path / f"{key}.zarr", expressed_only=False, overwrite=overwrite)
            Plan({"adata": source}, steps).run()
    finally:
        for k in graphs:
            source.obsp.pop(k, None)
        source.obsp.update(saved)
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
        x, extra = _fields(cfg)
        extra = {attr: A.from_json(f) for attr, f in extra.items()}
        dataset = GraphDataset(adata, by=key, x=A.from_json(x), extra=extra, edges=f"_{key}_connectivities")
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
    return _per_split([_run(path / f"{key}.zarr", [_load_store(cfg), _graphs(cfg, key)]) for key in keys])


def load_graph_datasets(cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of a run: opened from the stores in ``cfg.dataset.graph_store`` if set,
    else the outputs of :func:`preparation`'s plans, concatenated per split.
    """
    if cfg.dataset.graph_store is not None:
        if cfg.dataset.segmentation_robustness is not None:
            raise ValueError("segmentation_robustness needs the in-memory path: unset dataset.graph_store.")
        print(f"Reading graph stores {cfg.dataset.graph_store} (dataset.h5ad_data is not read)")
        return open_graph_stores(cfg.dataset.graph_store, cfg)
    return _per_split([plan.run() for plan in preparation(cfg)])


def preparation(cfg: CN) -> list[Plan]:
    """The data preparation of a run: one annchain plan per sample key, ending in that key's graphs (:func:`_graphs`,
    geome's ``geome:graph_datasets``). ``plan.to_yaml(path)`` writes one as a chain file of its steps.

    Which steps, decided here:

    - in memory: :func:`_prepare` on ``cfg.dataset.h5ad_data``;
    - into a store, if that would take more than ``cfg.dataset.budget_before_spill`` (a size such as ``"16 GiB"``:
      the data and a sorted copy per sample key): :func:`_prepare` into ``<key>.zarr`` in ``cfg.dataset.spill_path``
      (with no ``spill_path``, in memory anyway, with a warning);
    - a ``<key>.zarr`` already there: :func:`_load_store`, read as it is.
    """
    source, keys, spill = cfg.dataset.h5ad_data, cfg.dataset.sample_key, None
    if (need := memory_size(source) * (1 + len(keys))) > pint.Quantity(cfg.dataset.budget_before_spill).to("B").m:
        if cfg.dataset.spill_path is None:
            msg = f"{source} needs {need / 2**30:.1f} GiB > dataset.budget_before_spill; set dataset.spill_path"
            warnings.warn(f"{msg} to train from stores.", UserWarning, stacklevel=2)
        else:
            spill = Path(cfg.dataset.spill_path)
            print(f"{source} needs {need / 2**30:.1f} GiB in memory: graph stores in {spill}")
    plans = []
    for key in keys:
        store = None if spill is None else spill / f"{key}.zarr"
        if store is not None and store.exists():
            print(f"Reading {store} as it is (delete it to write it again)")
            src, steps = store, [_load_store(cfg)]
        else:
            src, steps = source, _prepare(source, cfg, key, store)
        plans.append(Plan({"source": InputPaths(src)}, [*steps, _graphs(cfg, key)]))
    return plans

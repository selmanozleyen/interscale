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
import hashlib
import json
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
_X_FIELD = ("layers", None)


def _x_field(cfg: CN) -> tuple:
    """The node features' field: X, or ``cfg.dataset.layer_key``."""
    return _X_FIELD if cfg.dataset.layer_key is None else ("layers", cfg.dataset.layer_key)


def _fields(cfg: CN) -> tuple:
    """``(x, extra)``: the node features and further per-cell arrays the model reads."""
    x = A.from_json(list(_x_field(cfg)))
    if cfg.model.global_component.get("parameters", CN()).get("type_gex_embedding") != "Precomputed":
        return x, {}
    return x, {"embeddings": A.obsm[cfg.model.global_component.get("latent_obsm_key")]}


def _datasets(sources: dict, cfg: CN, edges: dict[str, str]) -> list:
    """``[train, val(, test)]``: per split, the graphs of every sample key (``sources[key]``: AnnData or store)."""
    x, extra = _fields(cfg)
    split_key = cfg.dataset.split_key
    label = cfg.dataset.prediction_obs if "classification" in cfg.dataset.prediction_task else None
    out = []
    for split in ["train", "val", "test"]:
        per_key = [
            GraphDataset(
                source, by=[split_key, key], x=x, y=label, extra=extra,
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


def _load_step(backed: tuple = ()) -> dict:
    """Read ``source``, every field; ``backed`` ones stay on disk."""
    return {"step": "anndata:load", "inputs": {"source": "source"}, "backed": [list(f) for f in backed]}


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
    cfg: CN, key: str, target: Path | None = None, *, expressed_only: bool, overwrite: bool = False
) -> list[dict]:
    """The annchain steps from an AnnData (``adata``) to sample key ``key``'s graphs, in memory or in ``target``.

    Neighbours are built within each ``[split_key, key]`` value (``obsp[f"{key}_connectivities"]`` in memory,
    ``obsp["spatial_connectivities"]`` in a store), then the cells are sorted so each value is one contiguous run of
    rows: in memory, or streamed into the zarr store ``target`` (replacing one there only with ``overwrite``) and read
    back backed. With ``expressed_only`` the cells with no expression (``EXPRESSED`` false) are in no graph and left out.
    """
    by = [["obs", cfg.dataset.split_key], ["obs", key]]
    mask = ["obs", EXPRESSED] if expressed_only else None
    graph = key if target is None else STORE_KEY  # a store holds one key's graphs
    step, params = _neighbors(cfg)
    neighbors = {"use": ["obsm", "spatial"], "key": graph, "library": by, "mask_obs": mask, **params}
    sort = {"inputs": {"adata": "adata"}, "by": by, "mask": mask}
    if target is not None:
        sort["target"] = {"path": str(target), "overwrite": overwrite}
    return [
        {"step": step, "inputs": {"adata": "adata"}, **neighbors},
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
    return _sorted_datasets(adata, cfg, expressed_only=False)


def _sorted_datasets(adata: AnnData, cfg: CN, *, expressed_only: bool) -> list:
    keys = cfg.dataset.sample_key
    sources = {}
    for key in keys:
        for kind in ("connectivities", "distances"):  # annchain refuses to overwrite; rebuilding replaces them
            adata.obsp.pop(f"{key}_{kind}", None)
        sources[key] = Plan({"adata": adata}, _chain(cfg, key, expressed_only=expressed_only)).run()["sorted"]
    return _datasets(sources, cfg, {key: f"{key}_connectivities" for key in keys})


def write_graph_stores(
    source: AnnData | str | os.PathLike,
    cfg: CN,
    path: str | os.PathLike,
    *,
    backed: tuple = (),
    overwrite: bool = False,
) -> Path:
    """Write one ``<sample key>.zarr`` per key into ``path``, for :func:`open_graph_stores`. A store already there is
    replaced only with ``overwrite``; without it the plan refuses before writing.

    ``source`` is an AnnData, every cell kept and left as it was, or a stored one (a path, read once per key), whose
    cells with no expression are dropped, as :func:`load_graph_datasets` drops them. ``backed`` fields of a zarr
    source are read a block of rows at a time, never whole. Each store is written by ``anndata:sort`` with a ``target``.
    """
    path, keys = Path(path), cfg.dataset.sample_key
    if not isinstance(source, AnnData):
        for key in keys:
            steps = _chain(cfg, key, path / f"{key}.zarr", expressed_only=True, overwrite=overwrite)
            mask = {
                "step": "anndata:add_mask",
                "inputs": {"adata": "adata"},
                "use": _X_FIELD,
                "out": ["obs", EXPRESSED],
            }
            Plan({"source": InputPaths(source)}, [_load_step(backed), mask, *steps]).run()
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


def _spill_dir(cfg: CN) -> Path:
    """Where ``cfg``'s stores spill: a directory of ``spill_path`` named by the source and what shapes the graphs."""
    source = Path(cfg.dataset.h5ad_data).resolve()
    # a zarr store's chunks change in place without touching the directory, so take the newest file under it
    files = [source] if source.is_file() else [p for p in source.rglob("*") if p.is_file()]
    stamp = [(f.stat().st_size, f.stat().st_mtime_ns) for f in files]
    graphs = [str(source), sum(s for s, _ in stamp), max(m for _, m in stamp), cfg.dataset.split_key,
              list(cfg.dataset.sample_key)]  # fmt: skip
    digest = hashlib.sha1(json.dumps([*graphs, _neighbors(cfg)], default=str).encode()).hexdigest()[:12]
    return Path(cfg.dataset.spill_path) / f"{source.stem}-{digest}"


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
        dataset = GraphDataset(adata, by=key, x=x, extra=extra, edges=f"_{key}_connectivities")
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
    path = Path(path)
    sources = {key: path / f"{key}.zarr" for key in cfg.dataset.sample_key}
    if missing := [str(p) for p in sources.values() if not p.exists()]:
        raise FileNotFoundError(f"no graph store {missing}: write_graph_stores writes one per sample key.")
    return _datasets(sources, cfg, dict.fromkeys(sources, f"{STORE_KEY}_connectivities"))


def load_graph_datasets(cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of a run.

    From the stores in ``cfg.dataset.graph_store`` if set. Else ``cfg.dataset.h5ad_data`` is prepared in memory,
    unless that takes more than ``cfg.dataset.budget_before_spill`` (a size such as ``"16 GiB"``; the data, and a sorted copy per sample key): then
    it is sorted into stores under ``cfg.dataset.spill_path`` (:func:`write_graph_stores`; reused while the source
    and the graph settings are unchanged) and training reads them, or, with no ``spill_path``, it is loaded anyway,
    with a warning. From a zarr source X and the features are streamed into the stores; an ``.h5ad`` is read whole.
    """
    if cfg.dataset.graph_store is not None:
        if cfg.dataset.segmentation_robustness is not None:
            raise ValueError("segmentation_robustness needs the in-memory path: unset dataset.graph_store.")
        print(f"Reading graph stores {cfg.dataset.graph_store} (dataset.h5ad_data is not read)")
        return open_graph_stores(cfg.dataset.graph_store, cfg)
    if cfg.dataset.segmentation_robustness is not None:
        return build_graph_datasets(load_training_adata(cfg), cfg)
    source, limit = cfg.dataset.h5ad_data, pint.Quantity(cfg.dataset.budget_before_spill).to("B").magnitude
    keys = cfg.dataset.sample_key
    if (need := memory_size(source) * (1 + len(keys))) > limit:
        if cfg.dataset.spill_path is not None:
            spill = _spill_dir(cfg)
            if not (spill / "complete").exists():
                backed = tuple(dict.fromkeys([_X_FIELD, _x_field(cfg)])) if Path(source).is_dir() else ()
                print(f"{source} needs {need / 2**30:.1f} GiB in memory: sorting it into graph stores in {spill}")
                write_graph_stores(source, cfg, spill, backed=backed, overwrite=True)  # redo a write that stopped
                (spill / "complete").touch()
            return open_graph_stores(spill, cfg)
        warnings.warn(
            f"{source} needs {need / 2**30:.1f} GiB > dataset.budget_before_spill; set dataset.spill_path to train from "
            "stores.",
            UserWarning,
            stacklevel=2,
        )
    adata = Plan({"source": InputPaths(source)}, [_load_step()]).run()["adata"]
    add_mask(adata, use=_X_FIELD, out=["obs", EXPRESSED])
    return _sorted_datasets(adata, cfg, expressed_only=True)

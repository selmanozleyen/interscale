"""The ``[train, val(, test)]`` datasets of a run: one graph per (sample key, split, sample).

Each key of ``cfg.dataset.sample_key`` gives one graph per value of ``[cfg.dataset.split_key, key]``
(:class:`geome.GraphDataset`); several keys give several sets of graphs, concatenated per split.
Neighbours are computed per graph, on that graph's cells only. In memory the graphs are sliced from the AnnData;
with ``cfg.dataset.graph_store_dir`` they are read from a store that :func:`anndata_ooc.write_ordered` wrote once
from the file, without loading the matrices, one slice per graph.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import anndata
import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from anndata.acc import A
from anndata_ooc import write_ordered
from geome import GraphDataset, graph_rows
from torch.utils.data import ConcatDataset
from yacs.config import CfgNode as CN

from ._neighbors import neighbors

#: Bump when the way graphs are built changes, so old stores stop matching.
STORE_VERSION = 4
EDGES = "spatial_connectivities"


def _neighbors_kwargs(cfg: CN) -> dict:
    return {k: v for k, v in dict(cfg.dataset.spatial_neigbors_kwargs).items() if k != "library_key"}


def _embeddings_key(cfg: CN) -> str | None:
    precomputed = cfg.model.global_component.get("parameters", CN()).get("type_gex_embedding") == "Precomputed"
    return cfg.model.global_component.get("latent_obsm_key") if precomputed else None


def _label_key(cfg: CN) -> str | None:
    return cfg.dataset.prediction_obs if "classification" in cfg.dataset.prediction_task else None


def _datasets(sources: dict, cfg: CN, edges: dict[str, str]) -> list:
    """``[train, val(, test)]``: per split, the graphs of every sample key (``sources[key]``: AnnData or store)."""
    x = A.X if cfg.dataset.layer_key is None else A.layers[cfg.dataset.layer_key]
    embeddings = _embeddings_key(cfg)
    extra = {} if embeddings is None else {"embeddings": A.obsm[embeddings]}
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


def _graph_neighbors(adata: AnnData, by: list[str], kwargs: dict) -> sp.csr_matrix:
    """Every graph's neighbours, computed on that graph's cells, as one ``n_obs x n_obs`` matrix."""
    connectivities = neighbors(**kwargs)
    rows, cols, values = [], [], []
    for r in graph_rows(adata.obs, by)[1]:
        block = sp.coo_matrix(connectivities(adata[r]))
        rows.append(r[block.row])
        cols.append(r[block.col])
        values.append(block.data)
    n = adata.n_obs
    return sp.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def build_graph_datasets(adata: AnnData, cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of an in-memory AnnData.

    Adds one ``obsp[f"{key}_connectivities"]`` per sample key, in place.
    """
    edges = {}
    for key in cfg.dataset.sample_key:
        edges[key] = f"{key}_connectivities"
        adata.obsp[edges[key]] = _graph_neighbors(adata, [cfg.dataset.split_key, key], _neighbors_kwargs(cfg))
    return _datasets(dict.fromkeys(cfg.dataset.sample_key, adata), cfg, edges)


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
        import squidpy as sq

        from interscale.pp.segmentation_noise import apply_segmentation_noise

        node_fraction, overflow_fraction = cfg.dataset.segmentation_robustness
        print(f"Applying segmentation noise: node fraction {node_fraction}, overflow fraction {overflow_fraction}")
        sq.gr.spatial_neighbors(adata, **cfg.dataset.spatial_neigbors_kwargs)
        adata = apply_segmentation_noise(adata, node_fraction, overflow_fraction)
    return adata


def graph_store_fingerprint(cfg: CN) -> dict:
    """The config values the graphs depend on: equal fingerprints build identical stores.

    Training-only settings (masking, batch size, model, optimiser) are deliberately absent. The
    source enters as its path string plus size and mtime, so moving or copying it (new mtime)
    forces a rebuild, and for a ``.zarr`` directory an in-place rewrite of its arrays does not
    change the directory's own stat and is not detected.
    """
    source = str(cfg.dataset.h5ad_data)
    stat = os.stat(source) if source and os.path.exists(source) else None
    fingerprint = {
        "store_version": STORE_VERSION,
        "source": source,
        "source_size": None if stat is None else stat.st_size,
        "source_mtime_ns": None if stat is None else stat.st_mtime_ns,
        "layer_key": cfg.dataset.layer_key,
        "sample_key": list(cfg.dataset.sample_key),
        "split_key": cfg.dataset.split_key,
        "prediction_task": cfg.dataset.prediction_task,
        "prediction_obs": _label_key(cfg),
        "spatial_neighbors": _neighbors_kwargs(cfg),
        "embeddings_obsm_key": _embeddings_key(cfg),
        "segmentation_robustness": None
        if cfg.dataset.segmentation_robustness is None
        else list(cfg.dataset.segmentation_robustness),
    }
    # Segmentation noise is random, so the graphs also depend on the seed that drew it.
    if cfg.dataset.segmentation_robustness is not None:
        fingerprint["seed"] = int(cfg.optim.seed)
    return fingerprint


def graph_store_path(store_dir: str | os.PathLike, cfg: CN) -> Path:
    """``<store_dir>/<dataset.name>-<fingerprint hash>/``: one directory of stores (one per sample key) per config."""
    digest = hashlib.sha256(json.dumps(graph_store_fingerprint(cfg), sort_keys=True).encode()).hexdigest()[:16]
    return Path(store_dir) / f"{cfg.dataset.name or 'graphs'}-{digest}"


def write_graph_stores(source: AnnData | str | os.PathLike, cfg: CN, path: str | os.PathLike) -> Path:
    """Write one :func:`~anndata_ooc.write_ordered` store per sample key under ``path``, each with its graphs.

    ``source`` is a path (read without loading the matrices; cells with no expression are dropped) or an
    AnnData (taken as is). A key whose store exists is skipped, so an interrupted run resumes.
    """
    path = Path(path)
    x = "X" if cfg.dataset.layer_key is None else A.layers[cfg.dataset.layer_key]
    obsm = [A.obsm["spatial"]] + ([] if _embeddings_key(cfg) is None else [A.obsm[_embeddings_key(cfg)]])
    shard_rows = cfg.dataset.graph_store_shard_rows
    layout = {} if shard_rows is None else {"shard_rows": shard_rows}  # None: write_ordered's default
    for key in cfg.dataset.sample_key:
        if (path / f"{key}.zarr").exists():
            continue
        path.mkdir(parents=True, exist_ok=True)
        # A source written by a recent anndata reads obs_names back as nullable strings, which anndata
        # refuses to write again unless allowed. ponytail: belongs in write_ordered; move it there.
        with anndata.settings.override(allow_write_nullable_strings=True):
            write_ordered(
                source,
                path / f"{key}.zarr",
                by=[cfg.dataset.split_key, key],
                matrices=[x],
                obs=[] if _label_key(cfg) is None else [_label_key(cfg)],
                obsm=obsm,
                obsp={EDGES: neighbors(**_neighbors_kwargs(cfg))},
                row_filter=None if isinstance(source, AnnData) else "nonzero",
                **layout,
            )
    return path


def open_graph_stores(path: str | os.PathLike, cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of stores written by :func:`write_graph_stores`."""
    path = Path(path)
    sources = {key: path / f"{key}.zarr" for key in cfg.dataset.sample_key}
    return _datasets(sources, cfg, dict.fromkeys(sources, EDGES))


def load_graph_datasets(cfg: CN) -> list:
    """The ``[train, val(, test)]`` datasets of a run.

    With ``cfg.dataset.graph_store_dir`` set they come from the stores at
    :func:`~interscale.data.graph_store_path`, written on first use straight from ``h5ad_data``
    (segmentation noise needs the AnnData in memory); otherwise they are built in memory.
    """
    if not cfg.dataset.graph_store_dir:
        return build_graph_datasets(load_training_adata(cfg), cfg)
    return open_graph_stores(ensure_graph_stores(cfg), cfg)


def ensure_graph_stores(cfg: CN) -> Path:
    """The stores of ``cfg`` at :func:`graph_store_path`, written now unless they exist.

    What ``python -m interscale.preprocess`` runs ahead of training; training then only reuses them.
    """
    path = graph_store_path(cfg.dataset.graph_store_dir, cfg)
    if all((path / f"{key}.zarr").exists() for key in cfg.dataset.sample_key):
        print(f"Reusing graph stores {path}")
    else:
        print(f"Writing graph stores {path}")
        noise = cfg.dataset.segmentation_robustness is not None
        write_graph_stores(load_training_adata(cfg) if noise else cfg.dataset.h5ad_data, cfg, path)
    return path

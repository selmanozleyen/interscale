"""Training datasets are anndata-ooc partitions: sliced in memory, or read from write_ordered stores."""

import anndata
import numpy as np
import pandas as pd
import pytest
import torch

from interscale.data import (
    ConcatGraphDataset,
    GraphDataModule,
    _build,
    build_graph_datasets,
    ensure_graph_stores,
    graph_store_path,
    load_graph_datasets,
    open_graph_stores,
    write_graph_stores,
)
from interscale.model.local_model import LocalModel
from interscale.tl import prepare_geome_dataset

PRECOMPUTED = [
    "model.global_component.parameters.type_gex_embedding", "Precomputed",
    "model.global_component.latent_obsm_key", "latent",
]  # fmt: skip
KEYS = ("x", "edge_index", "y", "embeddings")


def _assert_same_graphs(datasets, reference):
    """``datasets`` hold the graphs ``prepare_geome_dataset`` (geome's Ann2Data) builds, in its order."""
    assert [len(d) for d in datasets] == [len(r) for r in reference]
    for dataset, graphs in zip(datasets, reference, strict=True):
        for i, graph in enumerate(graphs):
            for key in KEYS:
                assert (key in dataset[i]) == (key in graph), f"graph {i}: {key} present in only one"
                if key in graph:
                    assert torch.equal(dataset[i][key], graph[key]), f"graph {i}: {key} differs"


def _source(kind, adata, tmp_path):
    if kind == "memory":
        return adata
    path = tmp_path / ("in.zarr" if kind == "zarr" else "in.h5ad")
    adata.write_zarr(path) if kind == "zarr" else adata.write_h5ad(path)
    return path


@pytest.mark.parametrize(
    ("task", "sample_key", "sparse", "extra"),
    [
        ("classification", ("sample",), False, []),
        ("classification", ("sample", "fov"), True, ["dataset.layer_key", "log1p"]),
        ("regression", ("sample",), False, PRECOMPUTED),
    ],
)
@pytest.mark.parametrize("kind", ["in memory", "memory", "h5ad", "zarr"])
def test_graphs_match_ann2data(make_cfg, make_spatial_adata, tmp_path, task, sample_key, sparse, extra, kind):
    cfg = make_cfg(task=task, sample_key=sample_key, extra=extra)
    reference, _ = prepare_geome_dataset(make_spatial_adata(sparse=sparse), cfg)

    adata = make_spatial_adata(sparse=sparse)
    if kind == "in memory":
        datasets = build_graph_datasets(adata, cfg)
    else:
        datasets = open_graph_stores(write_graph_stores(_source(kind, adata, tmp_path), cfg, tmp_path / "g"), cfg)

    _assert_same_graphs(datasets, reference)


def test_several_sample_keys_are_concatenated(make_cfg, make_spatial_adata):
    cfg = make_cfg(sample_key=("sample", "fov"))
    train = build_graph_datasets(make_spatial_adata(), cfg)[0]
    alone = build_graph_datasets(make_spatial_adata(), make_cfg())[0]

    assert isinstance(train, ConcatGraphDataset)
    assert len(train) == len(alone) + len(train.datasets[1])
    np.testing.assert_array_equal(train.label_counts("node"), 2 * alone.label_counts("node"))


def test_a_split_missing_a_class_keeps_the_full_one_hot_width(make_cfg, make_spatial_adata):
    adata = make_spatial_adata()
    in_val = (adata.obs["split"] == "val").to_numpy()
    adata.obs["ct"] = adata.obs["ct"].astype(str)
    adata.obs.loc[in_val & (adata.obs["ct"] == "C").to_numpy(), "ct"] = "A"
    adata.obs["ct"] = adata.obs["ct"].astype("category")

    for dataset in build_graph_datasets(adata, make_cfg()):
        assert all(dataset[i].y.shape[1] == 3 for i in range(len(dataset)))


def test_store_path_depends_on_the_graph_config(make_cfg, tmp_path):
    cfg, other = make_cfg(), make_cfg(extra=["dataset.spatial_neigbors_kwargs.radius", 10])
    masking = make_cfg(extra=["dataset.mask_percentage", 0.1])

    assert graph_store_path(tmp_path, cfg) != graph_store_path(tmp_path, other)
    assert graph_store_path(tmp_path, cfg) == graph_store_path(tmp_path, masking)


def test_load_graph_datasets_trains_out_of_core(make_cfg, make_spatial_adata, tmp_path, monkeypatch):
    """With a store directory configured, the h5ad is never loaded into memory: the first run writes
    the stores from the file, later runs only open them."""
    make_spatial_adata().write_h5ad(tmp_path / "in.h5ad")
    epochs = ["optim.n_epochs", 2, "optim.min_epochs", 2, "optim.lr_warmup", 1, "optim.accelerator", "cpu"]
    cfg = make_cfg(task="regression", extra=["dataset.h5ad_data", str(tmp_path / "in.h5ad"), *epochs])
    monkeypatch.setattr(_build, "load_training_adata", lambda cfg: pytest.fail("loaded the AnnData into memory"))

    datasets = load_graph_datasets(cfg)
    monkeypatch.setattr(_build, "write_graph_stores", lambda *a, **k: pytest.fail("rewrote existing stores"))
    assert len(load_graph_datasets(cfg)[0]) == len(datasets[0])

    model = LocalModel(datasets[0], cfg)
    model.train(max_epochs=2, datamodule=GraphDataModule.from_cfg(datasets, cfg), enable_progress_bar=False)
    assert model.is_trained_


def test_preprocess_writes_the_stores_training_reuses(make_cfg, make_spatial_adata, tmp_path, monkeypatch):
    """``preprocess.py`` (``ensure_graph_stores``) writes the stores ahead of training, which only opens them.

    The source's obs_names are nullable strings, as recent anndata writes them (vannan25 is such a file).
    """
    adata = make_spatial_adata()
    adata.obs_names = pd.Index(adata.obs_names, dtype="string")
    with anndata.settings.override(allow_write_nullable_strings=True):
        adata.write_h5ad(tmp_path / "in.h5ad")
    cfg = make_cfg(task="regression", extra=["dataset.h5ad_data", str(tmp_path / "in.h5ad")])

    path = ensure_graph_stores(cfg)
    monkeypatch.setattr(_build, "write_graph_stores", lambda *a, **k: pytest.fail("rewrote existing stores"))

    assert path == graph_store_path(cfg.dataset.graph_store_dir, cfg)
    assert len(load_graph_datasets(cfg)[0]) > 0


def test_segmentation_noise_builds_the_store_from_memory(make_cfg, make_spatial_adata, monkeypatch):
    """Segmentation noise needs the whole AnnData, so that one case is not out of core."""
    cfg = make_cfg(extra=["dataset.segmentation_robustness", [0.1, 0.5]])
    loaded = []
    monkeypatch.setattr(_build, "load_training_adata", lambda cfg: loaded.append(1) or make_spatial_adata())

    load_graph_datasets(cfg)

    assert loaded == [1]

"""Training datasets in memory and from graph stores, both prepared by InterScale's annchain chain."""

import numpy as np
import pytest
import torch

from interscale.data import (
    ConcatGraphDataset,
    GraphDataModule,
    _build,
    build_graph_datasets,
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


@pytest.mark.parametrize(
    ("task", "sample_key", "sparse", "extra"),
    [
        ("classification", ("sample",), False, []),
        ("classification", ("sample", "fov"), True, ["dataset.layer_key", "log1p"]),
        ("regression", ("sample",), False, PRECOMPUTED),
    ],
)
@pytest.mark.parametrize("kind", ["memory", "store"])
def test_graphs_match_ann2data(make_cfg, make_spatial_adata, tmp_path, task, sample_key, sparse, extra, kind):
    cfg = make_cfg(task=task, sample_key=sample_key, extra=extra)
    reference, _ = prepare_geome_dataset(make_spatial_adata(sparse=sparse), cfg)

    adata = make_spatial_adata(sparse=sparse)
    if kind == "memory":
        datasets = build_graph_datasets(adata, cfg)
    else:
        datasets = open_graph_stores(write_graph_stores(adata, cfg, tmp_path), cfg)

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


def test_with_a_graph_store_training_only_opens_it(make_cfg, make_spatial_adata, tmp_path, monkeypatch):
    epochs = ["optim.n_epochs", 2, "optim.min_epochs", 2, "optim.lr_warmup", 1, "optim.accelerator", "cpu"]
    store = write_graph_stores(make_spatial_adata(), make_cfg(task="regression"), tmp_path)
    cfg = make_cfg(task="regression", extra=["dataset.graph_store", str(store), *epochs])
    monkeypatch.setattr(_build, "load_training_adata", lambda cfg: pytest.fail("read the AnnData"))

    datasets = load_graph_datasets(cfg)

    model = LocalModel(datasets[0], cfg)
    model.train(max_epochs=2, datamodule=GraphDataModule.from_cfg(datasets, cfg), enable_progress_bar=False)
    assert model.is_trained_


def test_without_a_graph_store_the_h5ad_is_prepared_in_memory(make_cfg, make_spatial_adata, tmp_path):
    """The h5ad is read and its cells with no expression are dropped before the graphs are built."""
    adata = make_spatial_adata()
    adata.X[0] = 0
    adata.write_h5ad(tmp_path / "in.h5ad")

    datasets = load_graph_datasets(make_cfg(extra=["dataset.h5ad_data", str(tmp_path / "in.h5ad")]))

    assert sum(d[i].num_nodes for d in datasets for i in range(len(d))) == adata.n_obs - 1


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
def test_above_the_memory_limit_the_cells_are_sorted_into_spill_path(make_cfg, make_spatial_adata, tmp_path, suffix):
    """The same graphs as in memory, read from stores in ``spill_path``; from a zarr source X stays backed."""
    adata = make_spatial_adata(sparse=True)
    adata.X[0] = 0
    getattr(adata, f"write_{suffix[1:]}")(source := tmp_path / f"in{suffix}")
    cfg = make_cfg(sample_key=("sample", "fov"), extra=["dataset.h5ad_data", str(source)])
    spill = make_cfg(
        sample_key=("sample", "fov"),
        extra=[
            "dataset.h5ad_data",
            str(source),
            "dataset.memory_limit",
            0.0,
            "dataset.spill_path",
            str(tmp_path / "s"),
        ],
    )

    stored = load_graph_datasets(spill)

    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["fov.zarr", "sample.zarr"]
    for got, expected in zip(stored, load_graph_datasets(cfg), strict=True):
        assert len(got) == len(expected)
        for a, b in zip(got.datasets, expected.datasets, strict=True):
            for i in range(len(b)):
                for key in KEYS:
                    assert (key in a[i]) == (key in b[i]) and (key not in b[i] or torch.equal(a[i][key], b[i][key]))


def test_above_the_memory_limit_without_spill_path_it_warns_and_loads(make_cfg, make_spatial_adata, tmp_path):
    make_spatial_adata().write_h5ad(tmp_path / "in.h5ad")
    cfg = make_cfg(extra=["dataset.h5ad_data", str(tmp_path / "in.h5ad"), "dataset.memory_limit", 0.0])
    with pytest.warns(UserWarning, match=r"Raise dataset.memory_limit .* or set dataset.spill_path"):
        datasets = load_graph_datasets(cfg)
    assert len(datasets[0]) > 0


@pytest.mark.parametrize("present", [(), ("sample",)])
def test_a_missing_store_raises(make_cfg, make_spatial_adata, tmp_path, present):
    if present:
        write_graph_stores(make_spatial_adata(), make_cfg(sample_key=present), tmp_path)
    with pytest.raises(FileNotFoundError, match="fov.zarr"):
        open_graph_stores(tmp_path, make_cfg(sample_key=("sample", "fov")))


def test_segmentation_noise_needs_the_in_memory_path(make_cfg, tmp_path):
    cfg = make_cfg(extra=["dataset.graph_store", str(tmp_path), "dataset.segmentation_robustness", [0.1, 0.5]])
    with pytest.raises(ValueError, match="in-memory path"):
        load_graph_datasets(cfg)

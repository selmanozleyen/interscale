"""Training datasets in memory and from graph stores, both prepared by InterScale's annchain chain."""

import shutil
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import yaml
from annchain import Plan, PlanError
from annchain_anndata import memory_size

from interscale.data import (
    ConcatGraphDataset,
    GraphDataModule,
    _build,
    build_graph_datasets,
    load_graph_datasets,
    load_training_adata,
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


def test_a_batch_from_several_sample_keys_reads_each_key_once(make_cfg, make_spatial_adata, tmp_path, monkeypatch):
    cfg = make_cfg(sample_key=("sample", "fov"))
    train = open_graph_stores(write_graph_stores(make_spatial_adata(), cfg, tmp_path), cfg)[0]
    indices = list(range(len(train)))[::-1]
    expected = [train[i] for i in indices]
    calls = []
    for d in train.datasets:
        monkeypatch.setattr(d, "__getitems__", lambda ids, read=d.__getitems__: calls.append(ids) or read(ids))

    batch = train.__getitems__(indices)

    assert len(calls) == 2  # one read per sample key, not one per graph
    for graph, want in zip(batch, expected, strict=True):
        assert torch.equal(graph.x, want.x) and torch.equal(graph.edge_index, want.edge_index)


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
    steps, plan = [], _build.Plan
    monkeypatch.setattr(_build, "Plan", lambda inputs, s: steps.extend(x["step"] for x in s) or plan(inputs, s))

    datasets = load_graph_datasets(cfg)

    assert steps == ["anndata:load", "geome:graph_datasets"]  # the one store opened, nothing prepared
    model = LocalModel(datasets[0], cfg)
    model.train(max_epochs=2, datamodule=GraphDataModule.from_cfg(datasets, cfg), enable_progress_bar=False)
    assert model.is_trained_


def _with_an_empty_cell(make_spatial_adata):
    """A sparse AnnData whose first cell has only explicit zeros, and the Ann2Data graphs of it without that cell."""
    adata = make_spatial_adata(sparse=True)
    adata.X[0] = 0  # explicit zeros: stored, yet no expression
    return adata, adata[1:].copy()


@pytest.mark.parametrize("suffix", [".h5ad", ".zarr"])
@pytest.mark.parametrize("spill", [False, True], ids=["memory", "spill"])
def test_a_stored_source_drops_empty_cells_in_memory_and_spilled(
    make_cfg, make_spatial_adata, tmp_path, monkeypatch, suffix, spill
):
    """The graphs of Ann2Data on the cells with expression; spilled from zarr, X is streamed (backed)."""
    adata, expressed = _with_an_empty_cell(make_spatial_adata)
    getattr(adata, f"write_{suffix[1:]}")(source := tmp_path / f"in{suffix}")
    extra = ["dataset.h5ad_data", str(source)]
    if spill:
        extra += ["dataset.budget_before_spill", "0 B", "dataset.spill_path", str(tmp_path / "s")]
    cfg = make_cfg(sample_key=("sample", "fov"), extra=extra)
    loads, plan = [], _build.Plan
    monkeypatch.setattr(_build, "Plan", lambda i, steps: loads.append(steps[0]) or plan(i, steps))

    datasets = load_graph_datasets(cfg)

    _assert_same_graphs(datasets, prepare_geome_dataset(expressed, cfg)[0])
    streamed = [["layers", None]] if spill and suffix == ".zarr" else []
    assert [load["backed"] for load in loads] == [streamed] * 2  # one chain per sample key
    if spill:
        assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["fov.zarr", "sample.zarr"]
        load_graph_datasets(cfg)
        assert ["fields" in load for load in loads[2:]] == [True] * 2  # the stores already there are opened


def test_above_the_budget_without_spill_path_it_warns_and_loads(make_cfg, make_spatial_adata, tmp_path):
    make_spatial_adata().write_h5ad(tmp_path / "in.h5ad")
    cfg = make_cfg(extra=["dataset.h5ad_data", str(tmp_path / "in.h5ad"), "dataset.budget_before_spill", "0 B"])
    with pytest.warns(UserWarning, match=r"> dataset.budget_before_spill; set dataset.spill_path"):
        datasets = load_graph_datasets(cfg)
    assert len(datasets[0]) > 0


def test_a_store_in_spill_path_is_read_as_it_is_and_says_how_to_rewrite_it(
    make_cfg, make_spatial_adata, tmp_path, capsys
):
    make_spatial_adata().write_h5ad(source := tmp_path / "in.h5ad")
    (tmp_path / "s" / "sample.zarr").mkdir(parents=True)  # not a store: reading it fails, nothing rewrites it
    cfg = make_cfg(extra=["dataset.h5ad_data", str(source), "dataset.budget_before_spill", "0 B",
                          "dataset.spill_path", str(tmp_path / "s")])  # fmt: skip
    with pytest.raises(Exception):  # noqa: B017 (whatever annchain raises on a broken store)
        load_graph_datasets(cfg)
    assert f"Reading {tmp_path / 's' / 'sample.zarr'} as it is (delete it" in capsys.readouterr().out


@pytest.mark.parametrize(("factor", "spills"), [(0.99, True), (1.01, False)])
def test_the_budget_is_a_size_with_units(make_cfg, make_spatial_adata, tmp_path, factor, spills):
    make_spatial_adata().write_h5ad(source := tmp_path / "in.h5ad")
    budget = f"{memory_size(source) * 2 * factor / 1024} KiB"  # the data and a sorted copy for the one sample key
    cfg = make_cfg(extra=["dataset.h5ad_data", str(source), "dataset.budget_before_spill", budget])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", UserWarning)
        load_graph_datasets(cfg)
    assert any("> dataset.budget_before_spill" in str(w.message) for w in record) is spills


def test_graphs_can_be_rebuilt_on_the_same_anndata(make_cfg, make_spatial_adata):
    adata, cfg = make_spatial_adata(), make_cfg(sample_key=("sample", "fov"))
    first = build_graph_datasets(adata, cfg)
    _assert_same_graphs(build_graph_datasets(adata, cfg), [[d[i] for i in range(len(d))] for d in first])


def test_write_graph_stores_leaves_its_anndata_unchanged(make_cfg, make_spatial_adata, tmp_path):
    adata = make_spatial_adata()
    own = adata.obsp["spatial_connectivities"] = sp.eye(adata.n_obs, format="csr")
    write_graph_stores(adata, make_cfg(sample_key=("sample", "fov")), tmp_path)
    assert list(adata.obsp) == ["spatial_connectivities"] and adata.obsp["spatial_connectivities"] is own
    assert list(adata.obs.columns) == list(make_spatial_adata().obs.columns)


def test_write_graph_stores_replaces_a_store_only_with_overwrite(make_cfg, make_spatial_adata, tmp_path):
    cfg = make_cfg()
    write_graph_stores(make_spatial_adata(), cfg, tmp_path)
    with pytest.raises(PlanError, match="targets are written once"):
        write_graph_stores(make_spatial_adata(), cfg, tmp_path)
    write_graph_stores(make_spatial_adata(), cfg, tmp_path, overwrite=True)
    open_graph_stores(tmp_path, cfg)


def test_load_training_adata_drops_cells_with_no_expression(make_cfg, make_spatial_adata, tmp_path):
    adata, expressed = _with_an_empty_cell(make_spatial_adata)
    adata.write_h5ad(tmp_path / "in.h5ad")
    loaded = load_training_adata(make_cfg(extra=["dataset.h5ad_data", str(tmp_path / "in.h5ad")]))
    assert list(loaded.obs_names) == list(expressed.obs_names)


def test_load_training_adata_applies_segmentation_noise(make_cfg, make_spatial_adata, tmp_path):
    make_spatial_adata().write_h5ad(tmp_path / "in.h5ad")
    extra = ["dataset.h5ad_data", str(tmp_path / "in.h5ad")]
    clean = load_training_adata(make_cfg(extra=extra))
    noisy = load_training_adata(make_cfg(extra=[*extra, "dataset.segmentation_robustness", [0.5, 0.5]]))
    assert noisy.shape == clean.shape and not np.array_equal(noisy.X, clean.X)


@pytest.mark.parametrize("spill", [False, True], ids=["memory", "spill"])
def test_segmentation_noise_is_a_step_of_the_plan(make_cfg, make_spatial_adata, tmp_path, spill):
    """``interscale:segmentation_noise`` (registered by interscale's entry point) changes X, not the graphs."""
    make_spatial_adata().write_h5ad(source := tmp_path / "in.h5ad")
    extra = ["dataset.h5ad_data", str(source)]
    if spill:
        extra += ["dataset.budget_before_spill", "0 B", "dataset.spill_path", str(tmp_path / "s")]
    clean = load_graph_datasets(make_cfg(extra=extra))[0]
    noisy = load_graph_datasets(make_cfg(extra=[*extra, "dataset.segmentation_robustness", [0.5, 0.5]]))[0]
    if spill:  # the first run's store is read as it is; noise needs its own
        noisy = load_graph_datasets(
            make_cfg(extra=[*extra[:-1], str(tmp_path / "n"), "dataset.segmentation_robustness", [0.5, 0.5]])
        )[0]
    assert len(noisy) == len(clean)
    pairs = [(noisy[i], clean[i]) for i in range(len(clean))]
    assert all(torch.equal(n.edge_index, c.edge_index) for n, c in pairs)
    assert not all(torch.equal(n.x, c.x) for n, c in pairs)


@pytest.mark.parametrize("spill", [False, True], ids=["memory", "spill"])
def test_the_preparation_is_chain_files_of_its_steps(make_cfg, make_spatial_adata, tmp_path, spill):
    """Each sample key's plan as YAML, loaded and run by annchain alone, gives the graphs training gets."""
    make_spatial_adata().write_h5ad(source := tmp_path / "in.h5ad")
    extra = ["dataset.h5ad_data", str(source)]
    if spill:
        extra += ["dataset.budget_before_spill", "0 B", "dataset.spill_path", str(tmp_path / "s")]
    cfg = make_cfg(sample_key=("sample", "fov"), extra=extra)
    outs = []
    for key, plan in zip(cfg.dataset.sample_key, _build.preparation(cfg), strict=True):
        plan.to_yaml(path := tmp_path / f"{key}.yml")
        assert [s["step"] for s in yaml.safe_load(path.read_text())["steps"]][-1] == "geome:graph_datasets"
        outs.append(Plan.load(path).run())
    shutil.rmtree(tmp_path / "s", ignore_errors=True)  # the reference prepares again
    _assert_same_graphs(_build._per_split(outs), load_graph_datasets(cfg))


def test_only_generic_coordinates_are_supported(make_cfg, make_spatial_adata):
    cfg = make_cfg(extra=["dataset.spatial_neigbors_kwargs.coord_type", "grid"])
    with pytest.raises(ValueError, match="only generic coordinates"):
        build_graph_datasets(make_spatial_adata(), cfg)


def test_remove_zero_expression_cells_is_deprecated(make_spatial_adata):
    from interscale.tl import remove_zero_expression_cells

    with pytest.warns(FutureWarning, match=r"add_mask \(no values\) and select"):
        remove_zero_expression_cells(make_spatial_adata())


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


@pytest.mark.parametrize(
    ("extra", "step", "params"),
    [
        ([], "squidpy:add_spatial_neighbors_radius", {"radius": 50}),
        (["dataset.spatial_neigbors_kwargs.radius", None], "squidpy:add_spatial_neighbors_knn", {"n_neighs": 6}),
    ],
)
def test_neighbors_step_follows_the_config(make_cfg, extra, step, params):
    assert _build._neighbors(make_cfg(extra=extra)) == (step, params)


def test_delaunay_picks_the_delaunay_step(make_cfg):
    cfg = make_cfg()
    cfg.defrost()
    cfg.dataset.spatial_neigbors_kwargs.delaunay = True
    assert _build._neighbors(cfg) == ("squidpy:add_spatial_neighbors_delaunay", {"radius": 50})

import ast
from contextlib import nullcontext
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import squidpy as sq
import torch
import zarr
from anndata.acc import A
from anndata.experimental import read_lazy as anndata_read_lazy
from anndata_ooc import Partition, read_matrices_lazy, write_ordered
from lightning.fabric.utilities.data import _set_sampler_epoch

from interscale.geome import GraphDataModule, GraphDataset, item_generator, neighbors
from interscale.tl import prepare_geome_dataset

KEYS = ("x", "edge_index", "y", "source_row")


def test_geome_imports_nothing_from_interscale():
    """So the folder can move to the geome package unchanged."""
    imported = set()
    for file in (Path(__file__).parents[1] / "src" / "interscale" / "geome").glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.add(node.module)
    assert {m for m in imported if m.split(".")[0] == "interscale"} == set()


def _neighbors(cfg):
    return {k: v for k, v in dict(cfg.dataset.spatial_neigbors_kwargs).items() if k != "library_key"}


def _write(adata, cfg, path, x="X", obsm=()):
    return write_ordered(
        adata, path, by=["split", "sample"], matrices=(x,), obs=("ct",), obsm=("obsm/spatial", *obsm),
        obsp={"spatial_connectivities": neighbors(**_neighbors(cfg))},
    )  # fmt: skip


def _assert_same(a_items, b_items, keys=KEYS):
    for a, b in zip(a_items, b_items, strict=True):
        for key in keys:
            assert torch.equal(a[key], b[key]), key


@pytest.mark.parametrize(("sparse", "layer"), [(False, None), (True, "log1p")])
def test_graphs_match_ann2data(make_cfg, make_spatial_adata, tmp_path, sparse, layer):
    cfg = make_cfg(extra=["dataset.layer_key", layer])
    reference, _ = prepare_geome_dataset(make_spatial_adata(sparse=sparse), cfg)
    x = "X" if layer is None else f"layers/{layer}"
    p = Partition(_write(make_spatial_adata(sparse=sparse), cfg, tmp_path / "o.zarr", x=x), by=["split", "sample"])

    for split, graphs in zip(("train", "val", "test"), reference, strict=True):
        dataset = GraphDataset(p, x=x, y="ct", split=split)
        assert len(graphs) == len(dataset)
        _assert_same(graphs, dataset.__getitems__(range(len(dataset))), keys=("x", "edge_index", "y"))


def test_any_source_gives_the_same_graphs(make_cfg, make_spatial_adata, tmp_path):
    cfg = make_cfg()
    path = _write(make_spatial_adata(sparse=True), cfg, tmp_path / "o.zarr")
    ad.read_zarr(path).write_h5ad(tmp_path / "o.h5ad")
    unordered = make_spatial_adata(sparse=True)
    sq.gr.spatial_neighbors(unordered, library_key="sample", **_neighbors(cfg))
    sources = {
        "in memory": ad.read_zarr(path),
        "anndata read_lazy": anndata_read_lazy(zarr.open_group(path, mode="r")),
        "read_matrices_lazy": read_matrices_lazy(path),
        "backed h5ad": tmp_path / "o.h5ad",
        "unordered, neighbours from squidpy": unordered,
    }
    reference = GraphDataset(Partition(path, by=["split", "sample"]), y="ct").__getitems__(range(5))
    for name, source in sources.items():
        with (
            pytest.warns(UserWarning)
            if name in ("anndata read_lazy", "read_matrices_lazy", "backed h5ad")
            else nullcontext()
        ):
            p = Partition(source, by=["split", "sample"])
        _assert_same(reference, GraphDataset(p, y="ct").__getitems__(range(5)))


def test_dataset_checks_its_arguments(make_cfg, make_spatial_adata, tmp_path):
    adata = make_spatial_adata()
    with pytest.raises(KeyError, match="spatial_neighbors"):
        GraphDataset(Partition(adata, by=["split", "sample"]))
    p = Partition(_write(adata, make_cfg(), tmp_path / "o.zarr"), by=["split", "sample"])
    with pytest.raises(ValueError, match="split needs a partition by 'split'"):
        GraphDataset(Partition(adata, by="sample"), split="train")
    with pytest.raises(ValueError, match="level"):
        GraphDataset(p, y="ct").label_counts("graphs")
    assert len(GraphDataset(p)) == 5 and len(GraphDataset(p, split="train")) == 3


def _datamodule(path, **kwargs):
    p = Partition(path, by=["split", "sample"])
    ds = {s: GraphDataset(p, y="ct", split=s) for s in ("train", "val", "test")}
    return GraphDataModule(**ds, predict=GraphDataset(p, y="ct"), **kwargs)


def test_datamodule_hands_idx_epoch_and_split_to_the_item_transform(make_cfg, make_spatial_adata, tmp_path):
    seen = []

    def item_transform(data, *, idx, epoch, split):
        seen.append((split, epoch))
        data.noise = torch.rand(1, generator=item_generator(0, idx, epoch if split == "train" else None))
        return data

    dm = _datamodule(
        _write(make_spatial_adata(), make_cfg(), tmp_path / "o.zarr"), batch_size=2, item_transform=item_transform
    )
    val = [b.noise for b in dm.val_dataloader()]
    assert (
        sum(b.num_graphs for b in dm.train_dataloader()) == 3
        and sum(b.num_graphs for b in dm.predict_dataloader()) == 5
    )
    loader = dm.train_dataloader()
    _set_sampler_epoch(loader, 3)  # what Lightning's fit loop does before every epoch
    list(loader)
    assert ("train", 3) in seen and {s for s, _ in seen} == {"train", "val", "predict"}
    assert [b.noise for b in dm.val_dataloader()][0].tolist() == val[0].tolist()


def test_train_shuffle_depends_on_seed_and_epoch_only(make_cfg, make_spatial_adata, tmp_path):
    path = _write(make_spatial_adata(), make_cfg(), tmp_path / "o.zarr")

    def order(epoch, seed=0):
        dm = _datamodule(path, seed=seed)
        dm.set_epoch(epoch)
        return [int(b.source_row[0]) for b in dm.train_dataloader()]

    assert order(0) == order(0) and order(5, seed=1) == order(5, seed=1)
    assert len({tuple(order(e)) for e in range(6)}) > 1


def test_datamodule_rejects_splits_with_different_genes(make_cfg, make_spatial_adata, tmp_path):
    cfg = make_cfg()
    a = Partition(_write(make_spatial_adata(), cfg, tmp_path / "a.zarr"), by=["split", "sample"])
    other = make_spatial_adata()
    other.var_names = [f"other{i}" for i in range(other.n_vars)]
    b = Partition(_write(other, cfg, tmp_path / "b.zarr"), by=["split", "sample"])
    with pytest.raises(ValueError, match="var_names"):
        GraphDataModule(train=GraphDataset(a, split="train"), val=GraphDataset(b, split="val"))


def test_every_spelling_gives_the_same_graphs(make_cfg, make_spatial_adata, tmp_path):
    cfg = make_cfg()
    p = Partition(
        _write(make_spatial_adata(sparse=True), cfg, tmp_path / "o.zarr", x="layers/log1p", obsm=(A.obsm["latent"],)),
        by=["split", "sample"],
    )
    datasets = [
        GraphDataset(p, x=A.layers["log1p"], y=A.obs["ct"], extra={"emb": A.obsm["latent"]}),
        GraphDataset(p, x="layers/log1p", y="ct", extra={"emb": "obsm/latent"}),
        GraphDataset(p, x="layers.log1p", y="obs.ct", extra={"emb": "obsm.latent"}),
    ]
    items = [d.__getitems__(range(len(d))) for d in datasets]
    for other in items[1:]:
        _assert_same(items[0], other, (*KEYS, "emb"))
    assert np.asarray(items[0][0].emb).shape[1] == 3

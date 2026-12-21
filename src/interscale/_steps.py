"""InterScale's annchain steps, registered through the ``annchain.steps`` entry point (``interscale:*``)."""

import numpy as np
from annchain import HANDLER
from annchain_core import step
from annchain_core.fields import SameFieldsAs
from anndata import AnnData
from anndata.acc import A, AdRef, GraphAcc, LayerAcc
from geome import GraphDataset
from torch.utils.data import Dataset

from interscale.data._build import ConcatGraphDataset
from interscale.data._datamodule import GraphDataModule
from interscale.pp.segmentation_noise import apply_segmentation_noise


def expressed_rows(x, block_rows: int = 65_536) -> np.ndarray:
    """Whether each row of ``x`` (dense, sparse or backed) has an entry that is not zero, a block of rows at a time."""
    out = np.empty(x.shape[0], dtype=bool)
    for start in range(0, x.shape[0], block_rows):
        block = x[start : start + block_rows]
        out[start : start + block.shape[0]] = np.asarray(abs(block).sum(axis=1)).ravel() > 0
    return out


def _check_expressed(out: AdRef) -> None:
    if HANDLER.path(out)[0] != "obs":
        raise ValueError(f"out is an obs column, got {list(HANDLER.path(out))}")


@step(
    "interscale:expressed",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_expressed,
)
def expressed(adata: AnnData, *, use: LayerAcc = A.X, out: AdRef):
    """Whether each cell has expression in ``use`` (any entry not zero), as the obs column ``out``. Backed arrays are
    read a block of rows at a time.

    Examples
    --------
    - {step: "interscale:expressed", inputs: {adata: adata}, use: [layers, null], out: [obs, expressed]}
    """
    return {"out": expressed_rows(adata[use])}


def _check_noise(node_fraction: float, overflow_fraction: float, graph: GraphAcc) -> None:
    for name, value in (("node_fraction", node_fraction), ("overflow_fraction", overflow_fraction)):
        if not 0 < value <= 1:
            raise ValueError(f"{name} is in (0, 1], got {value!r}")
    if HANDLER.path(graph)[0] != "obsp":
        raise ValueError(f"graph is an obsp field, got {list(HANDLER.path(graph))}")


@step(
    "interscale:segmentation_noise",
    reads={"adata": ["graph"]},
    reads_all=("adata",),
    outputs={"noisy": SameFieldsAs("adata")},
    validate_params=_check_noise,
)
def segmentation_noise(
    adata: AnnData,
    *,
    node_fraction: float,
    overflow_fraction: float,
    graph: GraphAcc = A.obsp["spatial_connectivities"],
):
    """A copy of ``adata`` with segmentation errors simulated: in ``node_fraction`` of the cells, ``overflow_fraction``
    of a random ``graph`` neighbour's X moves into the cell (:func:`~interscale.pp.segmentation_noise.apply_segmentation_noise`).
    """
    return apply_segmentation_noise(adata, node_fraction, overflow_fraction, adjacency_key=HANDLER.path(graph)[1])


def _concat(datasets: list[GraphDataset]) -> Dataset:
    return datasets[0] if len(datasets) == 1 else ConcatGraphDataset(datasets)


@step("interscale:data_module", outputs={"datamodule": GraphDataModule})
def data_module(
    train: dict[str, GraphDataset],
    val: dict[str, GraphDataset],
    test: dict[str, GraphDataset | None],
    *,
    batch_size: int = 1,
    seed: int = 0,
    num_workers: int = 0,
):
    """One geome data module over the graphs of every sample key: each split's datasets (one per key, as
    ``geome:graph_datasets`` makes them) concatenated. Without test graphs in any key, there is no test loader.

    Examples
    --------
    - {step: "interscale:data_module", inputs: {train: {sample: train_sample}, val: {sample: val_sample}, test: {sample: test_sample}}, batch_size: 4}
    """
    splits = [_concat(list(train.values())), _concat(list(val.values()))]
    if len(tests := [t for t in test.values() if t is not None]) > 0:
        splits.append(_concat(tests))
    return GraphDataModule(splits, batch_size=batch_size, num_workers=num_workers, seed=seed)

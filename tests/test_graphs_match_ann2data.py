"""geome's GraphDataset over InterScale's stores gives the graphs of InterScale's old Ann2Data pipeline.

geome's own behaviour (sources, spellings, the data module) is tested in geome.
"""

import pytest
import torch
from anndata_ooc import write_ordered
from geome import GraphDataset

from interscale.data._neighbors import neighbors
from interscale.tl import prepare_geome_dataset


def _write(adata, cfg, path, x="X"):
    kwargs = {k: v for k, v in dict(cfg.dataset.spatial_neigbors_kwargs).items() if k != "library_key"}
    return write_ordered(
        adata, path, by=["split", "sample"], matrices=(x,), obs=("ct",), obsm=("obsm/spatial",),
        obsp={"spatial_connectivities": neighbors(**kwargs)},
    )  # fmt: skip


@pytest.mark.parametrize(("sparse", "layer"), [(False, None), (True, "log1p")])
def test_graphs_match_ann2data(make_cfg, make_spatial_adata, tmp_path, sparse, layer):
    cfg = make_cfg(extra=["dataset.layer_key", layer])
    reference, _ = prepare_geome_dataset(make_spatial_adata(sparse=sparse), cfg)
    x = "X" if layer is None else f"layers/{layer}"
    path = _write(make_spatial_adata(sparse=sparse), cfg, tmp_path / "o.zarr", x=x)

    for split, graphs in zip(("train", "val", "test"), reference, strict=True):
        dataset = GraphDataset(path, by=["split", "sample"], x=x, y="ct", split=split)
        assert len(graphs) == len(dataset)
        for a, b in zip(graphs, (dataset[i] for i in range(len(dataset))), strict=True):
            for key in ("x", "edge_index", "y"):
                assert torch.equal(a[key], b[key]), key

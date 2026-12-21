from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data

from interscale.geome_dataloader import GraphAnnDataModule


def _module(device: str) -> GraphAnnDataModule:
    graphs = [[Data(x=torch.randn(n, 3), edge_index=torch.zeros(2, 0, dtype=torch.long)) for n in sizes]
              for sizes in ([5, 7, 4], [6], [3])]  # fmt: skip
    dm = GraphAnnDataModule(datas=graphs, batch_size=2, mask_percentage=0.5, on_device=True)
    dm.trainer = SimpleNamespace(strategy=SimpleNamespace(root_device=torch.device(device)))
    dm.setup()
    return dm


def test_a_cpu_trainer_leaves_the_graphs_and_workers_alone():
    dm = _module("cpu")
    assert dm.num_workers == 1
    assert all(not d.x.is_cuda and not d.mask.is_cuda for d in dm.train_data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_graphs_masks_and_batches_live_on_the_gpu():
    dm = _module("cuda")
    assert dm.num_workers == 0
    dm.resample_train_mask()
    for loader in (dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()):
        for batch in loader:
            assert batch.x.is_cuda and batch.mask.is_cuda and batch.edge_index.is_cuda and batch.batch.is_cuda

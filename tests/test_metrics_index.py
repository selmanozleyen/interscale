"""``_process_batch_for_metrics`` gathers the same rows as before it stopped syncing per graph."""

import random
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from interscale.module.base._base_global_module import GlobalModule
from interscale.tl.padding import pad_batch


def _old_padded_node_idx(batch, pad_index_nodes):
    """The index as main built it: a .item() and a host-to-device copy per graph."""
    nr_batches = int(batch.batch[-1]) + 1
    batch_sizes = torch.tensor([batch.batch.eq(i).sum().item() for i in range(nr_batches)])
    batch_starts = torch.cat([torch.tensor([0]), batch_sizes.cumsum(0)[:-1]])
    return torch.cat([torch.tensor(pad_index_nodes[i], dtype=torch.long) + batch_starts[i] for i in range(nr_batches)])


@pytest.mark.parametrize("max_seq_len", [50, 12])  # 12: some graphs are cut to max_seq_len
@pytest.mark.parametrize("get_mask", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_padded_node_idx_matches_the_per_graph_version(max_seq_len, get_mask, seed):
    torch.manual_seed(seed)
    random.seed(seed)
    graphs = [Data(x=torch.randn(n, 4), mask=torch.rand(n) < 0.3) for n in torch.randint(3, 30, (6,)).tolist()]
    batch = Batch.from_data_list(graphs)
    _, _, pad_index_nodes, *_ = pad_batch(
        batch.x, batch.batch, max_seq_len, get_mask=get_mask, keep_indices=batch.mask if get_mask else None
    )
    module = SimpleNamespace(mask_strategy="node")

    y_true, padded_node_idx, entry_mask = GlobalModule._process_batch_for_metrics(
        module, batch, "regression", "node", pad_index_nodes
    )

    expected = _old_padded_node_idx(batch, pad_index_nodes)
    assert torch.equal(padded_node_idx, expected)
    assert torch.equal(y_true, batch.x[expected])
    assert torch.equal(entry_mask, batch.mask[expected].unsqueeze(1).expand_as(y_true))

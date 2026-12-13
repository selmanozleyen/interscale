"""The masks the training plan draws on each batch."""

import pytest
import torch
from torch_geometric.data import Batch

from interscale.tl.masking import draw_mask
from interscale.train._trainingplans import TrainingPlan


class _Module(torch.nn.Module):
    n_output = 6

    def __init__(self, strategy="node", percentage=0.5):
        super().__init__()
        self.mask_strategy, self.mask_percentage = strategy, percentage


class _Trainer:
    predicting = False

    def __init__(self, training: bool):
        self.training = training


def _plan(level="node", strategy="node", seed=7) -> TrainingPlan:
    return TrainingPlan(_Module(strategy), "regression", level, "MSELoss", "gene", batch_size=2, mask_seed=seed)


def _batch(make_graph, sizes=(30, 20)) -> Batch:
    return Batch.from_data_list([make_graph(n) for n in sizes])


def _epoch(plan, make_graph, training, n_batches=3) -> list[torch.Tensor]:
    """The masks of one epoch's batches, after the hook that starts the epoch."""
    plan.trainer = _Trainer(training)
    if not training:
        plan.on_validation_epoch_start()
    return [plan.on_after_batch_transfer(_batch(make_graph), 0).mask for _ in range(n_batches)]


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_train_masks_change_every_epoch_and_follow_the_seed(make_graph):
    plan, again = _plan(), _plan()
    plan.on_train_start(), again.on_train_start()
    epoch0 = _epoch(plan, make_graph, training=True)

    assert not _same(epoch0, _epoch(plan, make_graph, training=True))
    assert _same(epoch0, _epoch(again, make_graph, training=True))


def test_val_masks_are_the_same_every_epoch(make_graph):
    plan = _plan()
    epoch0 = _epoch(plan, make_graph, training=False)

    assert _same(epoch0, _epoch(plan, make_graph, training=False))
    assert not _same(epoch0[:1], epoch0[1:2])  # the batches of one epoch still differ


def test_graph_level_val_is_not_masked(make_graph):
    plan = _plan(level="graph")
    plan.on_train_start()

    assert all(m.any() for m in _epoch(plan, make_graph, training=True))
    assert not any(m.any() for m in _epoch(plan, make_graph, training=False))


def test_every_graph_of_a_batch_has_a_masked_cell(make_graph):
    for seed in range(20):
        batch = draw_mask(_batch(make_graph, (5, 1, 7, 3)), "node", 0.0, torch.Generator().manual_seed(seed))
        assert torch.equal(torch.bincount(batch.batch[batch.mask], minlength=4), torch.ones(4, dtype=torch.long))


def test_gene_strategy_writes_gene_mask_and_derives_node_mask(make_graph):
    batch = draw_mask(_batch(make_graph), "gene", 0.4, torch.Generator().manual_seed(0))

    assert batch.gene_mask.shape == batch.x.shape
    assert torch.equal(batch.mask, batch.gene_mask.any(dim=1))
    assert batch.mask.all()


def test_node_strategy_writes_no_gene_mask(make_graph):
    assert "gene_mask" not in draw_mask(_batch(make_graph), "node", 0.4)


def test_invalid_strategy_is_rejected(make_graph):
    with pytest.raises(ValueError, match="mask_strategy"):
        draw_mask(_batch(make_graph), "cell", 0.4)

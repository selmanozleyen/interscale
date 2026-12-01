import pickle

import torch

from interscale.data import InMemoryGraphDataset, Mask


def _dataset(make_graph):
    return InMemoryGraphDataset([make_graph(30, 3) for _ in range(4)], var_names=["a", "b", "c"])


def _masks(mask, dataset, split, epoch=0) -> list[torch.Tensor]:
    return [mask(dataset[i], idx=i, epoch=epoch, split=split).mask for i in range(len(dataset))]


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_train_masks_depend_on_the_epoch(make_graph):
    dataset, mask = _dataset(make_graph), Mask(percentage=0.5, seed=7)
    epoch0 = _masks(mask, dataset, "train")

    assert _same(epoch0, _masks(mask, dataset, "train"))
    assert not _same(epoch0, _masks(mask, dataset, "train", epoch=1))


def test_val_and_test_masks_do_not(make_graph):
    dataset, mask = _dataset(make_graph), Mask(percentage=0.5, seed=7)

    for split in ("val", "test"):
        assert _same(_masks(mask, dataset, split), _masks(mask, dataset, split, epoch=4))


def test_stored_graphs_are_never_mutated(make_graph):
    stored = make_graph(30, 3)
    x_before = stored.x.clone()

    item = Mask(percentage=0.5)(stored, idx=0, epoch=0, split="train")

    assert "mask" not in stored
    assert item.x.data_ptr() == stored.x.data_ptr(), "items must share the stored tensors, not copy them"
    assert torch.equal(stored.x, x_before)


def test_graph_level_eval_splits_are_not_masked(make_graph):
    graph, mask = make_graph(30, 3), Mask(percentage=0.5, mask_eval=False)

    assert mask(graph, idx=0, epoch=0, split="train").mask.any()
    assert not mask(graph, idx=0, epoch=0, split="val").mask.any()


def test_workers_draw_the_same_masks(make_datamodule):
    """Worker processes unpickle the mask, so they must draw what the main process draws."""
    dm = make_datamodule(mask_percentage=0.5, num_workers=2)
    mask = pickle.loads(pickle.dumps(dm.val_dataloader().dataset.item_transform))

    received = [batch.mask for batch in dm.val_dataloader()]

    assert _same(_masks(mask, dm.val_data, "val"), received)


def test_prefetch_yields_the_plain_loaders_batches(make_datamodule):
    from interscale.geome._prefetch import Prefetch

    dm = make_datamodule(mask_percentage=0.5)  # num_workers=0 -> prefetched
    loader = dm.val_dataloader()
    assert isinstance(loader, Prefetch) and len(loader) == len(loader.iterable)
    for a, b in zip(loader, loader.iterable, strict=True):
        assert torch.equal(a.x, b.x) and torch.equal(a.mask, b.mask)


def test_prefetch_releases_its_thread_on_early_exit_and_forwards_errors():
    import threading

    import pytest

    from interscale.geome._prefetch import Prefetch

    before = threading.active_count()
    for _ in Prefetch(range(1000), depth=2):
        break
    assert threading.active_count() == before

    def broken():
        yield 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        list(Prefetch(broken()))

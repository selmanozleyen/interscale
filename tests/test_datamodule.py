import torch


def test_batches_carry_no_mask(make_datamodule):
    for batch in make_datamodule().train_dataloader():
        assert "mask" not in batch and "gene_mask" not in batch


def test_prefetch_yields_the_plain_loaders_batches(make_datamodule):
    from geome._prefetch import Prefetch

    loader = make_datamodule().val_dataloader()  # num_workers=0 -> prefetched
    assert isinstance(loader, Prefetch) and len(loader) == len(loader.iterable)
    for a, b in zip(loader, loader.iterable, strict=True):
        assert torch.equal(a.x, b.x)

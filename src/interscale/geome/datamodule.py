"""A Lightning DataModule over PyG datasets: batching, a prefetch thread, and an epoch-aware item transform.

Staged in InterScale until it moves to geome.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import Sampler
from torch_geometric.loader import DataLoader

from interscale.ooc import Prefetch


def item_generator(seed: int, idx: int, epoch: int | None = None) -> torch.Generator:
    """A generator that depends only on ``(seed, epoch, idx)`` -- or ``(seed, idx)`` for ``epoch=None``,
    i.e. the same draw every epoch -- whichever process draws from it.
    """
    words = [int(seed), int(idx)] if epoch is None else [int(seed), int(epoch), int(idx)]
    return torch.Generator().manual_seed(int(np.random.SeedSequence(words).generate_state(1, np.uint64)[0] >> 1))


class _Items(TorchDataset):
    """``dataset`` with ``item_transform(data, idx=, epoch=, split=)`` applied to every item."""

    def __init__(self, dataset, item_transform: Callable | None, split: str):
        self.dataset, self.item_transform, self.split, self.epoch = dataset, item_transform, split, 0

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitems__(self, indices):
        get = getattr(self.dataset, "__getitems__", None)
        items = get(indices) if get is not None else [self.dataset[i] for i in indices]
        if self.item_transform is None:
            return items
        return [
            self.item_transform(d, idx=int(i), epoch=self.epoch, split=self.split)
            for d, i in zip(items, indices, strict=True)
        ]

    def __getitem__(self, idx):
        return self.__getitems__([idx])[0]


class _EpochSampler(Sampler):
    """Indices in order, or shuffled by ``(seed, epoch)``; ``set_epoch`` also hands the epoch to the items.

    Lightning calls ``loader.sampler.set_epoch(epoch)`` before every epoch (the hook DDP's
    ``DistributedSampler`` uses), and before the loader forks any workers.
    """

    def __init__(self, items: _Items, shuffle: bool, seed: int):
        self.items, self.shuffle, self.seed, self.epoch = items, shuffle, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = self.items.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[int]:
        n = len(self.items)
        order = np.random.default_rng([self.seed, self.epoch]).permutation(n) if self.shuffle else np.arange(n)
        return iter(order.tolist())


class GraphDataModule(pl.LightningDataModule):
    """Loaders over PyG datasets, one per split, each given as a dataset.

    Parameters
    ----------
    train, val, test, predict
        PyG datasets, e.g. :class:`~interscale.geome.GraphDataset` s of one partition. Only train is shuffled.
    batch_size
        Graphs per batch.
    item_transform
        ``item_transform(data, *, idx, epoch, split) -> data`` applied to every graph, e.g. masking. Use
        :func:`item_generator` for randomness, so draws depend on ``(seed, epoch, idx)`` only. The epoch
        comes from the trainer; without Lightning, call :meth:`set_epoch`.
    seed
        Seeds the per-epoch shuffle of train.
    prefetch
        Batches loaded ahead on a background thread (:class:`~interscale.ooc.Prefetch`) when
        ``num_workers == 0``; 0 disables it.
    num_workers
        DataLoader worker processes; the default 0 uses the prefetch thread instead, which is faster
        for zarr-backed datasets.
    pin_memory
        ``"auto"`` pins batches when CUDA is available.
    """

    def __init__(
        self,
        train=None,
        val=None,
        test=None,
        predict=None,
        *,
        batch_size: int = 1,
        item_transform: Callable | None = None,
        seed: int = 0,
        prefetch: int = 2,
        num_workers: int = 0,
        pin_memory: bool | str = "auto",
    ):
        super().__init__()
        self.datasets = {
            name: ds
            for name, ds in {"train": train, "val": val, "test": test, "predict": predict}.items()
            if ds is not None
        }
        if not self.datasets:
            raise ValueError("pass at least one dataset.")
        for attr in ("var_names", "categories"):
            values = {
                name: getattr(ds, attr) for name, ds in self.datasets.items() if getattr(ds, attr, None) is not None
            }
            first = next(iter(values.items()), None)
            for name, value in values.items():
                if not np.array_equal(np.asarray(value), np.asarray(first[1])):
                    raise ValueError(f"{name} and {first[0]} datasets have different {attr}.")
        self._items = {name: _Items(ds, item_transform, name) for name, ds in self.datasets.items()}
        self._samplers = {name: _EpochSampler(items, name == "train", seed) for name, items in self._items.items()}
        self.batch_size, self.prefetch, self.num_workers = batch_size, prefetch, num_workers
        self.pin_memory = torch.cuda.is_available() if pin_memory == "auto" else bool(pin_memory)

    def set_epoch(self, epoch: int) -> None:
        """The epoch for the shuffle and ``item_transform``; Lightning sets it, so this is for other loops."""
        for sampler in self._samplers.values():
            sampler.set_epoch(epoch)

    def _loader(self, name: str):
        if name not in self._items:
            raise RuntimeError(f"no {name} dataset was given.")
        loader = DataLoader(
            self._items[name],
            batch_size=self.batch_size,
            sampler=self._samplers[name],
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        return Prefetch(loader, self.prefetch) if self.num_workers == 0 and self.prefetch else loader

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")

    def predict_dataloader(self):
        return self._loader("predict")

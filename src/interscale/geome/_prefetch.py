"""A background thread that runs an iterable a few items ahead."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable, Iterator


class Prefetch:
    """Iterate ``iterable`` on a background thread, ``depth`` items ahead.

    Meant for data loaders whose time goes to I/O and decompression (zarr, h5py), which release the GIL:
    the next batch loads while the current one is used, without worker processes. Items come out in
    ``iterable``'s order. An exception in the thread is re-raised in the consumer, and a consumer that
    stops early (``break``, an error) stops and joins the thread.

    Every other attribute (``len()``, ``sampler``, ``dataset``, ...) is ``iterable``'s, so a wrapped
    DataLoader still looks like one to Lightning, which calls ``loader.sampler.set_epoch(epoch)``.
    """

    def __init__(self, iterable: Iterable, depth: int = 2):
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}.")
        self.iterable, self.depth = iterable, depth

    def __len__(self) -> int:
        return len(self.iterable)

    def __getattr__(self, name: str):
        if name == "iterable":  # not set yet (e.g. while unpickling)
            raise AttributeError(name)
        return getattr(self.iterable, name)

    def __iter__(self) -> Iterator:
        q, stop, end = queue.Queue(self.depth), threading.Event(), object()

        def put(item) -> bool:
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        def fill() -> None:
            try:
                for item in self.iterable:
                    if not put(item):
                        return
                put(end)
            except BaseException as e:  # noqa: BLE001 -- handed to the consumer and re-raised there
                put(e)

        thread = threading.Thread(target=fill, daemon=True)
        thread.start()
        try:
            while (item := q.get()) is not end:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join()

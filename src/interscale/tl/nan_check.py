"""NaN checks that do not stop the GPU.

``assert not torch.any(torch.isnan(t))`` reads a GPU value on the host, so every check waits for all
queued GPU work. :func:`nan_check` only queues ``isnan(t).any()`` on the device; :func:`check_nans` reads
every queued flag with one sync and raises naming the tensors that had NaNs. The training plan calls it at
the end of every epoch, ``get_model_output`` before it returns, and :func:`nan_check` itself once
``MAX_PENDING`` flags are queued, which bounds both how late a NaN is reported and the memory held.
"""

import torch

MAX_PENDING = 256
_pending: list[tuple[str, torch.Tensor]] = []


def nan_check(name: str, tensor: torch.Tensor) -> None:
    """Raise if ``tensor`` has NaNs: at once on the CPU, at the next :func:`check_nans` on a GPU."""
    if not tensor.is_cuda:
        if torch.isnan(tensor).any():
            raise AssertionError(f"{name} contains NaN values")
        return
    _pending.append((name, torch.isnan(tensor).any()))
    if len(_pending) >= MAX_PENDING:
        check_nans()


def check_nans() -> None:
    """Read every queued flag with one host sync; raise naming the tensors that had NaNs."""
    if len(_pending) == 0:
        return
    names, flags = zip(*_pending, strict=True)
    _pending.clear()
    found = [name for name, bad in zip(names, torch.stack(flags).tolist(), strict=True) if bad]
    if len(found) > 0:
        raise AssertionError(f"{', '.join(dict.fromkeys(found))} contained NaN values")

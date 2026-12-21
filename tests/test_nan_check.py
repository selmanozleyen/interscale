import pytest
import torch

from interscale.tl import nan_check as nc


def test_a_cpu_tensor_is_checked_at_once():
    nc.nan_check("fine", torch.ones(3))
    with pytest.raises(AssertionError, match="y_pred contains NaN values"):
        nc.nan_check("y_pred", torch.tensor([1.0, float("nan")]))


def test_queued_flags_are_read_together_and_name_every_bad_tensor(monkeypatch):
    monkeypatch.setattr(nc, "_pending", [])
    for name, value in [("a", 1.0), ("b", float("nan")), ("c", 2.0), ("b", float("nan")), ("d", float("nan"))]:
        nc._pending.append((name, torch.isnan(torch.tensor([value])).any()))

    with pytest.raises(AssertionError, match=r"^b, d contained NaN values$"):
        nc.check_nans()
    assert nc._pending == []
    nc.check_nans()  # nothing queued: no error


def test_a_clean_queue_passes(monkeypatch):
    monkeypatch.setattr(nc, "_pending", [("x", torch.tensor(False)), ("y", torch.tensor(False))])
    nc.check_nans()
    assert nc._pending == []

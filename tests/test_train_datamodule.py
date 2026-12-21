"""A model is built from the data module it trains on: ``Model(dm, cfg)`` then ``model.train()``."""

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from interscale.data import GraphDataModule, InMemoryGraphDataset
from interscale.model.base._base_model import SAVE_KEYS
from interscale.model.combined_model import CombinedModel
from interscale.model.global_model import GlobalModel
from interscale.model.local_model import LocalModel
from interscale.train._trainingplans import TrainingPlan

GENES = [f"g{i}" for i in range(6)]
CLASSES = ["A", "B", "C"]
EPOCHS = ["optim.n_epochs", 2, "optim.min_epochs", 2, "optim.lr_warmup", 1, "optim.accelerator", "cpu"]
PCA = ["model.global_component.parameters.type_gex_embedding", "PCA"]
QUIET = {"enable_progress_bar": False, "enable_model_summary": False}
VALIDATION_STEP = TrainingPlan.validation_step


@pytest.fixture
def regression_dm(make_graph):
    """``regression_dm(test=False, genes=GENES)``: 3 train / 2 val (/ 1 test) graphs, 2 graphs a batch."""

    def make(test: bool = False, genes=GENES) -> GraphDataModule:
        torch.manual_seed(0)
        sizes = [[12, 10, 8], [9, 7]] + ([[6]] if test else [])
        datas = [InMemoryGraphDataset([make_graph(n) for n in split], var_names=genes) for split in sizes]
        return GraphDataModule(datas, batch_size=2)

    return make


class _Calls:
    """Records the data module each ``Trainer.fit/validate/test`` call gets."""

    def __init__(self, monkeypatch):
        self.calls = []
        for name in ("fit", "validate", "test"):
            original = getattr(pl.Trainer, name)
            monkeypatch.setattr(pl.Trainer, name, self._spy(name, original))

    def _spy(self, name, original):
        def call(trainer, plan, datamodule=None, *args, **kwargs):
            self.calls.append((name, datamodule))
            return original(trainer, plan, datamodule, *args, **kwargs)

        return call


@pytest.mark.parametrize("model_class", [CombinedModel, LocalModel, GlobalModel])
def test_the_model_trains_on_the_data_module_it_was_built_from(make_cfg, regression_dm, monkeypatch, model_class):
    cfg = make_cfg(task="regression", extra=[*EPOCHS, *PCA])
    dm = regression_dm()
    calls = _Calls(monkeypatch)

    model = model_class(dm, cfg)
    model.train(max_epochs=2, **QUIET)

    assert model.datamodule is dm
    assert (model.var_names, model.n_input, model.n_output) == (GENES, len(GENES), len(GENES))
    assert calls.calls == [("fit", dm), ("validate", dm)]  # no test dataset, so no test
    assert model.is_trained_


def test_the_cli_builds_the_model_from_the_run_data_module(make_cfg, regression_dm, monkeypatch):
    from interscale import main

    dm = regression_dm()
    monkeypatch.setattr(main, "load_data_module", lambda cfg: dm)

    assert main.build_run(make_cfg(task="regression"), "CombinedModel").datamodule is dm


def test_training_cannot_switch_data_modules(make_cfg, regression_dm):
    cfg = make_cfg(task="regression", extra=EPOCHS)
    model = LocalModel(regression_dm(), cfg)

    with pytest.raises(ValueError, match="built from"):
        model.train(max_epochs=2, datamodule=regression_dm(), **QUIET)


def test_a_model_built_from_a_dataset_cannot_train_alone(make_cfg, regression_dm):
    model = LocalModel(regression_dm().datasets["train"], make_cfg(task="regression"))

    with pytest.raises(ValueError, match="build it from a data module"):
        model.train(max_epochs=2)


def test_the_old_call_warns_and_checks_the_genes(make_cfg, regression_dm):
    cfg = make_cfg(task="regression", extra=EPOCHS)
    dm = regression_dm()
    model = LocalModel(dm.datasets["train"], cfg)

    with pytest.raises(ValueError, match="var_names"), pytest.warns(FutureWarning, match=r"Model\(dm, cfg\)"):
        model.train(max_epochs=2, datamodule=regression_dm(genes=GENES[::-1]), **QUIET)  # same width, other order
    with pytest.warns(FutureWarning, match=r"Model\(dm, cfg\)"):
        model.train(max_epochs=2, datamodule=dm, **QUIET)
    assert model.is_trained_


def test_the_model_is_built_without_loading_a_graph(make_cfg, make_graph):
    class _Exploding(InMemoryGraphDataset):
        def get(self, idx):
            raise AssertionError("building the model must not load a graph")

    labels = [[0, 0, 1], [2, 2, 2, 1], [0, 1, 0, 0, 2]]  # cells: A 5, B 3, C 4
    train = _Exploding([make_graph(len(y), labels=y) for y in labels], var_names=GENES, class_names=CLASSES)
    val = _Exploding([make_graph(2, labels=[0, 1])], var_names=GENES, class_names=CLASSES)

    model = CombinedModel(GraphDataModule([train, val]), make_cfg(loss="WeightedCE"))

    assert (model.var_names, model.class_names) == (GENES, CLASSES)
    assert (model.n_input, model.n_output) == (len(GENES), len(CLASSES))
    counts = np.array([5, 3, 4], dtype=np.float64)
    np.testing.assert_allclose(model.class_weights.numpy(), counts.sum() / (3 * counts), rtol=1e-6)


def test_a_data_module_without_a_train_dataset_before_setup_is_refused(make_cfg):
    class _Lazy(pl.LightningDataModule):
        def setup(self, stage):
            self.datasets = {}

    with pytest.raises(ValueError, match=r"before Lightning calls setup\(\)"):
        LocalModel(_Lazy(), make_cfg(task="regression"))


@pytest.mark.parametrize("test", [False, True], ids=["no-test", "test"])
@pytest.mark.parametrize("fractions", [(0.7, 0.2), (0.8, 0.2)], ids=["fractions<1", "fractions=1"])
def test_test_runs_when_the_data_module_has_a_test_dataset(make_cfg, regression_dm, monkeypatch, test, fractions):
    """Whatever the configured split fractions say: the store decides which splits there are."""
    splits = ["dataset.train_size", fractions[0], "dataset.val_size", fractions[1]]
    cfg = make_cfg(task="regression", extra=[*EPOCHS, *splits])
    calls = _Calls(monkeypatch)
    dm = regression_dm(test=test)

    LocalModel(dm, cfg).train(max_epochs=2, **QUIET)

    assert [name for name, _ in calls.calls] == ["fit", "validate", *(["test"] if test else [])]


class _PlainDataModule(pl.LightningDataModule):
    """An independent data module: PyG loaders in order over the same datasets, no geome."""

    def __init__(self, datasets: dict, batch_size: int):
        super().__init__()
        self.datasets, self.batch_size = datasets, batch_size

    def train_dataloader(self):
        return DataLoader(self.datasets["train"], batch_size=self.batch_size)

    def val_dataloader(self):
        return DataLoader(self.datasets["val"], batch_size=self.batch_size)


def _validation_outputs(model_class, dm, cfg, monkeypatch) -> list[tuple]:
    """Each validation batch's predictions, targets, mask and scored entries, from the initial weights."""
    seen = []

    def record(plan, batch):
        _, _, y_pred, y_true, _, entry_mask = plan.module._common_step(
            batch, plan.prediction_task, plan.prediction_level
        )
        seen.append((y_pred, y_true, batch.mask, entry_mask, batch.ptr))
        return VALIDATION_STEP(plan, batch)

    monkeypatch.setattr(TrainingPlan, "validation_step", record)
    torch.manual_seed(0)
    model = model_class(dm, cfg)
    # No training batch: the weights stay the initial ones, so only the loaders differ.
    model.train(max_epochs=1, limit_train_batches=0, num_sanity_val_steps=0, **QUIET)
    return seen


@pytest.mark.parametrize("strategy", ["node", "gene"])
def test_another_data_module_over_the_same_datasets_scores_the_same(make_cfg, regression_dm, monkeypatch, strategy):
    cfg = make_cfg(task="regression", extra=[*EPOCHS, *PCA, "dataset.mask_strategy", strategy])
    dm = regression_dm()
    plain = _PlainDataModule(dm.datasets, batch_size=dm.batch_size)

    geome = _validation_outputs(CombinedModel, dm, cfg, monkeypatch)
    other = _validation_outputs(CombinedModel, plain, cfg, monkeypatch)

    assert len(geome) == len(other) == 1  # 2 val graphs, 2 a batch
    for got, want in zip(other, geome, strict=True):
        for a, b in zip(got, want, strict=True):
            assert (a is None and b is None) or torch.equal(a, b)
    assert geome[0][2].any()  # something was scored


def test_a_trained_model_loads_from_a_dataset_alone(make_cfg, regression_dm, tmp_path):
    cfg = make_cfg(task="regression", extra=EPOCHS)
    model = LocalModel(regression_dm(), cfg)
    model.train(max_epochs=2, **QUIET)
    (path,) = (tmp_path / "models").glob(f"*{SAVE_KEYS.MODEL_FNAME}")

    loaded = LocalModel.load(cfg.model.save, InMemoryGraphDataset([], var_names=GENES), cfg)

    assert loaded.datamodule is None and loaded.is_trained_
    for key, value in model.module.state_dict().items():
        assert torch.equal(value, loaded.module.state_dict()[key])
    assert set(torch.load(path, weights_only=False)) == {SAVE_KEYS.MODEL_STATE_DICT_KEY, SAVE_KEYS.ATTR_DICT_KEY}
    for ckpt in (tmp_path / "models").glob("*.ckpt"):  # Lightning's: no data module state or hyperparameters
        assert not any("datamodule" in k.lower() or "DataModule" in k for k in torch.load(ckpt, weights_only=False))
    with pytest.raises(ValueError, match="var_names"):
        LocalModel.load(cfg.model.save, InMemoryGraphDataset([], var_names=GENES[::-1]), cfg)

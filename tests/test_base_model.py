"""Models are built from the PyG data contract (`interscale.data`), not from an AnnData registry."""

import numpy as np
import pytest
import torch

from interscale.data import InMemoryGraphDataset, build_graph_datasets, inference_graphs
from interscale.model.combined_model import CombinedModel
from interscale.model.global_model import GlobalModel
from interscale.model.local_model import LocalModel
from interscale.tl import geome_utils, prepare_geome_dataset

GENES = [f"g{i}" for i in range(6)]
CLASSES = ["A", "B", "C"]


@pytest.fixture
def classification_dataset(make_graph):
    # Graph majorities: A, C, A.
    graphs = [
        make_graph(3, labels=[0, 0, 1]),
        make_graph(4, labels=[2, 2, 2, 1]),
        make_graph(5, labels=[0, 1, 0, 0, 2]),
    ]
    return InMemoryGraphDataset(graphs, var_names=GENES, class_names=CLASSES)


def _balanced(counts):
    counts = np.asarray(counts, dtype=np.float64)
    return counts.sum() / (len(counts) * counts)  # sklearn's compute_class_weight("balanced")


# ----------------------------------------------------------------------- contract metadata


def test_model_reads_dimensions_and_classes_from_the_dataset(make_cfg, classification_dataset):
    model = LocalModel(classification_dataset, make_cfg())

    assert (model.n_input, model.n_output) == (len(GENES), len(CLASSES))
    assert model.class_names == CLASSES
    assert model.var_names == GENES
    assert model.class_weights is None


def test_regression_model_outputs_every_gene(make_cfg, make_graph):
    model = LocalModel(InMemoryGraphDataset([make_graph(4)], var_names=GENES), make_cfg(task="regression"))

    assert model.n_input == model.n_output == len(GENES)
    assert model.class_names is None


def test_classification_needs_class_names(make_cfg, make_graph):
    with pytest.raises(ValueError, match="class_names"):
        LocalModel(InMemoryGraphDataset([make_graph(2, labels=[0, 1])], var_names=GENES), make_cfg())


def test_num_classes_does_not_load_the_graphs(make_graph):
    """PyG's default `num_classes` loads every graph -- a full pass over an on-disk dataset."""

    class _Exploding(InMemoryGraphDataset):
        def get(self, idx):
            raise AssertionError("metadata must not touch the data")

    dataset = _Exploding([make_graph(1, labels=[0])], var_names=GENES, class_names=CLASSES)

    assert (dataset.num_classes, dataset.num_node_features) == (len(CLASSES), len(GENES))


def test_in_memory_dataset_validates_widths_against_metadata(make_graph):
    with pytest.raises(ValueError, match="one-hot y"):
        InMemoryGraphDataset([make_graph(2, labels=[0, 1])], var_names=GENES, class_names=CLASSES[:2])
    with pytest.raises(ValueError, match="features"):
        InMemoryGraphDataset([make_graph(1, labels=[0])], var_names=GENES[:-1], class_names=CLASSES)


# --------------------------------------------------------------------------- class weights


def test_node_level_weights_count_cells(make_cfg, classification_dataset):
    model = LocalModel(classification_dataset, make_cfg(loss="WeightedCE"))

    # cells: A = 2 + 0 + 3, B = 1 + 1 + 1, C = 0 + 3 + 1
    np.testing.assert_allclose(model.class_weights.numpy(), _balanced([5, 3, 4]), rtol=1e-6)


def test_graph_level_weights_count_graphs_by_majority_label(make_cfg, make_graph, classification_dataset):
    labels = [[0, 0, 1], [2, 2, 1], [0, 0, 2], [1, 1, 0]]  # majorities A, C, A, B
    dataset = InMemoryGraphDataset([make_graph(3, labels=y) for y in labels], var_names=GENES, class_names=CLASSES)
    cfg = make_cfg(level="graph", loss="WeightedCE")

    np.testing.assert_allclose(LocalModel(dataset, cfg).class_weights.numpy(), _balanced([2, 1, 1]), rtol=1e-6)
    # classification_dataset's majorities are A, C, A: no B graph, so the weights are undefined.
    with pytest.raises(ValueError, match="no training units"):
        LocalModel(classification_dataset, cfg)


def test_weights_match_the_previous_obs_based_computation(make_cfg, make_spatial_adata):
    """Same numbers as the AnnData-based weights this replaces: train-split cells per class."""
    adata = make_spatial_adata()
    cfg = make_cfg(loss="WeightedCE")
    counts = adata.obs.loc[adata.obs["split"] == "train", "ct"].astype(str).value_counts().reindex(CLASSES)

    model = LocalModel(build_graph_datasets(adata, cfg)[0], cfg)

    np.testing.assert_allclose(model.class_weights.numpy(), _balanced(counts), rtol=1e-6)


# --------------------------------------------------------------------------- build from AnnData


def test_build_graph_datasets_wraps_prepare_geome_dataset(make_cfg, make_spatial_adata):
    cfg = make_cfg()

    datasets = build_graph_datasets(make_spatial_adata(), cfg)
    reference, _ = prepare_geome_dataset(make_spatial_adata(), cfg)

    assert [len(d) for d in datasets] == [len(r) for r in reference] == [3, 1, 1]
    for dataset, graphs in zip(datasets, reference, strict=True):
        assert (dataset.var_names, dataset.class_names) == (GENES, CLASSES)
        for i, graph in enumerate(graphs):
            for key in ("x", "edge_index", "y"):
                assert torch.equal(dataset[i][key], graph[key])


# ----------------------------------------------------------------------------- save / load


def test_save_load_round_trip_and_metadata_check(make_cfg, classification_dataset):
    cfg = make_cfg()
    model = LocalModel(classification_dataset, cfg)
    model.save()

    loaded = LocalModel.load(cfg.model.save, classification_dataset, cfg)
    for key, value in model.module.state_dict().items():
        assert torch.equal(value, loaded.module.state_dict()[key])

    graphs = classification_dataset.data_list
    with pytest.raises(ValueError, match="var_names"):
        LocalModel.load(cfg.model.save, InMemoryGraphDataset(graphs, GENES[::-1], CLASSES), cfg)
    with pytest.raises(ValueError, match="class_names"):
        LocalModel.load(cfg.model.save, InMemoryGraphDataset(graphs, GENES, ["A", "C", "B"]), cfg)


def test_checkpoint_without_saved_metadata_still_loads(make_cfg, classification_dataset, tmp_path):
    """Checkpoints written before the metadata was saved carry only the state dict."""
    from interscale.model.base._base_model import SAVE_KEYS

    cfg = make_cfg()
    LocalModel(classification_dataset, cfg).save()
    (path,) = (tmp_path / "models").glob(f"*{SAVE_KEYS.MODEL_FNAME}")
    state = torch.load(path)[SAVE_KEYS.MODEL_STATE_DICT_KEY]
    torch.save({SAVE_KEYS.MODEL_STATE_DICT_KEY: state}, path)

    LocalModel.load(cfg.model.save, classification_dataset, cfg)


def test_get_model_output_rejects_an_adata_with_other_genes(make_cfg, classification_dataset, make_spatial_adata):
    model = LocalModel(classification_dataset, make_cfg())
    model.is_trained_ = True
    adata = make_spatial_adata()
    adata.var_names = [f"other{i}" for i in range(len(GENES))]

    with pytest.raises(ValueError, match="var_names"):
        model.get_model_output(adata)


# ------------------------------------------------------------------------------- model output


@pytest.mark.parametrize("sample_key", [("sample",), ("fov", "sample")])
def test_inference_graphs_match_ann2data(make_cfg, make_spatial_adata, sample_key):
    """``main``'s inference graphs: one per value of the first sample key, whatever the split."""
    cfg = make_cfg(sample_key=sample_key)
    adata = make_spatial_adata()
    before = (list(adata.obs_names), list(adata.obs.columns), list(adata.obsp))
    reference = geome_utils.graphs(geome_utils.prepare_a2d_dataset(cfg.clone())(make_spatial_adata()))

    got = inference_graphs(adata, cfg)

    assert len(got) == len(reference) == adata.obs[sample_key[0]].nunique()
    for (rows, graph), ref in zip(got, reference, strict=True):
        assert torch.equal(graph.x, ref.x) and torch.equal(graph.edge_index, ref.edge_index)
        np.testing.assert_array_equal(graph.x.numpy(), adata.X[rows])
    assert (list(adata.obs_names), list(adata.obs.columns), list(adata.obsp)) == before, "adata was changed"


@pytest.mark.parametrize("model_class", [LocalModel, GlobalModel, CombinedModel])
def test_get_model_output_fills_every_cell_and_keeps_obs_names(make_cfg, make_spatial_adata, model_class):
    cfg = make_cfg(task="regression", extra=["model.global_component.parameters.type_gex_embedding", "PCA"])
    model = model_class(build_graph_datasets(make_spatial_adata(), cfg)[0], cfg)
    model.is_trained_ = True
    model.module.eval()
    adata = make_spatial_adata()
    names = list(adata.obs_names)

    out = model.get_model_output(adata, prefix="p")

    assert list(out.obs_names) == names
    for key in [k for k in out.obsm if k.startswith("p_") and k != "p_attn_matrix"]:
        assert not np.isnan(out.obsm[key]).any(), key
    for key in [k for k in out.layers if isinstance(k, str) and k.startswith("p_")]:  # anndata 0.13 lists X as None
        assert out.layers[key].shape == out.shape and not np.isnan(out.layers[key]).any(), key


@pytest.mark.parametrize("model_class", [LocalModel, GlobalModel, CombinedModel])
def test_get_model_output_writes_each_cell_its_own_output(make_cfg, make_spatial_adata, model_class):
    """Shuffling the rows shuffles every per-cell output the same way (the models are permutation-equivariant)."""
    cfg = make_cfg(task="regression", extra=["model.global_component.parameters.type_gex_embedding", "PCA"])
    model = model_class(build_graph_datasets(make_spatial_adata(), cfg)[0], cfg)
    model.is_trained_ = True
    model.module.eval()
    adata = make_spatial_adata()
    perm = np.random.default_rng(1).permutation(adata.n_obs)

    out = model.get_model_output(adata.copy(), prefix="p")
    shuffled = model.get_model_output(adata[perm].copy(), prefix="p")

    outputs = [("obsm", k) for k in out.obsm if k.startswith("p_") and k != "p_attn_matrix"]
    outputs += [("layers", k) for k in out.layers if isinstance(k, str) and k.startswith("p_")]
    assert ("layers", "p_y_pred_local") in outputs or ("layers", "p_y_pred_global") in outputs
    for slot, key in outputs:
        got, want = getattr(shuffled, slot)[key], getattr(out, slot)[key][perm]
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5, err_msg=key)


def _with_gaps(adata):
    """An unused ``sample`` category, and three cells with no sample."""
    adata.obs["sample"] = adata.obs["sample"].cat.add_categories(["s9"])
    adata.obs.loc[adata.obs_names[:3], "sample"] = np.nan
    return adata


def test_get_model_output_skips_cells_with_no_sample(make_cfg, make_spatial_adata):
    cfg = make_cfg(task="regression")
    model = LocalModel(build_graph_datasets(make_spatial_adata(), cfg)[0], cfg)
    model.is_trained_ = True

    emb = model.get_model_output(_with_gaps(make_spatial_adata()), prefix="p").obsm["p_local_emb"]

    assert np.isnan(emb[:3]).all() and not np.isnan(emb[3:]).any()


def test_training_graphs_skip_cells_with_no_sample(make_cfg, make_spatial_adata):
    datasets = build_graph_datasets(_with_gaps(make_spatial_adata()), make_cfg())

    assert sum(d[i].num_nodes for d in datasets for i in range(len(d))) == make_spatial_adata().n_obs - 3

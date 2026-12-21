# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

InterScale is a Python package for multi-scale cell interaction analysis in spatial transcriptomics data. It combines a local, graph-based component (cell-neighborhood scale) with a global, transformer-based component (whole-sample scale) into a single trainable model. It is built on top of `geome`/PyTorch Geometric, AnnData (zarr graph stores for out-of-core training), scanpy/squidpy, and `lightning`/`pytorch_lightning` for training. `scvi-tools` is used only for `scvi.nn.Encoder` in the `SCVI` local module; data handling does not go through it.

For the scientific motivation, model design rationale, and terminology behind this architecture (from the InterScale preprint — Drummer, Jiménez et al., bioRxiv 2026), see [`.claude/background.md`](.claude/background.md). Read it before working on model/module architecture, loss functions, or the interpretability/evaluation pipeline — it explains _why_ the local/global split and dual-decoder design exist, not just what the code does.

## Common commands

This project uses `hatch` as the primary project manager (also works with `uv` or `pip`; see `docs/installation.md`).

```bash
# Install dev dependencies (uv)
uv sync --all-extras

# Install dev dependencies (pip)
pip install -e ".[dev,test,doc]"

# Run the full test suite
hatch test            # or: uv run pytest
hatch test --all      # across the full Python version matrix

# Run a single test file / test
uv run pytest tests/test_package.py
uv run pytest tests/test_package.py::test_import

# Lint / format (ruff + biome are also run via pre-commit)
uv run ruff check .
uv run ruff format .
pre-commit run --all-files

# Build docs
hatch run docs:build
hatch run docs:open
```

`geome` comes from a sibling checkout (`../geome` on its `feat/graph-dataset` branch), see "Sibling package" below.

Training entrypoints are run as scripts, not via a CLI command:

```bash
python src/interscale/main.py --cfg config_files/legnini_example.yaml --model_type CombinedModel
python src/interscale/main_sweep.py --cfg <cfg.yaml> --sweep_cfg <sweep.yaml> --model_type CombinedModel --sweep_goal hyperparmeter
```

`--model_type` is one of `LocalModel`, `GlobalModel`, `CombinedModel`. `main_sweep.py` additionally requires `wandb` and a sweep config with `sweep_goal` in `{robustness, segmentation, hyperparmeter, loss}`.

Ruff config lives in `pyproject.toml` (`[tool.ruff]`): line length 120, numpy docstring convention, many rules relaxed for legacy code (see `lint.ignore`). Tests are exempt from docstring rules (`D`).

## Architecture

### Config-driven design (yacs)

Everything is driven by a single `yacs` `CfgNode` (`cfg`), built via `interscale.config.load_config(cfg_path)`:
- `get_cfg_defaults()` assembles defaults from `config/{wandb,model,optim,dataset}_config.py`.
- `load_config` additionally loads component-specific defaults based on `cfg.model.local_component.name` / `cfg.model.global_component.name` (from `local_component_config.py` / `global_component_config.py`) _before_ merging the user's YAML file, then freezes the config.
- User-facing YAML files (see `config_files/legnini_example.yaml`) only need to override values relevant to their run — everything else falls back to defaults.
- The `cfg` object is threaded through nearly every layer (model, module, dataloader, geome dataset prep) rather than passed as individual kwargs.

### Model hierarchy (`interscale.model`)

`BaseModel` (`model/base/_base_model.py`) is built from a PyG dataset, not from an AnnData:
- `Model(dm, cfg)` takes the Lightning data module it trains on (normally `build_data_module(adata, cfg)` or `load_data_module(cfg)`) and reads only metadata from `dm.datasets["train"]`, an `interscale.data.ModelDataset` (a protocol) that must be set before `setup()`: `n_input = dataset.num_node_features`, `n_output` = `dataset.num_classes` (classification) or `n_input` (regression), `class_names = dataset.class_names`, and `WeightedCE` weights from `dataset.label_counts(prediction_level)`; no graph is loaded. It keeps `dm` as `model.datamodule`, and `model.train()` trains on it: `train(datamodule=)` with another module raises. `Model(dataset, cfg)` (a `ModelDataset` alone) is what `load` builds, for inference; such a model trains only through the deprecated `train(datamodule=dm)` (a `FutureWarning`, and the module's genes and classes must match). `train` runs `trainer.test` only when `dm.datasets` has a `"test"` dataset. There is no `_setup_anndata` and no `AnnDataManager`.
- `get_model_output(adata)` works on an in-memory AnnData: `BaseModel._prepare_output` checks the genes against `var_names` and builds the graphs with `data.inference_graphs`: geome's `GraphDataset`, one graph per value of the first sample key over all splits (as on `main`), neighbours built per graph with a temporary `obsp` that is removed afterwards. Each graph comes with its cells' row positions, which is how outputs are written back (`.iloc[rows]`); `obs_names` are left alone.
- `prediction_task` is `"classification"` or `"regression"`; `prediction_level` is `"node"` or `"graph"` — these gate a lot of branching throughout the codebase (loss selection, decoder output shape, evaluation output storage).
- `save`/`load` persist the module `state_dict` plus an `attr_dict` (`var_names`, `class_names`) that `load(dir_path, dataset, cfg, ...)` checks against the dataset it is given (checkpoints without it skip the check), with filenames derived from `tl.utils.get_model_filename_prefix(cfg, local_component, global_component)`. `load` includes legacy state-dict key remapping (`global_module.module.` → `global_module.`, stripped `module.` prefixes, and `tl.utils.detect_and_remap_state_dict_keys`) to stay compatible with older/wandb-saved checkpoints.

Three concrete models subclass `BaseModel`, differing in which components they instantiate and which module class they wrap:
- `LocalModel` — local (graph) component only.
- `GlobalModel` — global (transformer) component only.
- `CombinedModel` — both; wraps either `CombinedModule` or `DualDecoderCombinedModule` (when `cfg.model.decoder.dual_decoder` is `True`, both local and global components get their own decoder instead of sharing one).

Each subclass sets the class attributes `local_component` / `global_component` (they pick the checkpoint filename) and `interscale.model.MODEL_CLASSES` maps the `--model_type` names to the classes. Modules are built by `LocalModule.from_config` / `GlobalModule.from_config`, which dispatch on `cfg.model.local_component.name` / `cfg.model.global_component.name` (e.g. `"GCN"`, `"self-attn-transformer"`) — adding a component means a branch there plus a config file.

### Module hierarchy (`interscale.module`)

Mirrors the model hierarchy at the `pytorch_lightning`/`LightningModule` level:
- `BaseModule` (`module/base/_base_module.py`) owns the decoder (`interscale.nn`: `LinearDecoder`, `LinearLSEDecoder`, `NonLinearDecoder`, or `None` when a wrapping combined module owns decoding), and shared masking logic (`tl.masking.apply_mask`, via `_common_step_masking`) used for self-supervised/robustness training. `_common_step_masking` returns `(batch_masked, mask_idx, entry_mask)`; every `_common_step` returns `(local_emb, global_emb, y_pred, y_true, attn, entry_mask)`, and `entry_mask` is what restricts the loss and metrics under gene masking.
- `module/local_modules/` — local (graph) encoders: `GCN`, `GIN`, `Precomputed` (precomputed embeddings), `SCVI` (SCVI-based encoder).
- `module/global_modules/` — transformer-based global encoder (`TransformerNodeEncoderHook`) plus supporting transformer encoder/layer/utils, encoding whole-sample (long-range) context across cells.
- `module/combined_module/` — `CombinedModule` and `DualDecoderCombinedModule` compose a local module + global module sequentially: local embeddings feed into the global (transformer) component, and predictions/attention/CLS tokens are extracted from there (see `CombinedModel.get_model_output` in `model/combined_model.py` for the full inference/evaluation flow, including how attention matrices and horizontal/vertical CLS tokens are extracted and padded to `max_seq_len`).

### Data contract (`interscale.data`)

Everything between storage and model is a `torch_geometric.data.Dataset` following one contract (`data/_graph_dataset.py`, read its module docstring): `len()`/`get(i)` return one `Data` per graph with `x [N, G]`, `edge_index`, and for classification a one-hot `y [N, C]`; metadata `var_names`, `class_names`, `label_counts(level)`. `num_node_features`/`num_classes` come from metadata, because PyG's defaults load data (`num_classes` loads _every_ graph). Two implementations: `InMemoryGraphDataset` (a list of `Data`) and geome's `GraphDataset` (below), which is what training uses.

- `preparation(cfg)` — one annchain plan from one AnnData (`cfg.dataset.h5ad_data`) to one geome data module (`datamodule`); `load_data_module(cfg)` runs it (what `main.build_run` calls for `main.py`/`main_sweep.py`; the model is built from `dm`), `build_data_module(adata, cfg)` runs the same steps on an AnnData in memory, every cell kept, and `load_graph_datasets`/`build_graph_datasets` give the module's `[train, val(, test)]`. `plan.to_yaml(path)` is a chain file annchain runs alone to the same data module. A graph is the cells of one value of `[cfg.dataset.split_key, key]` for each key of `cfg.dataset.sample_key` (several keys give several sets of graphs, concatenated per split with `ConcatGraphDataset`, each cell once per key, as on `main`), so a sample with cells in two splits gives two graphs, each built on its own cells (InterScale's long-standing behaviour). The plan, per sample key, its objects suffixed `_<key>`: `anndata:load` (`_prepare`), `interscale:expressed` (cells with any non-zero X; annchain has no mask step), then `_chain`: `squidpy:spatial_neighbors_delaunay`/`_radius`/`_knn` with `library=[split, key]` (`obsp["spatial_connectivities"]`, `STORE_KEY`, for a stored source; `obsp[f"{key}_connectivities"]` for `build_data_module`'s one AnnData), then `anndata:sort` (`sorted_<key>`, into a store with a `target`), then `geome:graph_datasets` (`_graphs`: `train_<key>`, `val_<key>`, `test_<key>`, None without test cells); last, `interscale:data_module` (`_data_module`) concatenates each split's keys into one `GraphDataModule`. InterScale's steps (`interscale:expressed`, `interscale:segmentation_noise`, `interscale:data_module`) are in `interscale/_steps.py`, registered through interscale's `annchain.steps` entry point. annchain >= 0.13 (the AnnData steps) and annchain-core >= 0.11 (the engine, `import annchain_core`) from PyPI, hence Python >= 3.13 and anndata >= 0.14. annchain runs steps only in plans, and `Plan.run()` returns only what `returns=` names.
  - Segmentation noise is a step of the same plan: `interscale:segmentation_noise` runs after `anndata:select` of the expressed cells and its own neighbours (`obsp["interscale_noise_connectivities"]`), X loaded in memory; `_chain` then reads its output, `noisy_<key>`. `load_training_adata` applies it outside a plan.
  - **Graph stores**, out of core (`cfg.dataset.graph_store` = a directory, set per dataset): `preparation` runs `_prepare` into `<key>.zarr` there (`anndata:sort` with a `target`: obs sorted in memory, X/layers/obsm streamed a block of rows at a time with zarrs), or, if `<key>.zarr` is already there, `_load_store` (a backed `anndata:load` of the input `store_<key>` only; the store is already sorted, with its graphs), read as it is: delete it after changing the data or the graph settings. `write_graph_stores(source, cfg, path)` writes them ahead (replacing only with `overwrite=True`); `open_graph_stores` only opens them.
- Neighbours: every graph is built by one of annchain's `squidpy:spatial_neighbors_*` steps, picked by `_build._neighbors(cfg)` from `cfg.dataset.spatial_neigbors_kwargs`: Delaunay if `delaunay`, else radius if `radius` is set (every config sets one; `n_neighs` is then ignored), else kNN, the same graphs as the deprecated `sq.gr.spatial_neighbors`. Training and stores run it in `_chain`; the segmentation noise, `inference_graphs` and `tl.get_average_local_and_global_size` run it as a one-step plan through `_build._add_spatial_neighbors`.
- `GraphDataModule` (`data/_datamodule.py`, `.from_cfg(datasets, cfg)`; `interscale.geome_dataloader.GraphAnnDataModule` is a deprecated alias) is geome's data module, and its batches carry no mask. `TrainingPlan.on_after_batch_transfer` draws the mask on each batch, on its device (`tl.masking.draw_mask`): train from one generator seeded by `cfg.optim.seed` for the whole run (new masks every epoch), val/test from one restarted every epoch (the same masks every epoch; masked only for node-level learning). The draw is the same distribution as one per graph: the at-least-one-masked-cell rule is applied per graph, through `batch.batch`.

### Sibling package: `geome`

A `[tool.uv] sources` path to a sibling checkout, not a PyPI release: `../geome` must be on its `feat/graph-dataset` branch.

**`geome`** — `GraphDataset(source, by=, x=, y=, node_attrs=, split=, split_key=, edges="spatial_connectivities")`: one PyG graph per value of the `by` columns of `obs` (graphs are numbered by the `by` categories); `node_attrs` maps further graph attributes to a whole array (X, a layer, an obsm entry) or obs columns. `source` is an AnnData (in memory, backed or lazy) or a zarr store (a path, a `zarr.Group` or any zarr store) in which every graph is one contiguous run of rows (else it raises). Each graph carries `row`, its cells' row positions in `source`. `geome.ann2data`/`iterables`/`transforms` are deprecated (a `FutureWarning` on import); `tl.geome_utils` imports them inside its functions so `import interscale` stays quiet. Fields are `anndata.acc` references (`A.X`, `A.layers["k"]`, `A.obsm["k"]`) or their dotted strings (`"layers.k"`); `y` may also be a bare `obs` column name. From a store, `__getitems__` (what DataLoaders call per batch) reads each array once for the whole batch — the graphs' row ranges merged where they touch, as one zarr selection, all arrays awaited together (`geome/_zarr.py`, zarr internals, hence `zarr>=3.4,<3.5`) — through the zarrs codec pipeline, which `GraphDataset` sets on the arrays it opens (no global zarr setting). On vannan25 (A100) that is 10.8 s/epoch from a sharded store against 9.3 s in memory; reading graph by graph was 14.2 s, and zarr's default codecs on a sharded store 15 s. `GraphDataModule(train=, val=, test=, predict=, batch_size=, item_transform=, seed=)` shuffles train by `(seed, epoch)`; the epoch arrives through `loader.sampler.set_epoch`, which Lightning calls every epoch. InterScale passes no `item_transform`. With `num_workers=0` (the default; it measured faster than worker processes, which are re-forked every epoch) batches load on a prefetch thread (`geome._prefetch.Prefetch`).

`tests/test_graph_store.py` checks that both paths give the graphs of the old `prepare_geome_dataset` path.

### Legacy path: `tl.geome_utils`

`interscale.tl.geome_utils.prepare_geome_dataset` / `prepare_a2d_dataset` are the old Ann2Data path (geome's `Ann2DataBasic` with `ToCategoryIterator`, `AddEdgeIndex` per graph, `SaveOneHotEncodeLabels`), kept as the reference the tests compare against; neither training nor inference uses it.

### Masking (`tl/masking.py`)

Two config axes, both under `cfg.dataset`. Read the module docstring of `tl/masking.py` before changing any of them.

| key               | values                    | meaning                                                                                                                                                                                                                                                         |
| ----------------- | ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mask_strategy`   | `node` (default) / `gene` | Granularity. `node` blanks whole cells (`data.mask` `[N]`) and scores all G genes of them. `gene` blanks individual `(cell, gene)` entries (`data.gene_mask` `[N, G]`, every cell a target) and scores **only those entries**.                                  |
| `mask_percentage` | float                     | The Bernoulli rate, per cell under `node` and per entry under `gene` — one key, because the strategy already says what a unit is. Not comparable across strategies at equal values. `_validate_masking` rejects a regression config with a rate outside (0, 1]. |

Masked positions are always filled with `tl.masking.MASK_VALUE`, which is **-1** and is not
configurable. Two things are easy to get wrong here:

- **The strategy is passed explicitly, never inferred.** `apply_mask` and `_process_batch_for_metrics` both take/consult `mask_strategy` rather than checking whether a `gene_mask` attribute exists, so a stale mask on a reused `Data` object cannot turn a cell-masking run into a gene-masking one. That is why the dataloader has no clear-the-attribute helper.
- **The loss must be restricted to the masked entries under `gene`.** That is what `entry_mask` threads through `_common_step` → `TrainingPlan._regression_metrics` → `tl.masking.masked_loss`, and metrics go through `train._trainingplans.masked_regression_metrics` (same metric _names_, computed over masked entries only, verified against torchmetrics in `tests/test_gene_masking.py`). Without it the unmasked entries — which were handed to the model as input — make the objective the identity map. **Metric names are shared but the entry sets differ, so a `val_r2` from a `node` run and one from a `gene` run are not comparable as absolute numbers.**
- **`MASK_VALUE` must stay outside the layer's range; do not set it back to 0.** ~62% of legnini23's `log1p_norm` entries are already exactly 0 (and 648 cells are all-zero), so a zero fill makes a masked position indistinguishable from a real measurement — under `gene` the corruption becomes invisible and the model cannot tell which entries it is being asked for. Cell masking was less exposed because an all-zero _row_ is still mostly a pattern. Measured at gene rate 0.25 over 3 seeds: fill 0 gave `val_concordance_corr` 0.0696 ±0.0113, fill -1 gave 0.0799 ±0.0046 — better on every seed and with 2.5× less run-to-run spread, below the cell-masking baseline's own CV. A learnable per-gene `[MASK]` token (GraphMAE's design) was tried and tied with the fixed -1 to three decimals — it drifts only ~0.02–0.035 from any init — so it was removed rather than kept as an option.

The registered ablation pairs are `<dataset>/node_reg` (cell) vs `<dataset>/node_reg_genemask` (gene) — note each carries its own `dataset.name` so the two arms do not share a checkpoint prefix. `config_files/sweeps/mask_granularity_legnini.yaml` runs the granularity/rate grid.

### Preprocessing / robustness utilities (`interscale.pp`)

`pp.segmentation_noise.apply_segmentation_noise` simulates cell-segmentation errors (used when `cfg.dataset.segmentation_robustness` is set in `main.py`/`main_sweep.py`) for robustness sweeps.

### Datasets (`interscale.datasets`)

- `datasets/_legnini.py` provides `legnini()`, a loader for the Legnini et al. 2023 molecular cartography dataset used in the manuscript/tutorials — downloads from Zenodo and caches to `~/.cache/interscale/legnini_2023.h5ad`.


### Evaluation (`interscale.evaluation`)

Post-hoc analysis utilities operating on the `adata` produced by `save_evaluation_results`/`get_model_output`: gene loadings, gene-rank analysis, gene-set covariance, latent-space analysis, graph classification metrics, and network/attention stream visualization (`net_streams.py`).

## Repository conventions

- Numpy-style docstrings (see `docs/contributing.md`); many docstring lint rules are intentionally disabled in `pyproject.toml` for legacy modules, but new public APIs should still be documented in numpy style since `sphinx-autodoc-typehints`/napoleon render them for the docs site.
- Code style is enforced by `pre-commit` (ruff-check/format, biome-format, pyproject-fmt, whitespace/merge-conflict hooks) — run `pre-commit install` once locally.
- Tests live under `tests/`, use `pytest` with `--import-mode=importlib`; shared fixtures (e.g. a small synthetic `AnnData`) are defined in `conftest.py` at the repo root.
- Coverage is measured over the `interscale` package only (`[tool.coverage] run.source = ["interscale"]`), excluding `test_*.py` files.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

InterScale is a Python package for multi-scale cell interaction analysis in spatial transcriptomics data. It combines a local, graph-based component (cell-neighborhood scale) with a global, transformer-based component (whole-sample scale) into a single trainable model. It is built on top of `geome`/PyTorch Geometric, AnnData (with `anndata-ooc` for out-of-core stores), scanpy/squidpy, and `lightning`/`pytorch_lightning` for training. `scvi-tools` is used only for `scvi.nn.Encoder` in the `SCVI` local module; data handling does not go through it.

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

`geome` and `anndata-ooc` come from sibling checkouts (`../geome` on its `feat/graph-dataset` branch, `../anndata-ooc`), see "Sibling packages" below.

Training entrypoints are run as scripts, not via a CLI command:

```bash
python -m interscale.preprocess --cfg <cfg.yaml> --set dataset.graph_store_dir=<dir>   # optional: write the graph stores once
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
- `Model(train_dataset, cfg)` takes an `interscale.data.GraphDataset` (normally `build_graph_datasets(adata, cfg)[0]`) and reads only metadata from it: `n_input = dataset.num_node_features`, `n_output` = `dataset.num_classes` (classification) or `n_input` (regression), `class_names = dataset.class_names`, and `WeightedCE` weights from `dataset.label_counts(prediction_level)`. It keeps no reference to the data. There is no `_setup_anndata` and no `AnnDataManager`.
- `get_model_output(adata)` still works on an in-memory AnnData: `BaseModel._prepare_output` checks the genes against `var_names`, renumbers `obs_names` and rebuilds the graphs with `prepare_a2d_dataset`.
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

- `load_graph_datasets(cfg)` — what `main.py`/`main_sweep.py` call (via `main.build_run`): `[train, val(, test)]`. A graph is the cells of one value of `[cfg.dataset.split_key, cfg.dataset.sample_key]`. `sample_key` is one `obs` column: a one-element list is unwrapped with a `FutureWarning` (`config._validate_sample_key`, also run after sweep overrides), a longer one raises. A sample with cells in two splits gives two graphs, each built on its own cells (InterScale's long-standing behaviour).
  - Without `cfg.dataset.graph_store_dir`: `build_graph_datasets(load_training_adata(cfg), cfg)` — the AnnData in memory, neighbours computed per graph into `obsp`.
  - With it: `ensure_graph_stores(cfg)` writes the store `graphs.zarr` under `graph_store_path(dir, cfg)` (a directory named by `graph_store_fingerprint(cfg)`; bump `STORE_VERSION` when graph construction changes) unless they exist, then `open_graph_stores` reads them. Only segmentation noise (dense N×N adjacency) still loads the AnnData into memory.
- `python -m interscale.preprocess` (`src/interscale/preprocess.py`) runs `ensure_graph_stores` ahead of training with `main.py`'s config arguments, so writing the stores can be its own pipeline step; training with the same config only reuses them.
- `write_graph_stores` calls `anndata_ooc.write_ordered(by=[split_key, key], obsp={"spatial_connectivities": neighbors(...)})`, which orders the rows so every graph is one contiguous run and writes the graph's neighbours per graph. Stores are sharded by default (`write_ordered`'s `shard_rows=65536`; `dataset.graph_store_shard_rows` overrides it): on Lustre far fewer files, and vannan25's store wrote in ~70–100 s against ~200 s unsharded. `write_ordered` runs under `anndata.settings.override(allow_write_nullable_strings=True)`, because sources written by recent anndata read their `obs_names` back as nullable strings.
- Neighbours: `data/_neighbors.py` — `spatial_graph(adata, **cfg.dataset.spatial_neigbors_kwargs)` uses squidpy's `spatial_neighbors_delaunay`/`_radius`/`_knn` (the generic `sq.gr.spatial_neighbors` is deprecated and removed in squidpy 1.9), picking the mode it did: Delaunay if `delaunay`, else radius if `radius` is set (every config sets one; `n_neighs` is then ignored), else kNN. `neighbors(**kwargs)` wraps it as the per-graph `obsp` function. The graphs are identical to the deprecated call's.
- `GraphDataModule` (`data/_datamodule.py`, `.from_cfg(datasets, cfg)`; `interscale.geome_dataloader.GraphAnnDataModule` is a deprecated alias) is geome's data module with `Mask` as its `item_transform`: masks are drawn per item from `(seed, epoch, idx)` (train) or `(seed, idx)` (val/test, masked only for node-level learning), on a shallow copy, so stored graphs are never mutated and draws do not depend on `num_workers`.

### Sibling packages: `geome` and `anndata-ooc`

Both are `[tool.uv] sources` paths to sibling checkouts, not PyPI releases: `../geome` must be on its `feat/graph-dataset` branch, `../anndata-ooc` on `main`.

**`geome`** — `GraphDataset(source, by=, x=, y=, extra=, split=, split_key=, edges="spatial_connectivities")`: one PyG graph per value of the `by` columns of `obs` (graphs are numbered by the `by` categories). `source` is an AnnData in memory or a zarr store in which every graph is one contiguous run of rows (else it raises and points to `write_ordered`). Fields are `anndata.acc` references (`A.X`, `A.layers["k"]`, `A.obsm["k"]`) or their dotted strings (`"layers.k"`); `y` may also be a bare `obs` column name. From a store, `__getitems__` (what DataLoaders call per batch) reads each array once for the whole batch — the graphs' row ranges merged where they touch, as one zarr selection, all arrays awaited together (`geome/_zarr.py`, zarr internals, hence `zarr>=3.4,<3.5`) — through the zarrs codec pipeline, which `GraphDataset` sets on the arrays it opens (no global zarr setting). On vannan25 (A100) that is 10.8 s/epoch from a sharded store against 9.3 s in memory; reading graph by graph was 14.2 s, and zarr's default codecs on a sharded store 15 s. `GraphDataModule(train=, val=, test=, predict=, batch_size=, item_transform=, seed=)` shuffles train by `(seed, epoch)` and applies `item_transform(data, *, idx, epoch, split)`; the epoch arrives through `loader.sampler.set_epoch`, which Lightning calls every epoch. With `num_workers=0` (the default; it measured faster than worker processes, which are re-forked every epoch) batches load on a prefetch thread (`geome._prefetch.Prefetch`).

**`anndata-ooc`** (import `anndata_ooc`, scverse cookiecutter layout) — only writing: `write_ordered(source, out, by=, matrices=, obs=, obsm=, obsp={name: fn(part) -> sparse}, row_filter=, shard_rows=65536)` rewrites an AnnData, `.h5ad` or `.zarr` in one pass, never loading matrices from a path, to an ordinary zarr AnnData with each part contiguous and `obs["source_row"]`; `read_matrices_lazy(path)` opens one with obs/var/uns/obsm in memory and X/layers/obsp lazy (for scanpy and plotting, not training).

`tests/test_graphs_match_ann2data.py` checks geome's graphs from a store equal those of the old `prepare_geome_dataset` path.

### Legacy path: `tl.geome_utils`

`interscale.tl.geome_utils.prepare_geome_dataset` / `prepare_a2d_dataset` are the old Ann2Data path (geome's `Ann2DataBasic` with `ToCategoryIterator`, `AddEdgeIndex` per graph, `SaveOneHotEncodeLabels`), kept as the reference the tests compare against; training does not use it.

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

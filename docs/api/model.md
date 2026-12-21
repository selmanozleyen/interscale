# Model

InterScale is a model descigned for spatial transcpriptomics analysis. It provides, 1) **local and global embeddings** for gene level analysis and 2) **attention matrix** for cell-to-cell analysis.

![InterScale concept](../_static/img/InterScale_model.png)

## Overview

InterScale is a two component model. The local model learns cell representation of a local, spatial neighborhood and the global compponent learns tissue wide interactions between these neighborhoods.

### InterScale model

This is the main model class that can be used to define, train, and evaluate the model on an anndata. InterScale's `model` uses `module` to initialize the local and global components in the model (see below).

```{eval-rst}
.. module:: interscale.model
    :no-index:
.. currentmodule:: interscale

.. autosummary::
    :nosignatures:
    :toctree: generated

    model.CombinedModel
    model.GlobalModel
    model.LocalModel
```

### Data contract

Models are built from, and trained on, :class:`torch_geometric.data.Dataset` subclasses that follow a small contract: one graph per sample/window with `x [N, G]`, `edge_index` and, for classification, a one-hot `y [N, C]`, plus `var_names`, `class_names` and `label_counts()` as metadata. Training uses geome's `GraphDataset`, from one of two sources:

Both are prepared by one [annchain](https://github.com/theislab/annchain) plan, from one AnnData to one data module (`interscale.data.preparation(cfg)`; `plan.to_yaml(path)` writes it as a chain file). Per sample key: `anndata:load`, `interscale:expressed` (cells with expression), `squidpy:spatial_neighbors_radius` (or `_knn`, `_delaunay`: each graph's neighbours, built on its own cells), `anndata:sort` (each graph one contiguous run of rows) and `geome:graph_datasets` (the key's graphs per split); then `interscale:data_module` (every key's graphs per split, in one geome data module).

- **In memory**: `load_data_module` reads `dataset.h5ad_data` and runs the plan in memory; `build_data_module` runs it on an AnnData you have. With `dataset.segmentation_robustness`, `load_training_adata` applies the noise first.
- **Graph stores**: one `<sample key>.zarr` per key, written by `write_graph_stores`, whose last step is `anndata:sort` with a `target`: the cells are streamed into the store a block of rows at a time. Set `dataset.graph_store` to a directory for a dataset to be prepared out of core: training writes the stores missing there from `dataset.h5ad_data` and reads the ones already there as they are, so delete them after changing the data or the graph settings. Without it, the dataset is prepared in memory.

```{eval-rst}
.. currentmodule:: interscale

.. autosummary::
    :nosignatures:
    :toctree: generated

    data.ModelDataset
    data.InMemoryGraphDataset
    data.ConcatGraphDataset
    data.preparation
    data.load_data_module
    data.build_data_module
    data.load_training_adata
    data.build_graph_datasets
    data.inference_graphs
    data.write_graph_stores
    data.open_graph_stores
    data.load_graph_datasets
```

### InterScale module

InterScale is built from composable local and global modules. The combined modules wire them together into a full model. The base classes (`LocalModule`, `GlobalModule`) define the interface — subclass either to implement a custom architecture and pass it to any model class.

#### Combined modules

Two combined modules are available. `DualDecoderCombinedModule` is the default and trains a separate decoder for each scale. `CombinedModule` uses a single shared (global) decoder.

```{eval-rst}
.. module:: interscale.module
    :no-index:
.. currentmodule:: interscale

.. autosummary::
    :nosignatures:
    :toctree: generated

    module.DualDecoderCombinedModule
    module.CombinedModule
```

#### Local modules

`LocalModule` is the base class. Four ready-made implementations are provided; subclass `LocalModule` to define your own.

```{eval-rst}
.. currentmodule:: interscale

.. autosummary::
    :nosignatures:
    :toctree: generated

    module.GIN
    module.GCN
    module.SCVILocalModule
    module.PrecomputedEmbeddingModule
```

#### Global modules

`GlobalModule` is the base class. The default implementation is a transformer encoder with self-attention relevance hooks; subclass `GlobalModule` to define your own.

```{eval-rst}
.. currentmodule:: interscale

.. autosummary::
    :nosignatures:
    :toctree: generated

    module.TransformerNodeEncoderHook
```



## Usage example

```
import anndata as ad
import interscale
from interscale.config import load_config
from interscale.data import build_data_module

# Load your model and training configurations
cfg = load_config(cfg_path)

# One AnnData in, one data module out: one graph per sample, split into train / val (/ test)
adata = ad.read_h5ad("your_data.h5ad")
dm = build_data_module(adata, cfg)

# The model reads its input/output sizes and class names from the training split
model = interscale.model.CombinedModel(dm.datasets["train"], cfg=cfg)

# Train the model
model.train(max_epochs=20, datamodule=dm, early_stopping=True, wandb_use=False)

# Write embeddings, predictions and attention into the AnnData
result = model.get_model_output(adata)

# Please check tutorials for more details and downstream steps
```

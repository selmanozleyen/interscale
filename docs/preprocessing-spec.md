---
orphan: true
---

# Specification: InterScale preprocessing as declared pipeline steps

Status: draft, 2026-12-01. InterScale's side (requirements 1–3 below) is implemented on `so/preprocess-store`
ahead of the vannan25 acceptance checks, and geome's (requirement 1, `d964377` on `feat/graph-dataset`); the
pipeline and anndata-virtual-steps parts are not. Until the
pipeline exists, stores for `dataset.graph_store` must be written by hand in the same layout (the
`write_graph_stores` fixture in `conftest.py` shows it).

Builds on [anndata-virtual-steps](https://github.com/selmanozleyen/anndata-virtual-steps) (avs, `main` at `df2aa5b`).
It replaces the store writing that `python -m interscale.preprocess` did (removed on `so/preprocess-store`) with
steps of a Nextflow pipeline. Read
the avs README first, because this spec uses its terms:

- **base**: an immutable AnnData.
- **output store**: the base's obs/var plus only the fields a step wrote.
- **`reindexes`**: a step that changes the obs index, so its result is a new base.
- **`meta.fields`**: the field list each channel carries, used to check reads before anything is submitted.

## Goal

Turn the source AnnData into what InterScale training reads, as pipeline steps that each declare their AnnData reads
and writes. InterScale stops writing stores itself:

- it no longer computes neighbours in a preprocessing step;
- it no longer fingerprints configs to decide whether a store must be rebuilt.

Nextflow's `-resume` caching replaces the fingerprint, and a squidpy module replaces the neighbour code.

The graphs that training sees must stay **identical** to those of `build_graph_datasets` in memory, and to those
of the stores InterScale used to write.

## What `interscale.preprocess` did, and where each part goes

| before (`data/_build.py` at `33956ae`) | becomes |
| --- | --- |
| `remove_zero_expression_cells` (drop cells whose `X` row sums to 0) | `row_filter="nonzero"` of the order step |
| `write_ordered(by=[split_key, key])`: rows ordered so every graph is one contiguous run | **`ORDER`**, a `reindexes: obs` step whose script lives in the pipeline |
| `obsp={EDGES: neighbors(...)}`: neighbours per graph, inside `write_ordered` | **`SQUIDPY_SPATIAL_NEIGHBORS_RADIUS`** with `library_key` = a per-graph column (see below) |
| one store per `sample_key` entry | one pipeline branch per sample key |
| `graph_store_fingerprint`, `STORE_VERSION`, `graph_store_path`, "Reusing graph stores" | Nextflow `-resume` |
| `graph_store_shard_rows` | the order step's sharding |
| `matrices=[x]`, `obs=[label]`, `obsm=[spatial, embeddings]` (only what training needs) | every field is carried except `obsp`, which the order step refuses (avs's reindex semantics) |
| segmentation noise (`load_training_adata`, in memory) | **not covered**; it stays on the in-memory path (see "Not covered") |

### Neighbours per graph are one squidpy call

A graph is the cells of one `[split_key, sample_key]` value. InterScale used to loop over the graphs
(`_graph_neighbors`, now replaced by `add_graphs`) and call squidpy once per graph. It gives the same matrix as one call with `library_key` set to a column that names
each graph:

```python
adata.obs["graph"] = (adata.obs[split_key].astype(str) + "/" + adata.obs[sample_key].astype(str)).astype("category")
sq.gr.spatial_neighbors_radius(adata, library_key="graph", radius=r)
```

Checked on 3,000 cells: 8 graphs, with samples split across train and val, using squidpy 1.8.4. The radius and kNN
modes both gave the same nnz as the per-graph loop and a maximum difference of 0. So the order step writes
`obs.graph`, and the neighbour step is avs's existing `squidpy/spatial_neighbors_radius` module.

`spatial_neigbors_kwargs.library_key` stays ignored, as it is today (`_neighbors_kwargs` drops it).

## The pipeline

Per sample key `k` (InterScale configs have one; several keys give several branches):

```
source (.h5ad | .zarr | VIRTUAL_CONCAT refs)                     base, immutable
  └─ ORDER                       by=[split_key, k], row_filter=nonzero, out=obs.graph
       reindexes obs                                              -> new base: ordered.zarr (sharded)
     └─ SQUIDPY_SPATIAL_NEIGHBORS_RADIUS   spatial_key=spatial, library_key=graph, radius=r, key_added=spatial
          output store: obsp.spatial_connectivities, obsp.spatial_distances, uns.spatial_neighbors
        └─ VIRTUAL_COMPOSE                                        -> graphs.json (kerchunk refs, nothing copied)
           └─ INTERSCALE_TRAIN   (reads only; checked before submission)
```

The order comes **before** the neighbours, for two reasons:

- The neighbour step then never needs a reindex, so its output store holds only the `obsp` matrices (small) and
  nothing is copied after it.
- Computed on the ordered base, the matrix is block-diagonal in graph order. That is the layout geome reads edges
  from: each graph's rows are one run of `indptr`.

The order step therefore never sees an `obsp` and does not support one: a base that has one makes the script fail
before it writes anything, naming the keys. Reordering it would mean remapping every column index through the inverse permutation, which
nothing in this chain needs.

## Modules

Declarations in avs's `meta.yml` format, under `modules/<tool>/<name>/meta.yml`.

### `order` (new, pipeline-local)

```yaml
name: order
description: >
  Rows ordered so every value of `by` is one contiguous run, out of core, sharded; every field carried. Refuses a
  base with obsp (run neighbour steps after it). Optionally drops cells with no expression. Names each part in `out`.
anndata:
  reindexes: obs
  params: [by, row_filter, out]
  reads:
    "obs.${by[]}": {}            # one read per column of `by` (needs list params, see avs requirements)
    X: {when: row_filter}        # row_filter: nonzero | null
  writes:
    obs.source_row: {}           # each row's position in the base, to map results back to it
    "${out}": {}                 # e.g. obs.graph: "<split>/<sample>", categorical, in store order
```

Its script, `modules/order/run.py`, lives in the pipeline like `virtual_compose.py` and `virtual_concat.py`; there is
no package behind it. It computes the permutation in memory from `obs` (filter, then a stable sort by the `by`
categories, as `write_ordered` orders today) and writes the base in that order. There are two implementations, and
the benchmark below picks one:

- **anndata alone.** `ad.experimental.read_lazy(base)[perm]` reorders `X`, `layers` and `obsm` as dask arrays. `write_zarr` refuses the lazy `obs`/`var` (anndata 0.13.4: "Writing AnnData objects with a
  Dataset2D not supported yet"), so the script rebuilds `ad.AnnData(X=..., obs=obs.to_memory(), var=..., obsm=...)`
  from the lazy arrays and writes that with `auto_shard_zarr_v3`. Checked on 5,000 cells with sparse `X`: equal to
  `a[perm]` for `X` and `obs`, and `X` stays sparse. About 20 lines. Untested at
  scale: indexing by a permutation can make every output chunk gather from many input chunks.
- **`write_ordered`'s code, moved in.** It streams row blocks, so its memory is bounded, and it wrote vannan25's
  store in 70–100 s, and is the likely winner. It needs every field carried except `obsp` (`var`, `varm`, `varp`
  and `uns` copied as they are) and the nullable-strings setting moved inside, and it loses `obsp=fn`.

The script also checks that the result's fields equal the view's fields plus the declared writes, the same check as
`fields._writes`. avs's other `reindexes` modules (e.g. `scanpy/filter_cells`) keep its in-memory `write_base`.

### `squidpy/spatial_neighbors_radius` (exists in avs)

Used as is, with these params:

| param | value |
| --- | --- |
| `spatial_key` | `spatial` |
| `library_key` | `graph` |
| `radius` | `cfg.dataset.spatial_neigbors_kwargs.radius` |
| `key_added` | `spatial` |

It reads `obsm.spatial` and `obs.graph`: two floats and one categorical per cell, so `run_step.py`'s `to_memory()`
of the reads is fine even for vannan25. It writes `obsp.spatial_connectivities`, which is the name
training already uses (`EDGES`).

Every InterScale config sets `radius`. kNN and Delaunay modules (`spatial_graph`'s other modes) get declarations
only when a config needs them. avs had a kNN module up to `1b0db8c`.

### `interscale/train` (new, a consumer)

Training writes no AnnData fields, but declaring what it reads lets Nextflow refuse a miswired pipeline before it
submits anything, for example training on a base whose neighbour step did not run:

```yaml
name: interscale_train
description: InterScale training (main.py) on one graph store per sample key. Writes checkpoints, no AnnData fields.
anndata:
  params: [x, split_key, sample_key, label, embeddings, edges]
  reads:
    "${x}": {}                   # X or layers.<layer_key>
    "obs.${split_key}": {}
    "obs.${sample_key}": {}
    "obs.${label}": {}           # classification only; null for regression
    "${embeddings}": {}          # obsm.<latent_obsm_key> with Precomputed; else null
    "${edges}": {}               # obsp.spatial_connectivities
  writes: {}
```

## Requirements by repository

### anndata-ooc

Retired. Ordering is the pipeline's `order` step, and `read_matrices_lazy` is close to anndata's own `read_lazy`.
Nothing else uses it once InterScale's store-writing code is gone. geome only mentions `write_ordered` in docstrings
and in the "not ordered by" error, which should describe the layout (each graph one contiguous run of rows)
instead of naming the function.

### anndata-virtual-steps

1. **List-valued params** in templates: `"obs.${by[]}"` expands to one entry per element, in both `fields.py`
   `_sub`/`_resolve` and `nf/fields.nf` `resolve`/`entries`. If this is not wanted, the fallback is two scalar
   params, `split_key` and `sample_key`, in the `order` module.
2. **Modules that bring their own script.** `STEP` and `REINDEX` run `run_step.py MODULE ...`; a module directory
   may hold its own `run.py` instead, called with the same arguments. `check_declarations.py` covers it with a
   case that runs the script on a small store.
3. **Sharded output stores.** `write_output` writes with `anndata.settings.zarr_write_format = 3` and
   `auto_shard_zarr_v3 = True`, matching today's stores: geome reads the edge arrays as runs, and sharded stores
   wrote in 70–100 s against about 200 s unsharded on Lustre, with far fewer files.
4. The `order` module, the `interscale/train` declaration, and a chain in `nf/main.nf`:
   `ORDER → SPATIAL_NEIGHBORS_RADIUS → VIRTUAL_COMPOSE → (train)`. Add a miswired variant that trains
   without the neighbour step and must stop naming `obsp.spatial_connectivities`.

### geome (`feat/graph-dataset`)

1. Done: `GraphDataset(source=...)` takes a `zarr.Group` or any zarr store, so avs's `open_refs(path)` (a
   read-only `FsspecStore`) can be passed directly. Tested with an `FsspecStore` over a local store, batched
   reads included. Graphs carry `row` (positions in `source`); an `obs.source_row` column is not special.
2. The zarrs codec pipeline on an `FsspecStore` over kerchunk refs is **untested** (a plain local `FsspecStore`
   works). If zarrs refuses the store,
   geome falls back to zarr's default pipeline for it and says so once. The benchmark below decides whether that
   is acceptable.

### InterScale

1. Config: `dataset.graph_store`, a directory with one `<sample key>.zarr` per key (a composed `.json` once geome
   opens one). It replaces `dataset.graph_store_dir` and `dataset.graph_store_shard_rows`. With it set,
   `load_graph_datasets` calls `open_graph_stores` and does nothing else. Without it, InterScale prepares
   `h5ad_data` in memory (`load_training_adata`, then `add_graphs`: one squidpy call per key with a per-graph
   `library_key`, the pipeline's neighbour step), which tests, small data and segmentation noise use.
2. Removed: `preprocess.py`, `ensure_graph_stores`, `write_graph_stores`, `graph_store_fingerprint`,
   `graph_store_path`, `STORE_VERSION`, `_neighbors.neighbors`, and the `anndata-ooc` dependency and uv source.
   `spatial_graph` stays for the in-memory path. Tests build stores with the `write_graph_stores` fixture, the
   pipeline's layout made in memory.
3. Kept: `EDGES = "spatial_connectivities"` and `GraphDataset(by=[split_key, key])`: each store is ordered by
   exactly those columns, so geome's contiguity check still holds.

InterScale ships no Nextflow code. The `interscale/train` declaration lives with the other modules in the pipeline
project.

## Acceptance checks

1. **Same graphs.** A test in InterScale builds a small AnnData that has a sample spanning two splits. It runs the
   module scripts in sequence (`order/run.py`, `run_step.py squidpy/spatial_neighbors_radius`,
   `virtual_compose.py`) and checks that the `[train, val, test]` datasets from the composed store equal
   `build_graph_datasets` in memory, graph by graph. That means the same `x`, `y` and `edge_index`, with graphs
   matched by `(split, sample)`. It is the same shape of test as `tests/test_graph_store.py::test_graphs_match_ann2data`.
2. **Same training on vannan25 (A100, 3 epochs).** Val MSE 0.8656 and test r 0.0209, as in every run so far.
   Steady-state time per epoch from the composed refs should be at most about 11.5 s, against 10.8 s from today's
   sharded store and 9.3 s in memory.
3. **Preprocessing time and memory on vannan25.** Run both `order` implementations and report wall time and
   peak RSS against today's `write_ordered` (70–100 s, sharded, including neighbours). Keep the anndata-only one
   if it is close; otherwise move `write_ordered`'s code in. Report every step's wall time from the Nextflow
   trace.
4. **Miswired chains fail before submission.** Training without the neighbour step should fail naming
   `obsp.spatial_connectivities`. Training on outputs written for another base should fail on the base hash.
5. **`check_declarations.py` passes** with the new modules, including the reads each module must not need: for
   example, `order` without `row_filter` does not need `X`.

## Not covered

- **Segmentation noise** (`dataset.segmentation_robustness`). It changes cells, it is random, and it needs a whole
  sample's graph before the noise and a per-graph graph after. As a step it would be a `reindexes: obs` module
  reading `X`, `obsm.spatial` and a neighbour graph, with `seed` as a param. The neighbour graph it reads would then
  be carried into its new base and be wrong there. Robustness sweeps keep the in-memory path until that has an
  answer.
- **Publishing.** Composed refs are valid only while the base and `work/` exist (avs README). A run that must
  outlive `work/` materialises the composed store once, chunk-wise. That step is not part of this spec.
- **The `wrap_datasets` / `dataset_key` / `graph_keys` API and the geome deprecations** from the design note
  (`docs/lazy-transforms.md` on `so/lazy-transforms-ae6a06`). This spec keeps `GraphDataset(by=, split=)`.

## Open questions

- Does geome's batched read stay fast through kerchunk refs over a sharded base? Each reference is a byte range of
  a shard file, and zarr's sharding codec issues range reads through fsspec's reference filesystem. Acceptance
  check 2 answers this. If it is too slow, the fallback is for geome to open the base and the neighbour output
  store directly, as two zarr groups, instead of the composed refs.

## Order of work

1. The `order` step, both implementations, plus acceptance check 3 on vannan25 to pick one.
2. avs requirements 1–4, plus `check_declarations.py`.
3. geome requirement 1 (done).
4. Acceptance check 1, local.
5. Acceptance checks 2–3, vannan25 on the cluster.
6. InterScale requirements 1–3 (done, ahead of steps 1–5).

"""Partitions of an AnnData's rows, and reading them part by part without loading the matrices."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import zarr
from anndata import AnnData
from anndata.io import read_elem
from zarr.core.sync import sync

from interscale.ooc._fields import Field, as_acc, to_path
from interscale.ooc._zarr import gather, read_runs, runs

FORMAT_VERSION = 1
SPLITS = ("train", "val", "test")
UNS_KEY = "partition"


def _obs(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    obs = data.obs
    return obs.to_memory() if hasattr(obs, "to_memory") else obs  # anndata's read_lazy: xarray-backed obs


def _keys(by: str | Sequence[str]) -> list[str]:
    keys = [by] if isinstance(by, str) else list(by)
    if not keys or not all(isinstance(k, str) for k in keys):
        raise TypeError(f"by takes an obs column name or a list of them, got {by!r}.")
    return keys


def _find_parts(obs: pd.DataFrame, by: list[str], split_key: str | None, keep: np.ndarray | None = None):
    """``(split, key values, ascending rows)`` per non-empty part, ordered by split, then by the ``by`` categories."""
    missing = [k for k in [*by, *([split_key] if split_key else [])] if k not in obs.columns]
    if missing:
        raise KeyError(f"obs has no column {missing[0]!r}.")
    columns = [obs[k].astype("category") for k in by]
    codes = np.stack([c.cat.codes.to_numpy().astype(np.int64) for c in columns])
    valid = (codes >= 0).all(axis=0)
    combined = np.ravel_multi_index(tuple(np.where(valid, codes, 0)), [len(c.cat.categories) for c in columns])
    keep = valid if keep is None else valid & np.asarray(keep, bool)
    if split_key:
        splits = obs[split_key].astype(str).to_numpy()
        unknown = sorted(set(np.unique(splits[keep])) - set(SPLITS))
        if unknown:
            raise ValueError(f"obs[{split_key!r}] may hold only {SPLITS}; found {unknown}.")
    for split in SPLITS if split_key else (None,):
        rows = np.flatnonzero(keep & (splits == split)) if split_key else np.flatnonzero(keep)
        rows = rows[np.argsort(combined[rows], kind="stable")]
        for part in np.split(rows, np.flatnonzero(np.diff(combined[rows])) + 1):
            if len(part):
                values = tuple(str(c.cat.categories[codes[k, part[0]]]) for k, c in enumerate(columns))
                yield split, values, np.sort(part)


@dataclass
class Layout:
    """How a :class:`Partition`'s parts lie in its source, and whether reading them is out of core and fast."""

    backing: str
    """``"zarr"`` (read directly), ``"in memory"``, ``"backed"`` (``.h5ad``) or ``"lazy (dask)"``."""
    n_parts: int
    contiguous: bool
    """Whether every part is one contiguous block of rows, as :func:`write_ordered` writes them."""
    max_runs: int
    """The most row runs any part is split into (1 when contiguous)."""
    warnings: list[str] = field(default_factory=list)
    """Why reading parts from this source would be slow or not out of core; empty if it is fine."""


class Partition:
    """The rows of an AnnData split into disjoint parts, read part by part.

    A part is the cells of one value of ``by`` (one combination, for several columns) within one split of
    ``split_key``; parts are numbered ``0..n-1`` in the order of :attr:`parts`.

    Parameters
    ----------
    source
        A ``.zarr`` path, an ``.h5ad`` path, or an AnnData object (in memory, backed, or anndata's lazy).
        A ``.zarr`` path is read directly, each array once per :meth:`read`; a store written by
        :func:`write_ordered` also carries its parts, so ``by`` is not needed, and every part is one
        slice. Anything else is partitioned by ``by`` and sliced.
    by
        ``obs`` column, or list of columns, whose values define the parts.
    split_key
        Optional ``obs`` column holding ``"train"``, ``"val"`` or ``"test"`` per cell.

    Warns when reading would not be out of core or would be slow; :attr:`layout` says why.
    """

    def __init__(
        self,
        source: AnnData | str | os.PathLike,
        *,
        by: str | Sequence[str] | None = None,
        split_key: str | None = None,
    ):
        by = None if by is None else _keys(by)
        self.adata = self.store = None
        stored = None
        if isinstance(source, AnnData):  # never trust uns of an object: a subset keeps its parent's
            self.adata = source
        elif Path(source).suffix == ".zarr":
            self.store = zarr.open_group(source, mode="r")
            if "uns" in self.store and UNS_KEY in self.store["uns"]:
                stored = read_elem(self.store["uns"][UNS_KEY])
        else:
            import anndata as ad

            self.adata = ad.read_h5ad(source, backed="r")
            stored = self.adata.uns.get(UNS_KEY)
        if self.store is not None:
            self.obs = read_elem(self.store["obs"])
            self.var_names = pd.Index(read_elem(self.store["var"]).index.astype(str))
        else:
            self.obs, self.var_names = _obs(self.adata), pd.Index(self.adata.var_names.astype(str))

        self._ptr = self._rows = None
        if stored is not None:
            if int(stored["format_version"]) != FORMAT_VERSION:
                raise ValueError(f"partition format {stored['format_version']}, expected {FORMAT_VERSION}.")
            self.by, self.split_key = [str(k) for k in stored["by"]], str(stored["split_key"]) or None
            if (by is not None and by != self.by) or (split_key is not None and split_key != self.split_key):
                raise ValueError(
                    f"{source} is ordered by {self.by} (split_key={self.split_key!r}); it cannot be read "
                    f"as by={by}, split_key={split_key!r}. Write it again with write_ordered for that."
                )
            self._ptr = np.asarray(stored["ptr"], dtype=np.int64)
            if self._ptr[-1] != len(self.obs):
                raise ValueError(f"the stored parts cover {self._ptr[-1]} rows, but obs has {len(self.obs)}.")
            parts = pd.DataFrame(stored["parts"]).reset_index(drop=True)
        else:
            if by is None:
                raise ValueError("pass `by` (and `split_key`): only a store written by write_ordered knows its parts.")
            self.by, self.split_key = by, split_key
            found = list(_find_parts(self.obs, by, split_key))
            self._rows = [rows for *_, rows in found]
            parts = pd.DataFrame([values for _, values, _ in found], columns=by)
            parts["split"] = [s for s, _, _ in found]
            parts["size"] = [len(r) for r in self._rows]
        if self.split_key is None:
            parts["split"] = None
        self.parts = parts
        self._cache = {}
        self.layout = self._layout()
        for message in self.layout.warnings:
            warnings.warn(message, UserWarning, stacklevel=2)

    def __len__(self) -> int:
        return len(self.parts)

    def __repr__(self) -> str:
        split = "" if self.split_key is None else f", split by {self.split_key!r}"
        return (
            f"Partition of {len(self.obs)} rows into {len(self)} parts by {self.by}{split}\n"
            f"    {self.layout.backing}, {'contiguous' if self.layout.contiguous else 'scattered'} parts"
        )

    def rows(self, part: int) -> np.ndarray:
        """Ascending row positions of ``part`` in the source."""
        if self._rows is not None:
            return self._rows[part]
        return np.arange(self._ptr[part], self._ptr[part + 1])

    def has(self, key: Field) -> bool:
        """Whether the source holds the matrix ``key``."""
        path = to_path(key)
        if self.store is not None:
            return path in self.store
        try:
            as_acc(path).get(self.adata)
        except (KeyError, AttributeError):
            return False
        return True

    def read(self, keys: Sequence[Field], parts: Sequence[int]) -> dict[str, list]:
        """For each key, one block per part in ``parts``: numpy, or scipy CSR for sparse matrices.

        Keys are fields (``"X"``, ``"layers/<k>"``, ``A.obsm["<k>"]``, ...); the result is keyed by their
        ``/`` paths. An ``obsp`` key gives the part's square block with part-local indices: edges leaving
        the part are dropped. From a zarr store every array is read once for all ``parts``, as slices.
        """
        paths = list(dict.fromkeys(to_path(k) for k in keys))
        rows = [self.rows(int(p)) for p in parts]
        if self.store is None:
            return {path: [self._take(path, r) for r in rows] for path in paths}

        spans = [(int(c[0]), int(c[-1]) + 1) for r in rows for c in np.split(r, np.flatnonzero(np.diff(r) != 1) + 1)]
        merged = runs(np.asarray([a for a, _ in spans]), np.asarray([b for _, b in spans])) if spans else []
        every = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        bounds = np.cumsum([len(r) for r in rows])[:-1]
        coroutines, plan = [], []
        for path in paths:
            elem = self._zarr(path)
            plan.append((path, elem, len(coroutines)))
            if isinstance(elem, zarr.Array):
                coroutines.append(read_runs(elem, merged, 0))
            else:
                nnz = [(int(elem.indptr[a]), int(elem.indptr[b])) for a, b in merged]
                coroutines += [read_runs(elem.data, nnz, 0), read_runs(elem.indices, nnz, 0)]
        results = sync(gather(coroutines))
        out = {}
        for path, elem, i in plan:
            if isinstance(elem, zarr.Array):
                out[path] = np.split(results[i], bounds)
                continue
            data, indices = results[i], results[i + 1]
            counts = np.split(elem.indptr[every + 1] - elem.indptr[every], bounds)
            blocks, offset = [], 0
            for r, c in zip(rows, counts, strict=True):
                ptr = np.r_[0, np.cumsum(c)]
                block = sp.csr_matrix(
                    (data[offset : offset + ptr[-1]], indices[offset : offset + ptr[-1]], ptr),
                    shape=(len(r), elem.width),
                )
                blocks.append(_local(block, r) if path.startswith("obsp/") else block)
                offset += ptr[-1]
            out[path] = blocks
        return out

    def _zarr(self, path: str):
        if path not in self._cache:
            if path not in self.store:
                raise KeyError(f"the store has no {path!r}.")
            elem = self.store[path]
            self._cache[path] = _ZarrCSR(elem) if elem.attrs.get("encoding-type") == "csr_matrix" else elem
        return self._cache[path]

    def _take(self, path: str, rows: np.ndarray):
        elem = as_acc(path).get(self.adata)
        contiguous = rows[-1] - rows[0] + 1 == len(rows)
        block = elem[int(rows[0]) : int(rows[-1]) + 1] if contiguous else elem[rows]
        block = block.compute() if hasattr(block, "compute") else block  # lazy (dask)
        if path.startswith("obsp/"):
            return _local(sp.csr_matrix(block), rows)
        return block.tocsr() if sp.issparse(block) else np.asarray(block)

    def _layout(self) -> Layout:
        if self.store is not None:
            backing = "zarr"
        elif self.adata.isbacked:
            backing = "backed"
        else:
            lazy = any(hasattr(m, "compute") for m in [self.adata.X, *self.adata.layers.values()] if m is not None)
            backing = "lazy (dask)" if lazy else "in memory"
        per_part = (
            [1] * len(self.parts) if self._rows is None else [int((np.diff(r) != 1).sum()) + 1 for r in self._rows]
        )
        max_runs = max(per_part, default=1)
        notes = []
        if max_runs > 1 and backing != "in memory":
            notes.append(
                f"Parts are not contiguous (up to {max_runs} row runs per part), so every part is a scattered "
                "read. Write the data once with write_ordered(...) for fast out-of-core reads."
            )
        if backing == "backed":
            notes.append(
                "Backed mode keeps only X on disk; anndata loads layers and obsp into memory, so reading them "
                "is not out of core. Write a .zarr with write_ordered(...) and pass its path instead."
            )
        if backing == "lazy (dask)":
            notes.append(
                "Every slice of a lazy AnnData goes through dask (about 10x slower). Pass the .zarr path "
                "instead, which is read directly."
            )
        return Layout(backing, len(self.parts), max_runs == 1, max_runs, notes)


def _local(block: sp.csr_matrix, rows: np.ndarray) -> sp.csr_matrix:
    """The columns of ``block`` that are in ``rows``, renumbered to positions in ``rows``; entry order kept."""
    pos = np.minimum(np.searchsorted(rows, block.indices), len(rows) - 1)
    inside = rows[pos] == block.indices
    row_ids = np.repeat(np.arange(block.shape[0]), np.diff(block.indptr))
    indptr = np.r_[0, np.cumsum(np.bincount(row_ids[inside], minlength=block.shape[0]))]
    return sp.csr_matrix((block.data[inside], pos[inside], indptr), shape=(block.shape[0], len(rows)))


class _ZarrCSR:
    """A zarr CSR matrix: ``indptr`` held in memory, ``data``/``indices`` read as slice runs."""

    def __init__(self, group: zarr.Group):
        self.data, self.indices = group["data"], group["indices"]
        self.indptr = group["indptr"][:]
        self.width = int(group.attrs["shape"][1])


def read_matrices_lazy(path: str | os.PathLike) -> AnnData:
    """Open a ``.zarr`` AnnData with only the matrices lazy.

    ``obs``, ``var``, ``uns`` and ``obsm`` are read into memory -- pandas, dicts and numpy, as
    ``ad.read_zarr`` gives them -- so scanpy and plotting work on them as usual. ``X``, ``layers`` and
    ``obsp`` are lazy dask arrays (:func:`anndata.experimental.read_lazy`). For training, pass the path
    to :class:`Partition`, which reads the arrays directly instead of through dask.
    """
    from anndata.experimental import read_lazy

    group = zarr.open_group(path, mode="r")
    lazy = read_lazy(group)
    return AnnData(
        X=lazy.X,
        obs=read_elem(group["obs"]),
        var=read_elem(group["var"]),
        uns=read_elem(group["uns"]) if "uns" in group else {},
        obsm={key: read_elem(group["obsm"][key]) for key in group.get("obsm", {})},
        layers={key: lazy.layers[key] for key in lazy.layers},
        obsp={key: lazy.obsp[key] for key in lazy.obsp},
    )

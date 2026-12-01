"""Rewrite an AnnData so that every part of a :class:`~interscale.ooc.Partition` is one contiguous block."""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import zarr
from anndata import AnnData
from anndata.io import read_elem, sparse_dataset, write_elem

from interscale.ooc._fields import Field, as_acc, obs_column, to_path
from interscale.ooc._partition import FORMAT_VERSION, UNS_KEY, _find_parts, _keys
from interscale.ooc._zarr import Appender


class _Source:
    """Row access to an AnnData object, or to an ``.h5ad``/``.zarr`` file without loading its matrices."""

    def __init__(self, source: AnnData | str | os.PathLike):
        if isinstance(source, AnnData):
            self.adata, self.group = source, None
            self.obs, self.var = source.obs, source.var
        else:
            path = str(source)
            self.adata = None
            self.group = zarr.open_group(path, mode="r") if path.endswith(".zarr") else h5py.File(path, "r")
            self.obs, self.var = read_elem(self.group["obs"]), read_elem(self.group["var"])

    def element(self, path: str):
        if self.adata is not None:
            return as_acc(path).get(self.adata)
        if path not in self.group:
            raise KeyError(f"the source has no {path!r}.")
        elem = self.group[path]
        return sparse_dataset(elem) if elem.attrs.get("encoding-type") in ("csr_matrix", "csc_matrix") else elem

    @staticmethod
    def is_sparse(elem) -> bool:
        return sp.issparse(elem) or type(elem).__name__ in ("_CSRDataset", "_CSCDataset")

    @staticmethod
    def rows(elem, rows: np.ndarray):
        """``elem[rows]`` as scipy CSR or numpy; ascending ``rows``, read as slices where they are contiguous."""
        breaks = np.flatnonzero(np.diff(rows) != 1) + 1
        if len(breaks) < max(1, len(rows) // 64):  # mostly contiguous: one slice per run
            pieces = [elem[int(r[0]) : int(r[-1]) + 1] for r in np.split(rows, breaks)]
            stack = sp.vstack if sp.issparse(pieces[0]) else np.concatenate
            out = pieces[0] if len(pieces) == 1 else stack(pieces)
        elif isinstance(elem, zarr.Array):
            out = elem.get_orthogonal_selection((rows, slice(None)))
        else:
            out = elem[rows]
        return out.tocsr() if sp.issparse(out) else np.asarray(out)

    def nonzero_rows(self, chunk: int = 65536) -> np.ndarray:
        """Rows whose ``X`` sums to non-zero, read ``chunk`` rows at a time."""
        x, n = self.element("X"), len(self.obs)
        return np.concatenate([np.asarray(x[a : a + chunk].sum(axis=1)).ravel() != 0 for a in range(0, n, chunk)])


class _CSRWriter:
    """A CSR matrix written row block by row block, in whole chunks, with AnnData's encoding."""

    def __init__(self, group: zarr.Group, name: str, shape: tuple[int, int], dtype, chunk: int):
        self.group = group.create_group(name)
        self.group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": list(shape)})
        # scipy needs indices and indptr of one dtype, and nnz is unknown up front
        self.data = Appender(self.group.create_array("data", shape=(0,), chunks=(chunk,), dtype=dtype))
        self.indices = Appender(self.group.create_array("indices", shape=(0,), chunks=(chunk,), dtype=np.int64))
        self.indptr, self.dtype = [np.zeros(1, np.int64)], dtype

    def add(self, block: sp.csr_matrix, col_offset: int = 0) -> None:
        self.data.add(block.data.astype(self.dtype, copy=False))
        self.indices.add((block.indices + col_offset).astype(np.int64, copy=False))
        self.indptr.append(block.indptr[1:].astype(np.int64) + self.indptr[-1][-1])

    def close(self) -> None:
        self.data.flush()
        self.indices.flush()
        self.group.create_array("indptr", data=np.concatenate(self.indptr))


class _DenseWriter(Appender):
    def __init__(self, group: zarr.Group, name: str, width: int, dtype, chunk_rows: int, shard_rows: int | None):
        shards = None if shard_rows is None else (shard_rows, width)
        array = group.create_array(name, shape=(0, width), chunks=(chunk_rows, width), shards=shards, dtype=dtype)
        array.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
        super().__init__(array)

    def close(self) -> None:
        self.flush()


def _mapping(group: zarr.Group, name: str) -> zarr.Group:
    sub = group.require_group(name)
    sub.attrs.update({"encoding-type": "dict", "encoding-version": "0.1.0"})
    return sub


def _slot_path(field: Field, slots: tuple[str, ...], arg: str) -> str:
    path = to_path(field)
    if not (path in slots or path.split("/", 1)[0] in slots):
        raise ValueError(f"{arg} takes {' / '.join(slots)} fields, got {field!r}.")
    return path


def write_ordered(
    source: AnnData | str | os.PathLike,
    out: str | os.PathLike,
    *,
    by: str | Sequence[str],
    split_key: str | None = None,
    matrices: Sequence[Field] = ("X",),
    obs: Sequence[Field] = (),
    obsm: Sequence[Field] = (),
    obsp: Mapping[str, Callable[[AnnData], sp.spmatrix]] | None = None,
    row_filter: str | np.ndarray | None = None,
    chunk_rows: int = 1024,
    shard_rows: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Write ``source`` as a zarr AnnData whose rows are ordered so that every part is one contiguous block.

    The output is an ordinary AnnData (``ad.read_zarr``, scanpy and squidpy open it). Rows are ordered by
    split (``train``, ``val``, ``test``), then by part; inside a part they keep their source order.
    ``obs["source_row"]`` holds each row's position in ``source``, and ``uns["partition"]`` the parts, so
    :class:`~interscale.ooc.Partition` reads them without ``by``.

    One pass. From a path only ``obs`` and ``var`` are loaded: every matrix is read a part's rows at a
    time, as slices where those rows are contiguous in the source. Sparse matrices stay sparse. The
    output is written to a temporary sibling directory and renamed into place.

    Parameters
    ----------
    source
        An AnnData (in memory or backed), or an ``.h5ad``/``.zarr`` path.
    out
        Target ``.zarr`` directory.
    by, split_key
        The parts, as in :class:`~interscale.ooc.Partition`.
    matrices
        ``X`` and ``layers`` to keep: ``"X"``, ``A.layers["counts"]``, ``"layers.counts"`` or ``"layers/counts"``.
    obs
        ``obs`` columns to keep beyond ``by`` and ``split_key`` (bare names or fields).
    obsm
        ``obsm`` arrays to keep: ``A.obsm["spatial"]``, ``"obsm.spatial"`` or ``"obsm/spatial"``.
    obsp
        ``{name: function}``: ``function(part)`` gets each part as an AnnData holding its ``obs`` and the
        ``obsm`` arrays above, and returns its square sparse ``obsp[name]`` block, e.g. a neighbour graph.
        The written matrix is block-diagonal.
    row_filter
        ``"nonzero"`` drops cells whose ``X`` row sums to zero (computed in chunks), or a boolean mask.
    chunk_rows, shard_rows
        Rows per chunk, and optionally per shard, of the dense arrays (CSR arrays are chunked by entries).
    overwrite
        Replace an existing ``out``.

    Returns
    -------
    Path
        ``out``.
    """
    out = Path(out)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass overwrite=True to replace it.")
    by = _keys(by)
    src = _Source(source)
    if isinstance(row_filter, str):
        if row_filter != "nonzero":
            raise ValueError(f"row_filter takes 'nonzero' or a boolean mask, got {row_filter!r}.")
        keep = src.nonzero_rows()
    else:
        keep = None if row_filter is None else np.asarray(row_filter, bool)
    found = list(_find_parts(src.obs, by, split_key, keep=keep))
    order = np.concatenate([rows for *_, rows in found])
    ptr = np.r_[0, np.cumsum([len(rows) for *_, rows in found])].astype(np.int64)
    n = len(order)
    matrix_paths = [_slot_path(k, ("X", "layers"), "matrices") for k in matrices]
    obsm_paths = [_slot_path(k, ("obsm",), "obsm") for k in obsm]

    tmp = out.with_name(f".{out.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        root = zarr.open_group(tmp, mode="w")
        root.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        columns = list(dict.fromkeys([*by, *([split_key] if split_key else []), *map(obs_column, obs)]))
        obs_out = src.obs.iloc[order][columns].copy()
        obs_out["source_row"] = order
        write_elem(root, "obs", obs_out)
        write_elem(root, "var", src.var)
        for slot in ("layers", "obsm", "obsp", "varm", "varp"):
            _mapping(root, slot)

        readers, writers = {}, {}
        for path in [*matrix_paths, *obsm_paths]:
            elem = src.element(path)
            parent, leaf = (root, "X") if path == "X" else (root[path.split("/", 1)[0]], path.split("/", 1)[1])
            readers[path] = elem
            if _Source.is_sparse(elem):
                writers[path] = _CSRWriter(parent, leaf, (n, elem.shape[1]), elem.dtype, chunk_rows * 64)
            else:
                writers[path] = _DenseWriter(parent, leaf, elem.shape[1], elem.dtype, chunk_rows, shard_rows)
        graph_writers = {
            name: _CSRWriter(root["obsp"], name, (n, n), np.float32, chunk_rows * 64) for name in obsp or {}
        }

        for (_, _, rows), start in zip(found, ptr[:-1], strict=True):
            blocks = {path: _Source.rows(elem, rows) for path, elem in readers.items()}
            for path, block in blocks.items():
                writers[path].add(block)
            if graph_writers:
                part = AnnData(obs=src.obs.iloc[rows].copy(), obsm={p.split("/", 1)[1]: blocks[p] for p in obsm_paths})
                for name, function in obsp.items():
                    block = sp.csr_matrix(function(part), dtype=np.float32)
                    if block.shape != (len(rows), len(rows)):
                        raise ValueError(f"obsp[{name!r}] gave shape {block.shape} for a part of {len(rows)} rows.")
                    graph_writers[name].add(block, col_offset=int(start))
        for writer in [*writers.values(), *graph_writers.values()]:
            writer.close()

        parts = {k: np.asarray([values[i] for _, values, _ in found], dtype=object) for i, k in enumerate(by)}
        parts["split"] = np.asarray([s or "" for s, _, _ in found], dtype=object)
        parts["size"] = np.diff(ptr)
        write_elem(
            root,
            "uns",
            {
                UNS_KEY: {
                    "format_version": FORMAT_VERSION,
                    "by": np.asarray(by, dtype=object),
                    "split_key": split_key or "",
                    "ptr": ptr,
                    "parts": parts,
                }
            },
        )
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if overwrite and out.exists():
        shutil.rmtree(out)
    try:
        os.replace(tmp, out)
    except OSError:  # another process wrote the same output first; keep that one
        shutil.rmtree(tmp, ignore_errors=True)
        if not out.exists():
            raise
    return out

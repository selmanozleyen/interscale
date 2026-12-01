import ast
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import squidpy as sq
import zarr
from anndata.acc import A
from anndata.experimental import read_lazy as anndata_read_lazy

from interscale.ooc import Partition, read_matrices_lazy, write_ordered
from interscale.ooc._fields import as_acc, obs_column, to_path

SRC = Path(__file__).parents[1] / "src" / "interscale"
NEIGHBORS = {"radius": 50, "coord_type": "generic", "n_neighs": 6}


def _neighbors(part):
    conn, _ = sq.gr.spatial_neighbors(ad.AnnData(obsm={"spatial": part.obsm["spatial"]}), copy=True, **NEIGHBORS)
    return conn


def _write(adata, path, **kwargs):
    kwargs = {"by": "sample", "split_key": "split", "obs": ("ct",), "obsm": ("obsm/spatial",), **kwargs}
    return write_ordered(adata, path, obsp={"spatial_connectivities": _neighbors}, **kwargs)


def _with_connectivities(adata):
    sq.gr.spatial_neighbors(adata, library_key="sample", **NEIGHBORS)
    return adata


def _blocks(partition, keys=("X", "obsp/spatial_connectivities")):
    out = partition.read(keys, range(len(partition)))
    return {k: [b.toarray() if sp.issparse(b) else b for b in v] for k, v in out.items()}


def _imports(package: str) -> set[str]:
    names = set()
    for file in (SRC / package).glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module)
    return names


def test_ooc_depends_only_on_the_anndata_stack():
    allowed = {"anndata", "zarr", "h5py", "numpy", "scipy", "pandas", "interscale.ooc", *sys.stdlib_module_names}
    outside = {
        m for m in _imports("ooc") if not ({m, m.split(".")[0]} & allowed) and not m.startswith("interscale.ooc")
    }
    assert not outside, outside


def test_geome_uses_ooc_and_nothing_else_from_interscale():
    assert {m for m in _imports("geome") if m.startswith("interscale") and not m.startswith("interscale.ooc")} == set()


def test_parts_are_values_of_by_within_splits(make_spatial_adata):
    adata = make_spatial_adata()
    p = Partition(adata, by="sample", split_key="split")

    assert p.parts[["sample", "split"]].values.tolist() == [
        ["s1", "train"], ["s2", "train"], ["s3", "train"], ["s4", "val"], ["s5", "test"]
    ]  # fmt: skip
    for i in range(len(p)):
        rows = p.rows(i)
        assert (adata.obs["sample"].to_numpy()[rows] == p.parts["sample"][i]).all() and (np.diff(rows) > 0).all()
    assert p.parts["size"].sum() == adata.n_obs


def test_several_by_columns_partition_by_their_combinations(make_spatial_adata):
    adata = make_spatial_adata()
    p = Partition(adata, by=["sample", "fov"])

    rows = np.concatenate([p.rows(i) for i in range(len(p))])
    assert sorted(rows) == list(range(adata.n_obs)), "disjoint and complete"
    assert len(p) == len(adata.obs.groupby(["sample", "fov"], observed=True)) and p.parts["split"].isna().all()


def test_a_value_in_two_splits_is_two_parts(make_spatial_adata):
    adata = make_spatial_adata()
    adata.obs["split"] = np.where(np.arange(adata.n_obs) % 2, "train", "val")

    p = Partition(adata, by="sample", split_key="split")

    assert len(p) == 10 and p.parts.groupby("sample", observed=True).size().eq(2).all()


def test_unknown_split_values_are_an_error(make_spatial_adata):
    adata = make_spatial_adata()
    adata.obs["split"] = adata.obs["split"].astype(str).replace("val", "validation")
    with pytest.raises(ValueError, match="validation"):
        Partition(adata, by="sample", split_key="split")


def test_written_store_is_an_ordinary_anndata_ordered_by_part(make_spatial_adata, tmp_path):
    source = make_spatial_adata(sparse=True)
    path = _write(source, tmp_path / "o.zarr")
    adata = ad.read_zarr(path)
    p = Partition(path)

    assert sp.issparse(adata.X) and adata.n_obs == source.n_obs
    assert (p.by, p.split_key, p.layout.contiguous) == (["sample"], "split", True)
    np.testing.assert_array_equal(adata.X.toarray(), source.X[adata.obs["source_row"].to_numpy()].toarray())
    part_of = np.repeat(np.arange(len(p)), p.parts["size"])
    conn = adata.obsp["spatial_connectivities"].tocoo()
    assert (part_of[conn.row] == part_of[conn.col]).all(), "edges stay inside their part"
    for i in range(len(p)):
        assert adata.obs["sample"].iloc[p.rows(i)].eq(p.parts["sample"][i]).all()
    with pytest.raises(ValueError, match="ordered by"):
        Partition(path, by="fov")


@pytest.mark.parametrize("sparse", [False, True])
def test_every_source_reads_the_same_parts(make_spatial_adata, tmp_path, sparse):
    ordered = _write(make_spatial_adata(sparse=sparse), tmp_path / "o.zarr")
    unordered = _with_connectivities(make_spatial_adata(sparse=sparse))
    unordered.write_zarr(tmp_path / "u.zarr")
    reference = _blocks(Partition(ordered))
    sources = {
        "in memory": unordered,
        "unordered zarr": tmp_path / "u.zarr",
        "ordered, in memory": ad.read_zarr(ordered),
    }
    for name, source in sources.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = _blocks(Partition(source, by="sample", split_key="split"))
        assert bool(caught) == (name == "unordered zarr"), "only scattered reads from disk warn"
        for key in reference:
            for a, b in zip(reference[key], got[key], strict=True):
                np.testing.assert_array_equal(a, b, err_msg=f"{name} {key}")


def test_an_anndata_object_never_takes_its_parts_from_uns(make_spatial_adata, tmp_path):
    subset = ad.read_zarr(_write(make_spatial_adata(), tmp_path / "o.zarr"))[:30]

    with pytest.raises(ValueError, match="pass `by`"):
        Partition(subset)
    p = Partition(subset, by="sample", split_key="split")
    assert p.parts["size"].sum() == 30


def test_layout_warns_when_reading_is_not_out_of_core_or_slow(make_spatial_adata, tmp_path):
    ordered = _write(make_spatial_adata(), tmp_path / "o.zarr")
    assert Partition(ordered).layout.warnings == []
    adata = _with_connectivities(make_spatial_adata())
    in_memory = Partition(adata, by="sample", split_key="split").layout
    assert (in_memory.backing, in_memory.contiguous, in_memory.warnings) == ("in memory", False, [])

    adata.write_h5ad(tmp_path / "u.h5ad")
    with pytest.warns(UserWarning, match="write_ordered"):
        backed = Partition(tmp_path / "u.h5ad", by="sample", split_key="split").layout
    assert backed.backing == "backed" and len(backed.warnings) == 2
    with pytest.warns(UserWarning, match="dask"):
        lazy = Partition(anndata_read_lazy(zarr.open_group(ordered, mode="r")), by="sample", split_key="split").layout
    assert lazy.backing == "lazy (dask)" and lazy.contiguous and len(lazy.warnings) == 1


def test_read_matrices_lazy_holds_everything_but_the_matrices_in_memory(make_spatial_adata, tmp_path):
    adata = read_matrices_lazy(
        _write(make_spatial_adata(sparse=True), tmp_path / "o.zarr", obsm=("obsm/spatial", A.obsm["latent"]))
    )

    assert isinstance(adata.obs, pd.DataFrame) and isinstance(adata.obs["sample"].dtype, pd.CategoricalDtype)
    assert isinstance(adata.obsm["latent"], np.ndarray) and "partition" in adata.uns
    assert all(hasattr(m, "compute") for m in (adata.X, adata.obsp["spatial_connectivities"]))


def test_row_filter(make_spatial_adata, tmp_path):
    adata = make_spatial_adata(sparse=True)
    empty = np.arange(0, adata.n_obs, 7)
    adata.X[empty] = 0
    adata.X.eliminate_zeros()

    out = ad.read_zarr(_write(adata, tmp_path / "o.zarr", row_filter="nonzero"))

    assert out.n_obs == adata.n_obs - len(empty) and not np.isin(out.obs["source_row"], empty).any()
    with pytest.raises(ValueError, match="nonzeros"):
        _write(adata, tmp_path / "typo.zarr", row_filter="nonzeros")


@pytest.mark.parametrize(
    ("spellings", "path"),
    [
        ((A.X, "X"), "X"),
        ((A.layers["log1p"], "layers.log1p", "layers/log1p"), "layers/log1p"),
        ((A.obsm["latent"], "obsm.latent", "obsm/latent"), "obsm/latent"),
        ((A.obsp["spatial_connectivities"], "obsp.spatial_connectivities"), "obsp/spatial_connectivities"),
        ((A.obs["ct"], "obs.ct", "obs/ct"), "obs/ct"),
    ],
)
def test_accessors_dotted_strings_and_paths_name_the_same_field(spellings, path):
    for field in spellings:
        assert to_path(field) == path and as_acc(field) == as_acc(path)
    if path.startswith("obs/"):
        assert {obs_column(f) for f in (*spellings, "ct")} == {"ct"}

import numpy as np
import pytest
from anndata import AnnData
from scipy.spatial import cKDTree

from interscale.data._neighbors import spatial_graph


@pytest.fixture
def coords():
    return np.random.default_rng(0).random((300, 2)) * 100


def test_radius_mode_links_every_pair_within_the_radius(coords):
    conn, _ = spatial_graph(AnnData(obsm={"spatial": coords}), radius=10, n_neighs=6, copy=True)

    expected = {tuple(p) for p in cKDTree(coords).query_pairs(10)}
    rows, cols = conn.nonzero()
    assert {(min(r, c), max(r, c)) for r, c in zip(rows, cols, strict=True)} == expected  # n_neighs ignored


def test_without_a_radius_each_cell_gets_n_neighs(coords):
    conn, _ = spatial_graph(AnnData(obsm={"spatial": coords}), radius=None, n_neighs=4, copy=True)

    assert (conn.getnnz(axis=1) == 4).all()


def test_grid_coordinates_are_rejected(coords):
    with pytest.raises(ValueError, match="generic"):
        spatial_graph(AnnData(obsm={"spatial": coords}), coord_type="grid")

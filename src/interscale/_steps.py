"""InterScale's annchain steps, registered through the ``annchain.steps`` entry point (``interscale:*``)."""

from annchain import step
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from anndata import AnnData

from interscale.pp.segmentation_noise import apply_segmentation_noise


def _check_noise(p) -> None:
    for k in ("node_fraction", "overflow_fraction"):
        if not 0 < p[k] <= 1:
            raise ValueError(f"{k} is in (0, 1], got {p[k]!r}")
    if p["graph"][0] != "obsp":
        raise ValueError(f"graph is an obsp field, got {list(p['graph'])}")


@step(
    "interscale:segmentation_noise",
    reads={"adata": [ALL_FIELDS, "graph"]},
    outputs={"noisy": same_fields_as("adata")},
    validate_params=_check_noise,
)
def segmentation_noise(
    adata: AnnData,
    *,
    node_fraction: float,
    overflow_fraction: float,
    graph: Field = ("obsp", "spatial_connectivities"),
):
    """A copy of ``adata`` with segmentation errors simulated: in ``node_fraction`` of the cells, ``overflow_fraction``
    of a random ``graph`` neighbour's X moves into the cell (:func:`~interscale.pp.segmentation_noise.apply_segmentation_noise`).
    """
    return apply_segmentation_noise(adata, node_fraction, overflow_fraction, adjacency_key=graph[1])

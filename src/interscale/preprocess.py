"""Write a run's graph stores once, before training: order the cells per graph and compute their neighbours.

Takes the same config arguments as ``main.py`` and needs ``dataset.graph_store_dir``. Training with the same
config then reuses the stores instead of writing them on first use, so this can run as its own pipeline step::

    python -m interscale.preprocess --cfg cfg.yaml --set dataset.graph_store_dir=stores/
    python -m interscale.main --cfg cfg.yaml --set dataset.graph_store_dir=stores/ --model_type CombinedModel
"""

import argparse
import time

from interscale.config.cli import add_config_args, print_registry, resolve_cfg_from_args
from interscale.data import ensure_graph_stores
from interscale.tl import set_full_reproducibility

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_args(parser)
    args = parser.parse_args()
    if args.list_pairs:
        print_registry(args.registry)
        raise SystemExit(0)
    cfg = resolve_cfg_from_args(args, parser=parser)
    if not cfg.dataset.graph_store_dir:
        parser.error("set dataset.graph_store_dir (e.g. --set dataset.graph_store_dir=stores/).")
    set_full_reproducibility(cfg.optim.seed)  # as main.py: segmentation noise draws
    t0 = time.perf_counter()
    path = ensure_graph_stores(cfg)
    print(f"graph stores at {path} ({time.perf_counter() - t0:.1f} s)")

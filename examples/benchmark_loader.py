#!/usr/bin/env python
"""Compare Rill and PyG loader throughput on the same graph workload."""

import argparse
import importlib.util
import os
import platform
from statistics import median, stdev
from time import perf_counter

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import torch
import torch_geometric
from torch_geometric.datasets import Planetoid
from torch_geometric.loader import NeighborLoader

from rill import RillLoader


def load_graph(dataset_name, root):
    if dataset_name == "cora":
        dataset = Planetoid(root=root, name="Cora")
        data = dataset[0]
        available_seeds = torch.arange(int(data.num_nodes))
    else:
        try:
            from ogb.nodeproppred import PygNodePropPredDataset
        except ImportError as error:
            raise SystemExit(
                "The ogbn-products benchmark requires `ogb`; install with "
                '`python -m pip install ".[benchmark]"`.'
            ) from error

        safe_globals = getattr(torch.serialization, "safe_globals", None)
        if safe_globals is None:
            dataset = PygNodePropPredDataset(name="ogbn-products", root=root)
        else:
            from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
            from torch_geometric.data.storage import GlobalStorage

            with safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage]):
                dataset = PygNodePropPredDataset(name="ogbn-products", root=root)
        data = dataset[0]
        available_seeds = dataset.get_idx_split()["train"]
    return data, available_seeds


def count_seed_nodes(loader, *, is_rill, expected):
    count = 0
    for batch in loader:
        count += batch["batch_size"] if is_rill else batch.batch_size
    if count != expected:
        raise RuntimeError(f"loader yielded {count} seeds; expected {expected}")
    return count


def measure_epoch(loader, *, is_rill, seed_count):
    start = perf_counter()
    count_seed_nodes(loader, is_rill=is_rill, expected=seed_count)
    return perf_counter() - start


def summarize(durations, seed_count):
    epoch_seconds = median(durations)
    return {
        "median": epoch_seconds,
        "stdev": stdev(durations) if len(durations) > 1 else 0.0,
        "min": min(durations),
        "max": max(durations),
        "seeds_per_second": seed_count / epoch_seconds,
    }


def pyg_sampling_backend():
    available = [
        name
        for name in ("pyg_lib", "torch_sparse")
        if importlib.util.find_spec(name) is not None
    ]
    if not available:
        raise SystemExit(
            "PyG NeighborLoader needs a compatible pyg-lib or torch-sparse "
            "installation; see https://pytorch-geometric.readthedocs.io/en/"
            "stable/install/installation.html"
        )
    return ", ".join(available)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cora", "ogbn-products"), default="cora")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=None,
        help="number of seed nodes (ogbn-products defaults to 20,000)",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="match PyTorch intra-op and Rill Rayon thread counts (default: 1)",
    )
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.warmup < 0 or args.repeats <= 0:
        parser.error("batch-size and repeats must be positive; warmup cannot be negative")
    if args.num_seeds is not None and args.num_seeds <= 0:
        parser.error("num-seeds must be positive")
    if args.threads <= 0:
        parser.error("threads must be positive")

    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    backend = pyg_sampling_backend()
    root = args.root or ("/tmp/Cora" if args.dataset == "cora" else "/tmp/ogbn-products")
    data, available_seeds = load_graph(args.dataset, root)
    if args.num_seeds is None:
        seed_count = (
            int(data.num_nodes)
            if args.dataset == "cora"
            else min(20_000, available_seeds.numel())
        )
    else:
        seed_count = args.num_seeds
    if seed_count > available_seeds.numel():
        parser.error(
            f"num-seeds ({seed_count}) exceeds available seeds "
            f"({available_seeds.numel()})"
        )
    if seed_count == available_seeds.numel():
        seeds = available_seeds
    else:
        generator = torch.Generator().manual_seed(42)
        selected = torch.randperm(available_seeds.numel(), generator=generator)[:seed_count]
        seeds = available_seeds[selected]

    fanouts = [10, 10]
    started = perf_counter()
    rill_loader = RillLoader(
        data,
        num_neighbors=fanouts,
        batch_size=args.batch_size,
        shuffle=False,
        seed=42,
        input_nodes=seeds,
    )
    rill_setup_seconds = perf_counter() - started

    started = perf_counter()
    pyg_loader = NeighborLoader(
        data,
        num_neighbors=fanouts,
        batch_size=args.batch_size,
        shuffle=False,
        input_nodes=seeds,
        num_workers=0,
    )
    pyg_setup_seconds = perf_counter() - started

    try:
        count_seed_nodes(rill_loader, is_rill=True, expected=len(seeds))
        count_seed_nodes(pyg_loader, is_rill=False, expected=len(seeds))
    except ImportError as error:
        raise SystemExit(f"Sampling backend ({backend}) could not be loaded: {error}") from error

    print(
        f"host={platform.platform()} ({platform.machine()}); "
        f"PyTorch={torch.__version__}, PyG={torch_geometric.__version__}, "
        f"CUDA={torch.version.cuda}; backend={backend}"
    )
    print(
        f"torch_threads={torch.get_num_threads()}, "
        f"RAYON_NUM_THREADS={os.environ['RAYON_NUM_THREADS']}, "
        f"PyG num_workers=0"
    )
    print(
        f"dataset={args.dataset}, nodes={data.num_nodes}, "
        f"edges={data.edge_index.size(1)}, seeds={len(seeds)} "
        f"(available={available_seeds.numel()})"
    )
    print(
        f"fanouts={fanouts}, batch_size={args.batch_size}, "
        f"warmup={args.warmup}, repeats={args.repeats}"
    )
    print(
        f"loader construction: Rill={rill_setup_seconds:.3f}s, "
        f"PyG={pyg_setup_seconds:.3f}s"
    )
    print(
        "Timing iteration and batch assembly (including feature gathering); "
        "dataset download and loader construction are excluded."
    )

    loaders = {
        "Rill": (rill_loader, True),
        "PyG": (pyg_loader, False),
    }
    for _ in range(args.warmup):
        for name in ("Rill", "PyG"):
            loader, is_rill = loaders[name]
            measure_epoch(loader, is_rill=is_rill, seed_count=len(seeds))

    durations = {"Rill": [], "PyG": []}
    for repeat in range(args.repeats):
        order = ("Rill", "PyG") if repeat % 2 == 0 else ("PyG", "Rill")
        for name in order:
            loader, is_rill = loaders[name]
            durations[name].append(
                measure_epoch(loader, is_rill=is_rill, seed_count=len(seeds))
            )

    results = {
        name: summarize(samples, len(seeds)) for name, samples in durations.items()
    }
    for name, result in results.items():
        print(
            f"{name}: median {result['median'] * 1000:.2f} ms/epoch, "
            f"stdev {result['stdev'] * 1000:.2f} ms, "
            f"min {result['min'] * 1000:.2f} ms, "
            f"max {result['max'] * 1000:.2f} ms, "
            f"{result['seeds_per_second']:.0f} seeds/s"
        )

    print(
        "PyG/Rill loader speed ratio: "
        f"{results['PyG']['median'] / results['Rill']['median']:.2f}x"
    )


if __name__ == "__main__":
    main()
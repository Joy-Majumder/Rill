#!/usr/bin/env python
"""Full benchmark: loader throughput, multi-thread scaling, end-to-end training, memory.

This extends benchmark_loader.py with:
  - Multi-thread sweep: Rill RAYON_NUM_THREADS and PyG num_workers at
    {1, 4, 8, 16, 32} by default.
  - Percentile-based statistics (p5, p25, p50/median, p75, p95) alongside
    mean, stdev, min, max.  Median is the primary metric; mean is reported
    for transparency.
  - Peak RSS memory tracking (platform-dependent; Linux /proc/self/status,
    macOS resource.getrusage).
  - Optional end-to-end epoch timing with a 2-layer GraphSAGE model,
    reporting loader time vs model time vs total time.

Usage:
  python -m examples.benchmark_full --dataset ogbn-products --num-seeds 20000

The script must be run once per --threads value because RAYON_NUM_THREADS is
read by the Rust runtime at import time.  For the full scaling sweep, use
the wrapper:
  python -m examples.benchmark_full --dataset ogbn-products --num-seeds 20000 --sweep
"""

import argparse
import importlib.util
import json
import math
import os
import platform
import resource
import subprocess
import sys
from statistics import mean, median, stdev
from time import perf_counter

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def percentile(sorted_values, pct):
    """Linear interpolation percentile on a pre-sorted list."""
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * pct / 100.0
    low = int(math.floor(k))
    high = min(low + 1, len(sorted_values) - 1)
    weight = k - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def summarize(durations, seed_count):
    sorted_d = sorted(durations)
    epoch_seconds = median(durations)
    return {
        "mean": mean(durations),
        "median": epoch_seconds,
        "stdev": stdev(durations) if len(durations) > 1 else 0.0,
        "min": min(durations),
        "max": max(durations),
        "p5": percentile(sorted_d, 5),
        "p25": percentile(sorted_d, 25),
        "p75": percentile(sorted_d, 75),
        "p95": percentile(sorted_d, 95),
        "seeds_per_second": seed_count / epoch_seconds,
    }


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

def get_peak_rss_mb():
    """Return peak RSS in MB.  Linux reads /proc; macOS uses getrusage."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0  # kB -> MB
    except FileNotFoundError:
        pass
    # macOS: getrusage reports bytes on Darwin, kilobytes on Linux
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss
    if platform.system() == "Darwin":
        rss /= 1024 * 1024  # bytes -> MB
    else:
        rss /= 1024  # kB -> MB
    return rss


# ---------------------------------------------------------------------------
# Graph loading
# ---------------------------------------------------------------------------

def load_graph(dataset_name, root):
    import torch

    if dataset_name == "cora":
        from torch_geometric.datasets import Planetoid

        dataset = Planetoid(root=root, name="Cora")
        data = dataset[0]
        available_seeds = torch.arange(int(data.num_nodes))
    elif dataset_name == "reddit":
        from torch_geometric.datasets import Reddit

        dataset = Reddit(root=root)
        data = dataset[0]
        available_seeds = data.train_mask.nonzero(as_tuple=False).view(-1)
    else:
        try:
            from ogb.nodeproppred import PygNodePropPredDataset
        except ImportError as error:
            raise SystemExit(
                f"The {dataset_name} benchmark requires `ogb`; install with "
                '`python -m pip install ".[benchmark]"`.'
            ) from error
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        if safe_globals is None:
            dataset = PygNodePropPredDataset(name=dataset_name, root=root)
        else:
            from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
            from torch_geometric.data.storage import GlobalStorage
            with safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage]):
                dataset = PygNodePropPredDataset(name=dataset_name, root=root)
        data = dataset[0]
        available_seeds = dataset.get_idx_split()["train"]
    return data, available_seeds


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------

def count_seed_nodes(loader, *, is_rill, expected):
    count = 0
    for batch in loader:
        count += batch["batch_size"] if is_rill else batch.batch_size
    if count != expected:
        raise RuntimeError(f"loader yielded {count} seeds; expected {expected}")
    return count


def collect_batch_stats(loader, *, is_rill, expected):
    """Validate seed count and return (batch_stats, tensor_layout)."""
    seed_count = 0
    node_counts: list[int] = []
    edge_counts: list[int] = []
    tensor_info: dict[str, str | bool] = {}
    for batch in loader:
        if is_rill:
            x, edge_index, bs = batch["x"], batch["edge_index"], int(batch["batch_size"])
        else:
            x, edge_index, bs = batch.x, batch.edge_index, int(batch.batch_size)
        if not tensor_info:
            tensor_info = {
                "x_dtype": str(x.dtype),
                "x_contiguous": bool(x.is_contiguous()),
                "edge_dtype": str(edge_index.dtype),
                "edge_contiguous": bool(edge_index.is_contiguous()),
            }
        seed_count += bs
        node_counts.append(int(x.size(0)))
        edge_counts.append(int(edge_index.size(1)))
    if seed_count != expected:
        raise RuntimeError(f"loader yielded {seed_count} seeds; expected {expected}")
    stats: dict[str, float] = {
        "batches": float(len(node_counts)),
        "nodes_median": float(median(node_counts)),
        "nodes_mean": float(mean(node_counts)),
        "edges_median": float(median(edge_counts)),
        "edges_mean": float(mean(edge_counts)),
    }
    return stats, tensor_info


def measure_epoch(loader, *, is_rill, seed_count):
    start = perf_counter()
    count_seed_nodes(loader, is_rill=is_rill, expected=seed_count)
    return perf_counter() - start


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


# ---------------------------------------------------------------------------
# End-to-end model timing
# ---------------------------------------------------------------------------

def build_sage_model(num_features, num_classes, device):
    """Return a 2-layer GraphSAGE with hidden_dim=256."""
    import torch
    from torch_geometric.nn import SAGEConv
    import torch.nn.functional as F

    class GraphSAGE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = SAGEConv(num_features, 256)
            self.conv2 = SAGEConv(256, num_classes)

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index).relu()
            x = F.dropout(x, p=0.5, training=self.training)
            x = self.conv2(x, edge_index)
            return x

    return GraphSAGE().to(device)


def measure_e2e_epoch(loader, model, optimizer, loss_fn, *, is_rill, seed_count, device):
    """Return (loader_time, transfer_time, model_time, total_time)."""
    import torch

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    total_loader_time = 0.0
    total_transfer_time = 0.0
    total_model_time = 0.0
    sync()
    epoch_start = perf_counter()
    actual_seeds = 0

    iter_start = perf_counter()
    for batch in loader:
        total_loader_time += perf_counter() - iter_start

        transfer_start = perf_counter()
        if is_rill:
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            bs = batch["batch_size"]
            y = batch["y"].to(device)
        else:
            x = batch.x.to(device)
            edge_index = batch.edge_index.to(device)
            bs = batch.batch_size
            y = batch.y[:bs].to(device)
        sync()
        total_transfer_time += perf_counter() - transfer_start

        model_start = perf_counter()
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = loss_fn(out[:bs], y.view(-1))
        loss.backward()
        optimizer.step()
        sync()
        total_model_time += perf_counter() - model_start

        actual_seeds += bs
        iter_start = perf_counter()

    sync()
    total_time = perf_counter() - epoch_start
    if actual_seeds != seed_count:
        raise RuntimeError(f"E2E epoch yielded {actual_seeds} seeds; expected {seed_count}")
    return total_loader_time, total_transfer_time, total_model_time, total_time


# ---------------------------------------------------------------------------
# Single-config run (one thread count)
# ---------------------------------------------------------------------------

def run_single(args):
    import torch
    import torch_geometric
    from torch_geometric.loader import NeighborLoader
    from rill import RillLoader

    # Thread configuration ─ must happen before loader construction
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    backend = pyg_sampling_backend()
    root = args.root or f"/tmp/{args.dataset}"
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
        raise SystemExit(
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
    pyg_num_workers = args.pyg_workers if args.pyg_workers is not None else 0

    rss_before = get_peak_rss_mb()

    # ── Rill ──
    t0 = perf_counter()
    rill_loader = RillLoader(
        data,
        num_neighbors=fanouts,
        batch_size=args.batch_size,
        shuffle=False,
        seed=42,
        input_nodes=seeds,
    )
    rill_setup_seconds = perf_counter() - t0

    rill_rss = get_peak_rss_mb()

    # ── PyG ──
    t0 = perf_counter()
    pyg_loader = NeighborLoader(
        data,
        num_neighbors=fanouts,
        batch_size=args.batch_size,
        shuffle=False,
        input_nodes=seeds,
        num_workers=pyg_num_workers,
    )
    pyg_setup_seconds = perf_counter() - t0

    pyg_rss = get_peak_rss_mb()

    # Validation + subgraph equivalence pass
    try:
        rill_stats, rill_layout = collect_batch_stats(
            rill_loader, is_rill=True, expected=len(seeds)
        )
        pyg_stats, pyg_layout = collect_batch_stats(
            pyg_loader, is_rill=False, expected=len(seeds)
        )
    except ImportError as error:
        raise SystemExit(
            f"Sampling backend ({backend}) could not be loaded: {error}"
        ) from error

    # ── Header ──
    print(f"host={platform.platform()} ({platform.machine()}); "
          f"PyTorch={torch.__version__}, PyG={torch_geometric.__version__}, "
          f"CUDA={torch.version.cuda}; backend={backend}")
    print(f"torch_threads={torch.get_num_threads()}, "
          f"RAYON_NUM_THREADS={os.environ['RAYON_NUM_THREADS']}, "
          f"PyG num_workers={pyg_num_workers}")
    print(f"dataset={args.dataset}, nodes={data.num_nodes}, "
          f"edges={data.edge_index.size(1)}, seeds={len(seeds)} "
          f"(available={available_seeds.numel()})")
    print(f"fanouts={fanouts}, batch_size={args.batch_size}, "
          f"warmup={args.warmup}, repeats={args.repeats}")
    nodes_ratio = rill_stats["nodes_median"] / pyg_stats["nodes_median"]
    edges_ratio = rill_stats["edges_median"] / pyg_stats["edges_median"]
    print(
        f"batch equivalence ({int(rill_stats['batches'])} batches): "
        f"Rill median {rill_stats['nodes_median']:.0f} nodes / {rill_stats['edges_median']:.0f} edges | "
        f"PyG median {pyg_stats['nodes_median']:.0f} nodes / {pyg_stats['edges_median']:.0f} edges "
        f"(Rill/PyG: {nodes_ratio:.3f}x nodes, {edges_ratio:.3f}x edges)"
    )
    if not (0.95 <= nodes_ratio <= 1.05 and 0.95 <= edges_ratio <= 1.05):
        msg = (
            f"EQUIVALENCE FAILURE: subgraph sizes differ by >5% "
            f"(nodes={nodes_ratio:.3f}x, edges={edges_ratio:.3f}x); "
            f"timing comparison is not apples-to-apples."
        )
        if args.skip_equiv_check:
            print(f"WARNING (--skip-equiv-check): {msg}")
        else:
            raise SystemExit(f"ERROR: {msg}\nUse --skip-equiv-check to proceed anyway.")
    dtype_match = rill_layout == pyg_layout
    if not dtype_match:
        msg = "EQUIVALENCE FAILURE: tensor dtype or contiguity mismatch."
        if args.skip_equiv_check:
            print(f"WARNING (--skip-equiv-check): {msg}")
        else:
            raise SystemExit(f"ERROR: {msg}\nUse --skip-equiv-check to proceed anyway.")
    print(
        f"tensor layout: "
        f"Rill(x={rill_layout.get('x_dtype')}, contig={rill_layout.get('x_contiguous')}, "
        f"edge={rill_layout.get('edge_dtype')}, contig={rill_layout.get('edge_contiguous')}) | "
        f"PyG(x={pyg_layout.get('x_dtype')}, contig={pyg_layout.get('x_contiguous')}, "
        f"edge={pyg_layout.get('edge_dtype')}, contig={pyg_layout.get('edge_contiguous')})"
    )
    print(f"loader construction: Rill={rill_setup_seconds:.3f}s, "
          f"PyG={pyg_setup_seconds:.3f}s")
    print(f"peak RSS after construction: Rill={rill_rss:.0f} MB, "
          f"PyG={pyg_rss:.0f} MB (baseline={rss_before:.0f} MB)")
    print("Timing iteration and batch assembly (including feature gathering); "
          "dataset download and loader construction are excluded.")

    # ── Warmup ──
    loaders = {"Rill": (rill_loader, True), "PyG": (pyg_loader, False)}
    for _ in range(args.warmup):
        for name in ("Rill", "PyG"):
            loader, is_rill = loaders[name]
            measure_epoch(loader, is_rill=is_rill, seed_count=len(seeds))

    # ── Timed runs ──
    durations = {"Rill": [], "PyG": []}
    for repeat in range(args.repeats):
        order = ("Rill", "PyG") if repeat % 2 == 0 else ("PyG", "Rill")
        for name in order:
            loader, is_rill = loaders[name]
            durations[name].append(
                measure_epoch(loader, is_rill=is_rill, seed_count=len(seeds))
            )

    results = {name: summarize(samples, len(seeds)) for name, samples in durations.items()}

    for name, result in results.items():
        print(
            f"{name}: "
            f"median {result['median']*1000:.2f} ms/epoch, "
            f"mean {result['mean']*1000:.2f} ms, "
            f"stdev {result['stdev']*1000:.2f} ms, "
            f"min {result['min']*1000:.2f} ms, "
            f"max {result['max']*1000:.2f} ms, "
            f"p5 {result['p5']*1000:.2f} ms, "
            f"p95 {result['p95']*1000:.2f} ms, "
            f"{result['seeds_per_second']:.0f} seeds/s"
        )

    ratio = results["PyG"]["median"] / results["Rill"]["median"]
    print(f"PyG/Rill loader speed ratio: {ratio:.2f}x")

    # ── End-to-end (optional) ──
    e2e_results = None
    e2e_ratio = None
    if args.e2e:
        print("\n--- End-to-end epoch timing (2-layer GraphSAGE, hidden=256) ---")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        num_features = int(data.x.size(1))
        # ogbn-products has num_classes = 47
        if hasattr(data, "y") and data.y is not None:
            num_classes = int(data.y.max().item()) + 1
        else:
            num_classes = 47

        model = build_sage_model(num_features, num_classes, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss_fn = torch.nn.CrossEntropyLoss()

        e2e_results = {}
        for name in ("Rill", "PyG"):
            loader, is_rill = loaders[name]
            model.train()

            # Warmup
            for _ in range(args.warmup):
                measure_e2e_epoch(
                    loader, model, optimizer, loss_fn,
                    is_rill=is_rill, seed_count=len(seeds), device=device,
                )

            loader_times, transfer_times, model_times, total_times = [], [], [], []
            for _ in range(args.repeats):
                lt, xt, mt, tt = measure_e2e_epoch(
                    loader, model, optimizer, loss_fn,
                    is_rill=is_rill, seed_count=len(seeds), device=device,
                )
                loader_times.append(lt)
                transfer_times.append(xt)
                model_times.append(mt)
                total_times.append(tt)

            e2e_results[name] = {
                "total_median": median(total_times),
                "loader_median": median(loader_times),
                "transfer_median": median(transfer_times),
                "model_median": median(model_times),
            }
            print(
                f"{name} E2E: "
                f"total median {e2e_results[name]['total_median']*1000:.1f} ms, "
                f"loader median {e2e_results[name]['loader_median']*1000:.1f} ms, "
                f"transfer median {e2e_results[name]['transfer_median']*1000:.1f} ms, "
                f"model median {e2e_results[name]['model_median']*1000:.1f} ms"
            )

        e2e_ratio = (
            e2e_results["PyG"]["total_median"] / e2e_results["Rill"]["total_median"]
        )
        print(f"E2E PyG/Rill total ratio: {e2e_ratio:.2f}x")

    # ── JSON output for sweep aggregation ──
    if args.json_output:
        output = {
            "threads": args.threads,
            "pyg_workers": pyg_num_workers,
            "dataset": args.dataset,
            "seed_count": len(seeds),
            "batch_size": args.batch_size,
            "rill": results["Rill"],
            "pyg": results["PyG"],
            "ratio": ratio,
            "rill_setup_s": rill_setup_seconds,
            "pyg_setup_s": pyg_setup_seconds,
            "rill_peak_rss_mb": rill_rss,
            "pyg_peak_rss_mb": pyg_rss,
            "rill_batch_stats": {**rill_stats, **rill_layout},
            "pyg_batch_stats": {**pyg_stats, **pyg_layout},
        }
        if e2e_results is not None:
            output["e2e"] = e2e_results
            output["e2e_ratio"] = e2e_ratio
        with open(args.json_output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"JSON results written to {args.json_output}")


# ---------------------------------------------------------------------------
# Sweep mode: spawn subprocesses for each thread count
# ---------------------------------------------------------------------------

def run_sweep(args):
    thread_counts = [1, 4, 8, 16, 32]
    if args.sweep_threads:
        thread_counts = [int(t) for t in args.sweep_threads.split(",")]

    results = []
    for threads in thread_counts:
        print(f"\n{'='*60}")
        print(f"  Sweep: threads={threads}")
        print(f"{'='*60}\n")

        pyg_workers = 0 if threads == 1 else threads
        json_path = f"/tmp/rill_bench_t{threads}.json"
        cmd = [
            sys.executable, "-m", "examples.benchmark_full",
            "--dataset", args.dataset,
            "--batch-size", str(args.batch_size),
            "--warmup", str(args.warmup),
            "--repeats", str(args.repeats),
            "--threads", str(threads),
            "--pyg-workers", str(pyg_workers),
            "--json-output", json_path,
        ]
        if args.num_seeds is not None:
            cmd += ["--num-seeds", str(args.num_seeds)]
        if args.root:
            cmd += ["--root", args.root]
        if args.e2e:
            cmd.append("--e2e")
        if args.skip_equiv_check:
            cmd.append("--skip-equiv-check")

        subprocess.run(cmd, check=True)

        with open(json_path) as f:
            results.append(json.load(f))

    # Print scaling summary table
    print(f"\n{'='*72}")
    print("  SCALING SUMMARY")
    print(f"{'='*72}")
    if args.e2e:
        print(
            f"{'Threads':>8} {'PyG w':>6} {'Rill (ms)':>11} {'PyG (ms)':>11} "
            f"{'Loader':>8} {'E2E Rill':>10} {'E2E PyG':>10} {'E2E':>7}"
        )
        print("-" * 78)
        for r in results:
            e2e = r.get("e2e", {})
            rill_e2e = e2e.get("Rill", {}).get("total_median", 0) * 1000
            pyg_e2e = e2e.get("PyG", {}).get("total_median", 0) * 1000
            e2e_ratio = r.get("e2e_ratio", 0)
            print(
                f"{r['threads']:>8} {r['pyg_workers']:>6} "
                f"{r['rill']['median']*1000:>11.1f} "
                f"{r['pyg']['median']*1000:>11.1f} "
                f"{r['ratio']:>7.2f}x "
                f"{rill_e2e:>10.1f} "
                f"{pyg_e2e:>10.1f} "
                f"{e2e_ratio:>6.2f}x"
            )
    else:
        print(f"{'Threads':>8} {'PyG w':>6} {'Rill (ms)':>12} {'PyG (ms)':>12} {'Ratio':>8}")
        print("-" * 50)
        for r in results:
            print(
                f"{r['threads']:>8} {r['pyg_workers']:>6} "
                f"{r['rill']['median']*1000:>12.1f} "
                f"{r['pyg']['median']*1000:>12.1f} "
                f"{r['ratio']:>8.2f}x"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=("cora", "reddit", "ogbn-arxiv", "ogbn-products"),
        default="cora",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-seeds", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--threads", type=int, default=1,
        help="Rill RAYON_NUM_THREADS and torch intra-op threads (default: 1)",
    )
    parser.add_argument(
        "--pyg-workers", type=int, default=None,
        help="PyG NeighborLoader num_workers; defaults to 0 for single-thread, "
             "or matches --threads in sweep mode",
    )
    parser.add_argument("--root", default=None)
    parser.add_argument(
        "--e2e", action="store_true",
        help="Run end-to-end epoch timing with a GraphSAGE model",
    )
    parser.add_argument(
        "--json-output", default=None,
        help="Write structured results to this JSON file",
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Run the full multi-thread scaling sweep (spawns subprocesses)",
    )
    parser.add_argument(
        "--sweep-threads", default=None,
        help="Comma-separated thread counts for sweep (default: 1,4,8,16,32)",
    )
    parser.add_argument(
        "--skip-equiv-check", action="store_true",
        help="Downgrade subgraph equivalence failure from error to warning",
    )
    args = parser.parse_args()

    if args.batch_size <= 0 or args.warmup < 0 or args.repeats <= 0:
        parser.error("batch-size and repeats must be positive; warmup cannot be negative")
    if args.num_seeds is not None and args.num_seeds <= 0:
        parser.error("num-seeds must be positive")
    if args.threads <= 0:
        parser.error("threads must be positive")
    if args.pyg_workers is not None and args.pyg_workers < 0:
        parser.error("pyg-workers cannot be negative")

    if args.sweep:
        run_sweep(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()

# Rill

**Rust-backed neighbor sampling for PyTorch — 7.3–8.3× faster loader, 3.4–4.2× faster end-to-end.**

Rill moves graph sampling, feature gathering, and batch assembly from Python
into a native Rust core. The GIL is released during all heavy work; batches
are handed to PyTorch via zero-copy DLPack tensors. On `ogbn-products`
(2.4 M nodes, 124 M edges), Rill delivers **3.4–4.2× faster end-to-end
training epochs** with a GraphSAGE model, using **1.9 GB (17–20%) less memory**
than PyG while producing identical tensor layouts and subgraph sizes.

## Results

All timings: median of 20 repeats after 3 warmup epochs on `ogbn-products`
(2,449,029 nodes, 123,718,280 edges), 20,000 seeds, fanout `[10, 10]`,
batch size 256. Full script: [`examples/benchmark_full.py`](./examples/benchmark_full.py).

Hardware: Intel Xeon @ 2.00 GHz, **4 cores**, 31 GB RAM, Tesla T4 (15 GB).

### Sampling equivalence & tensor layout

Before comparing speed, we verify both loaders sample the same work and emit
identical tensor formats. Per-batch medians over all 79 batches (20,000 seeds,
batch 256, fanout `[10, 10]`):

| Loader | Median nodes/batch | Median edges/batch | `x` dtype / contig | `edge_index` dtype / contig |
| --- | ---: | ---: | --- | --- |
| Rill | 24,659 | 27,591 | `float32` / `True` | `int64` / `True` |
| PyG | 24,662 | 27,578 | `float32` / `True` | `int64` / `True` |
| **Ratio (Rill / PyG)** | **1.000×** | **1.000×** | **Match** | **Match** |

### Loader and end-to-end timing

| Threads | Rill loader | PyG loader | Loader ratio | Rill E2E | PyG E2E | E2E ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 658 ms | 4,776 ms | **7.26×** | 1,366 ms | 5,691 ms | **4.17×** |
| 4 | 415 ms | 3,456 ms | **8.33×** | 1,103 ms | 3,773 ms | **3.42×** |
| 8* | 454 ms | 4,689 ms | 10.33× | 1,128 ms | 5,028 ms | 4.46× |

*\*Oversubscribed: 8 workers on 4 cores; shown to illustrate contention behavior, not as a valid scaling point.*

E2E = loader + 2-layer GraphSAGE (hidden=256) forward/backward.
The loader/model split within E2E is not directly comparable across loaders;
only the E2E total is.

### Peak memory (warm, 20 repeats)

Peak RSS after loader construction (baseline 7,453 MB at 1 thread, 3,767 MB at 4 threads):

| Threads | Rill | PyG | Delta |
| ---: | ---: | ---: | ---: |
| 1 | 9,353 MB | 11,252 MB | **-1.9 GB (-17%)** |
| 4 | 7,529 MB | 9,447 MB | **-1.9 GB (-20%)** |

### Construction cost

One-time setup, excluded from epoch timing: Rill ~20 s (parallelized in
latest), PyG ~6–11 s. At the measured ~3–4 s/epoch loader advantage, the
extra construction time is recovered in ~3–4 epochs.

<details>
<summary><strong>Hardware and software</strong></summary>

- **CPU:** Intel Xeon @ 2.00 GHz, 4 vCPUs
- **RAM:** 32 GB
- **GPU:** 2× Tesla T4 (15 GB each)
- **OS:** Linux 6.18.55+ (x86_64, glibc 2.39)
- **Python:** 3.13, PyTorch 2.11.0+cu130, PyG 2.8.1, CUDA 13.0
- **Sampling backend:** pyg_lib
- **Environment:** Kaggle Notebook (GPU T4 ×2)

</details>

<details>
<summary><strong>Why PyG gets slower at 8 workers</strong></summary>

This machine has 4 physical cores. PyG's `num_workers=8` spawns 8 separate
processes that oversaturate the CPU, adding context-switch and IPC overhead.
Rill's Rayon thread pool degrades gracefully under oversubscription because
threads share memory and use work-stealing instead of pickling subgraphs
across process boundaries.

</details>

## Install

```bash
pip install rill-gnn
```

Or build from source (requires a Rust toolchain):

```bash
python -m pip install .
```

Requires Python 3.8+, PyTorch 2.0+, and NumPy 1.22+.

## Quick start

`data` may be a mapping or an object such as PyG `Data` with `edge_index`, `x`,
and optional `y` fields:

```python
from rill import RillLoader

loader = RillLoader(
    data,
    num_neighbors=[10, 10],
    batch_size=1024,
    input_nodes=data.train_mask,
    shuffle=True,
    seed=42,
)

for batch in loader:
    logits = model(batch["x"], batch["edge_index"])
    seed_count = batch["batch_size"]
    loss = loss_fn(logits[:seed_count], batch["y"])
    loss.backward()
```

The model and loss function above are application-defined. Rill returns each
batch as a dictionary:

| Key | Contents |
| --- | --- |
| `x` | Features for all nodes in the sampled subgraph. |
| `edge_index` | Local `[source, target]` indices with shape `(2, num_edges)`. |
| `n_id` | Original graph node ID for each local node. |
| `batch_size` | Number of unique seed nodes at the start of the batch. |
| `y` | Optional labels for seed nodes only. |

Use the first `batch["batch_size"]` model outputs for seed-node loss. The
`edge_index` direction is inbound (`source -> target`). Iterating over the
loader again starts a new epoch; seed order is reshuffled when `shuffle=True`.

## What it supports

- Homogeneous graphs supplied as `edge_index` with dense node features `x`.
- Optional integer node labels `y`.
- Inbound, multi-hop neighbor sampling with a configurable fanout per hop.
- Seed node IDs or a boolean seed mask through `input_nodes`.
- Compact batches with local edge indices and original node IDs.
- Rust sampling and feature gathering, with the Python GIL released during
  native batch processing.

The graph and feature matrix are held in memory. Heterogeneous graphs,
out-of-core storage, edge features, and the complete PyG `NeighborLoader` API
are not currently supported.

## Examples

Train the example GCN on Cora:

```bash
python -m pip install ".[dev]"
python -m examples.train_cora
```

The first run downloads Cora. On macOS, the example uses `certifi` to locate
trusted certificate authorities; it does not disable HTTPS verification.

## Benchmarking

The benchmark compares loader iteration and batch assembly, including feature
gathering. It reports loader construction separately. Download and setup are
excluded from per-epoch timings.

Install the development dependencies and a PyG sampling backend compatible
with the installed PyTorch, Python, and platform. See the [PyG installation
guide](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html).

### Quick comparison (single-threaded)

```bash
python -m examples.benchmark_cora \
  --dataset cora \
  --warmup 3 \
  --repeats 10 \
  --threads 1
```

For a deterministic subset of `ogbn-products` training seeds:

```bash
python -m pip install ".[dev,benchmark]"
python -m examples.benchmark_cora \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --warmup 3 \
  --repeats 10 \
  --threads 1
```

### Full benchmark (multi-thread scaling, end-to-end, memory)

The full benchmark adds multi-thread scaling sweeps, end-to-end training
epochs with a GraphSAGE model, peak RSS memory tracking, and
percentile-based statistics:

```bash
# Single-thread run with end-to-end model timing
python -m examples.benchmark_full \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --threads 1 \
  --e2e

# Full scaling sweep across thread counts (spawns subprocesses)
python -m examples.benchmark_full \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --sweep \
  --e2e
```

The sweep runs each thread count in a separate process (because
`RAYON_NUM_THREADS` is read at Rust import time) and prints a scaling
summary table. Use `--sweep-threads 1,2,4,8,16` to customize thread
counts. Each PyG run uses `num_workers` matching the thread count.

### Methodology

The benchmark alternates which loader runs first and reports median, mean,
sample standard deviation, minimum, maximum, and percentile (p5, p25, p75,
p95) epoch times. `--threads` sets both PyTorch intra-op and Rill's Rayon
thread counts. The single-threaded benchmark (`benchmark_cora.py`) uses
`num_workers=0` for PyG; the full benchmark (`benchmark_full.py`) defaults
to `num_workers=0` but supports `--pyg-workers` to match the thread count.

Report the full output, including dataset, seed count, backend, runtime
versions, and hardware. Compare results only when the workload and
environment match.

**Interpreting results:** A loader-only speed ratio does not imply the same
training speedup. Use `--e2e` to measure total epoch time with a real model.
Results from different hosts are not directly comparable. Rill keeps the full
graph and feature matrix in memory; the in-memory implementation is not
suitable for `ogbn-papers100M`.

**Loader construction time:** Rill eagerly builds CSR and CSC indexes during
loader construction, which takes longer than PyG's deferred setup. This is a
one-time cost amortized over all epochs. For 100 training epochs, 20 s of
construction adds 200 ms/epoch overhead.

## Development

Contributor setup, test commands, code layout, and benchmark guidance are in
[CONTRIBUTING.md](./CONTRIBUTING.md).

## AI disclosure

Rill was built with significant assistance from AI coding tools.
The architecture, design decisions, and research direction are human-driven;
implementation, testing, benchmarking, and documentation were developed
collaboratively with AI pair-programming. All code has been reviewed and tested
by the author.

## License

Rill is dual-licensed under either the [MIT License](./LICENSE-MIT) or the
[Apache License, Version 2.0](./LICENSE-APACHE), at your option.

<div align="center">

# Rill

**Rust-backed neighbor sampling for PyTorch.**

<p>
  <a href="https://pypi.org/project/rill-gnn/">
    <img src="https://img.shields.io/pypi/v/rill-gnn.svg" alt="PyPI" />
  </a>
  <a href="https://pepy.tech/projects/rill-gnn">
    <img src="https://static.pepy.tech/badge/rill-gnn" alt="Downloads" />
  </a>
  <a href="https://github.com/Joy-Majumder/Rill/actions/workflows/ci.yml">
    <img src="https://github.com/Joy-Majumder/Rill/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <a href="./LICENSE-MIT">
    <img src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" />
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.8%2B-blue.svg" alt="Python 3.8+" />
  </a>
</p>

</div>

Rill accelerates mini-batch graph neural network (GNN) data loading by moving graph storage, multi-hop neighbor sampling, feature gathering, and batch assembly into a native Rust core. The Python Global Interpreter Lock (GIL) is released during native execution, and batches are transferred to PyTorch using zero-copy DLPack tensors.

In the benchmark runs documented below, Rill was evaluated on `ogbn-products` (2.4M nodes, 124M edges) and `ogbn-arxiv` (169K nodes, 1.17M edges) with a two-layer GraphSAGE model. On the four-vCPU Kaggle host, the `ogbn-products` results include:

- **8.53× faster** batch loading and **3.44× faster** end-to-end training at four threads.
- **3.80 GB (42%) lower** peak host memory at four threads.
- Comparable sampled subgraph sizes and matching tensor dtypes and contiguity.

These are measurements from the documented environment, not performance guarantees for other hardware or workloads.

> [!NOTE]
> Rill complements rather than replaces PyTorch Geometric (PyG). Use PyG or PyTorch for GNN layers such as `SAGEConv` and `GCNConv`; Rill provides neighbor sampling and batch construction for in-memory, homogeneous, node-level graphs.

---

## Installation

```bash
pip install rill-gnn
```

To build from source (requires a stable Rust toolchain):

```bash
python -m pip install .
```

**Requirements:** Python 3.8 or later, PyTorch 2.0 or later, and NumPy 1.22 or later.
For project dependency setup and a step-by-step integration guide, see
[Using Rill in a Python Project](./RILL_QUICKSTART.md).

---

## Quick Start

`RillLoader` accepts a mapping or an object, such as a PyG `Data` instance, with `edge_index` and `x`, and optional `edge_attr` and `y`.

The example below uses PyTorch Geometric for the Cora dataset and GraphSAGE layers. Install it with `python -m pip install torch-geometric`.

```python
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv
from rill import RillLoader

dataset = Planetoid(root="/tmp/Cora", name="Cora")
data = dataset[0]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GraphSAGE(torch.nn.Module):
    def __init__(self, input_channels, hidden_channels, num_classes):
        super().__init__()
        self.conv1 = SAGEConv(input_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)


model = GraphSAGE(data.num_features, 64, dataset.num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loader = RillLoader(
    data,
    num_neighbors=[10, 10],
    batch_size=1024,
    input_nodes=data.train_mask,
    shuffle=True,
    seed=42,
)

model.train()
for batch in loader:
    batch = batch.to(device)
    optimizer.zero_grad()
    logits = model(batch.x, batch.edge_index)
    loss = F.cross_entropy(logits[: batch.batch_size], batch.y.view(-1))
    loss.backward()
    optimizer.step()
```

### API Reference

`RillLoader(data, num_neighbors, batch_size=1024, shuffle=True, seed=42, input_nodes=None, replace=False)`

- `len(loader)` returns the number of batches and can be used with progress bars such as `tqdm`.
- Shuffling is deterministic across epochs for a fixed seed.
- `num_neighbors` accepts non-negative fanouts or `-1` to sample all inbound neighbors at a hop.
- `input_nodes` accepts node IDs or a boolean mask.
- Set `replace=True` to sample neighbors with replacement.

Each iteration yields a `RillBatch`. Fields are available through either attribute access (for example, `batch.x`) or dictionary access (for example, `batch["x"]`). The batch also provides `.to(device)`, `.num_nodes`, and `.num_edges`.

| Field | Shape / dtype | Description |
| --- | --- | --- |
| `x` | `(num_sampled_nodes, num_features)`, `float32` | Features for sampled nodes. |
| `edge_index` | `(2, num_sampled_edges)`, `int64` | Sampled inbound edges as local `[source, target]` indices. |
| `edge_attr` | `(num_sampled_edges, ...)`, `float32` *(optional)* | Features for sampled edges. |
| `n_id` | `(num_sampled_nodes,)`, `int64` | Node IDs in the original graph. |
| `batch_size` | `int` | Number of unique seed nodes in the batch. |
| `num_nodes` | `int` | Number of sampled nodes in the batch. |
| `num_edges` | `int` | Number of sampled edges in the batch. |
| `y` | `(batch_size, ...)`, `int64` *(optional)* | Labels for seed nodes. |

---

## Benchmarks

Unless noted otherwise, timings are medians over 10 measured repeats after 3 warmup epochs, using 20,000 training seeds, fanouts `[10, 10]`, and a batch size of 256. Reproduce these measurements with [`examples/benchmark_full.py`](./examples/benchmark_full.py).

Sampling uses Rayon when a hop has at least 512 frontier nodes and an estimated
8,192 or more sampled edges. Parallel sampling uses chunks of at least 32
targets. Feature gathering switches to Rayon at 65,536 values and processes
rows in 32-row chunks. These are internal heuristics, not API guarantees, and
may behave differently across hardware and workloads.

### 1. Controlled Equivalence

Both loaders were run with the same input seeds and workload settings. The following table reports median batch sizes across 79 batches from the four-thread `ogbn-products` run, along with tensor layout:

| Loader | Median nodes per batch | Median edges per batch | `x` dtype / contiguous | `edge_index` dtype / contiguous |
| --- | ---: | ---: | --- | --- |
| **Rill** | 24,659 | 27,591 | `float32` / `True` | `int64` / `True` |
| **PyG (`pyg_lib`)** | 24,687 | 27,566 | `float32` / `True` | `int64` / `True` |
| **Ratio (Rill / PyG)** | **0.999×** | **1.001×** | **Match** | **Match** |

### 2. `ogbn-products` (2,449,029 nodes, 123,718,280 edges)

| Rill threads | PyG workers | Rill loader | PyG loader | Loader speedup (PyG/Rill) | Rill E2E | PyG E2E | E2E speedup (PyG/Rill) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 554 ms | 5,071 ms | **9.15×** | 1,246 ms | 5,979 ms | **4.80×** |
| 4 | 4 | 425 ms | 3,626 ms | **8.53×** | 1,138 ms | 3,913 ms | **3.44×** |
| 8* | 8 | 495 ms | 5,174 ms | 10.45× | 1,197 ms | 5,556 ms | 4.64× |
| 16* | 16 | 518 ms | 9,246 ms | 17.87× | 1,216 ms | 9,279 ms | 7.63× |
| 32* | 32 | 535 ms | 21,364 ms | 39.90× | 1,278 ms | 22,152 ms | 17.33× |

### 3. `ogbn-arxiv` (169,343 nodes, 1,166,243 edges)

The median subgraph sizes were 3,472 vs. 3,466 nodes per batch (1.002×) and 3,819 vs. 3,806 edges per batch (1.003×). Both loaders produced contiguous `float32` features and contiguous `int64` edge indices.

| Threads | Rill loader | PyG loader | Loader speedup | Rill E2E | PyG E2E | E2E speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 83.4 ms | 690.4 ms | **8.27×** | 337.3 ms | 964.7 ms | **2.86×** |
| 4 | 67.8 ms | 818.6 ms | **12.07×** | 326.9 ms | 1,135.5 ms | **3.47×** |
| 8\* | 81.2 ms | 1,521.7 ms | 18.74× | 329.4 ms | 1,833.3 ms | 5.56× |

*\*The Kaggle host had 4 vCPUs. PyTorch warned that using more than 4 DataLoader workers could reduce performance or cause instability. The 8-, 16-, and 32-thread rows are therefore oversubscribed; they do not measure scaling on hosts with 8, 16, or 32 CPU cores. PyG worker counts match the Rill thread counts, so the PyG results at these settings are also affected by oversubscription.*

`E2E` measures a full training epoch: batch loading, host-to-device transfer, and a two-layer GraphSAGE model (hidden size 256), including forward pass, loss calculation, backpropagation, and optimizer step. At four threads on `ogbn-products`, transfer took 552 ms with PyG and 187 ms with Rill. PyG's multi-worker inter-process communication (IPC) and CPU contention can also affect transfer and model timings. Compare E2E totals as measurements of these configurations, not as isolated model-performance results.

### 4. Peak Host Memory & Construction (`ogbn-products`)

| Metric | Threads | Rill | PyG | Difference (Rill vs. PyG) |
| --- | ---: | ---: | ---: | ---: |
| **Peak RSS** (baseline 7,465 MB) | 1 | 7,465 MB | 10,736 MB | **3.27 GB (30%) less** |
| **Peak RSS** (baseline 3,782 MB) | 4 | 5,291 MB | 9,087 MB | **3.80 GB (42%) less** |
| **Loader construction** (one-time) | 1 | 11.99 s | 10.69 s | Rill +1.30 s |
| **Loader construction** (one-time) | 4 | 10.74 s | 6.59 s | Rill +4.15 s |

Rill builds its CSC index during loader construction and borrows contiguous `float32` node and edge feature buffers without copying. PyG defers part of its setup until iteration. At four threads, Rill's additional construction time of about 4.15 seconds is recovered in approximately 1.3 training epochs.

<details>
<summary><strong>Test environment</strong></summary>

- **CPU:** Intel Xeon @ 2.00 GHz, 4 vCPUs
- **RAM:** 31 GB
- **GPU:** 2× Tesla T4 (15 GB each)
- **OS:** Linux 6.18.55+ (`x86_64`, `glibc` 2.39)
- **Stack:** Python 3.13, PyTorch `2.11.0+cu130`, PyG `2.8.1`, `pyg_lib`, CUDA `13.0`
- **Host:** Kaggle Notebook (GPU T4 ×2)

</details>

---

## Scope & Limitations

| Area | Status |
| --- | --- |
| Homogeneous in-memory graphs (`x`, `edge_index`, optional `edge_attr`, `y`) | Supported |
| Zero-copy feature buffer borrowing (`float32` `x` & `edge_attr`) | Supported |
| Multi-hop inbound sampling (`num_neighbors`, `-1` all-neighbors, `replace=True`) | Supported |
| Drop-in `RillBatch` (`batch.x`, `batch["x"]`, `batch.to(device)`) & `len(loader)` | Supported |
| Heterogeneous graphs (`HeteroData`) | Supported |
| Homogeneous edge-centric sampling (`RillLinkLoader`, caller-supplied links) | Supported |
| PyG `LinkNeighborLoader` API parity and heterogeneous link sampling | Planned (Phase 2) |
| Out-of-core / disk-backed graphs (e.g., `ogbn-papers100M`) | Planned (Phase 3) |
| 16+ core scaling and GPU occupancy | Thread sweep measured on a 4-vCPU Kaggle host; scaling on 16+ CPU cores and GPU occupancy remain unverified |

---

## Reproducing Benchmarks

Install the development and OGB benchmark dependencies, along with a compatible `pyg_lib` or `torch_sparse` build:

```bash
python -m pip install ".[dev,benchmark]"
```

Run the full thread-count sweep and collect end-to-end GraphSAGE timings:

```bash
python -m examples.benchmark_full \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --warmup 3 \
  --repeats 10 \
  --sweep \
  --sweep-threads 1,4,8,16,32 \
  --e2e
```

For a quick single-thread benchmark on Cora:

```bash
python -m examples.benchmark_loader \
  --dataset cora \
  --warmup 3 \
  --repeats 10 \
  --threads 1
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) for development setup, Rust/Python test commands, and benchmark methodology.

The default sweep tests 1, 4, 8, 16, and 32 threads. Choose other thread counts
with `--sweep-threads`. Counts above the host's available CPU capacity measure
oversubscription, not additional-core scaling.

---

## Roadmap

- Weighted neighbor sampling and broader PyG `LinkNeighborLoader` compatibility
- Out-of-core / memory-mapped graph storage for `ogbn-papers100M`
- 16+ core scaling and `Reddit` benchmarks

---

## AI Disclosure

AI tools assisted with parts of Rill's implementation, tests, benchmarks, and documentation. The project maintainer directs the architecture and design and is responsible for reviewing the project.

## License

Rill is dual-licensed. You may use it under the terms of either the [MIT License](./LICENSE-MIT) or the [Apache License, Version 2.0](./LICENSE-APACHE).

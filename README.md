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

Rill accelerates mini-batch GNN data loading by moving graph storage, multi-hop neighbor sampling, feature gathering, and batch assembly into a native Rust core. The Python GIL is released during all native work, and batches are handed to PyTorch via zero-copy DLPack tensors.

On `ogbn-products` (2.4M nodes, 124M edges) and `ogbn-arxiv` (169K nodes, 1.17M edges) with a 2-layer GraphSAGE model, Rill delivers:

- **8.2–12.1× faster** batch loading than PyG `NeighborLoader` (at 4 threads)
- **3.3–4.6× faster** end-to-end training epochs on `ogbn-products` (loader + transfer + model)
- **3.80 GB (42%) lower** peak host memory on `ogbn-products`
- **1.000–1.003× equivalent** subgraph sizes and identical tensor layouts (`float32` / `int64`, contiguous)

> [!NOTE]
> Rill is not a full replacement for PyTorch Geometric. You still use PyG or PyTorch for your GNN layers (`SAGEConv`, `GCNConv`, etc.); Rill replaces `NeighborLoader` for in-memory homogeneous node-level graphs.

---

## Installation

```bash
pip install rill-gnn
```

To build from source (requires a stable Rust toolchain):

```bash
python -m pip install .
```

**Requirements:** Python 3.8+, PyTorch 2.0+, NumPy 1.22+.

---

## Quick Start

`RillLoader` accepts any mapping or object (such as a PyG `Data` object) with `edge_index`, `x`, and optional `edge_attr` and `y`:

```python
import torch.nn.functional as F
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
    batch = batch.to(device)
    out = model(batch.x, batch.edge_index)
    loss = F.cross_entropy(out[: batch.batch_size], batch.y.view(-1))
    loss.backward()
```

### API Reference

`RillLoader(data, num_neighbors, batch_size=1024, shuffle=True, seed=42, input_nodes=None, replace=False)`

- Supports `len(loader)` (e.g., for `tqdm` progress bars) and deterministic per-epoch shuffling.
- `num_neighbors` accepts positive integers or `-1` (sample all inbound neighbors at that hop).
- `input_nodes` accepts node IDs or a boolean mask.
- `replace=True` enables sampling with replacement.

Each iteration yields a `RillBatch` supporting both attribute access (`batch.x`, `batch.to(device)`, `batch.num_nodes`, `batch.num_edges`) and dictionary access (`batch["x"]`):

| Field | Shape / Type | Description |
| --- | --- | --- |
| `x` | `(num_sampled_nodes, num_features)` `float32` | Node features for the sampled subgraph. |
| `edge_index` | `(2, num_sampled_edges)` `int64` | Local `[source, target]` inbound edges (`source -> target`). |
| `edge_attr` | `(num_sampled_edges, ...)` `float32` *(optional)* | Edge features for the sampled edges. |
| `n_id` | `(num_sampled_nodes,)` `int64` | Original graph node IDs. |
| `batch_size` | `int` | Number of unique seed nodes at the start of the batch. |
| `num_nodes` | `int` | Total number of sampled nodes in the batch. |
| `num_edges` | `int` | Total number of sampled edges in the batch. |
| `y` | `(batch_size, ...)` `int64` *(optional)* | Labels for the seed nodes only. |

---

## Benchmarks

All timings are medians over 10 timed repeats after 3 warmup epochs (`20,000` training seeds, fanout `[10, 10]`, batch size `256`).
Reproduce with [`examples/benchmark_full.py`](./examples/benchmark_full.py).

### 1. Controlled Equivalence

Both loaders sample the same workload and emit identical tensor formats (medians across all 79 batches on `ogbn-products`):

| Loader | Median nodes / batch | Median edges / batch | `x` dtype / contiguous | `edge_index` dtype / contiguous |
| --- | ---: | ---: | --- | --- |
| **Rill** | 24,659 | 27,591 | `float32` / `True` | `int64` / `True` |
| **PyG (`pyg_lib`)** | 24,659 | 27,574 | `float32` / `True` | `int64` / `True` |
| **Ratio (Rill / PyG)** | **1.000×** | **1.001×** | **Match** | **Match** |

### 2. `ogbn-products` (2,449,029 nodes, 123,718,280 edges)

| Threads | Rill loader | PyG loader | Loader speedup | Rill E2E | PyG E2E | E2E speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 566 ms | 4,925 ms | **8.71×** | 1,262 ms | 5,822 ms | **4.61×** |
| 4 | 418 ms | 3,452 ms | **8.25×** | 1,121 ms | 3,744 ms | **3.34×** |
| 8\* | 448 ms | 4,867 ms | 10.87× | 1,152 ms | 5,250 ms | 4.56× |

### 3. `ogbn-arxiv` (169,343 nodes, 1,166,243 edges)

Equivalence: `3,472` vs `3,466` nodes/batch (`1.002×`), `3,819` vs `3,806` edges/batch (`1.003×`), identical `float32` / `int64` contiguous tensors.

| Threads | Rill loader | PyG loader | Loader speedup | Rill E2E | PyG E2E | E2E speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 83.4 ms | 690.4 ms | **8.27×** | 337.3 ms | 964.7 ms | **2.86×** |
| 4 | 67.8 ms | 818.6 ms | **12.07×** | 326.9 ms | 1,135.5 ms | **3.47×** |
| 8\* | 81.2 ms | 1,521.7 ms | 18.74× | 329.4 ms | 1,833.3 ms | 5.56× |

*\*Oversubscribed: 8 workers on a 4-core CPU; included to illustrate contention behavior rather than as a scaling point.*

`E2E` measures the full training epoch: batch loading + host-to-device transfer + 2-layer GraphSAGE (`hidden=256`) forward, loss, backward, and optimizer step. Only E2E totals are compared head-to-head; PyG's multi-worker IPC and background CPU contention affect both transfer (`562 ms` vs `185 ms` at 4 threads on `ogbn-products`) and model execution.

### 4. Peak Host Memory & Construction (`ogbn-products`)

| Metric | Threads | Rill | PyG | Delta |
| --- | ---: | ---: | ---: | ---: |
| **Peak RSS** (baseline 7,466 MB) | 1 | 7,466 MB | 10,793 MB | **-3.33 GB (-31%)** |
| **Peak RSS** (baseline 3,766 MB) | 4 | 5,291 MB | 9,087 MB | **-3.80 GB (-42%)** |
| **Loader construction** (one-time) | 1 | 12.07 s | 10.52 s | +1.54 s |
| **Loader construction** (one-time) | 4 | 10.25 s | 6.33 s | +3.93 s |

Rill eagerly builds its CSC index in parallel and borrows contiguous `float32` node/edge feature buffers without copying, whereas PyG defers part of its setup to the first iteration. At 4 threads, Rill's extra `~3.93 s` construction cost is recovered in **~1.3 epochs**.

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
| Heterogeneous graphs (`HeteroData`) & link prediction (`LinkNeighborLoader`) | Planned (Phase 2) |
| Out-of-core / disk-backed graphs (e.g., `ogbn-papers100M`) | Planned (Phase 3) |
| 16+ core scaling & GPU SM occupancy benchmarks | Not yet benchmarked |

---

## Reproducing Benchmarks

Install the development and OGB benchmark extras (plus a compatible `pyg_lib` or `torch_sparse` build):

```bash
python -m pip install ".[dev,benchmark]"
```

Run the full multi-thread sweep with end-to-end GraphSAGE timing:

```bash
python -m examples.benchmark_full \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --warmup 3 \
  --repeats 10 \
  --sweep \
  --e2e
```

For a quick single-thread check on Cora:

```bash
python -m examples.benchmark_loader --dataset cora --warmup 3 --repeats 10 --threads 1
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) for development setup, Rust/Python test commands, and benchmark methodology.

---

## Roadmap

- Heterogeneous graph (`HeteroData`) and edge-centric (`LinkNeighborLoader`) sampling
- Out-of-core / memory-mapped graph storage for `ogbn-papers100M`
- 16+ core scaling and `Reddit` benchmarks

---

## AI Disclosure

Rill was built with significant assistance from AI coding tools. Architecture, design decisions, and research direction are human-driven; implementation, tests, benchmarks, and documentation were developed collaboratively with AI pair-programming. All code has been reviewed and tested by the author.

## License

Dual-licensed under either the [MIT License](./LICENSE-MIT) or the [Apache License, Version 2.0](./LICENSE-APACHE), at your option.

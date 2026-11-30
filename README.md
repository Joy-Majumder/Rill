# Rill

**Rust-backed neighbor sampling for PyTorch.**

Rill is an early-stage graph data-loading library. Its native Rust core builds
compressed graph indexes, samples inbound multi-hop neighborhoods, and gathers
node features. A PyO3 extension exposes batches to Python and PyTorch.

Rill is experimental and is **not a drop-in replacement** for every
`torch_geometric.loader.NeighborLoader` feature. Performance depends on graph
structure, batch configuration, hardware, and thread settings. The published
benchmark script is provided to measure those trade-offs; no general speedup
claim is made.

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

## Install

Install from a local checkout. A working Rust toolchain is required to build the
native extension.

```bash
python -m pip install .
```

The package requires Python 3.8+, PyTorch 2.0+, and NumPy 1.22+. Rust stable is
recommended.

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
For Cora:

```bash
python -m examples.benchmark_cora \
  --dataset cora \
  --warmup 3 \
  --repeats 10 \
  --threads 1
```

For a deterministic subset of `ogbn-products` training seeds, install the OGB
extra and run:

```bash
python -m pip install ".[dev,benchmark]"
python -m examples.benchmark_cora \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --warmup 3 \
  --repeats 10 \
  --threads 1
```

The benchmark alternates which loader runs first and reports median, sample
standard deviation, minimum, and maximum epoch times. `--threads` sets both
PyTorch intra-op and Rill's Rayon thread counts; PyG uses `num_workers=0`.
Report the full output, including dataset, seed count, backend, and runtime
versions. Compare results only when the workload and environment match.

For PyTorch versions that use restricted checkpoint loading by default, the
OGB path allowlists the PyG storage classes required by its processed graph.
It does not opt into unrestricted pickle loading.

This is a CPU loader benchmark, not an end-to-end training or GPU-utilization
benchmark. A loader-only speed ratio does not imply the same training speedup.
Results from different hosts (for example, a Mac and Kaggle) are not directly
comparable. Rill keeps the full graph and feature matrix in memory; the
in-memory implementation is not suitable for `ogbn-papers100M`.

## Development

Contributor setup, test commands, code layout, and benchmark guidance are in
[CONTRIBUTING.md](./CONTRIBUTING.md).

## License

Rill is dual-licensed under either the [MIT License](./LICENSE-MIT) or the
[Apache License, Version 2.0](./LICENSE-APACHE), at your option.

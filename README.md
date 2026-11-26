# Rill

**Stream graphs at Rust speed.**

Rill is an early-stage Rust-backed inbound neighbor sampler for PyTorch
workloads. It builds CSR/CSC graph indexes, samples compact multi-hop
subgraphs in parallel, and exposes the gathered arrays as PyTorch tensors via
NumPy's DLPack interface. Sampling and feature gathering allocate the batch;
the DLPack conversion avoids an additional copy when transferring those
arrays into PyTorch. The native sampler and feature gather release Python's
GIL while processing each batch.

Rill is not yet a drop-in replacement for every PyG `NeighborLoader` feature.
It currently supports homogeneous graphs, dense node features, optional
integer labels, and node-level seed batches. Performance and GPU-utilization
claims have not yet been benchmarked for this implementation.

## Install from source

Requires Python 3.8+, Rust, PyTorch 2.0+, and NumPy 1.22+.

```bash
python -m pip install .
```

For development, install Maturin and build the extension into the active
Python environment:

```bash
python -m pip install maturin
maturin develop
```

## Usage

`data` can be a mapping or an object (such as PyG `Data`) with `edge_index`,
`x`, and optional `y` fields. `input_nodes` selects the seed nodes to emit.
Returned batches are dictionaries containing PyTorch tensors:

```python
from rill import RillLoader

loader = RillLoader(
    data,
    num_neighbors=[10, 10],
    batch_size=1024,
    input_nodes=data.train_mask.nonzero().view(-1),
)

for batch in loader:
    # Seeds occupy the first batch["batch_size"] rows of x and model output.
    logits = model(batch["x"], batch["edge_index"])
    loss = loss_fn(logits[: batch["batch_size"]], batch["y"])
    loss.backward()
```

`edge_index` in each batch uses local node indices and inbound edge direction
(`source -> target`). `n_id` maps each local node back to its original graph
node. The first `batch_size` nodes are the unique seed nodes; `y`, when
provided, contains labels for those seed nodes only. Iterating over the loader
again starts a new epoch and reshuffles seeds when `shuffle=True`.
`input_nodes` accepts either node IDs or a boolean mask with one value per
graph node.

## Development

```bash
cargo test --workspace
python -m pip install .
```

## License

Dual-licensed under MIT or Apache 2.0 — pick whichever works for you.

---

## Transparency

This project was built with the assistance of AI. All architecture decisions, code, and documentation were reviewed by human developers.
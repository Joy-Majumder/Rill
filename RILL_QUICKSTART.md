# Using Rill in a Python Project

Rill is a Python package for sampling mini-batches from an in-memory,
homogeneous graph. Its Rust-backed sampler plugs into a PyTorch training loop;
you continue to define and run your GNN model with PyTorch or PyTorch Geometric.

## 1. Install Rill

Install the published package in the same environment as your project:

```bash
python -m pip install rill-gnn
```

The package requires Python 3.8+, PyTorch 2.0+, and NumPy 1.22+. If your
project uses a `requirements.txt`, add:

```text
rill-gnn
```

Or add it to your project dependencies in `pyproject.toml`:

```toml
[project]
dependencies = [
    "rill-gnn",
]
```

The install/distribution name is `rill-gnn`; the Python import package is
`rill`.

To install the current source checkout instead of the published package, run
this from the repository root:

```bash
python -m pip install .
```

## 2. Import and create a loader

`RillLoader` accepts a PyG `Data` object or a mapping containing `x` and
`edge_index`. The following example uses a PyG dataset:

```bash
python -m pip install torch-geometric
```

```python
import torch
from torch_geometric.datasets import Planetoid
from rill import RillLoader

dataset = Planetoid(root="data/Cora", name="Cora")
data = dataset[0]

loader = RillLoader(
    data,
    num_neighbors=[10, 10],  # sample up to 10 inbound neighbors at each hop
    batch_size=1024,
    input_nodes=data.train_mask,  # node IDs or a boolean mask
    shuffle=True,
    seed=42,
)

print(f"{len(loader)} batches per epoch")
for batch in loader:
    print(batch.x.shape, batch.edge_index.shape, batch.batch_size)
    break
```

For data that is not represented by a PyG object, provide a mapping with the
same fields:

```python
data = {
    "x": node_features,       # float32, shape (num_nodes, num_features)
    "edge_index": edge_index, # integer, shape (2, num_edges), [source, target]
    "y": node_labels,         # optional, one label per node
}
loader = RillLoader(data, num_neighbors=[10, 10], input_nodes=train_node_ids)
```

`edge_attr` is also supported as an optional per-edge feature array. `x` must
have shape `(num_nodes, num_features)`. `edge_attr` can have shape
`(num_edges,)` or `(num_edges, num_edge_features)`. Rill converts feature
arrays to `float32`; use contiguous `float32` arrays to avoid conversion
copies.

## Heterogeneous PyG graphs

`RillLoader` also accepts a PyG `HeteroData` object or a mapping with
`node_types`, `edge_types`, `x_dict`, `edge_index_dict`, and optional
`y_dict`/`edge_attr_dict` fields:

```python
from rill import RillLoader

loader = RillLoader(
    data,
    num_neighbors=[10, 10],
    batch_size=1024,
    input_nodes=("paper", data["paper"].train_mask),
)

for batch in loader:
    print(batch.x_dict)
    print(batch.edge_index_dict)
    print(batch.n_id_dict)
```

Heterogeneous batches use `x_dict`, `edge_index_dict`, `n_id_dict`, and optional
`y_dict`/`edge_attr_dict` mappings keyed by node type or edge type.

## Homogeneous link prediction

Use `RillLinkLoader` to sample neighborhoods around caller-supplied link pairs.
`data.edge_index` supplies message-passing edges; `edge_label_index` supplies
the links to predict. Remove held-out target edges from `data.edge_index` as
needed to avoid information leakage. Rill does not generate negative links.

```python
from rill import RillLinkLoader

loader = RillLinkLoader(
    data,
    num_neighbors=[10, 10],
    edge_label_index=train_edge_label_index,  # shape (2, num_links)
    edge_label=train_edge_labels,             # optional, one label per link
    batch_size=1024,  # links per batch
    shuffle=True,
    seed=42,
)

for batch in loader:
    # Link endpoints are remapped to rows in batch.x.
    print(batch.edge_label_index, batch.edge_label, batch.input_id)
```

`batch.edge_label_index` uses local node indices, `batch.n_id` maps those
indices back to original graph nodes, and `batch.input_id` identifies the
input links. Integer and floating-point link labels are supported.

## 3. Use batches in a training loop

Each yielded batch contains a compact sampled subgraph. `batch_size` marks how
many nodes at the start of `batch.x` are the seed nodes for that batch. Use
only those seed-node outputs to calculate the supervised loss:

```python
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)  # define your PyTorch/PyG model as usual
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for batch in loader:
    batch = batch.to(device)
    optimizer.zero_grad()

    logits = model(batch.x, batch.edge_index)
    loss = F.cross_entropy(
        logits[: batch.batch_size],
        batch.y,
    )
    loss.backward()
    optimizer.step()
```

This assumes the model accepts `(x, edge_index)` and that the graph has node
labels `y`. For an unsupervised task or a custom model, use the batch fields
needed by that task.

## Loader and batch reference

```python
RillLoader(
    data,
    num_neighbors,
    batch_size=1024,
    shuffle=True,
    seed=42,
    input_nodes=None,
    replace=False,
)
```

- `num_neighbors` has one non-negative fanout per hop; use `-1` to include all
  inbound neighbors at that hop.
- `input_nodes` selects seed nodes by node ID or boolean mask. If omitted, all
  graph nodes are seeds.
- `replace=True` samples with replacement.
- A new iteration over the loader starts the next epoch. Shuffled order is
  deterministic for a fixed seed.
- `len(loader)` gives the number of batches.

Each batch supports both attribute and dictionary access, such as `batch.x`
and `batch["x"]`. It can be moved to a device with `batch.to(device)`.

| Field | Meaning |
| --- | --- |
| `x` | Features of sampled nodes. |
| `edge_index` | Sampled edges as local `[source, target]` indices. |
| `n_id` | Original graph node ID corresponding to each row of `x`. |
| `batch_size` | Number of seed nodes at the start of the sampled nodes. |
| `y` | Labels for the seed nodes, when the input graph provides labels. |
| `edge_attr` | Features for sampled edges, when provided in the input graph. |

For a complete training example, see
[`examples/train_cora.py`](./examples/train_cora.py). See the
[README](./README.md) for benchmarks, scope, and limitations.

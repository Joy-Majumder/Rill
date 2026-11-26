# Rill

**Stream graphs at Rust speed.**

A "rill" is a small, fast stream — minimal, one syllable, four letters, and it describes exactly what the library does: stream graph data to your GPU without the Python bottleneck.

## The Problem

Graph Neural Network training is bottlenecked by the data loader, not the model:

- **GPU SM utilization below 38.7%** on average (dynamic GNN training on PyTorch Geometric)
- **GPU sits idle >60% of every training loop** waiting for Python to assemble the next mini-batch
- **Python GIL + multiprocessing IPC + memory duplication** make neighborhood sampling — an inherently irregular, pointer-chasing operation — the worst possible workload for pure Python

## The Solution

Rill moves the entire GNN sampling and feature-gathering pipeline into native Rust threads, then hands assembled tensors to PyTorch **without a single copy** via DLPack.

| Proven Elsewhere | What Rill Applies |
|-----------------|-------------------|
| `pyo3-dlpack` exports 1M-element tensor in **~3.2 µs** (vs ~99 µs copy) | Same DLPack handoff for graph feature tensors |
| `dataloader-rs` **4.9–6.6x faster** than PyTorch loader on vision data | Same Rust data-plane architecture for graph sampling |
| DeepL's Rust pipeline cut **memory 10x**, **latency 50x** at petabyte scale | Same `arrow-rs` + `PyO3` pattern for graph feature storage |

### Architecture

```
Python Training Loop                    Rust Core (no GIL)
─────────────────────                   ────────────────────
for batch in RillLoader(...):    ──▶   CSR/CSC Graph Store
    # drop-in replacement               │
                                        ▼
                              rayon Parallel Sampler
                                        │
                                        ▼
                              Feature Gather & Tensor Assembly
                                        │
                                        ▼
                              DLPack Capsule (zero-copy)
```

## Quick Start

```bash
pip install rill
```

```python
# Before: torch_geometric
from torch_geometric.loader import NeighborLoader
loader = NeighborLoader(data, num_neighbors=[10, 10], batch_size=1024)

# After: Rill (one import change)
from rill import RillLoader
loader = RillLoader(data, num_neighbors=[10, 10], batch_size=1024)

# Training loop unchanged
for batch in loader:
    out = model(batch.x, batch.edge_index)
    loss = loss_fn(out, batch.y)
    loss.backward()
```

## Why Rill?

- **Immediate GPU utilization gain** — Fix the <38.7% SM utilization problem, save hours per training run
- **Massive memory efficiency** — Zero-copy means large feature tensors never duplicated between Rust and Python
- **Frictionless adoption** — Same `for batch in loader:` loop, same API, one import change
- **Fills a real gap** — Image/video Rust loaders exist (`dataloader-rs`, `Vantix`, `avtensor`). GNN loaders do not.

## Installation

```bash
# Python
pip install rill

# Rust
cargo add rill
```

Requires Python 3.8+, PyTorch 2.0+, PyTorch Geometric 2.4+.

## License

Licensed under either of:
- MIT license ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

---

## Transparency

This project was built with the assistance of AI (Kilo Code / Nemotron 3 Ultra). All architecture decisions, code, and documentation were reviewed by human developers.
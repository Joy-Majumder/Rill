# Contributing to Rill

Thank you for considering a contribution. Rill is an early-stage project, so
APIs and implementation details may change. For substantial changes, open an
issue or discussion first to align on scope.

## Project layout

```text
.
├── examples/
│   ├── benchmark_loader.py  # Cora and ogbn-products loader comparison
│   └── train_cora.py       # End-to-end GCN example
├── rill-core/
│   └── src/
│       ├── graph.rs        # CSR/CSC graph and dense feature storage
│       ├── sampler.rs      # Neighbor sampling and compact subgraphs
│       └── tensor.rs       # Batch tensor assembly
├── rill-python/
│   ├── rill/               # Python loader wrapper
│   └── src/lib.rs          # PyO3 extension
└── tests/
    └── test_loader.py      # Python and PyG integration tests
```

## Development setup

Requirements:

- Python 3.8 or newer.
- A stable Rust toolchain and Cargo.
- PyTorch 2.0 or newer and NumPy 1.22 or newer.

Create and activate a virtual environment, then install the project and its
development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev]"
python -m pip install maturin
maturin develop
```

After changing Rust code, run `maturin develop` again to rebuild the Python
extension in the active environment.

## Validation

Run the Rust tests, formatter check, Clippy, and Python tests before submitting:

```bash
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
python -m pytest -q
```

The Python suite includes a PyG GCN optimizer-step integration test. Install
the development dependencies first if PyG or pytest is unavailable.

Run the Cora example when changing behavior that affects training:

```bash
python -m examples.train_cora
```

This downloads Cora on first use and needs network access.

## Benchmark methodology

Use the benchmark scripts rather than timing isolated code fragments:

```bash
python -m examples.benchmark_loader \
  --dataset cora \
  --warmup 3 \
  --repeats 10 \
  --threads 1
```

For the larger in-memory graph:

```bash
python -m pip install ".[dev,benchmark]"
python -m examples.benchmark_loader \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --warmup 3 \
  --repeats 10 \
  --threads 1
```

For the full benchmark with multi-thread scaling, end-to-end model timing,
and peak memory:

```bash
python -m examples.benchmark_full \
  --dataset ogbn-products \
  --num-seeds 20000 \
  --sweep \
  --e2e
```

PyG also requires a `pyg-lib` or `torch-sparse` build compatible with the
installed PyTorch, Python, and platform. Use the official [PyG installation
guide](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html).

For credible comparisons:

1. Keep dataset, seed IDs/count, fanouts, batch size, backend, and thread count
   identical.
2. Run both loaders in the same process and on the same host. The benchmark
   alternates execution order, warms both loaders, and reports distribution
   statistics.
3. Retain the full output: runtime versions, hardware, thread settings, setup
   times, medians, standard deviations, and ranges.
4. Repeat the command in the same runtime before treating a small difference as
   a performance result.
5. Separate loader-only throughput from end-to-end training time, memory use,
   and GPU utilization. Report each metric with its own methodology.

The default `--threads 1` matches PyTorch intra-op and Rill Rayon thread counts.
Use the same explicit value when testing another setting. PyG is configured
with `num_workers=0`; disclose this when presenting results. A loader speed
ratio is specific to its workload and is not evidence of equivalent
end-to-end training speedup.

Rill stores its graph and dense features in memory. The current implementation
is intended for in-memory workloads; do not use `ogbn-papers100M` as a
benchmark target without an out-of-core design.

## Implementation guidelines

- Keep changes focused and preserve the documented loader contract.
- Put graph storage and sampling logic in `rill-core`; keep Python integration
  in `rill-python`.
- Validate input shapes and ranges at API boundaries and return clear errors.
- Add focused tests for behavior changes, including edge cases where relevant.
- Avoid performance claims based only on microbenchmarks or one run. Include the
  workload, environment, and measurement spread.
- Do not commit generated build output, virtual environments, datasets, or
  benchmark artifacts.

## Pull requests

Please include:

- A concise description of the change and its motivation.
- Tests and validation commands run.
- Benchmark methodology and complete results for performance changes.
- Any API changes or known limitations.

Keep pull requests scoped to one coherent change where possible.

# Contributing to Rill

Rill is performance-critical graph ML infrastructure. Every pull request is held to strict correctness, reproducibility, and code-quality standards.

For substantial features or architectural changes, open an issue or discussion **before** writing code to align on scope.

---

## Project Layout

```text
.
├── examples/
│   ├── benchmark_full.py     # Multi-thread sweep, E2E GraphSAGE, memory, equivalence
│   ├── benchmark_loader.py   # Single-thread loader comparison (Cora / ogbn-products)
│   └── train_cora.py         # End-to-end GCN example
├── rill-core/
│   └── src/
│       ├── graph.rs          # CSR/CSC graph and dense feature storage
│       ├── sampler.rs        # Neighbor sampling and compact subgraphs
│       └── tensor.rs         # Batch tensor assembly
├── rill-python/
│   ├── rill/                 # Python RillLoader and RillBatch wrappers
│   └── src/lib.rs            # PyO3 extension
└── tests/
    └── test_loader.py        # Python and PyG integration tests
```

---

## Development Setup

Requirements:

- Python 3.8 or newer
- Stable Rust toolchain and Cargo
- PyTorch 2.0+ and NumPy 1.22+

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev]"
```

After editing Rust code, rebuild the extension in your active environment:

```bash
python -m pip install --no-build-isolation --no-deps .
```

---

## Mandatory Validation Checks

Every PR **must** pass all four checks locally before submission. Do not open a PR with failing formatting, warnings, or skipped tests:

```bash
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
python -m pytest -q
```

If your change affects training or batch structure, also run:

```bash
python -m examples.train_cora
```

---

## Strict Engineering Standards

1. **Architecture boundaries:** Graph storage, sampling, and tensor assembly belong in `rill-core`. Keep `rill-python` strictly for PyO3 bindings, validation, and Python wrappers.
2. **Input validation:** Validate shapes, dtypes, and index ranges at API boundaries and return explicit, actionable errors—never panic on user input.
3. **Tests required:** Every bug fix must include a regression test. Every new feature must include Rust unit tests (`rill-core`) and/or Python integration tests (`tests/test_loader.py`).
4. **No scope creep:** Keep PRs focused on a single coherent change. Do not include unrelated refactors, formatting churn, or unrequested file edits.
5. **Clean repository:** Never commit build artifacts, virtual environments, `.so`/`.pyd` binaries, `.zip` archives, `__pycache__/`, datasets, or temporary benchmark outputs.

---

## Benchmark & Performance Claim Rules

Unverified or cherry-picked performance claims will be rejected. For any PR claiming a speedup or memory reduction:

1. **Use `examples/benchmark_full.py`** rather than isolated micro-snippets.
2. **Prove equivalence:** Include the `batch equivalence` and `tensor layout` lines verifying that Rill and the baseline sample equivalent subgraphs (`0.95–1.05×`) with matching dtypes and contiguity.
3. **Warm runs only:** Use `--warmup 3` and at least `--repeats 10` (never report cold `warmup=0, repeats=1` timings).
4. **Full disclosure:** Paste the complete output—CPU/RAM/GPU hardware, software versions, thread counts, construction time, peak RSS, median/stdev/percentiles, and E2E totals.
5. **No extrapolation:** Separate loader-only speedups from end-to-end training speedups, and do not generalize results to untested core counts or datasets.

---

## AI-Assisted Contributions Policy

Using AI coding tools (Claude, Gemini, Copilot, Cursor, etc.) is **allowed**, subject to strict human accountability:

1. **Strict human review required:** You must personally read, understand, and verify **every line** of code, test, and documentation in your PR. If you cannot explain why a line exists or how an edge case behaves, do not submit it.
2. **No blind copy-paste:** Contributors are 100% responsible for correctness, memory safety (`unsafe` invariants, DLPack lifetimes), error handling, and benchmark accuracy.
3. **Mandatory disclosure:** Clearly state in your PR description if AI tools were used to generate or assist with the submission.
4. **Zero-tolerance for AI slop:** Unreviewed, hallucinated, bloated, or drive-by AI PRs—including PRs with fabricated benchmark numbers or failing CI—will be closed immediately without review.

---

## Pull Request Checklist

Before opening a PR, confirm all of the following in your description:

- [ ] Concise summary of the change and motivation
- [ ] All 4 mandatory checks (`cargo fmt`, `cargo test`, `cargo clippy`, `pytest`) pass locally
- [ ] New tests added for behavior changes or bug fixes
- [ ] Complete `benchmark_full.py` output included (if performance-related)
- [ ] AI tool usage disclosed and every line human-reviewed
- [ ] No build artifacts, datasets, or unrelated files included

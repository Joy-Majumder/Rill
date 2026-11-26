"""PyTorch-facing iterable wrapper around Rill's native sampler."""

import torch

from . import _rill


class RillLoader:
    """Yield compact, inbound-sampled mini-batches as PyTorch tensors.

    ``data`` may be a mapping or an object with ``edge_index``, ``x``, and
    optional ``y`` attributes. ``input_nodes`` selects the seed nodes to emit.
    """

    def __init__(
        self,
        data,
        num_neighbors,
        batch_size=1024,
        shuffle=True,
        seed=42,
        input_nodes=None,
    ):
        self._native = _rill.RillLoader(
            data,
            num_neighbors,
            batch_size,
            shuffle,
            seed,
            input_nodes,
        )

    def __iter__(self):
        self._native.reset()
        return self

    def __next__(self):
        batch = self._native.next_batch()
        if batch is None:
            raise StopIteration
        return {
            key: torch.from_dlpack(value) if hasattr(value, "__dlpack__") else value
            for key, value in batch.items()
        }

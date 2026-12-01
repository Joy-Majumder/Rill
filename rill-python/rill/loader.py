"""PyTorch-facing iterable wrapper around Rill's native sampler."""

import torch

from . import _rill


class RillBatch(dict):
    """Mini-batch dictionary that also supports attribute access and ``.to(device)``.

    Allows both dict-style (``batch["x"]``) and PyG-style (``batch.x``) access.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    @property
    def num_nodes(self):
        return int(self["x"].size(0))

    @property
    def num_edges(self):
        return int(self["edge_index"].size(1))

    def to(self, device, *args, **kwargs):
        """Return a new ``RillBatch`` with all tensor values moved to ``device``."""
        return RillBatch(
            {
                key: value.to(device, *args, **kwargs)
                if torch.is_tensor(value)
                else value
                for key, value in self.items()
            }
        )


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
        replace=False,
    ):
        self._native = _rill.RillLoader(
            data,
            num_neighbors,
            batch_size,
            shuffle,
            seed,
            input_nodes,
            replace,
        )

    def __len__(self):
        return len(self._native)

    def __iter__(self):
        self._native.reset()
        return self

    def __next__(self):
        batch = self._native.next_batch()
        if batch is None:
            raise StopIteration
        return RillBatch(
            {
                key: torch.from_dlpack(value) if hasattr(value, "__dlpack__") else value
                for key, value in batch.items()
            }
        )

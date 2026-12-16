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
        if "x_dict" in self:
            return sum(int(tensor.size(0)) for tensor in self["x_dict"].values())
        return int(self["x"].size(0))

    @property
    def num_edges(self):
        if "edge_index_dict" in self:
            return sum(int(edge_index.size(1)) for edge_index in self["edge_index_dict"].values())
        return int(self["edge_index"].size(1))

    def to(self, device, *args, **kwargs):
        """Return a new ``RillBatch`` with all tensor values moved to ``device``."""
        def move(value):
            if torch.is_tensor(value):
                return value.to(device, *args, **kwargs)
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            return value

        return RillBatch(
            {
                key: move(value)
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
        is_heterogeneous = hasattr(data, "node_types") and hasattr(data, "edge_types")
        if isinstance(data, dict):
            is_heterogeneous = "node_types" in data and "edge_types" in data

        if is_heterogeneous:
            self._native = _rill.RillHeteroLoader(
                data,
                num_neighbors,
                batch_size,
                shuffle,
                seed,
                input_nodes,
                replace,
            )
        else:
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
        def convert(value):
            if hasattr(value, "__dlpack__"):
                return torch.from_dlpack(value)
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            return value

        return RillBatch(
            {
                key: convert(value)
                for key, value in batch.items()
            }
        )


class RillLinkLoader(RillLoader):
    """Yield sampled subgraphs around batches of homogeneous link examples.

    ``edge_label_index`` contains the source and destination node IDs for the
    links to predict. These links are separate from ``data.edge_index``, which
    supplies message-passing edges.
    """

    def __init__(
        self,
        data,
        num_neighbors,
        edge_label_index,
        edge_label=None,
        batch_size=1024,
        shuffle=True,
        seed=42,
        replace=False,
    ):
        self._native = _rill.RillLoader(
            data,
            num_neighbors,
            batch_size,
            shuffle,
            seed,
            None,
            replace,
            edge_label_index,
            edge_label,
        )

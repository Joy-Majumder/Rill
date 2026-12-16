import numpy as np
import pytest
import torch

from rill import RillLinkLoader, RillLoader


def graph_data():
    return {
        "edge_index": torch.tensor([[0, 2, 1], [1, 1, 3]], dtype=torch.long),
        "x": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        "y": torch.tensor([10, 11, 12, 13]),
    }


def test_loader_returns_compact_tensors_and_seed_labels():
    loader = RillLoader(
        graph_data(),
        num_neighbors=[2],
        batch_size=2,
        shuffle=False,
        input_nodes=[1, 3],
    )
    batch = next(iter(loader))

    assert batch["batch_size"] == 2
    node_ids = batch["n_id"].tolist()
    assert node_ids[:2] == [1, 3]
    assert set(node_ids) == {0, 1, 2, 3}
    expected_x = graph_data()["x"][node_ids]
    assert torch.equal(batch["x"], expected_x)
    assert batch["edge_index"].shape == (2, 3)
    assert batch["y"].tolist() == [11, 13]
    sampled_edges = {
        (node_ids[source], node_ids[target])
        for source, target in batch["edge_index"].t().tolist()
    }
    assert sampled_edges == {(0, 1), (2, 1), (1, 3)}


def test_loader_yields_partial_final_batch_and_resets_each_epoch():
    loader = RillLoader(
        graph_data(),
        num_neighbors=[1],
        batch_size=2,
        shuffle=False,
        input_nodes=[0, 1, 2],
    )

    first_epoch = list(loader)
    second_epoch = list(loader)
    assert [batch["batch_size"] for batch in first_epoch] == [2, 1]
    assert [batch["n_id"][: batch["batch_size"]].tolist() for batch in first_epoch] == [
        [0, 1],
        [2],
    ]
    assert [batch["n_id"][: batch["batch_size"]].tolist() for batch in second_epoch] == [
        [0, 1],
        [2],
    ]


def test_loader_accepts_boolean_seed_mask():
    loader = RillLoader(
        graph_data(),
        num_neighbors=[1],
        batch_size=4,
        shuffle=False,
        input_nodes=torch.tensor([False, True, False, True]),
    )
    batch = next(iter(loader))
    assert batch["n_id"][: batch["batch_size"]].tolist() == [1, 3]
    assert batch["y"].tolist() == [11, 13]


def test_loader_accepts_non_contiguous_numpy_inputs():
    edge_storage = np.array(
        [[0, 99, 2, 99, 1, 99], [1, 99, 1, 99, 3, 99]], dtype=np.int64
    )
    feature_storage = np.arange(16, dtype=np.float64).reshape(4, 4)
    data = {
        "edge_index": edge_storage[:, ::2],
        "x": feature_storage[:, ::2],
        "y": torch.tensor([10, 11, 12, 13]),
    }

    batch = next(
        iter(
            RillLoader(
                data,
                num_neighbors=[2],
                batch_size=2,
                shuffle=False,
                input_nodes=np.array([1, 3], dtype=np.int64),
            )
        )
    )

    assert batch["n_id"][:2].tolist() == [1, 3]
    assert batch["x"].dtype == torch.float32
    assert torch.equal(batch["x"][:2], torch.tensor([[4, 6], [12, 14]]))
    assert batch["y"].tolist() == [11, 13]


def test_loader_preserves_two_dimensional_label_shape():
    data = graph_data()
    data["y"] = torch.arange(8).reshape(4, 2)
    batch = next(
        iter(
            RillLoader(
                data,
                num_neighbors=[1],
                batch_size=2,
                shuffle=False,
                input_nodes=[1, 3],
            )
        )
    )
    assert batch["y"].tolist() == [[2, 3], [6, 7]]


def test_loader_batches_train_a_gcn():
    from torch_geometric.nn import GCNConv

    class GCN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = GCNConv(2, 4)
            self.second = GCNConv(4, 2)

        def forward(self, x, edge_index):
            return self.second(self.first(x, edge_index).relu(), edge_index)

    data = graph_data()
    data["y"] = torch.tensor([0, 1, 0, 1])
    loader = RillLoader(
        data,
        num_neighbors=[2, 2],
        batch_size=2,
        shuffle=False,
        input_nodes=[0, 1, 2, 3],
    )
    model = GCN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    seed_count = 0

    for batch in loader:
        optimizer.zero_grad()
        logits = model(batch["x"], batch["edge_index"])
        loss = torch.nn.functional.cross_entropy(
            logits[: batch["batch_size"]], batch["y"]
        )
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
        seed_count += batch["batch_size"]

    assert seed_count == 4


def test_loader_rejects_invalid_edges():
    data = graph_data()
    data["edge_index"] = torch.tensor([[4], [0]], dtype=torch.long)
    with pytest.raises(ValueError, match="outside the graph"):
        RillLoader(data, num_neighbors=[1])


def test_loader_supports_attribute_access_and_to_device():
    loader = RillLoader(
        graph_data(),
        num_neighbors=[2],
        batch_size=2,
        shuffle=False,
        input_nodes=[1, 3],
    )
    batch = next(iter(loader)).to("cpu")

    assert batch.batch_size == 2
    assert batch.num_nodes == int(batch.x.size(0))
    assert batch.num_edges == int(batch.edge_index.size(1))
    assert len(loader) == 1
    assert torch.equal(batch.x, batch["x"])
    assert torch.equal(batch.edge_index, batch["edge_index"])
    assert torch.equal(batch.n_id, batch["n_id"])
    assert torch.equal(batch.y, batch["y"])
    with pytest.raises(AttributeError):
        _ = batch.missing_key


def test_loader_supports_all_neighbors_fanout():
    loader = RillLoader(
        graph_data(),
        num_neighbors=[-1],
        batch_size=1,
        shuffle=False,
        input_nodes=[1],
    )
    batch = next(iter(loader))
    assert batch.edge_index.shape == (2, 2)

    with pytest.raises(ValueError, match="num_neighbors"):
        RillLoader(graph_data(), num_neighbors=[-2])


def test_loader_supports_sampling_with_replacement():
    loader = RillLoader(
        graph_data(),
        num_neighbors=[5],
        batch_size=1,
        shuffle=False,
        input_nodes=[1],
        replace=True,
    )
    batch = next(iter(loader))
    assert batch.edge_index.shape == (2, 5)


def test_loader_gathers_edge_attr_1d_and_2d():
    data_1d = graph_data()
    data_1d["edge_attr"] = torch.tensor([10.0, 20.0, 30.0])
    batch_1d = next(
        iter(
            RillLoader(
                data_1d,
                num_neighbors=[2],
                batch_size=2,
                shuffle=False,
                input_nodes=[1, 3],
            )
        )
    )
    assert batch_1d.edge_attr.shape == (3,)
    node_ids = batch_1d.n_id.tolist()
    edge_map = {
        (node_ids[src], node_ids[dst]): float(attr)
        for (src, dst), attr in zip(batch_1d.edge_index.t().tolist(), batch_1d.edge_attr.tolist())
    }
    assert edge_map == {(0, 1): 10.0, (2, 1): 20.0, (1, 3): 30.0}

    data_2d = graph_data()
    data_2d["edge_attr"] = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    batch_2d = next(
        iter(
            RillLoader(
                data_2d,
                num_neighbors=[2],
                batch_size=2,
                shuffle=False,
                input_nodes=[1, 3],
            )
        )
    )
    assert batch_2d.edge_attr.shape == (3, 2)


def test_dlpack_batch_survives_loader_deletion():
    import gc

    data = graph_data()
    data["edge_attr"] = torch.tensor([1.0, 2.0, 3.0])
    loader = RillLoader(
        data,
        num_neighbors=[2],
        batch_size=2,
        shuffle=False,
        input_nodes=[1, 3],
    )
    batch = next(iter(loader))
    expected_x = batch.x.clone()
    expected_edge_index = batch.edge_index.clone()
    expected_edge_attr = batch.edge_attr.clone()
    expected_y = batch.y.clone()

    del loader
    del data
    gc.collect()

    assert torch.equal(batch.x, expected_x)
    assert torch.equal(batch.edge_index, expected_edge_index)
    assert torch.equal(batch.edge_attr, expected_edge_attr)
    assert torch.equal(batch.y, expected_y)


def test_heterogeneous_loader_supports_node_and_edge_type_dicts():
    data = {
        "node_types": ["author", "paper"],
        "edge_types": [("author", "writes", "paper")],
        "x_dict": {
            "author": torch.arange(4, dtype=torch.float32).reshape(2, 2),
            "paper": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        },
        "y_dict": {"paper": torch.tensor([0, 1, 0, 1])},
        "edge_index_dict": {
            ("author", "writes", "paper"): torch.tensor(
                [[0, 1, 1], [0, 1, 3]], dtype=torch.long
            )
        },
    }

    loader = RillLoader(
        data,
        num_neighbors=[1, 1],
        batch_size=2,
        shuffle=False,
        input_nodes={"paper": [1, 3]},
    )
    batch = next(iter(loader))

    assert batch.batch_size == 2
    assert batch.n_id_dict["paper"].tolist() == [1, 3]
    assert set(batch.n_id_dict["author"].tolist()) == {1}
    assert batch.x_dict["paper"].shape == (2, 2)
    assert batch.edge_index_dict[("author", "writes", "paper")].shape == (2, 2)
    assert batch.y_dict["paper"].tolist() == [1, 1]
    assert batch.num_nodes == 3
    assert batch.num_edges == 2


def test_link_loader_batches_edges_and_maps_link_endpoints_locally():
    links = torch.tensor([[1, 0, 3], [3, 1, 2]], dtype=torch.long)
    labels = torch.tensor([1, 0, 1], dtype=torch.long)
    loader = RillLinkLoader(
        graph_data(),
        num_neighbors=[1],
        edge_label_index=links,
        edge_label=labels,
        batch_size=2,
        shuffle=False,
    )

    batches = list(loader)
    assert len(loader) == 2
    assert [batch.batch_size for batch in batches] == [2, 1]
    assert [batch.input_id.tolist() for batch in batches] == [[0, 1], [2]]
    assert [batch.edge_label.tolist() for batch in batches] == [[1, 0], [1]]

    for batch in batches:
        local_links = batch.edge_label_index.t().tolist()
        original_nodes = batch.n_id.tolist()
        expected_links = links[:, batch.input_id].t().tolist()
        assert [
            (original_nodes[src], original_nodes[dst]) for src, dst in local_links
        ] == [tuple(link) for link in expected_links]

    assert [batch.batch_size for batch in list(loader)] == [2, 1]


def test_link_loader_preserves_float_multitarget_labels():
    links = torch.tensor([[0, 2], [3, 0]], dtype=torch.long)
    labels = torch.tensor([[0.25, 0.75], [1.0, 0.0]], dtype=torch.float32)
    batch = next(
        iter(
            RillLinkLoader(
                graph_data(),
                num_neighbors=[1],
                edge_label_index=links,
                edge_label=labels,
                batch_size=2,
                shuffle=False,
            )
        )
    )

    assert batch.edge_label.dtype == torch.float32
    assert torch.equal(batch.edge_label, labels)
    assert batch.edge_label_index.shape == (2, 2)


def test_link_loader_rejects_invalid_link_indices_and_labels():
    with pytest.raises(ValueError, match="edge_label_index"):
        RillLinkLoader(
            graph_data(),
            num_neighbors=[1],
            edge_label_index=torch.tensor([[0], [4]]),
        )

    with pytest.raises(ValueError, match="edge_label"):
        RillLinkLoader(
            graph_data(),
            num_neighbors=[1],
            edge_label_index=torch.tensor([[0, 1], [1, 2]]),
            edge_label=torch.tensor([1]),
        )

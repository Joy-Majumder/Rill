#!/usr/bin/env python
"""Example: Train a simple GCN on Cora using RillLoader."""

import os

import certifi

# Some macOS Python installations do not configure OpenSSL's CA bundle.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from rill import RillLoader

dataset = Planetoid(root="/tmp/Cora", name="Cora")
data = dataset[0]

loader = RillLoader(
    data,
    num_neighbors=[10, 10],
    batch_size=1024,
    shuffle=True,
    input_nodes=data.train_mask.nonzero().view(-1),
)

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GCN(dataset.num_features, 64, dataset.num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

model.train()
for epoch in range(1, 101):
    total_loss = 0
    for batch in loader:
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        optimizer.zero_grad()
        out = model(batch["x"], batch["edge_index"])
        loss = F.cross_entropy(out[: batch["batch_size"]], batch["y"])
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch:03d}, Loss: {total_loss:.4f}")

model.eval()
with torch.no_grad():
    out = model(data.x.to(device), data.edge_index.to(device))
    pred = out.argmax(dim=1)
    acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean()
    print(f"Test Accuracy: {acc:.4f}")
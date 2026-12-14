"""Unit tests for GraphSense Week 4 GNN pipeline, models, and leakage guards.

Covers (Task 8):
  1. Zero-hop check: SupplyChainGCN(L=0) matches NodeMLP(L=0) identically.
  2. Permutation equivariance: shuffling node ordering permutes predictions identically.
  3. No test-set access during training: test_dataset.access_count == 0 after training.
  4. Snapshot edge alignment: snapshot edge_index/edge_weight match edges.csv & meta.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from graphsense.data import load_dataset
from graphsense.gnn_data import build_gnn_datasets, make_dataloaders
from graphsense.models import NodeMLP, SupplyChainGCN
from graphsense.train_gnn import train_single_model
from graphsense.utils import get_project_root, set_seed


@pytest.fixture(autouse=True)
def run_around_tests():
    set_seed(42)
    torch.manual_seed(42)
    yield


def get_seed42_data():
    root = get_project_root()
    seed_dir = root / "data" / "seed_42"
    if not seed_dir.exists():
        pytest.skip(f"Data directory {seed_dir} does not exist.")
    return load_dataset(seed_dir), seed_dir


def test_zero_hop_gcn_equals_mlp():
    """Verify SupplyChainGCN(L=0) produces identical logits to NodeMLP(L=0)."""
    data, _ = get_seed42_data()
    ds = build_gnn_datasets(data)
    snap = ds["train"][0]

    mlp = NodeMLP(in_dim=ds["num_features"], hidden_dim=32, num_layers=0, dropout=0.0)
    gcn = SupplyChainGCN(in_dim=ds["num_features"], hidden_dim=32, num_layers=0, dropout=0.0, direction="upstream")

    # Copy weights from MLP to GCN (input_proj and head)
    gcn.input_proj.load_state_dict(mlp.input_proj.state_dict())
    gcn.head.load_state_dict(mlp.head.state_dict())

    mlp.eval()
    gcn.eval()
    with torch.no_grad():
        out_mlp = mlp(snap.x)
        out_gcn = gcn(snap.x, snap.edge_index, snap.edge_weight)

    torch.testing.assert_close(out_mlp, out_gcn, rtol=1e-6, atol=1e-6)


def test_gcn_permutation_equivariant():
    """Verify shuffling node ordering permutes GCN predictions identically."""
    data, _ = get_seed42_data()
    ds = build_gnn_datasets(data)
    snap = ds["train"][10]
    n_nodes = snap.x.shape[0]

    gcn = SupplyChainGCN(in_dim=ds["num_features"], hidden_dim=32, num_layers=2, dropout=0.0, direction="upstream")
    gcn.eval()

    rng = np.random.default_rng(123)
    perm = torch.from_numpy(rng.permutation(n_nodes)).long()
    inv_perm = torch.argsort(perm)

    x_perm = snap.x[perm]
    edge_index_perm = inv_perm[snap.edge_index]

    with torch.no_grad():
        out_orig = gcn(snap.x, snap.edge_index, snap.edge_weight)
        out_perm = gcn(x_perm, edge_index_perm, snap.edge_weight)

    torch.testing.assert_close(out_orig[perm], out_perm, rtol=1e-5, atol=1e-5)


def test_no_test_access_during_training():
    """Verify test_dataset.access_count remains 0 throughout training & val tuning."""
    data, _ = get_seed42_data()
    ds = build_gnn_datasets(data)
    train_loader, val_loader, test_loader = make_dataloaders(ds, batch_size=32)

    assert ds["test"].access_count == 0
    model = SupplyChainGCN(in_dim=ds["num_features"], hidden_dim=32, num_layers=1, dropout=0.1)
    _ = train_single_model(
        model, train_loader, val_loader,
        target="y_onset_next_7d", max_epochs=2, patience=2, seed=0,
    )
    assert ds["train"].access_count > 0
    assert ds["val"].access_count > 0
    assert ds["test"].access_count == 0, (
        f"Test dataset was accessed {ds['test'].access_count} times during training!"
    )


def test_snapshot_edge_alignment():
    """Verify snapshot edge_index and edge_weight match edges.csv exactly."""
    data, seed_dir = get_seed42_data()
    edges_df = pd.read_csv(seed_dir / "edges.csv")
    ds = build_gnn_datasets(data, edge_mode="normal")
    snap = ds["train"][0]

    expected_src = torch.from_numpy(edges_df["src"].values).long()
    expected_dst = torch.from_numpy(edges_df["dst"].values).long()
    expected_w = torch.from_numpy(edges_df["dependency_weight"].values).float()

    assert torch.equal(snap.edge_index[0], expected_src)
    assert torch.equal(snap.edge_index[1], expected_dst)
    torch.testing.assert_close(snap.edge_weight, expected_w, rtol=1e-5, atol=1e-5)


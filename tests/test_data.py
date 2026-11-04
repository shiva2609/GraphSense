"""Unit tests and sanity checks for GraphSense supply chain dataset.

Validates:
1. Directed acyclic graph (DAG) structure and echelon hierarchy (checking skip edges).
2. Buyer dependency weights summing to 1.
3. No isolated nodes in the network.
4. Non-overlapping temporal splits and absence of label leakage across split boundaries.
5. Consistency between PyG tensor shapes and meta.json specifications.
6. Reversible missingness imputation.
"""

from pathlib import Path
from typing import List, Tuple

import networkx as nx
import numpy as np
import pytest
import torch

from graphsense.data import get_split_day_indices, load_dataset, load_raw_tensors_and_meta, revert_imputation
from graphsense.utils import get_project_root, set_seed

# Seeds generated as part of task 2
TEST_SEEDS = [42, 43, 44]


@pytest.fixture(autouse=True)
def run_around_tests():
    """Ensure determinism across test runs."""
    set_seed(42)
    yield


def get_seed_dir(seed: int) -> Path:
    """Return path to data directory for a given seed."""
    root = get_project_root()
    seed_dir = root / "data" / f"seed_{seed}"
    if not seed_dir.exists():
        pytest.skip(f"Data directory {seed_dir} does not exist. Run scripts/make_data.sh first.")
    return seed_dir


@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_tensor_shapes_match_meta(seed: int):
    """Verify that all tensor dimensions in graph_tensors.npz match meta.json."""
    seed_dir = get_seed_dir(seed)
    tensors, meta, _ = load_raw_tensors_and_meta(seed_dir)

    expected_shapes = meta["shapes"]

    # Dynamic features shape: [T, N, F]
    assert list(tensors["x_dyn"].shape) == expected_shapes["x_dyn"], (
        f"x_dyn shape mismatch: {tensors['x_dyn'].shape} vs {expected_shapes['x_dyn']}"
    )

    # Static node features shape: [N, F_static]
    assert list(tensors["x_static"].shape) == expected_shapes["x_static"], (
        f"x_static shape mismatch: {tensors['x_static'].shape} vs {expected_shapes['x_static']}"
    )

    # Edge attributes shape: [E, F_edge]
    assert list(tensors["edge_attr"].shape) == expected_shapes["edge_attr"], (
        f"edge_attr shape mismatch: {tensors['edge_attr'].shape} vs {expected_shapes['edge_attr']}"
    )

    # Edge index shape: [2, E]
    assert list(tensors["edge_index"].shape) == expected_shapes["edge_index"], (
        f"edge_index shape mismatch: {tensors['edge_index'].shape} vs {expected_shapes['edge_index']}"
    )

    # Labels shape: [T, N]
    t_dim, n_dim, _ = expected_shapes["x_dyn"]
    assert tensors["y_disrupt"].shape == (t_dim, n_dim)
    assert tensors["y_onset"].shape == (t_dim, n_dim)
    assert tensors["y_severity"].shape == (t_dim, n_dim)
    assert tensors["disrupted_now"].shape == (t_dim, n_dim)

    # Split and label_valid shape: [T]
    assert tensors["split"].shape == (t_dim,)
    assert tensors["label_valid"].shape == (t_dim,)


@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_graph_is_dag_and_tier_structure(seed: int):
    """Verify graph is a DAG, edges flow supplier -> customer, and report skip edges.

    Generator echelons:
        0: raw_material
        1: component_supplier
        2: manufacturer
        3: distribution_center
        4: retailer
    """
    seed_dir = get_seed_dir(seed)
    data = load_dataset(seed_dir)

    # Build NetworkX DiGraph
    edge_index = data.edge_index.cpu().numpy()
    g = nx.DiGraph()
    g.add_nodes_from(range(data.num_nodes))
    edges: List[Tuple[int, int]] = list(zip(edge_index[0], edge_index[1]))
    g.add_edges_from(edges)

    # 1. Graph is directed and acyclic
    assert nx.is_directed_acyclic_graph(g), "Supply chain graph contains cycles; must be a DAG."

    # 2. Extract node echelons from static features (first 5 columns are one-hot echelon)
    echelons = torch.argmax(data.x[:, :5], dim=1).cpu().numpy()

    # 3. Analyze edge echelon spans (check for skip edges)
    src_nodes = edge_index[0]
    dst_nodes = edge_index[1]
    src_ech = echelons[src_nodes]
    dst_ech = echelons[dst_nodes]

    ech_diff = dst_ech - src_ech

    # In a forward supply chain, suppliers must precede customers
    assert np.all(ech_diff > 0), "All edges must point forward from upstream to downstream tiers."

    # Check for skip edges (where dst_ech > src_ech + 1)
    skip_edges = np.where(ech_diff > 1)[0]
    reverse_edges = np.where(ech_diff <= 0)[0]

    assert len(reverse_edges) == 0, f"Found {len(reverse_edges)} non-forward edges."
    # The synthetic generator creates edges strictly between adjacent tiers k -> k+1
    print(f"\n[Seed {seed}] Total edges: {len(src_nodes)}, Skip edges (span > 1): {len(skip_edges)}")
    assert len(skip_edges) == 0, (
        f"Generator produced {len(skip_edges)} skip edges between non-adjacent tiers; expected 0."
    )
    assert np.all(ech_diff == 1), "All edges in the generator connect adjacent tiers k -> k+1."


@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_buyer_dependency_weights_sum_to_one(seed: int):
    """Verify that for every buyer (customer node), its inbound dependency weights sum to 1."""
    seed_dir = get_seed_dir(seed)
    data = load_dataset(seed_dir)

    edge_index = data.edge_index.cpu().numpy()
    dst_nodes = edge_index[1]

    # Column index 2 of edge_attr is dependency_weight (see meta['edge_features'])
    dep_weight_idx = data.meta["edge_features"].index("dependency_weight")
    weights = data.edge_attr[:, dep_weight_idx].cpu().numpy()

    # All weights must be non-negative
    assert np.all(weights >= 0.0), "Dependency weights must be non-negative."

    # Group by customer (dst)
    unique_buyers = np.unique(dst_nodes)
    weight_sums = np.bincount(dst_nodes, weights=weights, minlength=data.num_nodes)[unique_buyers]

    np.testing.assert_allclose(
        weight_sums,
        1.0,
        rtol=1e-5,
        atol=1e-5,
        err_msg="Inbound dependency weights do not sum to 1 for all buyers.",
    )


@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_no_isolated_nodes(seed: int):
    """Verify that no node in the supply chain is disconnected (total degree > 0)."""
    seed_dir = get_seed_dir(seed)
    data = load_dataset(seed_dir)

    edge_index = data.edge_index.cpu().numpy()
    in_degrees = np.bincount(edge_index[1], minlength=data.num_nodes)
    out_degrees = np.bincount(edge_index[0], minlength=data.num_nodes)
    total_degrees = in_degrees + out_degrees

    isolated = np.where(total_degrees == 0)[0]
    assert len(isolated) == 0, f"Found {len(isolated)} isolated nodes with 0 total degree: {isolated}"

    # Upstream source nodes (raw materials, echelon 0) must have out_degree > 0
    echelons = torch.argmax(data.x[:, :5], dim=1).cpu().numpy()
    raw_material_nodes = np.where(echelons == 0)[0]
    assert np.all(out_degrees[raw_material_nodes] > 0), "All raw material nodes must supply downstream nodes."

    # Downstream sink nodes (retailers, echelon 4) must have in_degree > 0
    retailer_nodes = np.where(echelons == 4)[0]
    assert np.all(in_degrees[retailer_nodes] > 0), "All retailer nodes must receive from upstream nodes."


@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_splits_no_overlap_and_no_leakage(seed: int):
    """Verify temporal splits are strictly non-overlapping and free of label leakage.

    Detailed boundary check:
    - Labels look ahead H = 7 days.
    - If purge_boundary_leakage is True:
        max(train_days) + horizon < min(val_days)
        max(val_days) + horizon < min(test_days)
    - All test days have valid labels (test_day + horizon < T).
    """
    seed_dir = get_seed_dir(seed)
    tensors, _, config = load_raw_tensors_and_meta(seed_dir)

    horizon = config.get("horizon", 7)
    split_indices = get_split_day_indices(
        split=tensors["split"],
        label_valid=tensors["label_valid"],
        horizon=horizon,
        purge_boundary_leakage=True,
    )

    tr_days = split_indices["train"]
    va_days = split_indices["val"]
    te_days = split_indices["test"]
    purged_tr = split_indices["purged_train_leakage"]
    purged_va = split_indices["purged_val_leakage"]

    # 1. Non-empty splits
    assert len(tr_days) > 0, "Train split is empty."
    assert len(va_days) > 0, "Val split is empty."
    assert len(te_days) > 0, "Test split is empty."

    # 2. Mutually disjoint day sets
    tr_set, va_set, te_set = set(tr_days), set(va_days), set(te_days)
    assert len(tr_set & va_set) == 0, "Train and val day sets overlap!"
    assert len(va_set & te_set) == 0, "Val and test day sets overlap!"
    assert len(tr_set & te_set) == 0, "Train and test day sets overlap!"

    # 3. Monotonic ordering in time
    assert max(tr_days) < min(va_days), "Train days must strictly precede validation days."
    assert max(va_days) < min(te_days), "Validation days must strictly precede test days."

    # 4. Zero label leakage across boundaries
    # The last training day's lookahead horizon (t + horizon) must strictly precede val start
    assert max(tr_days) + horizon < min(va_days), (
        f"Leakage detected: max train day {max(tr_days)} + H={horizon} ({max(tr_days) + horizon}) "
        f"reaches into validation start day {min(va_days)}."
    )

    # The last validation day's lookahead horizon must strictly precede test start
    assert max(va_days) + horizon < min(te_days), (
        f"Leakage detected: max val day {max(va_days)} + H={horizon} ({max(va_days) + horizon}) "
        f"reaches into test start day {min(te_days)}."
    )

    # Exactly H days were purged from train and val
    assert len(purged_tr) == horizon, f"Expected {horizon} purged train days, got {len(purged_tr)}"
    assert len(purged_va) == horizon, f"Expected {horizon} purged val days, got {len(purged_va)}"

    # 5. All test days must have label_valid == True
    assert np.all(tensors["label_valid"][te_days]), "Test split contains days with invalid/uncomputed labels."


@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_imputation_and_reversibility(seed: int):
    """Verify that imputation removes all NaNs and can be exactly reversed."""
    seed_dir = get_seed_dir(seed)
    data = load_dataset(seed_dir)

    # 1. Imputed dynamic tensor must have zero NaNs
    assert not torch.isnan(data.x_dyn).any(), "Imputed x_dyn still contains NaNs."

    # 2. Raw dynamic tensor has NaNs matching missingness mask
    raw_nan_mask = torch.isnan(data.x_dyn_raw)
    assert torch.equal(raw_nan_mask, data.x_dyn_missing), "Missingness mask does not match raw NaNs."

    # 3. Reversing imputation restores NaNs exactly
    reverted = revert_imputation(data.x_dyn, data.x_dyn_missing)
    assert torch.equal(torch.isnan(reverted), raw_nan_mask), "Reversion did not restore NaNs accurately."


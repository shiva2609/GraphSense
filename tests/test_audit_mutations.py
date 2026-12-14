"""Targeted unit tests closing mutation testing gaps identified during audit.

Covers:
1. MUT-2: Catches cross-node lag roll/shift (ensures lag features strictly preserve node identity).
2. MUT-3: Catches upstream/downstream adjacency swaps (ensures topological directionality).
3. MUT-4: Catches global scaler leakage (ensures StandardScaler is fit strictly on X_train).
"""

from pathlib import Path
import numpy as np
import pytest

from graphsense.baselines import LogisticRegressionBaseline
from graphsense.data import load_dataset
from graphsense.features import build_all_day_features, build_tabular_splits
from graphsense.utils import get_project_root, set_seed


@pytest.fixture(autouse=True)
def run_around_tests():
    set_seed(42)
    yield


def get_test_data():
    root = get_project_root()
    seed_dir = root / "data" / "seed_42"
    if not seed_dir.exists():
        pytest.skip(f"Data directory {seed_dir} does not exist.")
    return load_dataset(seed_dir)


def test_lag_features_strictly_preserve_node_identity():
    """Catch MUT-2: Ensure lag features are computed per-node, not shifted across nodes."""
    data = get_test_data()
    all_feats, feat_names = build_all_day_features(data, include_neighbours=False)
    
    T, N, F = data.x_dyn.shape
    x_dyn = data.x_dyn.cpu().numpy()
    x_static = data.x.cpu().numpy()
    F_static = x_static.shape[1]
    
    # Feature columns for lag1 are [F_static + F : F_static + 2*F]
    t = 100
    lag1_col_start = F_static + F
    lag1_col_end = F_static + 2 * F
    
    lag1_actual = all_feats[t, :, lag1_col_start:lag1_col_end] # [N, F]
    lag1_expected = x_dyn[t - 1] # [N, F]
    
    # Check that lag1 matches its own node exactly
    np.testing.assert_allclose(
        lag1_actual,
        lag1_expected,
        rtol=1e-5,
        atol=1e-5,
        err_msg="MUT-2 Violation: lag1 does not match own node's t-1 values (cross-node shift detected)!"
    )
    
    # Verify that shifted comparison would fail
    lag1_rolled = np.roll(lag1_expected, 1, axis=0)
    assert not np.allclose(lag1_actual, lag1_rolled, atol=1e-2), (
        "Test sanity check failed: rolled node values should not match unrolled node values."
    )


def test_neighbour_aggregates_directional_integrity():
    """Catch MUT-3: Ensure upstream/downstream adjacency matrices are not transposed or swapped."""
    data = get_test_data()
    all_feats, feat_names = build_all_day_features(data, include_neighbours=True)
    
    # Echelon 0 (Raw Material) has NO upstream suppliers: upstream_mean must be exactly 0
    # Echelon 4 (Retailer) has NO downstream customers: downstream_mean must be exactly 0
    echelons = data.x[:, :5].cpu().numpy().argmax(axis=1)
    rm_mask = (echelons == 0)
    rt_mask = (echelons == 4)
    
    # From get_feature_names:
    # 64..69: upstream_mean
    # 88..93: downstream_mean
    t = 100
    up_mean_rm = all_feats[t, rm_mask, 64:70]
    down_mean_rt = all_feats[t, rt_mask, 88:94]
    
    np.testing.assert_allclose(
        up_mean_rm,
        0.0,
        atol=1e-6,
        err_msg="MUT-3 Violation: Raw Material nodes (echelon 0) have non-zero upstream aggregate! A_in and A_out are swapped."
    )
    
    np.testing.assert_allclose(
        down_mean_rt,
        0.0,
        atol=1e-6,
        err_msg="MUT-3 Violation: Retailer nodes (echelon 4) have non-zero downstream aggregate! A_in and A_out are swapped."
    )


def test_scaler_fit_strictly_on_train_split():
    """Catch MUT-4: Ensure StandardScaler in LogisticRegressionBaseline is fit only on X_train."""
    data = get_test_data()
    tab = build_tabular_splits(data, feature_set="node_only")
    
    X_tr = tab["train"]["X"]
    y_tr = tab["train"]["y_disrupt"]
    X_va = tab["val"]["X"]
    y_va = tab["val"]["y_disrupt"]
    
    lr = LogisticRegressionBaseline(random_state=42)
    lr.fit_and_tune(X_tr, y_tr, X_va, y_va)
    
    expected_tr_mean = np.mean(X_tr.astype(np.float64), axis=0)
    actual_scaler_mean = lr.scaler.mean_
    
    # Scaler mean must match X_tr mean
    np.testing.assert_allclose(
        actual_scaler_mean,
        expected_tr_mean,
        rtol=1e-5,
        atol=1e-5,
        err_msg="MUT-4 Violation: Scaler mean does not match train split mean (global data leakage detected)!"
    )
    
    # Scaler mean must NOT match combined train + val mean
    combined_mean = np.mean(np.vstack([X_tr, X_va]).astype(np.float64), axis=0)
    assert not np.allclose(actual_scaler_mean, combined_mean, atol=1e-2), (
        "MUT-4 Violation: Scaler mean equals combined train+val mean!"
    )

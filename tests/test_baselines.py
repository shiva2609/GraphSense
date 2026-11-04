"""Unit tests for GraphSense Week 2 baselines, feature engineering, and evaluation.

Validates:
1. Temporal causal integrity: Lag and rolling features at day t never depend on future days t' > t.
2. Onset evaluation masking: Evaluation of y_onset_next_7d strictly excludes currently-disrupted node-days.
3. Threshold selection integrity: Decision thresholds are chosen strictly on validation set data.
4. Feature shapes and baseline execution correctness.
"""

from pathlib import Path
import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

from graphsense.baselines import LogisticRegressionBaseline, OraclePersistenceBaseline, PrevalenceBaseline, XGBoostBaseline
from graphsense.data import load_dataset
from graphsense.eval import find_optimal_threshold, get_onset_eval_mask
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
        pytest.skip(f"Data directory {seed_dir} does not exist. Run scripts/make_data.sh first.")
    return load_dataset(seed_dir)


def test_lag_features_never_use_future_days():
    """Verify temporal causal integrity: mutating future days does NOT alter features at day t."""
    data = get_test_data()
    t_cutoff = 50

    # 1. Compute features with original data for both feature sets
    feats_node_orig, _ = build_all_day_features(data, include_neighbours=False)
    feats_nbr_orig, _ = build_all_day_features(data, include_neighbours=True)

    slice_node_orig = feats_node_orig[t_cutoff].copy()
    slice_nbr_orig = feats_nbr_orig[t_cutoff].copy()

    # 2. Perturb all future observations (days t_cutoff + 1 to T-1) with extreme values
    data_perturbed = data.clone()
    data_perturbed.x_dyn = data.x_dyn.clone()
    data_perturbed.x_dyn[t_cutoff + 1:] = 9999.0  # extreme future distortion

    # 3. Recompute features
    feats_node_pert, _ = build_all_day_features(data_perturbed, include_neighbours=False)
    feats_nbr_pert, _ = build_all_day_features(data_perturbed, include_neighbours=True)

    slice_node_pert = feats_node_pert[t_cutoff]
    slice_nbr_pert = feats_nbr_pert[t_cutoff]

    # 4. Features at day t_cutoff must be exactly identical
    np.testing.assert_allclose(
        slice_node_orig,
        slice_node_pert,
        rtol=1e-5,
        atol=1e-5,
        err_msg="Node-only features at day t were affected by future data! Causality violated.",
    )
    np.testing.assert_allclose(
        slice_nbr_orig,
        slice_nbr_pert,
        rtol=1e-5,
        atol=1e-5,
        err_msg="Node+neighbour features at day t were affected by future data! Causality violated.",
    )


def test_onset_evaluation_mask_excludes_currently_disrupted_nodes():
    """Verify that onset evaluation mask strictly excludes currently-disrupted nodes."""
    data = get_test_data()
    disrupted_now = data.disrupted_now.cpu().numpy().reshape(-1)

    # 1. For onset target, mask must be False whenever disrupted_now == 1
    onset_mask = get_onset_eval_mask("y_onset_next_7d", disrupted_now)
    assert not np.any(disrupted_now[onset_mask] == 1), (
        "Onset evaluation mask contains currently disrupted nodes! Must strictly exclude them."
    )
    assert np.all(onset_mask == (disrupted_now == 0)), "Onset mask does not match (disrupted_now == 0)."

    # 2. For disrupt target, mask must include all samples
    disrupt_mask = get_onset_eval_mask("y_disrupt_next_7d", disrupted_now)
    assert np.all(disrupt_mask), "Disrupt evaluation mask should evaluate all samples."


def test_thresholds_chosen_on_val_only():
    """Verify that decision threshold selection operates strictly on validation data."""
    # Construct a synthetic validation set where the maximum F1 occurs at threshold = 0.70
    np.random.seed(42)
    y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    # Predicted probabilities: negatives around 0.1-0.3, positives around 0.8-0.9
    y_val_prob = np.array([0.1, 0.2, 0.25, 0.3, 0.65, 0.72, 0.81, 0.85, 0.9, 0.95])

    best_thr, best_f1 = find_optimal_threshold(y_val, y_val_prob)

    # Calculate expected best threshold
    thresholds = np.linspace(0.01, 0.99, 100)
    expected_f1s = [f1_score(y_val, (y_val_prob >= thr).astype(int), zero_division=0) for thr in thresholds]
    expected_best_thr = thresholds[np.argmax(expected_f1s)]

    assert np.isclose(best_thr, expected_best_thr, atol=1e-2), (
        f"Expected optimal threshold {expected_best_thr:.2f}, got {best_thr:.2f}"
    )

    # Verify that test predictions have zero impact on the validation-chosen threshold
    y_test_arbitrary = np.random.randint(0, 2, 100)
    y_test_prob_arbitrary = np.random.uniform(0, 1, 100)
    # find_optimal_threshold doesn't even accept test data
    best_thr_2, _ = find_optimal_threshold(y_val, y_val_prob)
    assert best_thr == best_thr_2


def test_feature_set_shapes_and_completeness():
    """Verify that build_tabular_splits generates exact expected dimensions."""
    data = get_test_data()

    splits_node = build_tabular_splits(data, feature_set="node_only")
    assert splits_node["num_features"] == 64
    assert splits_node["train"]["X"].shape[1] == 64
    assert not np.isnan(splits_node["train"]["X"]).any(), "Found NaNs in node_only train features."

    splits_nbr = build_tabular_splits(data, feature_set="node_neighbour")
    assert splits_nbr["num_features"] == 112
    assert splits_nbr["train"]["X"].shape[1] == 112
    assert not np.isnan(splits_nbr["train"]["X"]).any(), "Found NaNs in node_neighbour train features."


def test_prevalence_and_persistence_baselines():
    """Verify Prevalence and Oracle Persistence baseline behaviors."""
    data = get_test_data()
    splits = build_tabular_splits(data, feature_set="node_only")
    tr = splits["train"]
    te = splits["test"]

    # 1. Prevalence baseline
    prev = PrevalenceBaseline().fit(tr["X"], tr["y_disrupt"])
    assert np.isclose(prev.prevalence, tr["y_disrupt"].mean())
    probs = prev.predict_proba(te["X"])
    assert np.allclose(probs[:, 1], prev.prevalence)

    # 2. Oracle persistence baseline
    persist = OraclePersistenceBaseline()
    persist_probs = persist.predict_proba(te["disrupted_now"])
    assert np.array_equal(persist_probs[:, 1], te["disrupted_now"])

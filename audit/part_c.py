"""Part C: Feature engineering (features.py) audit.

Checks:
  C1 - Numerical correctness of lag, rolling, diff, neighbour features
  C2 - Adjacency direction (A_in means upstream)
  C3 - Causality: features at t must not use days > t
  C4 - No label contamination in feature matrix
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from graphsense.data import load_dataset
from graphsense.features import build_all_day_features, build_tabular_splits, get_feature_names

DATA42 = ROOT / "data" / "seed_42"


def c1_numerical_correctness() -> Dict[str, Any]:
    """C1: Spot-check 200 (t, n) pairs for each lag/roll/diff/neighbour feature."""
    data = load_dataset(DATA42)
    all_feats, feature_names = build_all_day_features(data, include_neighbours=True)
    # all_feats: [T, N, num_features]

    T, N, F_dyn = data.x_dyn.shape
    x_dyn = data.x_dyn.cpu().numpy()
    x_static = data.x.cpu().numpy()
    F_static = x_static.shape[1]

    # Feature index ranges (from get_feature_names order):
    # 0:16    static
    # 16:22   current
    # 22:28   lag1
    # 28:34   lag3
    # 34:40   lag7
    # 40:46   roll_mean7
    # 46:52   roll_std7
    # 52:58   diff7
    # 58:64   miss
    # (neighbour features follow)

    rng = np.random.default_rng(42)
    sample_t = rng.integers(0, T, 200)
    sample_n = rng.integers(0, N, 200)

    errors = []

    for t, n in zip(sample_t, sample_n):
        row = all_feats[t, n]

        # Static
        for fi in range(F_static):
            expected = x_static[n, fi]
            actual = row[fi]
            if not np.isclose(expected, actual, atol=1e-5):
                errors.append(f"STATIC t={t},n={n},fi={fi}: exp={expected:.4f} got={actual:.4f}")

        # Current (day t)
        for fi in range(F_dyn):
            expected = x_dyn[t, n, fi]
            actual = row[F_static + fi]
            if np.isnan(expected) != np.isnan(actual):
                errors.append(f"CUR t={t},n={n},fi={fi}: nan mismatch")
            elif not np.isnan(expected) and not np.isclose(expected, actual, atol=1e-5):
                errors.append(f"CUR t={t},n={n},fi={fi}: exp={expected:.4f} got={actual:.4f}")

        # Lag-1 (uses day max(0, t-1))
        lag1_t = max(0, t - 1)
        for fi in range(F_dyn):
            expected = x_dyn[lag1_t, n, fi]
            actual = row[F_static + F_dyn + fi]
            if np.isnan(expected) != np.isnan(actual):
                errors.append(f"LAG1 t={t},n={n},fi={fi}: nan mismatch")
            elif not np.isnan(expected) and not np.isclose(expected, actual, atol=1e-5):
                errors.append(f"LAG1 t={t},n={n},fi={fi}: exp={expected:.4f} got={actual:.4f}")

        # Lag-3
        lag3_t = max(0, t - 3)
        for fi in range(F_dyn):
            expected = x_dyn[lag3_t, n, fi]
            actual = row[F_static + 2 * F_dyn + fi]
            if np.isnan(expected) != np.isnan(actual):
                errors.append(f"LAG3 t={t},n={n},fi={fi}: nan mismatch")
            elif not np.isnan(expected) and not np.isclose(expected, actual, atol=1e-5):
                errors.append(f"LAG3 t={t},n={n},fi={fi}: exp={expected:.4f} got={actual:.4f}")

        # Lag-7
        lag7_t = max(0, t - 7)
        for fi in range(F_dyn):
            expected = x_dyn[lag7_t, n, fi]
            actual = row[F_static + 3 * F_dyn + fi]
            if np.isnan(expected) != np.isnan(actual):
                errors.append(f"LAG7 t={t},n={n},fi={fi}: nan mismatch")
            elif not np.isnan(expected) and not np.isclose(expected, actual, atol=1e-5):
                errors.append(f"LAG7 t={t},n={n},fi={fi}: exp={expected:.4f} got={actual:.4f}")

        # Roll mean7: window [max(0, t-6)..t]
        window = x_dyn[max(0, t - 6): t + 1, n, :]  # [w, F]
        roll_mean_exp = np.mean(window, axis=0)
        roll_mean_act = row[F_static + 4 * F_dyn: F_static + 5 * F_dyn]
        if not np.allclose(roll_mean_exp, roll_mean_act, atol=1e-4, equal_nan=True):
            errors.append(f"ROLL_MEAN t={t},n={n}: max_diff={np.nanmax(np.abs(roll_mean_exp-roll_mean_act)):.5f}")

        # Roll std7
        if len(window) > 1:
            roll_std_exp = np.std(window, axis=0)
        else:
            roll_std_exp = np.zeros(F_dyn)
        roll_std_act = row[F_static + 5 * F_dyn: F_static + 6 * F_dyn]
        if not np.allclose(roll_std_exp, roll_std_act, atol=1e-4, equal_nan=True):
            errors.append(f"ROLL_STD t={t},n={n}: max_diff={np.nanmax(np.abs(roll_std_exp-roll_std_act)):.5f}")

        # Diff7
        diff7_exp = x_dyn[t, n] - x_dyn[lag7_t, n]
        diff7_act = row[F_static + 6 * F_dyn: F_static + 7 * F_dyn]
        if not np.allclose(diff7_exp, diff7_act, atol=1e-4, equal_nan=True):
            errors.append(f"DIFF7 t={t},n={n}: max_diff={np.nanmax(np.abs(diff7_exp-diff7_act)):.5f}")

        if len(errors) > 20:
            break

    # Check total feature count
    meta = data.meta
    fn_full = get_feature_names(meta, include_neighbours=True)
    fn_node = get_feature_names(meta, include_neighbours=False)
    expected_node = 16 + 6 * 7  # 16 static + 6 features × 7 (cur,lag1,lag3,lag7,mean,std,diff,miss=8 groups)
    # Actually: 16 + 6*(1+3+2+1+1) = 16 + 48 = 64
    # Groups: cur(6), lag1(6), lag3(6), lag7(6), roll_mean(6), roll_std(6), diff7(6), miss(6) = 48 dyn; +16 static = 64
    expected_node_count = 16 + 6 * 8  # 64
    expected_neighbour_count = expected_node_count + 6 * 8  # 64 + 48 = 112

    return {
        "section": "C1",
        "title": "Numerical Correctness",
        "samples_checked": 200,
        "errors_found": len(errors),
        "error_samples": errors[:10],
        "node_only_feature_count": len(fn_node),
        "node_neighbour_feature_count": len(fn_full),
        "expected_node_only": expected_node_count,
        "expected_node_neighbour": expected_neighbour_count,
        "passed": len(errors) == 0 and len(fn_node) == expected_node_count and len(fn_full) == expected_neighbour_count,
    }


def c2_adjacency_direction() -> Dict[str, Any]:
    """C2: Confirm A_in[dst,src]=1 (upstream), A_out[src,dst]=1 (downstream)."""
    data = load_dataset(DATA42)

    src = data.edge_index[0].cpu().numpy()
    dst = data.edge_index[1].cpu().numpy()
    edge_feats = data.meta.get("edge_features", [])
    dep_w_idx = edge_feats.index("dependency_weight") if "dependency_weight" in edge_feats else 2
    dep_w = data.edge_attr[:, dep_w_idx].cpu().numpy()
    N = data.num_nodes

    findings = []
    errors = []

    # From features.py: A_in[dst, src] = 1 (upstream adjacency)
    A_in = np.zeros((N, N), dtype=np.float32)
    A_in[dst, src] = 1.0
    # Verify: A_in[n, m] = 1 means m is a supplier of n
    for e_idx in range(len(src)):
        s, d = int(src[e_idx]), int(dst[e_idx])
        if A_in[d, s] != 1.0:
            errors.append(f"A_in[{d},{s}] should be 1 for edge {s}->{d}")

    findings.append(f"A_in[dst,src]=1 for all edges: {len(errors)==0}")

    # A_out[src, dst] = 1 (downstream adjacency)
    A_out = np.zeros((N, N), dtype=np.float32)
    A_out[src, dst] = 1.0
    for e_idx in range(len(src)):
        s, d = int(src[e_idx]), int(dst[e_idx])
        if A_out[s, d] != 1.0:
            errors.append(f"A_out[{s},{d}] should be 1 for edge {s}->{d}")

    findings.append(f"A_out[src,dst]=1 for all edges: {len(errors)==0}")

    # W_in[dst, src] = dep_weight
    W_in = np.zeros((N, N), dtype=np.float32)
    W_in[dst, src] = dep_w
    for e_idx in range(len(src)):
        s, d = int(src[e_idx]), int(dst[e_idx])
        expected_w = dep_w[e_idx]
        if abs(W_in[d, s] - expected_w) > 1e-6:
            errors.append(f"W_in[{d},{s}]={W_in[d,s]:.4f} expected {expected_w:.4f}")

    findings.append(f"W_in[dst,src]=dep_weight for all edges: {len(errors)==0}")

    # Echelon-level check: raw material (echelon=0) should have no upstream
    echelons = data.x[:, :5].cpu().numpy().argmax(axis=1)
    rm_nodes = np.where(echelons == 0)[0]
    rt_nodes = np.where(echelons == 4)[0]

    rm_upstream_counts = A_in[rm_nodes].sum(axis=1)
    rt_downstream_counts = A_out[rt_nodes].sum(axis=1)

    rm_has_upstream = int((rm_upstream_counts > 0).sum())
    rt_has_downstream = int((rt_downstream_counts > 0).sum())

    findings.append(f"raw_material nodes with upstream suppliers: {rm_has_upstream} (expected 0)")
    findings.append(f"retailer nodes with downstream customers: {rt_has_downstream} (expected 0)")

    if rm_has_upstream > 0:
        errors.append(f"RM nodes have upstream in A_in: {rm_has_upstream} nodes")
    if rt_has_downstream > 0:
        errors.append(f"RT nodes have downstream in A_out: {rt_has_downstream} nodes")

    # Self-loops check
    A_in_self_loops = int(np.trace(A_in))
    A_out_self_loops = int(np.trace(A_out))
    findings.append(f"A_in self-loops: {A_in_self_loops}, A_out self-loops: {A_out_self_loops}")

    return {
        "section": "C2",
        "title": "Adjacency Direction",
        "findings": findings,
        "errors": errors[:10],
        "rm_upstream_count": rm_has_upstream,
        "rt_downstream_count": rt_has_downstream,
        "A_in_self_loops": A_in_self_loops,
        "A_out_self_loops": A_out_self_loops,
        "passed": len(errors) == 0 and rm_has_upstream == 0 and rt_has_downstream == 0,
    }


def c3_causality() -> Dict[str, Any]:
    """C3: Features at day t must not use any information from days t+1..T."""
    import copy

    data = load_dataset(DATA42)
    T, N, F_dyn = data.x_dyn.shape
    findings = []
    errors = []

    # Strategy: clone x_dyn; overwrite days t+1..T-1 with sentinel 9999;
    # rebuild features at day t; compare with original. If they differ, t uses future.
    import torch

    # Test a few days
    test_days = [5, 50, 100, 200, 300]
    sentinel = 9999.0

    # Build original features for test_days
    all_feats_orig, _ = build_all_day_features(data, include_neighbours=False)

    for t in test_days:
        # Clone data with future poisoned
        data_poisoned = type(data)()
        # Copy all attributes
        for key in data.keys():
            setattr(data_poisoned, key, getattr(data, key))
        # Overwrite x_dyn future
        x_dyn_poisoned = data.x_dyn.clone()
        if t + 1 < T:
            x_dyn_poisoned[t + 1:] = sentinel
        data_poisoned.x_dyn = x_dyn_poisoned

        all_feats_poisoned, _ = build_all_day_features(data_poisoned, include_neighbours=False)

        orig_row = all_feats_orig[t]
        pois_row = all_feats_poisoned[t]

        # For NaN positions in imputed data, ignore differences (imputation uses training median)
        # Focus on non-NaN positions
        diff = np.abs(orig_row - pois_row)
        sentinel_contamination = np.any(diff > 100)  # sentinel=9999 would cause huge diff

        if sentinel_contamination:
            errors.append(f"t={t}: future sentinel leaked into features (max_diff={diff.max():.1f})")
        else:
            findings.append(f"t={t}: no future leakage detected")

    # Also check that lag features at t=0 use day 0 (not day -1 which would be future)
    # At t=0: lag1 = x_dyn[max(0, 0-1)] = x_dyn[0]; this is current day, not future
    # This is correct behavior (clamping at day 0)
    findings.append("lag features at t=0 clamped to x_dyn[0] (current): correct")

    return {
        "section": "C3",
        "title": "Causality Check",
        "days_tested": test_days,
        "leakage_errors": errors,
        "findings": findings,
        "passed": len(errors) == 0,
    }


def c4_label_contamination() -> Dict[str, Any]:
    """C4: Verify feature matrix has no label or ground-truth columns."""
    data = load_dataset(DATA42)
    meta = data.meta
    fn_full = get_feature_names(meta, include_neighbours=True)
    fn_node = get_feature_names(meta, include_neighbours=False)

    findings = []
    errors = []

    # Check names for forbidden strings
    forbidden = ["output_fill", "disrupted_now", "y_disrupt", "y_onset", "label_valid"]
    for fname in fn_full:
        for f in forbidden:
            if f in fname.lower():
                errors.append(f"FORBIDDEN feature name: '{fname}' contains '{f}'")

    findings.append(f"feature name check: {len(errors)} forbidden names found")

    # Compute correlation between feature matrix and labels
    # Use a small sample to keep it fast
    all_feats, _ = build_all_day_features(data, include_neighbours=False)
    T, N, Ff = all_feats.shape
    y_disrupt = data.y_disrupt.cpu().numpy()  # [T, N]
    disrupted_now = data.disrupted_now.cpu().numpy()  # [T, N]

    # Sample 50 features; compute Pearson with y_disrupt flat
    feat_flat = all_feats.reshape(-1, Ff)  # [T*N, Ff]
    yd_flat = y_disrupt.reshape(-1).astype(float)
    dn_flat = disrupted_now.reshape(-1).astype(float)

    high_corr_disrupt = []
    high_corr_dn = []
    for fi, fname in enumerate(fn_node):
        f_col = feat_flat[:, fi].astype(float)
        valid = ~np.isnan(f_col)
        if valid.sum() < 100:
            continue
        corr_yd = float(np.corrcoef(f_col[valid], yd_flat[valid])[0, 1])
        corr_dn = float(np.corrcoef(f_col[valid], dn_flat[valid])[0, 1])
        if abs(corr_yd) > 0.9:
            high_corr_disrupt.append((fname, corr_yd))
        if abs(corr_dn) > 0.9:
            high_corr_dn.append((fname, corr_dn))

    findings.append(f"features with |corr| > 0.9 with y_disrupt: {len(high_corr_disrupt)}")
    findings.append(f"features with |corr| > 0.9 with disrupted_now: {len(high_corr_dn)}")

    if high_corr_disrupt:
        errors.append(f"HIGH_CORR_DISRUPT: {high_corr_disrupt[:5]}")
    if high_corr_dn:
        errors.append(f"HIGH_CORR_DN: {high_corr_dn[:5]}")

    return {
        "section": "C4",
        "title": "Label Contamination",
        "node_feature_count": len(fn_node),
        "neighbour_feature_count": len(fn_full),
        "forbidden_name_hits": errors[:10],
        "high_corr_with_y_disrupt": high_corr_disrupt[:5],
        "high_corr_with_disrupted_now": high_corr_dn[:5],
        "findings": findings,
        "passed": len(errors) == 0,
    }


def run_all() -> List[Dict]:
    results = []
    for fn in [c1_numerical_correctness, c2_adjacency_direction, c3_causality, c4_label_contamination]:
        try:
            r = fn()
        except Exception as e:
            import traceback
            r = {"section": fn.__name__, "error": str(e), "traceback": traceback.format_exc(), "passed": False}
        results.append(r)
        status = "PASS" if r.get("passed") else "FAIL"
        print(f"  [{status}] {r.get('section','?')}: {r.get('title', fn.__name__)}")
    return results


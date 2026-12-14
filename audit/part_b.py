"""Part B: Loader (data.py) audit.

Checks:
  B1 - Split correctness (embargo boundaries)
  B2 - Imputation order and train-only median
  B3 - Snapshot shape
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from graphsense.data import (
    get_split_day_indices,
    impute_dynamic_features,
    load_dataset,
    revert_imputation,
    get_snapshot,
)

DATA42 = ROOT / "data" / "seed_42"


def b1_split_correctness() -> Dict[str, Any]:
    """B1: Independently verify split boundaries and embargo."""
    with open(DATA42 / "config.json") as f:
        config = json.load(f)
    with np.load(DATA42 / "graph_tensors.npz") as f:
        split_arr = f["split"]
        label_valid = f["label_valid"]

    T = len(split_arr)
    H = config.get("horizon", 7)
    train_frac = config.get("train_frac", 0.6)
    val_frac = config.get("val_frac", 0.2)

    # Independent split computation
    tr_end = int(T * train_frac)
    va_end = int(T * (train_frac + val_frac))
    expected_split = np.where(np.arange(T) < tr_end, 0, np.where(np.arange(T) < va_end, 1, 2))

    split_mismatch = int(np.sum(split_arr != expected_split))

    # Get loader's day indices
    day_idx = get_split_day_indices(split_arr, label_valid, horizon=H)
    tr = day_idx["train"]
    va = day_idx["val"]
    te = day_idx["test"]
    purged_tr = day_idx["purged_train_leakage"]
    purged_va = day_idx["purged_val_leakage"]
    purged_te = day_idx["purged_test_unlabeled"]

    findings = []

    # Embargo: last H days of train must be purged
    # tr_end is the boundary; raw_train = [0..tr_end-1]
    raw_train = np.where(split_arr == 0)[0]
    expected_purged_tr = raw_train[raw_train >= tr_end - H]
    expected_clean_tr = raw_train[raw_train < tr_end - H]

    purge_tr_ok = set(purged_tr.tolist()) == set(expected_purged_tr.tolist())
    clean_tr_ok = set(tr.tolist()) == set(expected_clean_tr.tolist())
    findings.append(f"purged_train correct: {purge_tr_ok}")
    findings.append(f"clean_train correct: {clean_tr_ok}")

    # Val embargo: last H days of val purged
    raw_val = np.where(split_arr == 1)[0]
    va_end_actual = raw_val[-1] + 1
    expected_purged_va = raw_val[raw_val >= va_end_actual - H]
    purge_va_ok = set(purged_va.tolist()) == set(expected_purged_va.tolist())
    findings.append(f"purged_val correct: {purge_va_ok}")

    # Non-overlap between train, val, test
    tr_set, va_set, te_set = set(tr), set(va), set(te)
    overlap_tr_va = tr_set & va_set
    overlap_tr_te = tr_set & te_set
    overlap_va_te = va_set & te_set
    findings.append(f"train∩val overlap: {len(overlap_tr_va)}")
    findings.append(f"train∩test overlap: {len(overlap_tr_te)}")
    findings.append(f"val∩test overlap: {len(overlap_va_te)}")

    # Gap sizes
    min_val = int(min(va)) if len(va) > 0 else -1
    max_train = int(max(tr)) if len(tr) > 0 else -1
    gap_tr_va = min_val - max_train - 1
    min_test = int(min(te)) if len(te) > 0 else -1
    max_val = int(max(va)) if len(va) > 0 else -1
    gap_va_te = min_test - max_val - 1
    findings.append(f"gap between clean_train and val: {gap_tr_va} days (expected ≥ H={H})")
    findings.append(f"gap between clean_val and test: {gap_va_te} days (expected ≥ H={H})")

    # Prove ∀ t∈train: t+H < min(val_days)  [i.e., label window doesn't reach val]
    max_tr_window = int(max(tr)) + H if len(tr) > 0 else -1
    leakage_into_val = max_tr_window >= min_val if len(va) > 0 else False
    findings.append(f"max_train_day + H = {max_tr_window}, min_val_day = {min_val}, leakage = {leakage_into_val}")

    # Test days all have label_valid=True
    test_all_valid = bool(np.all(label_valid[te]))
    findings.append(f"all test days have label_valid: {test_all_valid}")

    passed = (split_mismatch == 0 and purge_tr_ok and clean_tr_ok and purge_va_ok
              and len(overlap_tr_va) == 0 and len(overlap_tr_te) == 0 and len(overlap_va_te) == 0
              and gap_tr_va >= H and gap_va_te >= H and not leakage_into_val and test_all_valid)

    return {
        "section": "B1",
        "title": "Split Correctness",
        "T": T, "H": H,
        "split_code_mismatch": split_mismatch,
        "train_days": len(tr),
        "val_days": len(va),
        "test_days": len(te),
        "purged_train_days": len(purged_tr),
        "purged_val_days": len(purged_va),
        "purged_test_days": len(purged_te),
        "gap_train_val_days": gap_tr_va,
        "gap_val_test_days": gap_va_te,
        "leakage_into_val": leakage_into_val,
        "all_test_days_label_valid": test_all_valid,
        "findings": findings,
        "passed": passed,
    }


def b2_imputation_correctness() -> Dict[str, Any]:
    """B2: Verify ffill runs per-node, medians from train_days only, revert works."""
    with np.load(DATA42 / "graph_tensors.npz") as f:
        x_dyn_raw = f["x_dyn"]       # [T, N, F]
        split_arr = f["split"]
        label_valid = f["label_valid"]
    with open(DATA42 / "config.json") as f:
        config = json.load(f)

    H = config.get("horizon", 7)
    day_idx = get_split_day_indices(split_arr, label_valid, horizon=H)
    train_days = day_idx["train"]

    T, N, F = x_dyn_raw.shape
    findings = []

    # Run imputation
    imputed, missing_mask, stats = impute_dynamic_features(x_dyn_raw, train_days=train_days)

    # 1. No NaNs in imputed
    no_nans = not np.any(np.isnan(imputed))
    findings.append(f"no NaNs in imputed output: {no_nans}")

    # 2. Forward-fill is per-node per-feature (not across nodes)
    # Verify: for a node with NaN at t=0, ffill should propagate from later non-NaN values → median
    # Manually check a sample node-feature with leading NaN
    leading_nan_found = False
    for fi in range(F):
        for n in range(N):
            if np.isnan(x_dyn_raw[0, n, fi]):
                leading_nan_found = True
                # After imputation, should be filled with median (not a neighbor's value)
                expected_med = stats["feature_medians"][fi]
                if not np.isclose(imputed[0, n, fi], expected_med, atol=1e-5):
                    findings.append(f"WARNING: leading NaN at f={fi},n={n} imputed={imputed[0,n,fi]:.4f} expected_median={expected_med:.4f}")
                break
        if leading_nan_found:
            break
    if not leading_nan_found:
        findings.append("INFO: No leading NaN at t=0 found in this dataset — ffill leading edge not tested.")

    # 3. Medians computed from train_days only
    for fi in range(F):
        train_vals = x_dyn_raw[train_days, :, fi]
        valid_train = train_vals[~np.isnan(train_vals)]
        expected_med = float(np.median(valid_train)) if len(valid_train) > 0 else 0.0
        actual_med = stats["feature_medians"][fi]
        if not np.isclose(expected_med, actual_med, atol=1e-5):
            findings.append(f"FAIL: median for f={fi} expected={expected_med:.4f} got={actual_med:.4f}")
        else:
            findings.append(f"OK: median f={fi} matches train-only computation: {actual_med:.4f}")

    # 4. Revert imputation restores NaNs exactly
    reverted = revert_imputation(imputed, missing_mask)
    nan_restored_correctly = bool(np.all(np.isnan(reverted) == missing_mask))
    findings.append(f"revert restores NaN positions exactly: {nan_restored_correctly}")

    # 5. Non-NaN values unchanged
    non_missing = ~missing_mask
    unchanged = bool(np.allclose(imputed[non_missing], x_dyn_raw[non_missing], atol=1e-6, equal_nan=False))
    findings.append(f"non-NaN values unchanged after imputation: {unchanged}")

    passed = no_nans and nan_restored_correctly and unchanged

    return {
        "section": "B2",
        "title": "Imputation Correctness",
        "feature_medians": stats["feature_medians"],
        "missing_rate": stats["missing_rate"],
        "findings": findings,
        "passed": passed,
    }


def b3_snapshot_shape() -> Dict[str, Any]:
    """B3: Verify get_snapshot() returns correct shapes and merges features properly."""
    data = load_dataset(DATA42)
    findings = []

    T, N, F_dyn = data.x_dyn.shape
    F_static = data.x.shape[1]
    E = data.edge_index.shape[1]

    t_test = 100
    snap = get_snapshot(data, t=t_test)

    # Shape: [N, F_static + F_dyn]
    expected_feat_dim = F_static + F_dyn
    actual_feat_dim = snap.x.shape[1]
    shape_ok = snap.x.shape == (N, expected_feat_dim)
    findings.append(f"snapshot x shape: {list(snap.x.shape)} expected [{N}, {expected_feat_dim}]: {shape_ok}")

    # First F_static cols = static features
    static_match = bool((snap.x[:, :F_static] == data.x).all())
    findings.append(f"first {F_static} cols = data.x (static): {static_match}")

    # Last F_dyn cols = x_dyn[t]
    dyn_match = bool((snap.x[:, F_static:] == data.x_dyn[t_test]).all())
    findings.append(f"last {F_dyn} cols = data.x_dyn[{t_test}]: {dyn_match}")

    # Edge index and edge attr unchanged
    ei_ok = bool((snap.edge_index == data.edge_index).all())
    ea_ok = bool((snap.edge_attr == data.edge_attr).all())
    findings.append(f"edge_index unchanged: {ei_ok}, edge_attr unchanged: {ea_ok}")

    # Out-of-range check
    try:
        get_snapshot(data, t=-1)
        oob_ok = False
    except IndexError:
        oob_ok = True
    findings.append(f"out-of-range t raises IndexError: {oob_ok}")

    passed = shape_ok and static_match and dyn_match and ei_ok and ea_ok and oob_ok

    return {
        "section": "B3",
        "title": "Snapshot Shape",
        "N": N, "F_static": F_static, "F_dyn": F_dyn, "E": E,
        "snapshot_shape": list(snap.x.shape),
        "findings": findings,
        "passed": passed,
    }


def run_all() -> List[Dict]:
    results = []
    for fn in [b1_split_correctness, b2_imputation_correctness, b3_snapshot_shape]:
        try:
            r = fn()
        except Exception as e:
            import traceback
            r = {"section": fn.__name__, "error": str(e), "traceback": traceback.format_exc(), "passed": False}
        results.append(r)
        status = "PASS" if r.get("passed") else "FAIL"
        print(f"  [{status}] {r.get('section','?')}: {r.get('title', fn.__name__)}")
    return results


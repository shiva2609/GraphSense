"""Data loading and preprocessing utilities for GraphSense.

Loads graph tensors and metadata produced by generate_synthetic_supply_chain.py,
constructs PyTorch Geometric Data structures, handles missingness via forward-fill
and median imputation, and generates strictly leakage-free temporal split masks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def impute_dynamic_features(
    x_dyn: np.ndarray,
    train_days: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Impute missing values (NaNs) in dynamic features via forward-fill then median.

    The imputation strategy is:
    1. Identify all NaN entries and construct a boolean missingness mask.
    2. Forward-fill along the temporal dimension (axis 0) for each node and feature.
       This carries forward the most recently observed state.
    3. For any remaining missing entries (e.g. if the series begins with NaN at t=0),
       fill with the feature median calculated across training days (or all non-NaN
       values if train_days is not provided) to prevent validation/test leakage.
    4. Provide the exact statistics and a reversible mechanism via revert_imputation().

    Args:
        x_dyn: Dynamic features array of shape [T, N, F].
        train_days: Optional 1D array of day indices corresponding to the train split.

    Returns:
        imputed_x: Cleaned array of shape [T, N, F] with no NaNs.
        missing_mask: Boolean array of shape [T, N, F] (True where raw data was NaN).
        stats: Dictionary containing feature-level medians and missingness rates.
    """
    if x_dyn.ndim != 3:
        raise ValueError(f"Expected x_dyn to have 3 dimensions [T, N, F], got shape {x_dyn.shape}")

    t_dim, n_dim, f_dim = x_dyn.shape
    missing_mask = np.isnan(x_dyn)
    missing_count = int(np.sum(missing_mask))
    missing_rate = float(np.mean(missing_mask))

    # Step 1: Forward-fill along time (axis 0) for each (node, feature)
    # Reshape to 2D [T, N * F] for efficient vectorized pandas forward-fill
    flat_series = x_dyn.reshape(t_dim, n_dim * f_dim)
    df_flat = pd.DataFrame(flat_series)
    df_ffill = df_flat.ffill()
    imputed_flat = df_ffill.to_numpy()
    imputed = imputed_flat.reshape(t_dim, n_dim, f_dim).copy()

    # Step 2: Impute any remaining NaNs with training medians (or overall medians)
    medians: List[float] = []
    for f in range(f_dim):
        if train_days is not None and len(train_days) > 0:
            slice_vals = x_dyn[train_days, :, f]
        else:
            slice_vals = x_dyn[:, :, f]

        valid_vals = slice_vals[~np.isnan(slice_vals)]
        med = float(np.median(valid_vals)) if len(valid_vals) > 0 else 0.0
        medians.append(med)

        # Apply median where values are still NaN
        nan_locs = np.isnan(imputed[:, :, f])
        if np.any(nan_locs):
            imputed[nan_locs, f] = med

    stats = {
        "missing_count": missing_count,
        "missing_rate": missing_rate,
        "feature_medians": medians,
        "remaining_nans": int(np.isnan(imputed).sum()),
    }
    return imputed, missing_mask, stats


def revert_imputation(
    imputed_x_dyn: Union[np.ndarray, torch.Tensor],
    missing_mask: Union[np.ndarray, torch.Tensor],
) -> Union[np.ndarray, torch.Tensor]:
    """Revert imputed dynamic tensor back to the raw tensor containing NaNs.

    Args:
        imputed_x_dyn: Imputed dynamic tensor or array [T, N, F].
        missing_mask: Boolean mask [T, N, F] where True indicates original NaN.

    Returns:
        Tensor or array with NaNs restored at the original missing locations.
    """
    if isinstance(imputed_x_dyn, np.ndarray):
        reverted = imputed_x_dyn.copy()
        mask_np = missing_mask if isinstance(missing_mask, np.ndarray) else missing_mask.cpu().numpy()
        reverted[mask_np] = np.nan
        return reverted
    elif isinstance(imputed_x_dyn, torch.Tensor):
        reverted = imputed_x_dyn.clone()
        mask_torch = missing_mask if isinstance(missing_mask, torch.Tensor) else torch.from_numpy(missing_mask)
        reverted[mask_torch] = float("nan")
        return reverted
    else:
        raise TypeError(f"Unsupported type {type(imputed_x_dyn)}")


def get_split_day_indices(
    split: Union[np.ndarray, torch.Tensor],
    label_valid: Union[np.ndarray, torch.Tensor],
    horizon: int = 7,
    purge_boundary_leakage: bool = True,
) -> Dict[str, np.ndarray]:
    """Return train, val, and test day indices with explicit temporal boundary handling.

    Labels (y_disrupt_next_Hd, y_onset_next_Hd, y_severity_next_Hd) predict disruption
    over a future window of H days: [t + 1, ..., t + H].
    When evaluating temporal splits:
    - Days near the end of the train split [tr_end - H, tr_end - 1] have label windows
      that extend into the validation split days (t + 1 >= tr_end).
    - Days near the end of the val split [va_end - H, va_end - 1] have label windows
      that extend into the test split days (t + 1 >= va_end).
    - If `purge_boundary_leakage` is True, these H days prior to each boundary are
      purged (embargoed) from train and val evaluation to guarantee zero target leakage.
    - Test days only include days where `label_valid` is True (the generator already sets
      label_valid=False for the final H days of simulation [T - H, T - 1]).

    Args:
        split: 1D array or tensor of split codes (0: train, 1: val, 2: test).
        label_valid: 1D boolean array or tensor of valid label indicators.
        horizon: Prediction horizon H in days (default: 7).
        purge_boundary_leakage: Whether to purge boundary days to eliminate leakage.

    Returns:
        Dictionary mapping:
            'train': array of train day indices
            'val': array of val day indices
            'test': array of test day indices
            'purged_train_leakage': array of train day indices excluded due to boundary leakage
            'purged_val_leakage': array of val day indices excluded due to boundary leakage
            'purged_test_unlabeled': array of test day indices excluded due to label_valid=False
    """
    if isinstance(split, torch.Tensor):
        split_np = split.cpu().numpy()
    else:
        split_np = np.asarray(split)

    if isinstance(label_valid, torch.Tensor):
        valid_np = label_valid.cpu().numpy().astype(bool)
    else:
        valid_np = np.asarray(label_valid, dtype=bool)

    raw_train = np.where(split_np == 0)[0]
    raw_val = np.where(split_np == 1)[0]
    raw_test = np.where(split_np == 2)[0]

    purged_train = np.array([], dtype=int)
    purged_val = np.array([], dtype=int)

    if purge_boundary_leakage and len(raw_train) > 0:
        tr_end = raw_train[-1] + 1
        clean_train = raw_train[raw_train < tr_end - horizon]
        purged_train = raw_train[raw_train >= tr_end - horizon]
    else:
        clean_train = raw_train

    if purge_boundary_leakage and len(raw_val) > 0:
        va_end = raw_val[-1] + 1
        clean_val = raw_val[raw_val < va_end - horizon]
        purged_val = raw_val[raw_val >= va_end - horizon]
    else:
        clean_val = raw_val

    # For test, labels must be valid (horizon must not extend past simulation end)
    clean_test = raw_test[valid_np[raw_test]]
    purged_test = raw_test[~valid_np[raw_test]]

    return {
        "train": clean_train,
        "val": clean_val,
        "test": clean_test,
        "purged_train_leakage": purged_train,
        "purged_val_leakage": purged_val,
        "purged_test_unlabeled": purged_test,
    }


def load_raw_tensors_and_meta(
    seed_dir: Union[str, Path]
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    """Load graph_tensors.npz, meta.json, and config.json from a seed directory.

    Args:
        seed_dir: Path to directory containing the dataset files.

    Returns:
        tensors: Dict mapping tensor names to numpy arrays.
        meta: Parsed meta.json dictionary.
        config: Parsed config.json dictionary.
    """
    path = Path(seed_dir)
    npz_path = path / "graph_tensors.npz"
    meta_path = path / "meta.json"
    cfg_path = path / "config.json"

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing graph_tensors.npz in {seed_dir}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta.json in {seed_dir}")

    with np.load(npz_path) as data:
        tensors = {k: data[k] for k in data.files}

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    config = {}
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    return tensors, meta, config


def load_dataset(
    seed_dir: Union[str, Path],
    purge_boundary_leakage: bool = True,
) -> Data:
    """Load GraphSense supply chain graph and time series as a PyTorch Geometric Data object.

    Args:
        seed_dir: Path to directory containing seed dataset (e.g. data/seed_42).
        purge_boundary_leakage: Whether to purge boundary days from train/val splits.

    Returns:
        PyG Data object with static graph structure, dynamic node feature tensors,
        imputed values, missingness masks, ground-truth labels, and temporal split masks.
    """
    tensors, meta, config = load_raw_tensors_and_meta(seed_dir)

    x_dyn_raw = tensors["x_dyn"]  # [T, N, F]
    horizon = config.get("horizon", 7)
    split_raw = tensors["split"]
    label_valid_raw = tensors["label_valid"]

    # Calculate split day indices
    day_indices = get_split_day_indices(
        split=split_raw,
        label_valid=label_valid_raw,
        horizon=horizon,
        purge_boundary_leakage=purge_boundary_leakage,
    )

    # Impute missing values using forward fill and train medians
    x_dyn_imputed, missing_mask, stats = impute_dynamic_features(
        x_dyn=x_dyn_raw,
        train_days=day_indices["train"],
    )

    t_dim = x_dyn_raw.shape[0]
    n_dim = tensors["x_static"].shape[0]

    # Construct temporal masks of shape [T]
    train_mask = np.zeros(t_dim, dtype=bool)
    train_mask[day_indices["train"]] = True

    val_mask = np.zeros(t_dim, dtype=bool)
    val_mask[day_indices["val"]] = True

    test_mask = np.zeros(t_dim, dtype=bool)
    test_mask[day_indices["test"]] = True

    # Build PyG Data object
    pyg_data = Data(
        # Static node attributes: [N, F_static]
        x=torch.from_numpy(tensors["x_static"]).to(torch.float32),
        # Graph connectivity: [2, E] (directed supplier -> customer)
        edge_index=torch.from_numpy(tensors["edge_index"]).to(torch.int64),
        # Static edge attributes: [E, F_edge]
        edge_attr=torch.from_numpy(tensors["edge_attr"]).to(torch.float32),
        # Dynamic node features: [T, N, F_dyn] (imputed)
        x_dyn=torch.from_numpy(x_dyn_imputed).to(torch.float32),
        # Dynamic node features raw with NaNs preserved: [T, N, F_dyn]
        x_dyn_raw=torch.from_numpy(x_dyn_raw).to(torch.float32),
        # Missingness indicator: [T, N, F_dyn]
        x_dyn_missing=torch.from_numpy(missing_mask).to(torch.bool),
        # Prediction targets: [T, N]
        y_disrupt=torch.from_numpy(tensors["y_disrupt"]).to(torch.int64),
        y_onset=torch.from_numpy(tensors["y_onset"]).to(torch.int64),
        y_severity=torch.from_numpy(tensors["y_severity"]).to(torch.float32),
        # Concurrent status: [T, N]
        disrupted_now=torch.from_numpy(tensors["disrupted_now"]).to(torch.int64),
        # Valid label flags: [T]
        label_valid=torch.from_numpy(label_valid_raw).to(torch.bool),
        # Generator split code array: [T] (0: train, 1: val, 2: test)
        split=torch.from_numpy(split_raw).to(torch.int64),
        # Temporal evaluation masks: [T]
        train_mask=torch.from_numpy(train_mask).to(torch.bool),
        val_mask=torch.from_numpy(val_mask).to(torch.bool),
        test_mask=torch.from_numpy(test_mask).to(torch.bool),
        # Edge ground-truth attribution: [T, E]
        edge_gt_contribution=torch.from_numpy(tensors["edge_gt_contribution"]).to(torch.float32),
        num_nodes=n_dim,
    )

    # Attach metadata and helper dictionaries
    pyg_data.meta = meta
    pyg_data.config = config
    pyg_data.imputation_stats = stats
    pyg_data.day_indices = day_indices

    return pyg_data


def get_snapshot(data: Data, t: int) -> Data:
    """Extract a single time-step snapshot as a PyG Data object.

    Combines static node features and dynamic features at day t into a single node
    feature tensor [N, F_static + F_dyn].

    Args:
        data: Full GraphSense PyG Data object.
        t: Time step index (0 <= t < T).

    Returns:
        PyG Data object containing graph at time step t.
    """
    if t < 0 or t >= data.x_dyn.shape[0]:
        raise IndexError(f"Day {t} out of range [0, {data.x_dyn.shape[0]})")

    node_features = torch.cat([data.x, data.x_dyn[t]], dim=-1)

    snapshot = Data(
        x=node_features,
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
        y_disrupt=data.y_disrupt[t],
        y_onset=data.y_onset[t],
        y_severity=data.y_severity[t],
        disrupted_now=data.disrupted_now[t],
        edge_gt_contribution=data.edge_gt_contribution[t],
        day=t,
        num_nodes=data.num_nodes,
    )
    return snapshot


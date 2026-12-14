"""Feature engineering for GraphSense non-GNN tabular baselines.

Constructs strictly causal temporal lag and rolling features at day t, missingness
indicators, and graph-aware 1-hop and 2-hop neighbourhood aggregates without a GNN.

Guarantees:
1. Zero future leakage: Features at day t depend strictly on observations at days <= t.
2. Ground-truth exclusion: Never uses simulator ground truth (output_fill_rate or disrupted_now).
3. Two distinct feature sets: 'node_only' (64 features) and 'node_neighbour' (112 features).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch_geometric.data import Data


def compute_neighbour_aggregates(
    x_t: np.ndarray,
    A_in: np.ndarray,
    A_out: np.ndarray,
    W_in: np.ndarray,
    A_2hop: np.ndarray,
    suppliers_by_node: List[np.ndarray],
    customers_by_node: List[np.ndarray],
) -> np.ndarray:
    """Compute 1-hop and 2-hop topological aggregates of dynamic features at day t.

    Args:
        x_t: Dynamic feature matrix at day t of shape [N, F].
        A_in: Unweighted upstream supplier adjacency matrix [N, N].
        A_out: Unweighted downstream customer adjacency matrix [N, N].
        W_in: Dependency-weighted upstream adjacency matrix [N, N].
        A_2hop: 2-hop upstream supplier adjacency matrix [N, N].
        suppliers_by_node: Precomputed list of upstream supplier indices per node.
        customers_by_node: Precomputed list of downstream customer indices per node.

    Returns:
        Array of shape [N, 8 * F] containing:
        - upstream_mean [N, F]
        - upstream_max [N, F]
        - upstream_min [N, F]
        - upstream_weighted_mean [N, F]
        - downstream_mean [N, F]
        - downstream_max [N, F]
        - downstream_min [N, F]
        - upstream_2hop_mean [N, F]
    """
    n_nodes, n_features = x_t.shape

    # 1. Upstream direct suppliers mean
    in_degrees = A_in.sum(axis=1)
    in_degrees_safe = np.maximum(in_degrees, 1.0)[:, None]
    up_mean = np.where(in_degrees[:, None] > 0, (A_in @ x_t) / in_degrees_safe, 0.0)

    # 2. Upstream direct suppliers max and min
    up_max = np.zeros((n_nodes, n_features), dtype=np.float32)
    up_min = np.zeros((n_nodes, n_features), dtype=np.float32)
    for i, sups in enumerate(suppliers_by_node):
        if len(sups) > 0:
            up_max[i] = np.max(x_t[sups], axis=0)
            up_min[i] = np.min(x_t[sups], axis=0)

    # 3. Weighted direct upstream suppliers mean (dependency_weight sums to 1.0 per buyer)
    up_weighted_mean = W_in @ x_t

    # 4. Downstream direct customers mean
    out_degrees = A_out.sum(axis=1)
    out_degrees_safe = np.maximum(out_degrees, 1.0)[:, None]
    down_mean = np.where(out_degrees[:, None] > 0, (A_out @ x_t) / out_degrees_safe, 0.0)

    # 5. Downstream direct customers max and min
    down_max = np.zeros((n_nodes, n_features), dtype=np.float32)
    down_min = np.zeros((n_nodes, n_features), dtype=np.float32)
    for i, custs in enumerate(customers_by_node):
        if len(custs) > 0:
            down_max[i] = np.max(x_t[custs], axis=0)
            down_min[i] = np.min(x_t[custs], axis=0)

    # 6. 2-hop upstream suppliers mean
    deg_2hop = A_2hop.sum(axis=1)
    deg_2hop_safe = np.maximum(deg_2hop, 1.0)[:, None]
    up_2hop_mean = np.where(deg_2hop[:, None] > 0, (A_2hop @ x_t) / deg_2hop_safe, 0.0)

    return np.hstack([
        up_mean,
        up_max,
        up_min,
        up_weighted_mean,
        down_mean,
        down_max,
        down_min,
        up_2hop_mean,
    ]).astype(np.float32)


def get_feature_names(meta: Dict[str, Any], include_neighbours: bool = False) -> List[str]:
    """Generate descriptive names for all tabular features in exact column order."""
    dyn_names = meta.get(
        "dyn_features",
        ["inventory_days", "utilization", "on_time_delivery", "lead_time_ratio", "spot_price_index", "news_risk_score"],
    )
    static_names = meta.get(
        "static_features",
        [
            "is_raw_material", "is_component_supplier", "is_manufacturer", "is_distribution_center", "is_retailer",
            "lat_norm", "lon_norm", "log_capacity_z", "target_inv_days_norm", "resilience",
            "financial_health", "base_reliability", "in_degree_norm", "out_degree_norm", "criticality", "port_dependent",
        ],
    )

    names: List[str] = []
    # 1. Static node features (16)
    names.extend(static_names)

    # 2. Dynamic current day t features (6)
    names.extend([f"{f}" for f in dyn_names])

    # 3. Lags: t-1, t-3, t-7 (18)
    names.extend([f"{f}_lag1" for f in dyn_names])
    names.extend([f"{f}_lag3" for f in dyn_names])
    names.extend([f"{f}_lag7" for f in dyn_names])

    # 4. Rolling 7-day mean and std (12)
    names.extend([f"{f}_roll_mean7" for f in dyn_names])
    names.extend([f"{f}_roll_std7" for f in dyn_names])

    # 5. 7-day change (6)
    names.extend([f"{f}_diff7" for f in dyn_names])

    # 6. Missingness indicators at day t (6)
    names.extend([f"{f}_is_missing" for f in dyn_names])

    if include_neighbours:
        # 7. Direct upstream supplier aggregates (18)
        names.extend([f"{f}_upstream_mean" for f in dyn_names])
        names.extend([f"{f}_upstream_max" for f in dyn_names])
        names.extend([f"{f}_upstream_min" for f in dyn_names])
        # 8. Dependency-weighted upstream mean (6)
        names.extend([f"{f}_upstream_weighted_mean" for f in dyn_names])
        # 9. Direct downstream customer aggregates (18)
        names.extend([f"{f}_downstream_mean" for f in dyn_names])
        names.extend([f"{f}_downstream_max" for f in dyn_names])
        names.extend([f"{f}_downstream_min" for f in dyn_names])
        # 10. 2-hop upstream suppliers mean (6)
        names.extend([f"{f}_upstream_2hop_mean" for f in dyn_names])

    return names


def build_all_day_features(
    data: Data,
    include_neighbours: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """Build the feature matrix across all days T and nodes N strictly up to day t.

    Args:
        data: GraphSense PyG Data object.
        include_neighbours: If True, include graph neighbourhood aggregates.

    Returns:
        all_features: Array of shape [T, N, num_features].
        feature_names: List of column names.
    """
    t_dim, n_dim, f_dim = data.x_dyn.shape
    x_dyn = data.x_dyn.cpu().numpy()
    x_missing = data.x_dyn_missing.cpu().numpy().astype(np.float32)
    x_static = data.x.cpu().numpy()

    # Precompute graph structure matrices if neighbour features are requested
    if include_neighbours:
        src = data.edge_index[0].cpu().numpy()
        dst = data.edge_index[1].cpu().numpy()
        # Find index of dependency_weight
        edge_feats = data.meta.get("edge_features", [])
        dep_w_idx = edge_feats.index("dependency_weight") if "dependency_weight" in edge_feats else 2
        dep_w = data.edge_attr[:, dep_w_idx].cpu().numpy()

        # Edge direction: src=supplier -> dst=customer
        # A_in[buyer, supplier] = 1  (upstream adjacency: who supplies to me)
        # A_out[supplier, customer] = 1  (downstream adjacency: who I supply to)
        A_in = np.zeros((n_dim, n_dim), dtype=np.float32)
        A_in[dst, src] = 1.0  # dst is buyer, src is supplier

        W_in = np.zeros((n_dim, n_dim), dtype=np.float32)
        W_in[dst, src] = dep_w

        A_out = np.zeros((n_dim, n_dim), dtype=np.float32)
        A_out[src, dst] = 1.0  # src is supplier, dst is customer

        A_2hop = ((A_in @ A_in) > 0).astype(np.float32)

        suppliers_by_node = [np.where(A_in[i] > 0)[0] for i in range(n_dim)]
        customers_by_node = [np.where(A_out[i] > 0)[0] for i in range(n_dim)]
    else:
        A_in = A_out = W_in = A_2hop = None
        suppliers_by_node = customers_by_node = None

    feature_names = get_feature_names(data.meta, include_neighbours=include_neighbours)
    daily_features: List[np.ndarray] = []

    for t in range(t_dim):
        # 1. Current dynamic observations at day t
        cur = x_dyn[t]  # [N, F]

        # 2. Causal lags clamped at day 0 (no future leakage)
        lag1 = x_dyn[max(0, t - 1)]
        lag3 = x_dyn[max(0, t - 3)]
        lag7 = x_dyn[max(0, t - 7)]

        # 3. Rolling 7-day window [max(0, t-6) .. t]
        window = x_dyn[max(0, t - 6): t + 1]
        roll_mean = np.mean(window, axis=0)
        roll_std = np.std(window, axis=0) if len(window) > 1 else np.zeros_like(cur)

        # 4. 7-day change
        diff7 = cur - lag7

        # 5. Missingness mask at day t
        miss = x_missing[t]

        # Combine node-level features: [N, 64]
        node_feats = np.hstack([
            x_static, cur, lag1, lag3, lag7, roll_mean, roll_std, diff7, miss
        ]).astype(np.float32)

        if include_neighbours:
            # Compute neighbourhood aggregates: [N, 48]
            nbr_feats = compute_neighbour_aggregates(
                x_t=cur,
                A_in=A_in,
                A_out=A_out,
                W_in=W_in,
                A_2hop=A_2hop,
                suppliers_by_node=suppliers_by_node,
                customers_by_node=customers_by_node,
            )
            combined_day = np.hstack([node_feats, nbr_feats])
        else:
            combined_day = node_feats

        daily_features.append(combined_day)

    all_features = np.stack(daily_features, axis=0)  # [T, N, num_features]
    return all_features, feature_names


def get_feature_names_v2(meta: Dict[str, Any]) -> List[str]:
    """Return feature names for node_neighbour_v2 set (112 + 54 = 166 features).

    Extends node_neighbour (112) with:
    - Lagged upstream mean at t-1, t-3, t-7 (3 * 6 = 18 features)
    - Delta upstream mean (upstream_mean(t) - upstream_mean(t-7)) (6 features)
    - Lagged downstream mean at t-1, t-3, t-7 (3 * 6 = 18 features)
    - Delta downstream mean (downstream_mean(t) - downstream_mean(t-7)) (6 features)
    - Lead-time-aligned upstream (per-edge lag using edge lead time) (6 features)
    Total: 112 + 18 + 6 + 18 + 6 + 6 = 166
    """
    base = get_feature_names(meta, include_neighbours=True)  # 112
    dyn_names = meta.get(
        "dyn_features",
        ["inventory_days", "utilization", "on_time_delivery", "lead_time_ratio",
         "spot_price_index", "news_risk_score"],
    )
    extras: List[str] = []
    for lag in [1, 3, 7]:
        extras.extend([f"{f}_upstream_mean_lag{lag}" for f in dyn_names])
    extras.extend([f"{f}_upstream_mean_delta7" for f in dyn_names])
    for lag in [1, 3, 7]:
        extras.extend([f"{f}_downstream_mean_lag{lag}" for f in dyn_names])
    extras.extend([f"{f}_downstream_mean_delta7" for f in dyn_names])
    extras.extend([f"{f}_upstream_lead_aligned" for f in dyn_names])
    return base + extras


def _extend_v2_neighbour_features(
    data: "Data",
    all_features: np.ndarray,
    feature_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Extend node_neighbour [T, N, 112] features with v2 lagged/delta/lead-time aggregates.

    Adds:
    - Lagged upstream mean at t-1, t-3, t-7 (18 features)
    - Delta upstream mean (6 features): upstream_mean(t) - upstream_mean(t-7)
    - Lagged downstream mean at t-1, t-3, t-7 (18 features)
    - Delta downstream mean (6 features): downstream_mean(t) - downstream_mean(t-7)
    - Lead-time-aligned upstream (6 features): each supplier's features taken at
      t - round(edge_lead_time), aggregated by dependency_weight.

    All are strictly causal (use days <= t only).

    Args:
        data: PyG Data object (needs edge_index, edge_attr, x_dyn).
        all_features: Array [T, N, 112] from build_all_day_features(include_neighbours=True).
        feature_names: 112 feature names.

    Returns:
        (all_features_extended [T, N, 166], feature_names_extended [166])
    """
    t_dim, n_dim, f_dim = data.x_dyn.shape
    x_dyn = data.x_dyn.cpu().numpy()  # [T, N, F_dyn]

    # Build upstream & downstream adjacency [N, N]
    src = data.edge_index[0].cpu().numpy()
    dst = data.edge_index[1].cpu().numpy()
    edge_feats = data.meta.get("edge_features", [])
    dep_w_idx = edge_feats.index("dependency_weight") if "dependency_weight" in edge_feats else 2
    lt_idx = edge_feats.index("lead_time_norm") if "lead_time_norm" in edge_feats else 1
    dep_w = data.edge_attr[:, dep_w_idx].cpu().numpy()
    lead_time_norm = data.edge_attr[:, lt_idx].cpu().numpy()
    # lead_time_norm = lead_time_days / 30 in generator; recover actual lead time
    lead_time_days = np.round(lead_time_norm * 30).astype(int)

    # Unweighted upstream A_in[buyer, supplier] and downstream A_out[supplier, customer]
    A_in = np.zeros((n_dim, n_dim), dtype=np.float32)
    A_in[dst, src] = 1.0
    in_degrees = A_in.sum(axis=1)
    in_degrees_safe = np.maximum(in_degrees, 1.0)[:, None]

    A_out = np.zeros((n_dim, n_dim), dtype=np.float32)
    A_out[src, dst] = 1.0
    out_degrees = A_out.sum(axis=1)
    out_degrees_safe = np.maximum(out_degrees, 1.0)[:, None]

    # Precompute upstream & downstream mean for all days [T, N, F_dyn]
    upstream_mean_all = np.zeros((t_dim, n_dim, f_dim), dtype=np.float32)
    downstream_mean_all = np.zeros((t_dim, n_dim, f_dim), dtype=np.float32)
    for t in range(t_dim):
        xf = x_dyn[t]  # [N, F_dyn]
        upstream_mean_all[t] = np.where(in_degrees[:, None] > 0, (A_in @ xf) / in_degrees_safe, 0.0)
        downstream_mean_all[t] = np.where(out_degrees[:, None] > 0, (A_out @ xf) / out_degrees_safe, 0.0)

    # Build per-edge lead-time-aligned aggregates [T, N, F_dyn]
    # For each edge (src=supplier, dst=buyer), at day t use x_dyn[max(0, t - lt), src]
    # aggregated by dep_w
    lead_aligned_all = np.zeros((t_dim, n_dim, f_dim), dtype=np.float32)
    lead_aligned_denom = np.zeros(n_dim, dtype=np.float32)
    np.add.at(lead_aligned_denom, dst, dep_w)
    t_grid = np.arange(t_dim)[:, None]  # [T, 1]
    t_lags = np.maximum(0, t_grid - lead_time_days[None, :])  # [T, E]
    edge_vals = x_dyn[t_lags, src[None, :], :] * dep_w[None, :, None]  # [T, E, F_dyn]
    for e_idx in range(len(src)):
        lead_aligned_all[:, dst[e_idx], :] += edge_vals[:, e_idx, :]
    denom = np.where(lead_aligned_denom > 0, lead_aligned_denom, 1.0)
    lead_aligned_all = np.where(lead_aligned_denom[None, :, None] > 0, lead_aligned_all / denom[None, :, None], 0.0)

    # Assemble extended features [T, N, 54 extra]
    extra_parts: List[np.ndarray] = []
    for agg_all in (upstream_mean_all, downstream_mean_all):
        for lag in [1, 3, 7]:
            lagged = np.zeros_like(agg_all)
            for t in range(t_dim):
                lagged[t] = agg_all[max(0, t - lag)]
            extra_parts.append(lagged)
        delta7 = np.zeros_like(agg_all)
        for t in range(t_dim):
            delta7[t] = agg_all[t] - agg_all[max(0, t - 7)]
        extra_parts.append(delta7)

    extra_parts.append(lead_aligned_all)

    extra = np.concatenate(extra_parts, axis=-1)  # [T, N, 54]
    all_features_ext = np.concatenate([all_features, extra], axis=-1)  # [T, N, 166]

    new_names = get_feature_names_v2(data.meta)
    return all_features_ext, new_names


def build_tabular_splits(
    data: Data,
    feature_set: str = "node_only",
) -> Dict[str, Any]:
    """Extract flattened tabular train/val/test splits and metadata targets.

    Args:
        data: GraphSense PyG Data object.
        feature_set: 'node_only' (64), 'node_neighbour' (112), or
                     'node_neighbour_v2' (142 = 112 + lagged/delta/lead-time features).

    Returns:
        Dictionary containing X and y matrices for train, val, and test splits,
        along with auxiliary evaluation metadata (disrupted_now, echelons, etc.).
    """
    if feature_set not in ("node_only", "node_neighbour", "node_neighbour_v2"):
        raise ValueError(f"Unknown feature_set '{feature_set}'. Must be 'node_only', 'node_neighbour', or 'node_neighbour_v2'.")

    include_neighbours = feature_set in ("node_neighbour", "node_neighbour_v2")
    all_features, feature_names = build_all_day_features(data, include_neighbours=include_neighbours)

    # For node_neighbour_v2: extend with lagged/delta/lead-time neighbour features
    if feature_set == "node_neighbour_v2":
        all_features, feature_names = _extend_v2_neighbour_features(data, all_features, feature_names)

    day_indices = data.day_indices
    tr_days = day_indices["train"]
    va_days = day_indices["val"]
    te_days = day_indices["test"]

    n_dim = data.num_nodes
    echelons = torch.argmax(data.x[:, :5], dim=1).cpu().numpy()

    # Dynamic target arrays: [T, N]
    y_disrupt = data.y_disrupt.cpu().numpy()
    y_onset = data.y_onset.cpu().numpy()
    disrupted_now = data.disrupted_now.cpu().numpy()

    def flatten_split(days: np.ndarray) -> Dict[str, np.ndarray]:
        d_len = len(days)
        # X: [days * N, num_features]
        X = all_features[days].reshape(d_len * n_dim, -1)
        yd = y_disrupt[days].reshape(-1)
        yo = y_onset[days].reshape(-1)
        dn = disrupted_now[days].reshape(-1)

        # Repetition metadata
        ech_tiled = np.tile(echelons, d_len)
        nid_tiled = np.tile(np.arange(n_dim), d_len)
        day_repeated = np.repeat(days, n_dim)

        return {
            "X": X,
            "y_disrupt": yd,
            "y_onset": yo,
            "disrupted_now": dn,
            "echelons": ech_tiled,
            "node_ids": nid_tiled,
            "days": day_repeated,
        }

    train_data = flatten_split(tr_days)
    val_data = flatten_split(va_days)
    test_data = flatten_split(te_days)

    return {
        "feature_set": feature_set,
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "train": train_data,
        "val": val_data,
        "test": test_data,
    }


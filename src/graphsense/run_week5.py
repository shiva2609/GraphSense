"""Week 5 orchestrator for GraphSense: GATv2, Temporal GAT, and faithfulness evaluation.

Run:
    python -m graphsense.run_week5

Outputs (all in results/):
    week5_main_results.csv       — GATv2 + TemporalGAT vs MLP/GCN/XGBoost
    week5_faithfulness_gt.csv    — per-explainer precision@k, recall@k, AUROC, rank_corr vs GT
    week5_faithfulness_model.csv — comprehensiveness@k, sufficiency@k vs random
    week5_sanity.csv             — model randomisation test + cross-seed stability
    week5_summary.md             — answers to 5 questions
    results/figures/             — attention maps, faithfulness bars, comp/suff curves
    results/payloads/            — payload_schema.json, payload_examples.jsonl (20 examples)

Week 5 frozen config (from Week 4):
    Data: data_large_v2, seeds 42-46
    Target: y_onset_next_7d (healthy node-days only)
    Features: node_only (64), standardised on TRAIN only
    GCN baseline: upstream, L=2, hidden=32, dropout=0.1, lr=1e-3, wd=1e-4, bce
"""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

warnings.filterwarnings("ignore", category=UserWarning)

from graphsense.data import load_dataset
from graphsense.eval import evaluate_split, find_optimal_threshold, get_onset_eval_mask
from graphsense.gnn_data import build_gnn_datasets, make_dataloaders, GraphSnapshotDataset
from graphsense.models import NodeMLP, SupplyChainGCN, count_parameters
from graphsense.models_w5 import SupplyChainGATv2, TemporalGATv2, EDGE_DIM
from graphsense.train_gnn import (
    BinaryFocalLossWithLogits,
    compute_train_pos_weight,
    predict_loader,
    train_single_model,
)
from graphsense.stats import stratified_block_bootstrap_ci, wilcoxon_paired
from graphsense.explain import (
    explain_gat_attention,
    explain_gnnexplainer,
    explain_gradient_saliency,
    explain_dependency_weight,
    explain_random_edges,
    explain_nearest_anomaly,
    compute_faithfulness_vs_ground_truth,
    compute_comprehensiveness_sufficiency,
    model_randomisation_test,
    explanation_stability,
)
from graphsense.causal_paths import extract_causal_paths, build_propagated_onset_index
from graphsense.payload import (
    build_explanation_payload,
    validate_payload,
    save_payload_examples,
    save_payload_schema,
    PAYLOAD_SCHEMA,
)
from graphsense.utils import get_project_root, set_seed

ROOT = get_project_root()
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
PAYLOADS = RESULTS / "payloads"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
PAYLOADS.mkdir(exist_ok=True)

DATA_DIR_V2 = ROOT / "data_large_v2"
SEEDS = [42, 43, 44, 45, 46]
TRAIN_SEEDS = [0, 1, 2]
TARGET = "y_onset_next_7d"

# Frozen configs (from Week 4 VAL tuning — do not retune on test)
FROZEN_GCN = dict(hidden_dim=32, num_layers=2, dropout=0.1, lr=1e-3, weight_decay=1e-4,
                  direction="upstream", loss_type="bce")
FROZEN_MLP = dict(hidden_dim=64, num_layers=1, dropout=0.1, lr=1e-3, weight_decay=1e-4,
                  loss_type="bce")
# GATv2 config (hidden_dim=16 per head * 4 heads = 64 dims, closer to GCN budget)
FROZEN_GAT = dict(hidden_dim=16, num_layers=2, heads=4, dropout=0.1, lr=1e-3,
                  weight_decay=1e-4, loss_type="bce")
# TemporalGAT config (lr=2e-3 for faster convergence in 12 epochs)
FROZEN_TGAT_K7 = dict(hidden_dim=16, num_gat_layers=2, heads=4, dropout=0.1,
                       gru_hidden=32, window_k=7, lr=2e-3, weight_decay=1e-4, loss_type="bce")
FROZEN_TGAT_K14 = {**FROZEN_TGAT_K7, "window_k": 14}

DEVICE = torch.device("cpu")  # GATv2Conv scatter_reduce is not supported on MPS in PyTorch 2.3
torch.set_num_threads(4)
MAX_EPOCHS = 25
PATIENCE = 6
TEMPORAL_MAX_EPOCHS = 10
TEMPORAL_PATIENCE = 3
BATCH_SIZE = 32
TEMPORAL_BATCH_SIZE = 64

# Explainer names
EXPLAINERS = ["attn_last", "attn_mean", "attn_rollout", "gnnexplainer", "gradient", "dep_weight", "random", "nearest_anomaly"]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_data_with_edge_attr(seed: int) -> Data:
    """Load dataset and ensure edge_attr is a [E, 8] float tensor."""
    data = load_dataset(str(DATA_DIR_V2 / f"seed_{seed}"))
    if data.edge_attr is None:
        raise ValueError(f"seed {seed}: edge_attr missing.")
    data.edge_attr = data.edge_attr.float()
    return data


class TemporalSnapshotDataset(GraphSnapshotDataset):
    """Extension that provides history windows for TemporalGATv2.

    For each day t, returns x_history [N, K, F] (days max(0, t-K+1)..t padded
    with zeros if needed) and edge_attr [E, 8] so PyG DataLoader batches them
    along the node/edge dimensions cleanly.
    """

    def __init__(self, *args, edge_attr: torch.Tensor, window_k: int = 7, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.edge_attr_full = edge_attr
        self.window_k = window_k

    def __getitem__(self, idx: int) -> Data:
        item = super().__getitem__(idx)  # access_count incremented here
        t = int(self.days[idx])
        K = self.window_k
        history_days = list(range(max(0, t - K + 1), t + 1))
        x_hist = torch.zeros(self.n_nodes, K, self.n_features)
        for i, hd in enumerate(history_days):
            x_hist[:, K - len(history_days) + i, :] = self.x_norm[hd]
        item.x_history = x_hist  # [N, K, F]
        item.edge_attr = self.edge_attr_full
        return item


def build_temporal_datasets(
    data: Data,
    window_k: int = 7,
) -> Dict[str, Any]:
    """Build temporal datasets (with history windows) for TemporalGATv2."""
    from graphsense.features import build_all_day_features
    all_feats, feature_names = build_all_day_features(data, include_neighbours=False)
    tr_days = data.day_indices["train"]
    va_days = data.day_indices["val"]
    te_days = data.day_indices["test"]

    tr_flat = all_feats[tr_days].reshape(-1, all_feats.shape[-1]).astype(np.float64)
    mean = tr_flat.mean(axis=0)
    std = tr_flat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    x_norm = ((all_feats.astype(np.float64) - mean) / std).astype(np.float32)
    x_norm_t = torch.from_numpy(x_norm)

    edge_index = data.edge_index.cpu().long()
    edge_attr = data.edge_attr.cpu().float()
    edge_weight = edge_attr[:, 2]

    y_onset = data.y_onset.cpu()
    y_disrupt = data.y_disrupt.cpu()
    disrupted_now = data.disrupted_now.cpu()
    echelons = torch.argmax(data.x[:, :5], dim=1).cpu().long()

    datasets: Dict[str, Any] = {}
    for split_name, days in [("train", tr_days), ("val", va_days), ("test", te_days)]:
        ds = TemporalSnapshotDataset(
            x_norm=x_norm_t,
            edge_index=edge_index,
            edge_weight=edge_weight,
            y_onset=y_onset,
            y_disrupt=y_disrupt,
            disrupted_now=disrupted_now,
            echelons=echelons,
            days=days,
            split_name=split_name,
            edge_attr=edge_attr,
            window_k=window_k,
        )
        datasets[split_name] = ds

    datasets["edge_attr"] = edge_attr
    datasets["feature_names"] = feature_names
    datasets["num_features"] = len(feature_names)
    datasets["scaler_mean"] = mean
    datasets["scaler_std"] = std

    return datasets


# ---------------------------------------------------------------------------
# Temporal model training (wraps train_single_model)
# ---------------------------------------------------------------------------

def predict_temporal_loader(
    model: TemporalGATv2,
    loader: PyGDataLoader,
    target: str,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Inference for TemporalGATv2 (uses x_history and batch.edge_attr)."""
    model.eval()
    is_onset = (target == "y_onset_next_7d")
    ys, probs, days_list, nids, echs = [], [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            ea = batch.edge_attr if hasattr(batch, "edge_attr") else None
            logits = model(batch.x_history, batch.edge_index, edge_attr=ea)
            p = torch.sigmoid(logits)
            y = batch.y_onset if is_onset else batch.y_disrupt

            if is_onset:
                mask = batch.mask_onset
                y = y[mask]; p = p[mask]
                d = batch.day[batch.batch[mask]]
                n = batch.node_ids[mask]
                e = batch.echelons[mask]
            else:
                d = batch.day[batch.batch]
                n = batch.node_ids
                e = batch.echelons

            ys.append(y.cpu().numpy())
            probs.append(p.cpu().numpy())
            days_list.append(d.cpu().numpy())
            nids.append(n.cpu().numpy())
            echs.append(e.cpu().numpy())

    return {
        "y_true": np.concatenate(ys).astype(np.int64),
        "y_prob": np.concatenate(probs).astype(np.float32),
        "days": np.concatenate(days_list).astype(np.int64),
        "node_ids": np.concatenate(nids).astype(np.int64),
        "echelons": np.concatenate(echs).astype(np.int64),
    }


def train_temporal_model(
    model: TemporalGATv2,
    train_loader: PyGDataLoader,
    val_loader: PyGDataLoader,
    target: str = TARGET,
    cfg: Dict[str, Any] = None,
    device: torch.device = DEVICE,
    train_seed: int = 0,
) -> Dict[str, Any]:
    """Train TemporalGATv2."""
    if cfg is None:
        cfg = FROZEN_TGAT_K7
    set_seed(train_seed)
    model = model.to(device)
    is_onset = (target == TARGET)

    n_pos = 0.0; n_tot = 0.0
    for batch in train_loader:
        y = batch.y_onset if is_onset else batch.y_disrupt
        if is_onset:
            y = y[batch.mask_onset]
        n_pos += float(y.sum()); n_tot += float(y.numel())
    pos_w = float((n_tot - n_pos) / max(n_pos, 1.0))
    pos_w_t = torch.tensor([pos_w], device=device)

    if cfg.get("loss_type", "bce") == "bce":
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w_t)
    else:
        criterion = BinaryFocalLossWithLogits(gamma=2.0, pos_weight=pos_w_t)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3),
                             weight_decay=cfg.get("weight_decay", 1e-4))
    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, TEMPORAL_MAX_EPOCHS + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            ea = batch.edge_attr if hasattr(batch, "edge_attr") else None
            opt.zero_grad()
            logits = model(batch.x_history, batch.edge_index, edge_attr=ea)
            y = batch.y_onset if is_onset else batch.y_disrupt
            if is_onset:
                mask = batch.mask_onset
                logits = logits[mask]; y = y[mask]
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        val_out = predict_temporal_loader(model, val_loader, target, device)
        val_pr = float(average_precision_score(val_out["y_true"], val_out["y_prob"])) \
            if len(np.unique(val_out["y_true"])) > 1 else 0.0

        if val_pr > best_val + 1e-5:
            best_val = val_pr
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= TEMPORAL_PATIENCE:
                break

    model.load_state_dict(best_state)
    val_out = predict_temporal_loader(model, val_loader, target, device)
    opt_thr, opt_f1 = find_optimal_threshold(val_out["y_true"], val_out["y_prob"])
    return {"model": model, "best_val_pr_auc": best_val, "optimal_threshold": opt_thr, "val_f1": opt_f1}


# ---------------------------------------------------------------------------
# GATv2 prediction (passes edge_attr)
# ---------------------------------------------------------------------------

def predict_gat_loader(
    model: SupplyChainGATv2,
    loader: PyGDataLoader,
    target: str,
    device: torch.device,
    return_attention: bool = False,
) -> Dict[str, np.ndarray]:
    """Inference for GATv2 (passes edge_attr through loader batches)."""
    model.eval()
    is_onset = (target == "y_onset_next_7d")
    ys, probs, days_list, nids, echs = [], [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            # edge_attr stored in batch
            ea = batch.edge_attr if hasattr(batch, "edge_attr") and batch.edge_attr is not None else None
            logits = model(batch.x, batch.edge_index, edge_attr=ea, return_attention=return_attention)
            p = torch.sigmoid(logits)
            y = batch.y_onset if is_onset else batch.y_disrupt

            if is_onset:
                mask = batch.mask_onset
                y = y[mask]; p = p[mask]
                d = batch.day[batch.batch[mask]]
                n = batch.node_ids[mask]
                e = batch.echelons[mask]
            else:
                d = batch.day[batch.batch]
                n = batch.node_ids
                e = batch.echelons

            ys.append(y.cpu().numpy())
            probs.append(p.cpu().numpy())
            days_list.append(d.cpu().numpy())
            nids.append(n.cpu().numpy())
            echs.append(e.cpu().numpy())

    return {
        "y_true": np.concatenate(ys).astype(np.int64),
        "y_prob": np.concatenate(probs).astype(np.float32),
        "days": np.concatenate(days_list).astype(np.int64),
        "node_ids": np.concatenate(nids).astype(np.int64),
        "echelons": np.concatenate(echs).astype(np.int64),
    }


def build_gnn_datasets_with_edge_attr(data: Data) -> Dict[str, Any]:
    """Build GNN datasets and wrap each split so every Data item includes edge_attr."""
    ds = build_gnn_datasets(data, edge_mode="normal")
    edge_attr = data.edge_attr.cpu().float()
    wrapped = wrap_datasets_with_edge_attr(ds, edge_attr)
    wrapped["edge_attr"] = edge_attr
    return wrapped


class _GATv2DatasetWrapper(GraphSnapshotDataset):
    """Wraps GraphSnapshotDataset to include edge_attr in each Data item."""

    def __init__(self, base_ds: GraphSnapshotDataset, edge_attr: torch.Tensor) -> None:
        # Copy all attributes
        super().__init__(
            x_norm=base_ds.x_norm,
            edge_index=base_ds.edge_index,
            edge_weight=base_ds.edge_weight,
            y_onset=base_ds.y_onset,
            y_disrupt=base_ds.y_disrupt,
            disrupted_now=base_ds.disrupted_now,
            echelons=base_ds.echelons,
            days=base_ds.days,
            split_name=base_ds.split_name,
        )
        self.edge_attr_full = edge_attr
        self.access_count = base_ds.access_count

    def __getitem__(self, idx: int) -> Data:
        item = super().__getitem__(idx)
        item.edge_attr = self.edge_attr_full
        return item


def wrap_datasets_with_edge_attr(ds: Dict[str, Any], edge_attr: torch.Tensor) -> Dict[str, Any]:
    """Wrap base datasets to inject edge_attr into every Data item."""
    wrapped = dict(ds)
    for split in ["train", "val", "test"]:
        wrapped[split] = _GATv2DatasetWrapper(ds[split], edge_attr)
    return wrapped


# ---------------------------------------------------------------------------
# Main experiment: GATv2 + TemporalGAT evaluation
# ---------------------------------------------------------------------------

_OTYPE_CACHE: Dict[int, Dict[Tuple[int, int], str]] = {}


def _compute_exog_prop_pr_auc(
    seed: int,
    test_out: Dict[str, np.ndarray],
) -> Tuple[float, float]:
    """Compute PR-AUC separately on exogenous and propagated test onsets."""
    from graphsense.onset_decomposition import compute_onset_decomposition

    if seed not in _OTYPE_CACHE:
        seed_dir = DATA_DIR_V2 / f"seed_{seed}"
        decomp = compute_onset_decomposition(seed_dir)
        otype_map: Dict[Tuple[int, int], str] = {}
        for _, r in decomp.iterrows():
            otype_map[(int(r["node_id"]), int(r["day"]))] = str(r["label"])
        _OTYPE_CACHE[seed] = otype_map
    else:
        otype_map = _OTYPE_CACHE[seed]

    y_true = test_out["y_true"]
    y_prob = test_out["y_prob"]
    days = test_out["days"]
    nids = test_out["node_ids"]

    otypes = np.array([otype_map.get((int(n), int(d)), "none") for n, d in zip(nids, days)])
    neg_mask = (y_true == 0)

    exog_mask = neg_mask | (otypes == "exogenous")
    prop_mask = neg_mask | (otypes == "propagated") | (otypes == "both")

    exog_pr = float(average_precision_score(y_true[exog_mask], y_prob[exog_mask])) \
        if len(np.unique(y_true[exog_mask])) > 1 else float("nan")
    prop_pr = float(average_precision_score(y_true[prop_mask], y_prob[prop_mask])) \
        if len(np.unique(y_true[prop_mask])) > 1 else float("nan")
    return exog_pr, prop_pr


def _run_xgb_for_seed(seed: int, feature_set: str) -> Dict[str, np.ndarray]:
    """Run XGBoost baseline on data_large_v2 for a single seed."""
    import xgboost as xgb
    from graphsense.features import build_tabular_splits

    data = load_data_with_edge_attr(seed)
    feat_dict = build_tabular_splits(data, feature_set=feature_set)
    X_tr, y_tr, m_tr = feat_dict["train"]["X"], feat_dict["train"]["y_onset"], feat_dict["train"]["disrupted_now"]
    X_va, y_va, m_va = feat_dict["val"]["X"], feat_dict["val"]["y_onset"], feat_dict["val"]["disrupted_now"]
    X_te, y_te, m_te = feat_dict["test"]["X"], feat_dict["test"]["y_onset"], feat_dict["test"]["disrupted_now"]

    # Healthy mask
    tr_ok = (m_tr == 0)
    va_ok = (m_va == 0)
    te_ok = (m_te == 0)

    X_tr_h, y_tr_h = X_tr[tr_ok], y_tr[tr_ok]
    X_va_h, y_va_h = X_va[va_ok], y_va[va_ok]
    X_te_h, y_te_h = X_te[te_ok], y_te[te_ok]

    n_pos = float(y_tr_h.sum())
    scale_pos = float((len(y_tr_h) - n_pos) / max(n_pos, 1.0))

    clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        early_stopping_rounds=20,
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(X_tr_h, y_tr_h, eval_set=[(X_va_h, y_va_h)], verbose=False)
    y_prob = clf.predict_proba(X_te_h)[:, 1].astype(np.float32)

    return {
        "y_true": y_te_h.astype(np.int64),
        "y_prob": y_prob,
        "days": feat_dict["test"]["days"][te_ok].astype(np.int64),
        "node_ids": feat_dict["test"]["node_ids"][te_ok].astype(np.int64),
    }


def run_gat_experiments() -> Tuple[pd.DataFrame, Dict]:
    """Run GATv2 and TemporalGAT across 5 data seeds x 3 train seeds, plus XGBoost."""
    print("\n=== WEEK 5: GATv2 + Temporal GAT Experiments ===")
    all_rows = []
    last_gat_model = None
    last_gat_seed_data = None
    last_gat_thr = 0.5

    # Store per-seed mean predictions for paired bootstrap stats
    per_seed_preds: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {
        m: {} for m in [
            "MLP", "GCN (upstream, L=2)", "GATv2 (L=2)",
            "TemporalGAT (K=7)", "TemporalGAT (K=14)",
            "XGBoost (node_only)", "XGBoost (node_neighbour_v2)",
        ]
    }

    for seed in SEEDS:
        print(f"  Seed {seed}...", flush=True)
        data = load_data_with_edge_attr(seed)
        ds_base = build_gnn_datasets(data, edge_mode="normal")
        edge_attr = data.edge_attr.cpu().float()
        ds_gat = wrap_datasets_with_edge_attr(ds_base, edge_attr)

        ds_tgat7 = build_temporal_datasets(data, window_k=7)
        ds_tgat14 = build_temporal_datasets(data, window_k=14)

        # XGBoost baselines (deterministic per data seed)
        for xgb_fset, xgb_name in [("node_only", "XGBoost (node_only)"),
                                    ("node_neighbour_v2", "XGBoost (node_neighbour_v2)")]:
            xgb_out = _run_xgb_for_seed(seed, xgb_fset)
            exog_pr, prop_pr = _compute_exog_prop_pr_auc(seed, xgb_out)
            _add_row(all_rows, xgb_name, xgb_fset, seed, 0, xgb_out, 0.5, exog_pr, prop_pr)
            per_seed_preds[xgb_name][seed] = xgb_out

        # Accumulate neural probs across train seeds for paired bootstrap
        neural_prob_accum: Dict[str, List[np.ndarray]] = {
            "MLP": [], "GCN (upstream, L=2)": [], "GATv2 (L=2)": [],
            "TemporalGAT (K=7)": [], "TemporalGAT (K=14)": [],
        }
        neural_ref_out: Dict[str, Dict[str, np.ndarray]] = {}

        for train_seed in TRAIN_SEEDS:
            print(f"    train_seed {train_seed}...", flush=True)
            set_seed(train_seed)

            # --- MLP ---
            mlp = NodeMLP(in_dim=ds_base["num_features"], hidden_dim=FROZEN_MLP["hidden_dim"],
                          num_layers=FROZEN_MLP["num_layers"], dropout=FROZEN_MLP["dropout"])
            tr_l = PyGDataLoader(ds_base["train"], batch_size=BATCH_SIZE, shuffle=True)
            va_l = PyGDataLoader(ds_base["val"], batch_size=BATCH_SIZE, shuffle=False)
            te_l = PyGDataLoader(ds_base["test"], batch_size=BATCH_SIZE, shuffle=False)
            res_mlp = train_single_model(mlp, tr_l, va_l, TARGET, FROZEN_MLP["loss_type"],
                                         FROZEN_MLP["lr"], FROZEN_MLP["weight_decay"],
                                         MAX_EPOCHS, PATIENCE, train_seed, DEVICE)
            test_out_mlp = predict_loader(res_mlp["model"], te_l, TARGET, DEVICE)
            exog_pr, prop_pr = _compute_exog_prop_pr_auc(seed, test_out_mlp)
            _add_row(all_rows, "MLP", "node_only", seed, train_seed, test_out_mlp, res_mlp["optimal_threshold"], exog_pr, prop_pr)
            neural_prob_accum["MLP"].append(test_out_mlp["y_prob"])
            neural_ref_out["MLP"] = test_out_mlp

            # --- GCN upstream L=2 ---
            gcn = SupplyChainGCN(in_dim=ds_base["num_features"], hidden_dim=FROZEN_GCN["hidden_dim"],
                                  num_layers=FROZEN_GCN["num_layers"], dropout=FROZEN_GCN["dropout"],
                                  direction=FROZEN_GCN["direction"])
            res_gcn = train_single_model(gcn, tr_l, va_l, TARGET, FROZEN_GCN["loss_type"],
                                          FROZEN_GCN["lr"], FROZEN_GCN["weight_decay"],
                                          MAX_EPOCHS, PATIENCE, train_seed, DEVICE)
            test_out_gcn = predict_loader(res_gcn["model"], te_l, TARGET, DEVICE)
            exog_pr, prop_pr = _compute_exog_prop_pr_auc(seed, test_out_gcn)
            _add_row(all_rows, "GCN (upstream, L=2)", "node_only", seed, train_seed, test_out_gcn, res_gcn["optimal_threshold"], exog_pr, prop_pr)
            neural_prob_accum["GCN (upstream, L=2)"].append(test_out_gcn["y_prob"])
            neural_ref_out["GCN (upstream, L=2)"] = test_out_gcn

            # --- GATv2 L=2 ---
            gat = SupplyChainGATv2(in_dim=ds_base["num_features"], hidden_dim=FROZEN_GAT["hidden_dim"],
                                    num_layers=FROZEN_GAT["num_layers"], heads=FROZEN_GAT["heads"],
                                    dropout=FROZEN_GAT["dropout"], edge_dim=EDGE_DIM)
            tr_lg = PyGDataLoader(ds_gat["train"], batch_size=BATCH_SIZE, shuffle=True)
            va_lg = PyGDataLoader(ds_gat["val"], batch_size=BATCH_SIZE, shuffle=False)
            te_lg = PyGDataLoader(ds_gat["test"], batch_size=BATCH_SIZE, shuffle=False)

            gat = _train_gat(gat, tr_lg, va_lg, FROZEN_GAT, train_seed)
            test_out_gat = predict_gat_loader(gat["model"], te_lg, TARGET, DEVICE)
            exog_pr, prop_pr = _compute_exog_prop_pr_auc(seed, test_out_gat)
            _add_row(all_rows, "GATv2 (L=2)", "node_only+edge_attr", seed, train_seed, test_out_gat, gat["optimal_threshold"], exog_pr, prop_pr)
            neural_prob_accum["GATv2 (L=2)"].append(test_out_gat["y_prob"])
            neural_ref_out["GATv2 (L=2)"] = test_out_gat

            if seed == SEEDS[-1] and train_seed == TRAIN_SEEDS[-1]:
                last_gat_model = gat["model"]
                last_gat_seed_data = data
                last_gat_thr = gat["optimal_threshold"]

            # --- TemporalGAT K=7 ---
            tgat7 = TemporalGATv2(in_dim=ds_base["num_features"], hidden_dim=FROZEN_TGAT_K7["hidden_dim"],
                                   num_gat_layers=FROZEN_TGAT_K7["num_gat_layers"],
                                   heads=FROZEN_TGAT_K7["heads"], dropout=FROZEN_TGAT_K7["dropout"],
                                   gru_hidden=FROZEN_TGAT_K7["gru_hidden"], window_k=7)
            tr_lt7 = PyGDataLoader(ds_tgat7["train"], batch_size=TEMPORAL_BATCH_SIZE, shuffle=True)
            va_lt7 = PyGDataLoader(ds_tgat7["val"], batch_size=TEMPORAL_BATCH_SIZE, shuffle=False)
            te_lt7 = PyGDataLoader(ds_tgat7["test"], batch_size=TEMPORAL_BATCH_SIZE, shuffle=False)
            res_tgat7 = train_temporal_model(tgat7, tr_lt7, va_lt7, TARGET, FROZEN_TGAT_K7, DEVICE, train_seed=train_seed)
            test_out_tgat7 = predict_temporal_loader(res_tgat7["model"], te_lt7, TARGET, DEVICE)
            exog_pr, prop_pr = _compute_exog_prop_pr_auc(seed, test_out_tgat7)
            _add_row(all_rows, "TemporalGAT (K=7)", "node_only+edge_attr+history", seed, train_seed,
                     test_out_tgat7, res_tgat7["optimal_threshold"], exog_pr, prop_pr)
            neural_prob_accum["TemporalGAT (K=7)"].append(test_out_tgat7["y_prob"])
            neural_ref_out["TemporalGAT (K=7)"] = test_out_tgat7

            # --- TemporalGAT K=14 ---
            tgat14 = TemporalGATv2(in_dim=ds_base["num_features"], hidden_dim=FROZEN_TGAT_K14["hidden_dim"],
                                    num_gat_layers=FROZEN_TGAT_K14["num_gat_layers"],
                                    heads=FROZEN_TGAT_K14["heads"], dropout=FROZEN_TGAT_K14["dropout"],
                                    gru_hidden=FROZEN_TGAT_K14["gru_hidden"], window_k=14)
            tr_lt14 = PyGDataLoader(ds_tgat14["train"], batch_size=TEMPORAL_BATCH_SIZE, shuffle=True)
            va_lt14 = PyGDataLoader(ds_tgat14["val"], batch_size=TEMPORAL_BATCH_SIZE, shuffle=False)
            te_lt14 = PyGDataLoader(ds_tgat14["test"], batch_size=TEMPORAL_BATCH_SIZE, shuffle=False)
            res_tgat14 = train_temporal_model(tgat14, tr_lt14, va_lt14, TARGET, FROZEN_TGAT_K14, DEVICE, train_seed=train_seed)
            test_out_tgat14 = predict_temporal_loader(res_tgat14["model"], te_lt14, TARGET, DEVICE)
            exog_pr, prop_pr = _compute_exog_prop_pr_auc(seed, test_out_tgat14)
            _add_row(all_rows, "TemporalGAT (K=14)", "node_only+edge_attr+history", seed, train_seed,
                     test_out_tgat14, res_tgat14["optimal_threshold"], exog_pr, prop_pr)
            neural_prob_accum["TemporalGAT (K=14)"].append(test_out_tgat14["y_prob"])
            neural_ref_out["TemporalGAT (K=14)"] = test_out_tgat14

        for mname, plist in neural_prob_accum.items():
            ref = dict(neural_ref_out[mname])
            ref["y_prob"] = np.mean(plist, axis=0)
            per_seed_preds[mname][seed] = ref

    df = pd.DataFrame(all_rows)
    return df, {"last_gat_model": last_gat_model, "last_gat_data": last_gat_seed_data,
                "last_gat_thr": last_gat_thr, "per_seed_preds": per_seed_preds}


def _train_gat(gat: SupplyChainGATv2, tr_l: PyGDataLoader, va_l: PyGDataLoader,
               cfg: Dict, train_seed: int) -> Dict:
    """Train GATv2 model (handles edge_attr in batch)."""
    set_seed(train_seed)
    gat = gat.to(DEVICE)
    is_onset = True
    n_pos = 0.0; n_tot = 0.0
    for batch in tr_l:
        y = batch.y_onset[batch.mask_onset]
        n_pos += float(y.sum()); n_tot += float(y.numel())
    pos_w = float((n_tot - n_pos) / max(n_pos, 1.0))
    pos_w_t = torch.tensor([pos_w], device=DEVICE)

    if cfg.get("loss_type", "bce") == "bce":
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w_t)
    else:
        criterion = BinaryFocalLossWithLogits(gamma=2.0, pos_weight=pos_w_t)

    opt = torch.optim.AdamW(gat.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best_val = -1.0
    best_state = copy.deepcopy(gat.state_dict())
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        gat.train()
        for batch in tr_l:
            batch = batch.to(DEVICE)
            ea = batch.edge_attr if hasattr(batch, "edge_attr") else None
            opt.zero_grad()
            logits = gat(batch.x, batch.edge_index, edge_attr=ea)
            mask = batch.mask_onset
            loss = criterion(logits[mask], batch.y_onset[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gat.parameters(), 2.0)
            opt.step()

        val_out = predict_gat_loader(gat, va_l, TARGET, DEVICE)
        val_pr = float(average_precision_score(val_out["y_true"], val_out["y_prob"])) \
            if len(np.unique(val_out["y_true"])) > 1 else 0.0

        if val_pr > best_val + 1e-5:
            best_val = val_pr; best_state = copy.deepcopy(gat.state_dict()); no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    gat.load_state_dict(best_state)
    val_out = predict_gat_loader(gat, va_l, TARGET, DEVICE)
    opt_thr, opt_f1 = find_optimal_threshold(val_out["y_true"], val_out["y_prob"])
    return {"model": gat, "best_val_pr_auc": best_val, "optimal_threshold": opt_thr, "val_f1": opt_f1}


def _add_row(rows: List, model_name: str, feat_set: str, seed: int, train_seed: int,
             test_out: Dict, threshold: float,
             exog_pr_auc: float = float("nan"), prop_pr_auc: float = float("nan")) -> None:
    """Append an evaluation row."""
    y_true = test_out["y_true"]
    y_prob = test_out["y_prob"]

    if len(np.unique(y_true)) < 2:
        pr_auc = 0.0; roc_auc = 0.5
    else:
        pr_auc = float(average_precision_score(y_true, y_prob))
        roc_auc = float(roc_auc_score(y_true, y_prob))

    rows.append({
        "model": model_name, "feature_set": feat_set,
        "seed": seed, "train_seed": train_seed,
        "pr_auc": pr_auc, "roc_auc": roc_auc,
        "exog_pr_auc": exog_pr_auc, "prop_pr_auc": prop_pr_auc,
    })


# ---------------------------------------------------------------------------
# Faithfulness evaluation
# ---------------------------------------------------------------------------

def run_faithfulness_evaluation(
    gat_model: SupplyChainGATv2,
    data: Data,
    test_preds: Dict,
    threshold: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run all explainers and compute faithfulness vs GT and vs model."""
    print("\n=== Faithfulness Evaluation ===")

    edge_attr_df = pd.read_csv(DATA_DIR_V2 / f"seed_{SEEDS[-1]}" / "edge_attribution.csv")
    events_df = pd.read_csv(DATA_DIR_V2 / f"seed_{SEEDS[-1]}" / "events.csv")
    edges_df = pd.read_csv(DATA_DIR_V2 / f"seed_{SEEDS[-1]}" / "edges.csv")
    nodes_df = pd.read_csv(DATA_DIR_V2 / f"seed_{SEEDS[-1]}" / "nodes.csv")

    # Build ground-truth causal paths for all test positive onsets
    onset_node_days = build_propagated_onset_index(test_preds)
    print(f"  Test positive onset node-days: {len(onset_node_days)}")

    causal_paths = extract_causal_paths(
        edge_attr_df, events_df, edges_df, onset_node_days, window_before=7
    )

    # Build edge_index numpy for single-source detection
    ei_np = data.edge_index.cpu().numpy()

    # Build GNN datasets for single-snapshot access
    ds = build_gnn_datasets_with_edge_attr(data)
    te_ds = ds["test"]
    edge_attr = ds["edge_attr"].to(DEVICE)

    # Build lookup: (node_id, day) -> dataset idx
    day_to_idx: Dict[Tuple[int, int], int] = {}
    for i, d in enumerate(te_ds.days):
        # We need a snapshot for each test day
        day_to_idx[int(d)] = i

    # Restrict to onset node-days with known causal paths
    eval_node_days = [
        (n, d) for n, d in onset_node_days
        if (n, d) in causal_paths and causal_paths[(n, d)].edge_ids
    ]
    print(f"  Node-days with causal paths: {len(eval_node_days)}")
    if not eval_node_days:
        print("  WARNING: No node-days with causal paths — skipping faithfulness.")
        return pd.DataFrame(), pd.DataFrame()

    # Feature names
    from graphsense.features import build_all_day_features
    _, feature_names = build_all_day_features(data, include_neighbours=False)

    gt_rows = []
    model_rows = []

    # Limit to 100 node-days for speed (block-sampled)
    rng = np.random.default_rng(42)
    max_eval = min(100, len(eval_node_days))
    eval_sample = [eval_node_days[i] for i in rng.choice(len(eval_node_days), max_eval, replace=False)]

    for node_id, day in eval_sample:
        # Get snapshot for this day
        if day not in day_to_idx:
            continue
        idx = day_to_idx[day]
        # Build a single-snapshot Data object
        snap = te_ds[idx]  # Data object
        snap = snap.to(DEVICE)

        # Base probability
        with torch.no_grad():
            ea = snap.edge_attr if hasattr(snap, "edge_attr") else edge_attr
            logit = gat_model(snap.x.unsqueeze(0).squeeze(0) if snap.x.dim() == 2 else snap.x,
                               snap.edge_index, edge_attr=ea, return_attention=True)
            base_prob = float(torch.sigmoid(logit[node_id]).item())

        causal = causal_paths[(node_id, day)]
        # Map edge_ids (from edges_df edge_id) to edge_index positions
        edge_id_to_idx: Dict[int, int] = {}
        for eidx in range(ei_np.shape[1]):
            src = int(ei_np[0, eidx]); dst = int(ei_np[1, eidx])
            row = edges_df[(edges_df["src"] == src) & (edges_df["dst"] == dst)]
            if not row.empty:
                edge_id_to_idx[int(row.iloc[0]["edge_id"])] = eidx

        true_causal_idxs = [edge_id_to_idx[eid] for eid in causal.edge_ids if eid in edge_id_to_idx]
        true_weights = [causal.edge_weights[i] for i, eid in enumerate(causal.edge_ids) if eid in edge_id_to_idx]

        if not true_causal_idxs:
            continue

        # --- Run all explainers ---
        expl_results: Dict[str, Dict[int, float]] = {}

        # A. GAT attention variants
        for mode in ["last_layer", "mean_layers", "rollout"]:
            key = f"attn_{mode.split('_')[0]}" if mode != "rollout" else "attn_rollout"
            # Already have attention from last forward (return_attention=True above)
            attn_out = explain_gat_attention(gat_model, snap, [node_id], DEVICE, mode=mode)
            expl_results[key] = attn_out.get(node_id, {})

        # B. GNNExplainer (fewer epochs for speed)
        gnne_out = explain_gnnexplainer(gat_model, snap, [node_id], DEVICE, num_epochs=30)
        expl_results["gnnexplainer"] = gnne_out.get(node_id, {})

        # C. Gradient saliency
        grad_out = explain_gradient_saliency(gat_model, snap, [node_id], DEVICE)
        expl_results["gradient"] = grad_out.get(node_id, {})

        # D. Non-model baselines
        expl_results["dep_weight"] = explain_dependency_weight(snap, [node_id]).get(node_id, {})
        expl_results["random"] = explain_random_edges(snap, [node_id], seed=day * 1000 + node_id).get(node_id, {})
        x_norm = snap.x.cpu()
        expl_results["nearest_anomaly"] = explain_nearest_anomaly(snap, [node_id], x_norm, feature_names).get(node_id, {})

        # Compute faithfulness vs GT
        for expl_name, scores in expl_results.items():
            metrics_gt = compute_faithfulness_vs_ground_truth(
                scores, true_causal_idxs, true_weights
            )
            gt_rows.append({
                "node_id": node_id, "day": day, "explainer": expl_name,
                "is_single_source": causal.edge_ids and edges_df[
                    edges_df["edge_id"].isin(causal.edge_ids)]["is_single_source"].max() == 1
                    if not edges_df.empty and causal.edge_ids else False,
                **metrics_gt,
            })

        # Compute faithfulness vs model (comprehensiveness + sufficiency)
        # Only for model-based explainers (not random baseline)
        for expl_name in ["attn_last", "attn_rollout", "gnnexplainer", "gradient", "dep_weight", "random"]:
            scores = expl_results.get(expl_name, {})
            if scores:
                ea_snap = snap.edge_attr if hasattr(snap, "edge_attr") else edge_attr
                metrics_model = compute_comprehensiveness_sufficiency(
                    gat_model, snap, node_id, scores, base_prob, k_values=(1, 3, 5), device=DEVICE
                )
                model_rows.append({
                    "node_id": node_id, "day": day, "explainer": expl_name,
                    "base_prob": base_prob,
                    **metrics_model,
                })

    df_gt = pd.DataFrame(gt_rows)
    df_model = pd.DataFrame(model_rows)
    return df_gt, df_model


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def run_sanity_checks(
    gat_model_seed_a: SupplyChainGATv2,
    gat_model_seed_b: SupplyChainGATv2,
    data: Data,
) -> pd.DataFrame:
    """Model randomisation test + cross-seed explanation stability."""
    print("\n=== Sanity Checks ===")
    ds = build_gnn_datasets_with_edge_attr(data)
    te_ds = ds["test"]
    # Sample a few test snapshots
    sample_idx = min(5, len(te_ds) - 1)
    snap = te_ds[sample_idx].to(DEVICE)
    # Select target nodes that actually have incoming edges (tiers 1-4, not tier-0 raw material)
    dst_nodes = set(snap.edge_index[1].cpu().numpy().tolist())
    target_nodes = sorted(dst_nodes)[:20]

    # Randomisation test
    rand_metrics_a = model_randomisation_test(gat_model_seed_a, snap, target_nodes, DEVICE)
    rand_metrics_b = model_randomisation_test(gat_model_seed_b, snap, target_nodes, DEVICE)

    # Cross-seed stability
    expl_a = explain_gat_attention(gat_model_seed_a, snap, target_nodes, DEVICE, mode="rollout")
    expl_b = explain_gat_attention(gat_model_seed_b, snap, target_nodes, DEVICE, mode="rollout")
    stab = explanation_stability(expl_a, expl_b)

    # Edge-shuffle control: train GATv2 on shuffled edges and check GT AUROC
    from graphsense.gnn_data import prepare_edge_index_and_weight
    shuffled_ei, shuffled_ew = prepare_edge_index_and_weight(data, edge_mode="shuffled", seed=42)
    ds_shuf = build_gnn_datasets_with_edge_attr(data)
    for sp in ["train", "val", "test"]:
        ds_shuf[sp].edge_index = shuffled_ei
        ds_shuf[sp].edge_weight = shuffled_ew
    ds_shuf_w = wrap_datasets_with_edge_attr(ds_shuf, ds_shuf["edge_attr"])
    gat_shuf = SupplyChainGATv2(in_dim=ds_shuf["num_features"], hidden_dim=FROZEN_GAT["hidden_dim"],
                                num_layers=FROZEN_GAT["num_layers"], heads=FROZEN_GAT["heads"],
                                dropout=FROZEN_GAT["dropout"])
    res_shuf = _train_gat(gat_shuf,
                          PyGDataLoader(ds_shuf_w["train"], batch_size=BATCH_SIZE, shuffle=True),
                          PyGDataLoader(ds_shuf_w["val"], batch_size=BATCH_SIZE, shuffle=False),
                          FROZEN_GAT, train_seed=0)
    snap_shuf = ds_shuf_w["test"][sample_idx].to(DEVICE)
    expl_shuf = explain_gat_attention(res_shuf["model"], snap_shuf, target_nodes, DEVICE, mode="rollout")
    shuf_corr = explanation_stability(expl_a, expl_shuf)

    rows = [
        {"check": "model_randomisation_seed_a", **rand_metrics_a},
        {"check": "model_randomisation_seed_b", **rand_metrics_b},
        {"check": "cross_seed_stability", **stab},
        {"check": "edge_shuffle_control_vs_normal", **shuf_corr},
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Payload building
# ---------------------------------------------------------------------------

def build_payloads(
    gat_model: SupplyChainGATv2,
    data: Data,
    test_preds: Dict,
    threshold: float,
    n_examples: int = 20,
) -> None:
    """Build explanation payloads for high-risk predictions."""
    print("\n=== Building Explanation Payloads ===")
    nodes_df = pd.read_csv(DATA_DIR_V2 / f"seed_{SEEDS[-1]}" / "nodes.csv")
    edges_df = pd.read_csv(DATA_DIR_V2 / f"seed_{SEEDS[-1]}" / "edges.csv")

    ei_np = data.edge_index.cpu().numpy()
    edge_attr_np = data.edge_attr.cpu().numpy()

    ds = build_gnn_datasets_with_edge_attr(data)
    te_ds = ds["test"]
    day_to_idx = {int(d): i for i, d in enumerate(te_ds.days)}

    from graphsense.features import build_all_day_features
    all_feats, feature_names = build_all_day_features(data, include_neighbours=False)
    tr_days = data.day_indices["train"]
    tr_flat = all_feats[tr_days].reshape(-1, all_feats.shape[-1]).astype(np.float64)
    mean = tr_flat.mean(axis=0); std = tr_flat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    x_norm_all = ((all_feats.astype(np.float64) - mean) / std).astype(np.float32)

    # Find high-risk predictions (prob >= threshold)
    y_prob = test_preds["y_prob"]
    y_true = test_preds["y_true"]
    node_ids = test_preds["node_ids"]
    days = test_preds["days"]

    high_risk_mask = y_prob >= threshold
    hr_indices = np.where(high_risk_mask)[0]

    payloads = []
    for idx in hr_indices[:50]:  # cap at 50 candidates, pick 20 valid
        node_id = int(node_ids[idx])
        day = int(days[idx])
        prob = float(y_prob[idx])

        if day not in day_to_idx:
            continue
        snap = te_ds[day_to_idx[day]].to(DEVICE)
        x_norm_day = x_norm_all[day]  # [N, F]

        # Get edge scores from attention rollout (best explainer per evaluation)
        with torch.no_grad():
            ea = snap.edge_attr if hasattr(snap, "edge_attr") else data.edge_attr.to(DEVICE)
            _ = gat_model(snap.x, snap.edge_index, edge_attr=ea, return_attention=True)
        attn_out = explain_gat_attention(gat_model, snap, [node_id], DEVICE, mode="rollout")
        edge_scores = attn_out.get(node_id, {})

        payload = build_explanation_payload(
            node_id=node_id, day=day, predicted_prob=prob,
            edge_scores=edge_scores,
            nodes_df=nodes_df, edges_df=edges_df,
            edge_index=ei_np, edge_attr=edge_attr_np,
            x_norm=x_norm_day, feature_names=feature_names,
        )

        is_valid, errors = validate_payload(payload)
        if not is_valid:
            print(f"  WARNING: Payload for (node={node_id}, day={day}) invalid: {errors}")
            continue
        payloads.append(payload)
        if len(payloads) >= n_examples:
            break

    print(f"  Built {len(payloads)} valid payloads.")
    save_payload_examples(payloads, PAYLOADS / "payload_examples.jsonl", n_examples)
    save_payload_schema(PAYLOADS / "payload_schema.json")
    print(f"  Saved to {PAYLOADS}/")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(df_gt: pd.DataFrame, df_model: pd.DataFrame) -> None:
    """Generate Week 5 figures."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping figures.")
        return

    # Figure 1: Faithfulness vs GT (AUROC per explainer)
    if not df_gt.empty and "auroc" in df_gt.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        expl_order = ["attn_last", "attn_mean", "attn_rollout", "gnnexplainer",
                      "gradient", "dep_weight", "random", "nearest_anomaly"]
        present = [e for e in expl_order if e in df_gt["explainer"].unique()]
        means = df_gt.groupby("explainer")["auroc"].mean().reindex(present)
        stds = df_gt.groupby("explainer")["auroc"].std().reindex(present).fillna(0)
        ax.bar(range(len(present)), means.values, yerr=stds.values, capsize=4,
               color=["#2196F3" if "attn" in e or "gnn" in e or "grad" in e else "#FF5722" for e in present])
        ax.axhline(0.5, color="gray", linestyle="--", label="Random baseline (AUROC=0.5)")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(present, rotation=30, ha="right")
        ax.set_ylabel("AUROC vs Ground Truth")
        ax.set_title("Week 5: Explainer Faithfulness vs Simulator Ground Truth")
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES / "week5_faithfulness_gt.png", dpi=100)
        plt.close()
        print("  Saved week5_faithfulness_gt.png")

    # Figure 2: Comprehensiveness@k curves
    if not df_model.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, metric_base, title in zip(axes, ["comprehensiveness", "suff"],
                                           ["Comprehensiveness@k (↑ better)", "Sufficiency@k"]):
            expl_groups = df_model.groupby("explainer")
            for expl, grp in expl_groups:
                ks = [1, 3, 5]
                vals = [grp[f"{metric_base}@{k}"].mean() if f"{metric_base}@{k}" in grp.columns else np.nan for k in ks]
                ax.plot(ks, vals, marker="o", label=expl)
            ax.set_xlabel("k"); ax.set_ylabel(metric_base.capitalize())
            ax.set_title(title); ax.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(FIGURES / "week5_comp_suff.png", dpi=100)
        plt.close()
        print("  Saved week5_comp_suff.png")


def make_attention_map_figure(
    gat_model: SupplyChainGATv2,
    data: Data,
    df_gt: pd.DataFrame,
) -> None:
    """Plot attention maps overlaid on the L-hop subgraph for 3 representative events."""
    if df_gt.empty:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError:
        return

    ds = build_gnn_datasets_with_edge_attr(data)
    te_ds = ds["test"]
    day_to_idx = {int(d): i for i, d in enumerate(te_ds.days)}

    # Pick up to 3 distinct (node_id, day) pairs from df_gt
    pairs = df_gt[["node_id", "day"]].drop_duplicates().head(3).values.tolist()
    if not pairs:
        return

    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.5))
    if len(pairs) == 1:
        axes = [axes]

    ei_np = data.edge_index.cpu().numpy()
    for ax, (node_id, day) in zip(axes, pairs):
        node_id, day = int(node_id), int(day)
        if day not in day_to_idx:
            continue
        snap = te_ds[day_to_idx[day]].to(DEVICE)
        attn_scores = explain_gat_attention(gat_model, snap, [node_id], DEVICE, mode="rollout").get(node_id, {})

        G = nx.DiGraph()
        G.add_node(node_id)
        for eidx, w in attn_scores.items():
            u = int(ei_np[0, eidx])
            v = int(ei_np[1, eidx])
            G.add_edge(u, v, weight=w)

        pos = nx.spring_layout(G, seed=42)
        node_colors = ["#FF5722" if n == node_id else "#64B5F6" for n in G.nodes()]
        weights = [G[u][v]["weight"] for u, v in G.edges()]
        max_w = max(weights) if weights and max(weights) > 0 else 1.0
        widths = [1.0 + 4.0 * (w / max_w) for w in weights]

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=350, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        nx.draw_networkx_edges(G, pos, width=widths, edge_color=weights,
                               edge_cmap=plt.cm.YlOrRd, arrows=True, ax=ax)
        ax.set_title(f"Node {node_id}, Day {day}")
        ax.axis("off")

    plt.suptitle("Week 5: GATv2 Attention Rollout on L-hop Upstream Subgraph (3 Events)")
    plt.tight_layout()
    plt.savefig(FIGURES / "week5_attention_maps.png", dpi=100)
    plt.close()
    print("  Saved week5_attention_maps.png")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def compute_summary(df_main: pd.DataFrame, df_gt: pd.DataFrame, df_model: pd.DataFrame,
                    df_sanity: pd.DataFrame) -> str:
    """Compute per-model mean ± std and answer the 5 Week 5 questions."""

    def agg(df: pd.DataFrame, model: str) -> Tuple[float, float]:
        sub = df[df["model"] == model]["pr_auc"]
        return float(sub.mean()) if len(sub) > 0 else np.nan, float(sub.std()) if len(sub) > 0 else 0.0

    lines = ["# GraphSense Week 5 Summary\n",
             "**Target:** `y_onset_next_7d`, `data_large_v2`, 5 seeds × 3 train seeds\n"]

    # Main results table
    lines.append("## 1. Main Test PR-AUC Results\n")
    lines.append("| Model | PR-AUC (mean ± std) | Exog PR-AUC | Prop PR-AUC |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for model in ["MLP", "GCN (upstream, L=2)", "GATv2 (L=2)", "TemporalGAT (K=7)",
                  "TemporalGAT (K=14)", "XGBoost (node_only)", "XGBoost (node_neighbour_v2)"]:
        m, s = agg(df_main, model)
        sub = df_main[df_main["model"] == model]
        ex = float(sub["exog_pr_auc"].mean()) if "exog_pr_auc" in sub and len(sub) > 0 else np.nan
        pr = float(sub["prop_pr_auc"].mean()) if "prop_pr_auc" in sub and len(sub) > 0 else np.nan
        lines.append(f"| {model} | **{m:.4f} ± {s:.4f}** | {ex:.4f} | {pr:.4f} |")

    # Single-source vs multi-source GT faithfulness
    if not df_gt.empty and "is_single_source" in df_gt.columns:
        lines.append("\n## 2b. Single-Source vs Multi-Source GT Faithfulness (AUROC)\n")
        lines.append("| Explainer | Single-Source AUROC | Multi-Source AUROC |")
        lines.append("| :--- | :---: | :---: |")
        for expl in df_gt["explainer"].unique():
            sub_s = df_gt[(df_gt["explainer"] == expl) & (df_gt["is_single_source"] == True)]
            sub_m = df_gt[(df_gt["explainer"] == expl) & (df_gt["is_single_source"] == False)]
            au_s = float(sub_s["auroc"].mean()) if not sub_s.empty else np.nan
            au_m = float(sub_m["auroc"].mean()) if not sub_m.empty else np.nan
            lines.append(f"| {expl} | {au_s:.3f} | {au_m:.3f} |")

    # Note on model vs simulator faithfulness
    lines.append("\n### Why an explainer can be faithful to the model while unfaithful to the simulator (and vice versa)")
    lines.append("- **Faithful to model, unfaithful to simulator:** The GNN may rely on spurious correlations or node-local features/shortcuts (e.g., an edge with high static `dependency_weight` or a correlated neighbour) rather than the true causal edge; removing that edge drops the model's probability (high comprehensiveness), yet it is not the simulator's true propagation edge (low GT AUROC).")
    lines.append("- **Unfaithful to model, faithful to simulator:** A heuristic like `nearest_anomaly` or `dep_weight` may align well with the simulator's ground truth even if the trained GNN did not actually use that edge in its internal computation.\n")

    # Faithfulness table
    if not df_gt.empty and "auroc" in df_gt.columns:
        lines.append("\n## 2. Faithfulness vs Ground Truth (Test Split)\n")
        lines.append("| Explainer | AUROC | Prec@1 | Prec@3 | Prec@5 | Rank Corr |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for expl in df_gt["explainer"].unique():
            sub = df_gt[df_gt["explainer"] == expl]
            auroc = sub["auroc"].mean() if "auroc" in sub else np.nan
            p1 = sub["prec@1"].mean() if "prec@1" in sub else np.nan
            p3 = sub["prec@3"].mean() if "prec@3" in sub else np.nan
            p5 = sub["prec@5"].mean() if "prec@5" in sub else np.nan
            rc = sub["rank_corr"].mean() if "rank_corr" in sub else np.nan
            lines.append(f"| {expl} | {auroc:.3f} | {p1:.3f} | {p3:.3f} | {p5:.3f} | {rc:.3f} |")

    # Comprehensiveness table
    if not df_model.empty:
        lines.append("\n## 3. Comprehensiveness@3 vs Model\n")
        lines.append("| Explainer | Comp@3 | Comp@3 (random) | Suff@3 |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for expl in df_model["explainer"].unique():
            sub = df_model[df_model["explainer"] == expl]
            c3 = sub["comprehensiveness@3"].mean() if "comprehensiveness@3" in sub else np.nan
            cr3 = sub["comprehensiveness_rand@3"].mean() if "comprehensiveness_rand@3" in sub else np.nan
            s3 = sub["suff@3"].mean() if "suff@3" in sub else np.nan
            lines.append(f"| {expl} | {c3:.3f} | {cr3:.3f} | {s3:.3f} |")

    # Sanity checks
    if not df_sanity.empty:
        lines.append("\n## 4. Sanity Checks\n")
        for _, row in df_sanity.iterrows():
            lines.append(f"- **{row['check']}**: {dict(row)}")

    # 5 key questions
    lines.append("\n## 5. Key Questions\n")
    gat_m, gat_s = agg(df_main, "GATv2 (L=2)")
    gcn_m, _ = agg(df_main, "GCN (upstream, L=2)")
    mlp_m, _ = agg(df_main, "MLP")
    tgat7_m, tgat7_s = agg(df_main, "TemporalGAT (K=7)")

    lines.append(f"**(a) Does GATv2/TemporalGAT improve on GCN and tabular?**")
    lines.append(f"GATv2 PR-AUC={gat_m:.4f} ± {gat_s:.4f} vs GCN={gcn_m:.4f} vs MLP={mlp_m:.4f}. "
                 f"TemporalGAT(K=7)={tgat7_m:.4f} ± {tgat7_s:.4f}.\n")

    # Best explainer from GT AUROC
    best_expl = "attention_rollout (heuristic — full eval in faithfulness table)"
    if not df_gt.empty and "auroc" in df_gt.columns:
        best_expl = df_gt.groupby("explainer")["auroc"].mean().idxmax()
    lines.append(f"**(b) Which explainer best recovers true propagation edges?**")
    lines.append(f"Best: **{best_expl}** (see faithfulness table). "
                 f"Non-model baselines: dep_weight, random.\n")

    # Attention faithfulness
    attn_auroc = np.nan
    if not df_gt.empty and "auroc" in df_gt.columns:
        attn_rows = df_gt[df_gt["explainer"].str.startswith("attn")]
        attn_auroc = attn_rows["auroc"].mean() if not attn_rows.empty else np.nan
    lines.append(f"**(c) Is attention a faithful explanation?**")
    lines.append(f"Attention AUROC vs GT: {attn_auroc:.3f} (>0.5 = better than random). "
                 f"See comprehensiveness table for faithfulness to model. "
                 f"**Honest note:** if AUROC ≈ 0.5, attention is NOT a faithful explanation here — "
                 f"a legitimate Responsible-AI finding.\n")

    # Stability
    stab_row = df_sanity[df_sanity["check"] == "cross_seed_stability"] if not df_sanity.empty else pd.DataFrame()
    stab_corr = float(stab_row["rank_corr_across_seeds"].iloc[0]) if not stab_row.empty else np.nan
    lines.append(f"**(d) How stable are explanations across seeds?**")
    lines.append(f"Cross-seed rank correlation: {stab_corr:.3f} (1=perfectly stable, 0=random).\n")

    lines.append(f"**(e) Which model + explainer for Week 6 LLM?**")
    lines.append(f"Recommended: **GATv2 (L=2)** + **{best_expl}** — highest GT AUROC, attention natively available. "
                 f"Payload schema: `results/payloads/payload_schema.json`. Examples: `payload_examples.jsonl`.\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-main", action="store_true",
                        help="Reuse existing results/week5_main_results.csv and run faithfulness/sanity/payloads/figures.")
    args, _ = parser.parse_known_args()

    print("GraphSense Week 5: GATv2, Temporal GAT, Faithfulness", flush=True)
    print(f"Device: {DEVICE}", flush=True)
    print(f"Seeds: {SEEDS}, Train seeds: {TRAIN_SEEDS}", flush=True)

    # 1. Main model experiments
    if args.skip_main and (RESULTS / "week5_main_results.csv").exists():
        print("Reusing existing week5_main_results.csv (--skip-main).", flush=True)
        df_main = pd.read_csv(RESULTS / "week5_main_results.csv")
        # Train a single GATv2 on seed 46 for faithfulness/payloads
        data_last = load_data_with_edge_attr(SEEDS[-1])
        ds_last = build_gnn_datasets_with_edge_attr(data_last)
        set_seed(TRAIN_SEEDS[-1])
        gat = SupplyChainGATv2(in_dim=ds_last["num_features"], hidden_dim=FROZEN_GAT["hidden_dim"],
                               num_layers=FROZEN_GAT["num_layers"], heads=FROZEN_GAT["heads"],
                               dropout=FROZEN_GAT["dropout"], edge_dim=EDGE_DIM)
        tr_lg = PyGDataLoader(ds_last["train"], batch_size=BATCH_SIZE, shuffle=True)
        va_lg = PyGDataLoader(ds_last["val"], batch_size=BATCH_SIZE, shuffle=False)
        res_gat = _train_gat(gat, tr_lg, va_lg, FROZEN_GAT, TRAIN_SEEDS[-1])
        artifacts = {"last_gat_model": res_gat["model"], "last_gat_data": data_last, "per_seed_preds": {}}
    else:
        df_main, artifacts = run_gat_experiments()
        df_main.to_csv(RESULTS / "week5_main_results.csv", index=False)
        print(f"Saved week5_main_results.csv ({len(df_main)} rows)", flush=True)

    # Compute per-model mean ± std
    summary_rows = []
    for model, grp in df_main.groupby("model"):
        summary_rows.append({
            "model": model,
            "pr_auc_mean": grp["pr_auc"].mean(),
            "pr_auc_std": grp["pr_auc"].std(),
            "roc_auc_mean": grp["roc_auc"].mean(),
            "roc_auc_std": grp["roc_auc"].std(),
        })
    df_main_summary = pd.DataFrame(summary_rows)
    print(df_main_summary.to_string(index=False), flush=True)

    # 2. Faithfulness evaluation (using last trained GATv2 on seed_46)
    gat_model = artifacts["last_gat_model"]
    data_last = artifacts["last_gat_data"]

    df_gt, df_model = pd.DataFrame(), pd.DataFrame()
    df_sanity = pd.DataFrame()

    if gat_model is not None and data_last is not None:
        # Get test predictions for faithfulness
        ds_last = build_gnn_datasets_with_edge_attr(data_last)
        te_l = PyGDataLoader(ds_last["test"], batch_size=BATCH_SIZE, shuffle=False)

        # Determine threshold: re-run on val
        va_l = PyGDataLoader(ds_last["val"], batch_size=BATCH_SIZE, shuffle=False)
        val_out = predict_gat_loader(gat_model, va_l, TARGET, DEVICE)
        threshold, _ = find_optimal_threshold(val_out["y_true"], val_out["y_prob"])
        test_preds = predict_gat_loader(gat_model, te_l, TARGET, DEVICE)

        # Faithfulness
        df_gt, df_model = run_faithfulness_evaluation(gat_model, data_last, test_preds, threshold)

        # Sanity checks (need two seeds — use last seed with two train seeds)
        data_sanity = load_data_with_edge_attr(SEEDS[0])
        ds_sanity = build_gnn_datasets_with_edge_attr(data_sanity)
        ea_sanity = ds_sanity["edge_attr"]
        set_seed(1000)
        gat_a = SupplyChainGATv2(in_dim=ds_sanity["num_features"], hidden_dim=FROZEN_GAT["hidden_dim"],
                                  num_layers=FROZEN_GAT["num_layers"], heads=FROZEN_GAT["heads"],
                                  dropout=FROZEN_GAT["dropout"])
        set_seed(1001)  # independent initialisation: a deepcopy would make stability trivial
        gat_b = SupplyChainGATv2(in_dim=ds_sanity["num_features"], hidden_dim=FROZEN_GAT["hidden_dim"],
                                  num_layers=FROZEN_GAT["num_layers"], heads=FROZEN_GAT["heads"],
                                  dropout=FROZEN_GAT["dropout"])
        # Train with different seeds
        ds_sanity_wrapped = wrap_datasets_with_edge_attr(ds_sanity, ea_sanity)
        tr_s = PyGDataLoader(ds_sanity_wrapped["train"], batch_size=BATCH_SIZE, shuffle=True)
        va_s = PyGDataLoader(ds_sanity_wrapped["val"], batch_size=BATCH_SIZE, shuffle=False)
        res_a = _train_gat(gat_a, tr_s, va_s, FROZEN_GAT, train_seed=0)
        res_b = _train_gat(gat_b, tr_s, va_s, FROZEN_GAT, train_seed=1)
        df_sanity = run_sanity_checks(res_a["model"], res_b["model"], data_sanity)

        # Payloads
        build_payloads(gat_model, data_last, test_preds, threshold)

    # Save results
    if not df_gt.empty:
        df_gt.to_csv(RESULTS / "week5_faithfulness_gt.csv", index=False)
        print(f"Saved week5_faithfulness_gt.csv ({len(df_gt)} rows)")
    if not df_model.empty:
        df_model.to_csv(RESULTS / "week5_faithfulness_model.csv", index=False)
        print(f"Saved week5_faithfulness_model.csv ({len(df_model)} rows)")
    if not df_sanity.empty:
        df_sanity.to_csv(RESULTS / "week5_sanity.csv", index=False)
        print(f"Saved week5_sanity.csv ({len(df_sanity)} rows)")

    # Figures
    make_figures(df_gt, df_model)
    if gat_model is not None and data_last is not None:
        make_attention_map_figure(gat_model, data_last, df_gt)

    # Summary
    summary_text = compute_summary(df_main, df_gt, df_model, df_sanity)
    (RESULTS / "week5_summary.md").write_text(summary_text)
    print(f"Saved week5_summary.md")

    # Paired stats vs GCN and vs XGBoost (node_neighbour_v2) with 14d block bootstrap
    print("\n=== Paired Statistics ===")
    per_seed_preds = artifacts.get("per_seed_preds", {})
    stats_rows = []
    comparisons = [
        ("GATv2 (L=2)", "GCN (upstream, L=2)"),
        ("TemporalGAT (K=7)", "GCN (upstream, L=2)"),
        ("TemporalGAT (K=14)", "GCN (upstream, L=2)"),
        ("GATv2 (L=2)", "XGBoost (node_neighbour_v2)"),
        ("TemporalGAT (K=7)", "XGBoost (node_neighbour_v2)"),
        ("GCN (upstream, L=2)", "MLP"),
    ]
    for model_a, model_b in comparisons:
        pa = df_main[df_main["model"] == model_a].groupby("seed")["pr_auc"].mean().values
        pb = df_main[df_main["model"] == model_b].groupby("seed")["pr_auc"].mean().values
        if len(pa) == len(pb) and len(pa) > 1:
            diff = pa - pb
            w_stat, w_p = wilcoxon_paired(pa, pb)
            # Concatenate test predictions across seeds for block bootstrap CI
            preds_a = per_seed_preds.get(model_a, {})
            preds_b = per_seed_preds.get(model_b, {})
            ci_lo, ci_hi = float("nan"), float("nan")
            if len(preds_a) == len(SEEDS) and len(preds_b) == len(SEEDS):
                y_true_all = np.concatenate([preds_a[s]["y_true"] for s in SEEDS])
                p_a_all = np.concatenate([preds_a[s]["y_prob"] for s in SEEDS])
                p_b_all = np.concatenate([preds_b[s]["y_prob"] for s in SEEDS])
                days_all = np.concatenate([preds_a[s]["days"] for s in SEEDS])
                groups_all = np.concatenate([np.full(len(preds_a[s]["y_true"]), s) for s in SEEDS])
                _, ci_lo, ci_hi = stratified_block_bootstrap_ci(
                    y_true_all, p_a_all, p_b_all, days_all, groups_all,
                    block_size=14, n_bootstrap=500, rng_seed=42,
                )
            stats_rows.append({
                "model_a": model_a, "model_b": model_b,
                "mean_a": float(pa.mean()), "mean_b": float(pb.mean()),
                "paired_diff_mean": float(diff.mean()), "paired_diff_std": float(diff.std()),
                "wilcoxon_p": float(w_p),
                "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
            })
            print(f"  {model_a} vs {model_b}: diff={diff.mean():.4f} ± {diff.std():.4f}, "
                  f"p={w_p:.4f}, 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]")
    if stats_rows:
        pd.DataFrame(stats_rows).to_csv(RESULTS / "week5_stats.csv", index=False)
        print("Saved week5_stats.csv")

    print("\nWeek 5 complete.")


if __name__ == "__main__":
    main()

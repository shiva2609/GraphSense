"""Week 4 runner and orchestrator for GraphSense GNN experiments.

Benchmark configuration (from Week 3):
  - Data: data_large_v2 (seeds 42-46, 1095 days, 150 events, reporting lag +
    obs_noise=0.15 + market-level spot_price_index)
  - Primary target: y_onset_next_7d (trained & evaluated strictly on healthy
    node-days: disrupted_now == 0)
  - GNN input: node_only features (64 features, standardised on TRAIN only)
  - Fair comparison against Prevalence, XGBoost (node_only), XGBoost
    (node_neighbour_v2), MLP, GCN (best), GCN (edge-shuffled), GCN (reversed).

Usage:
  python -m graphsense.run_week4
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss

from graphsense.baselines import PrevalenceBaseline
from graphsense.data import load_dataset
from graphsense.eval import TIER_KEYS, evaluate_split, find_optimal_threshold
from graphsense.features import build_tabular_splits
from graphsense.gnn_data import build_gnn_datasets, make_dataloaders
from graphsense.models import NodeMLP, SupplyChainGCN, count_parameters
from graphsense.onset_decomposition import compute_onset_decomposition
from graphsense.stats import block_bootstrap_ci, wilcoxon_paired
from graphsense.train_gnn import predict_loader, train_single_model
from graphsense.utils import get_project_root, set_seed

DATA_SEEDS = [42, 43, 44, 45, 46]
TRAIN_SEEDS = [0, 1, 2]
TARGET = "y_onset_next_7d"

# 12-config documented tuning grid (shared budget for MLP, GCN, and XGBoost)
NEURAL_GRID: List[Dict[str, Any]] = [
    {"hidden_dim": 32,  "num_layers": 2, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4},
    {"hidden_dim": 64,  "num_layers": 1, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4},
    {"hidden_dim": 64,  "num_layers": 2, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4},
    {"hidden_dim": 64,  "num_layers": 2, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-3},
    {"hidden_dim": 64,  "num_layers": 3, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
    {"hidden_dim": 64,  "num_layers": 4, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
    {"hidden_dim": 64,  "num_layers": 2, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-4},
    {"hidden_dim": 64,  "num_layers": 3, "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-3},
    {"hidden_dim": 128, "num_layers": 2, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
    {"hidden_dim": 128, "num_layers": 2, "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-3},
    {"hidden_dim": 128, "num_layers": 3, "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-4},
    {"hidden_dim": 32,  "num_layers": 3, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-3},
]

XGB_GRID: List[Dict[str, Any]] = [
    {"max_depth": d, "learning_rate": lr, "subsample": ss, "colsample_bytree": cs, "min_child_weight": mcw}
    for d, lr, ss, cs, mcw in [
        (3, 0.05, 0.9, 0.9, 1),
        (3, 0.05, 0.8, 0.8, 5),
        (4, 0.05, 0.9, 0.9, 1),
        (4, 0.05, 0.8, 0.8, 5),
        (4, 0.03, 0.9, 0.8, 1),
        (4, 0.03, 0.8, 0.9, 5),
        (5, 0.05, 0.9, 0.9, 1),
        (5, 0.05, 0.8, 0.8, 5),
        (5, 0.03, 0.8, 0.8, 1),
        (5, 0.03, 0.8, 0.8, 10),
        (6, 0.03, 0.8, 0.8, 5),
        (3, 0.03, 0.9, 0.9, 1),
    ]
]


def _eval_decomp_groups(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    days: np.ndarray,
    nids: np.ndarray,
    decomp_lookup: Dict[Tuple[int, int], str],
) -> Dict[str, float]:
    """Compute exogenous and propagated onset PR-AUC."""
    labels = np.array([
        decomp_lookup.get((int(d), int(n)), "none") if y == 1 else "neg"
        for d, n, y in zip(days, nids, y_true)
    ])
    out: Dict[str, float] = {}
    for grp in ["exogenous", "propagated"]:
        mask = (y_true == 0) | (labels == grp)
        n_pos = int((labels == grp).sum())
        if n_pos > 0 and len(np.unique(y_true[mask])) > 1:
            out[f"{grp}_pr_auc"] = float(average_precision_score(y_true[mask], y_prob[mask]))
        else:
            out[f"{grp}_pr_auc"] = float("nan")
        out[f"{grp}_n"] = n_pos
    return out


def tune_on_val(root: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Run 12-config hyperparameter search strictly on VAL split (seed 42)."""
    seed_dir = root / "data_large_v2" / "seed_42"
    data = load_dataset(seed_dir, purge_boundary_leakage=True)
    ds = build_gnn_datasets(data, edge_mode="normal")
    tr_l, va_l, _ = make_dataloaders(ds, batch_size=32)

    tuning_rows: List[Dict[str, Any]] = []

    # 1. Tune MLP (12 configs)
    best_mlp_cfg, best_mlp_score = NEURAL_GRID[0], -1.0
    for idx, cfg in enumerate(NEURAL_GRID):
        m = NodeMLP(in_dim=ds["num_features"], hidden_dim=cfg["hidden_dim"],
                    num_layers=cfg["num_layers"], dropout=cfg["dropout"])
        res = train_single_model(
            m, tr_l, va_l, target=TARGET, loss_type="bce",
            lr=cfg["lr"], weight_decay=cfg["weight_decay"], max_epochs=30, patience=8, seed=0
        )
        tuning_rows.append({
            "model": "MLP", "config_id": idx, "direction": "none", "loss_type": "bce",
            **cfg, "n_params": count_parameters(m), "val_pr_auc": res["best_val_pr_auc"],
        })
        if res["best_val_pr_auc"] > best_mlp_score:
            best_mlp_score = res["best_val_pr_auc"]
            best_mlp_cfg = {**cfg, "loss_type": "bce"}

    # 2. Tune GCN (12 configs on upstream + check directions & focal on best config)
    best_gcn_cfg, best_gcn_score = {**NEURAL_GRID[0], "direction": "upstream", "loss_type": "bce"}, -1.0
    for idx, cfg in enumerate(NEURAL_GRID):
        m = SupplyChainGCN(in_dim=ds["num_features"], hidden_dim=cfg["hidden_dim"],
                           num_layers=cfg["num_layers"], dropout=cfg["dropout"], direction="upstream")
        res = train_single_model(
            m, tr_l, va_l, target=TARGET, loss_type="bce",
            lr=cfg["lr"], weight_decay=cfg["weight_decay"], max_epochs=30, patience=8, seed=0
        )
        tuning_rows.append({
            "model": "GCN", "config_id": idx, "direction": "upstream", "loss_type": "bce",
            **cfg, "n_params": count_parameters(m), "val_pr_auc": res["best_val_pr_auc"],
        })
        if res["best_val_pr_auc"] > best_gcn_score:
            best_gcn_score = res["best_val_pr_auc"]
            best_gcn_cfg = {**cfg, "direction": "upstream", "loss_type": "bce"}

    # Check directions (downstream, bidirectional) and focal loss on best GCN geometry on VAL
    base_geo = {k: best_gcn_cfg[k] for k in ["hidden_dim", "num_layers", "dropout", "lr", "weight_decay"]}
    for direction in ["downstream", "bidirectional"]:
        m = SupplyChainGCN(in_dim=ds["num_features"], hidden_dim=base_geo["hidden_dim"],
                           num_layers=base_geo["num_layers"], dropout=base_geo["dropout"], direction=direction)
        res = train_single_model(
            m, tr_l, va_l, target=TARGET, loss_type="bce",
            lr=base_geo["lr"], weight_decay=base_geo["weight_decay"], max_epochs=30, patience=8, seed=0
        )
        tuning_rows.append({
            "model": "GCN", "config_id": 99, "direction": direction, "loss_type": "bce",
            **base_geo, "n_params": count_parameters(m), "val_pr_auc": res["best_val_pr_auc"],
        })
        if res["best_val_pr_auc"] > best_gcn_score:
            best_gcn_score = res["best_val_pr_auc"]
            best_gcn_cfg = {**base_geo, "direction": direction, "loss_type": "bce"}

    # Check focal loss on best GCN direction
    m_foc = SupplyChainGCN(in_dim=ds["num_features"], hidden_dim=best_gcn_cfg["hidden_dim"],
                           num_layers=best_gcn_cfg["num_layers"], dropout=best_gcn_cfg["dropout"],
                           direction=best_gcn_cfg["direction"])
    res_foc = train_single_model(
        m_foc, tr_l, va_l, target=TARGET, loss_type="focal",
        lr=best_gcn_cfg["lr"], weight_decay=best_gcn_cfg["weight_decay"], max_epochs=30, patience=8, seed=0
    )
    tuning_rows.append({
        "model": "GCN", "config_id": 100, "direction": best_gcn_cfg["direction"], "loss_type": "focal",
        **base_geo, "n_params": count_parameters(m_foc), "val_pr_auc": res_foc["best_val_pr_auc"],
    })
    if res_foc["best_val_pr_auc"] > best_gcn_score:
        best_gcn_score = res_foc["best_val_pr_auc"]
        best_gcn_cfg = {**best_gcn_cfg, "loss_type": "focal"}

    # 3. Tune XGBoost (node_only & node_neighbour_v2, 12 configs each)
    best_xgb_node_cfg, best_xgb_nbr_cfg = XGB_GRID[0], XGB_GRID[0]
    for fset in ["node_only", "node_neighbour_v2"]:
        splits = build_tabular_splits(data, feature_set=fset)
        tr, va = splits["train"], splits["val"]
        X_tr, y_tr = tr["X"][tr["disrupted_now"] == 0], tr["y_onset"][tr["disrupted_now"] == 0]
        X_va, y_va = va["X"][va["disrupted_now"] == 0], va["y_onset"][va["disrupted_now"] == 0]
        spw = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))

        best_s, best_c = -1.0, XGB_GRID[0]
        for idx, cfg in enumerate(XGB_GRID):
            clf = xgb.XGBClassifier(
                n_estimators=250, early_stopping_rounds=20, eval_metric="aucpr",
                scale_pos_weight=spw, n_jobs=1, random_state=42, verbosity=0, **cfg
            )
            clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            vp = clf.predict_proba(X_va)[:, 1]
            sc = float(average_precision_score(y_va, vp))
            tuning_rows.append({
                "model": f"XGBoost_{fset}", "config_id": idx, "direction": "none", "loss_type": "aucpr",
                **cfg, "n_params": 0, "val_pr_auc": sc,
            })
            if sc > best_s:
                best_s = sc
                best_c = cfg
        if fset == "node_only":
            best_xgb_node_cfg = best_c
        else:
            best_xgb_nbr_cfg = best_c

    assert ds["test"].access_count == 0, "Test data accessed during VAL tuning!"
    return best_mlp_cfg, best_gcn_cfg, best_xgb_node_cfg, best_xgb_nbr_cfg, pd.DataFrame(tuning_rows)


def run_frozen_experiments(
    root: Path,
    mlp_cfg: Dict[str, Any],
    gcn_cfg: Dict[str, Any],
    xgb_node_cfg: Dict[str, Any],
    xgb_nbr_cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, List[Dict[str, np.ndarray]]], Dict[str, Any]]:
    """Evaluate all frozen models on 5 data seeds x 3 train seeds (for neural)."""
    main_rows: List[Dict[str, Any]] = []
    depth_dir_rows: List[Dict[str, Any]] = []
    # Store test predictions per data_seed (averaged over train_seeds for neural) for block bootstrap & calibration
    preds_by_model: Dict[str, List[Dict[str, np.ndarray]]] = {}
    curve_histories: Dict[str, Any] = {"MLP": [], "GCN": []}

    for d_seed in DATA_SEEDS:
        set_seed(d_seed)
        seed_dir = root / "data_large_v2" / f"seed_{d_seed}"
        data = load_dataset(seed_dir, purge_boundary_leakage=True)
        decomp_df = compute_onset_decomposition(seed_dir)
        decomp_lookup = decomp_df.set_index(["day", "node_id"])["label"].to_dict()

        # --- 1. Tabular baselines: Prevalence, XGB node_only, XGB node_neighbour_v2 ---
        for fset, cfg in [("node_only", xgb_node_cfg), ("node_neighbour_v2", xgb_nbr_cfg)]:
            splits = build_tabular_splits(data, feature_set=fset)
            tr, va, te = splits["train"], splits["val"], splits["test"]
            tr_m, va_m, te_m = (tr["disrupted_now"] == 0), (va["disrupted_now"] == 0), (te["disrupted_now"] == 0)
            X_tr, y_tr = tr["X"][tr_m], tr["y_onset"][tr_m]
            X_va, y_va = va["X"][va_m], va["y_onset"][va_m]
            X_te, y_te = te["X"][te_m], te["y_onset"][te_m]
            ech_te, days_te, nids_te = te["echelons"][te_m], te["days"][te_m], te["node_ids"][te_m]

            if fset == "node_only":
                prev = PrevalenceBaseline().fit(X_tr, y_tr)
                prev_thr, _ = find_optimal_threshold(y_va, prev.predict_proba(X_va)[:, 1])
                prev_prob = prev.predict_proba(X_te)[:, 1]
                pm = evaluate_split(y_te, prev_prob, threshold=prev_thr, echelons=ech_te)
                dec = _eval_decomp_groups(y_te, prev_prob, days_te, nids_te, decomp_lookup)
                main_rows.append({
                    "data_seed": d_seed, "train_seed": 0, "model": "Prevalence",
                    "brier": float(brier_score_loss(y_te, prev_prob)), **pm, **dec,
                })
                preds_by_model.setdefault("Prevalence", []).append({
                    "y_true": y_te, "y_prob": prev_prob, "days": days_te,
                    "seeds": np.full(len(y_te), d_seed, dtype=np.int64),
                })

            spw = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))
            clf = xgb.XGBClassifier(
                n_estimators=250, early_stopping_rounds=20, eval_metric="aucpr",
                scale_pos_weight=spw, n_jobs=1, random_state=d_seed, verbosity=0, **cfg
            )
            clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            va_p = clf.predict_proba(X_va)[:, 1]
            thr, _ = find_optimal_threshold(y_va, va_p)
            te_p = clf.predict_proba(X_te)[:, 1]
            xm = evaluate_split(y_te, te_p, threshold=thr, echelons=ech_te)
            dec = _eval_decomp_groups(y_te, te_p, days_te, nids_te, decomp_lookup)
            mname = f"XGBoost ({fset})"
            main_rows.append({
                "data_seed": d_seed, "train_seed": 0, "model": mname,
                "brier": float(brier_score_loss(y_te, te_p)), **xm, **dec,
            })
            preds_by_model.setdefault(mname, []).append({
                "y_true": y_te, "y_prob": te_p, "days": days_te,
                "seeds": np.full(len(y_te), d_seed, dtype=np.int64),
            })

        # --- 2. Neural models: MLP, GCN (best), GCN (edge-shuffled), GCN (reversed) ---
        neural_specs = [
            ("MLP", "normal", mlp_cfg),
            (f"GCN ({gcn_cfg['direction']}, L={gcn_cfg['num_layers']})", "normal", gcn_cfg),
            ("GCN (edge-shuffled)", "shuffled", gcn_cfg),
            ("GCN (reversed)", "reversed", gcn_cfg),
        ]

        for mname, edge_mode, cfg in neural_specs:
            ds = build_gnn_datasets(data, edge_mode=edge_mode, edge_shuffle_seed=d_seed)
            tr_l, va_l, te_l = make_dataloaders(ds, batch_size=32)

            seed_probs = []
            for t_seed in TRAIN_SEEDS:
                if mname == "MLP":
                    model = NodeMLP(
                        in_dim=ds["num_features"], hidden_dim=cfg["hidden_dim"],
                        num_layers=cfg["num_layers"], dropout=cfg["dropout"]
                    )
                else:
                    model = SupplyChainGCN(
                        in_dim=ds["num_features"], hidden_dim=cfg["hidden_dim"],
                        num_layers=cfg["num_layers"], dropout=cfg["dropout"],
                        direction=cfg["direction"],
                    )

                before_test_acc = ds["test"].access_count
                res = train_single_model(
                    model, tr_l, va_l, target=TARGET, loss_type=cfg["loss_type"],
                    lr=cfg["lr"], weight_decay=cfg["weight_decay"], max_epochs=35, patience=8, seed=t_seed
                )
                assert ds["test"].access_count == before_test_acc, "Test data accessed during training!"

                if d_seed == 42 and t_seed == 0 and mname in ("MLP", f"GCN ({gcn_cfg['direction']}, L={gcn_cfg['num_layers']})"):
                    key = "MLP" if mname == "MLP" else "GCN"
                    curve_histories[key] = res["history"]

                te_out = predict_loader(res["model"], te_l, target=TARGET)
                y_te, p_te = te_out["y_true"], te_out["y_prob"]
                seed_probs.append(p_te)

                mm = evaluate_split(y_te, p_te, threshold=res["optimal_threshold"], echelons=te_out["echelons"])
                dec = _eval_decomp_groups(y_te, p_te, te_out["days"], te_out["node_ids"], decomp_lookup)
                main_rows.append({
                    "data_seed": d_seed, "train_seed": t_seed, "model": mname,
                    "brier": float(brier_score_loss(y_te, p_te)), **mm, **dec,
                })

            # Ensemble/mean prob over the 3 training seeds for this data seed (for paired block bootstrap)
            mean_p = np.mean(seed_probs, axis=0)
            preds_by_model.setdefault(mname, []).append({
                "y_true": y_te, "y_prob": mean_p, "days": te_out["days"],
                "seeds": np.full(len(y_te), d_seed, dtype=np.int64),
            })

        # --- 3. Depth (L=1..4) and Direction ablations (1 train seed per data seed) ---
        ds_norm = build_gnn_datasets(data, edge_mode="normal")
        tr_l, va_l, te_l = make_dataloaders(ds_norm, batch_size=32)

        for L in [1, 2, 3, 4]:
            m_d = SupplyChainGCN(
                in_dim=ds_norm["num_features"], hidden_dim=gcn_cfg["hidden_dim"],
                num_layers=L, dropout=gcn_cfg["dropout"], direction=gcn_cfg["direction"]
            )
            res_d = train_single_model(
                m_d, tr_l, va_l, target=TARGET, loss_type=gcn_cfg["loss_type"],
                lr=gcn_cfg["lr"], weight_decay=gcn_cfg["weight_decay"], max_epochs=35, patience=8, seed=0
            )
            te_out = predict_loader(res_d["model"], te_l, target=TARGET)
            mm = evaluate_split(te_out["y_true"], te_out["y_prob"], threshold=res_d["optimal_threshold"], echelons=te_out["echelons"])
            dec = _eval_decomp_groups(te_out["y_true"], te_out["y_prob"], te_out["days"], te_out["node_ids"], decomp_lookup)
            depth_dir_rows.append({
                "ablation_type": "depth", "data_seed": d_seed, "L": L, "direction": gcn_cfg["direction"],
                **mm, **dec,
            })

        for direction in ["upstream", "downstream", "bidirectional"]:
            m_dir = SupplyChainGCN(
                in_dim=ds_norm["num_features"], hidden_dim=gcn_cfg["hidden_dim"],
                num_layers=gcn_cfg["num_layers"], dropout=gcn_cfg["dropout"], direction=direction
            )
            res_dir = train_single_model(
                m_dir, tr_l, va_l, target=TARGET, loss_type=gcn_cfg["loss_type"],
                lr=gcn_cfg["lr"], weight_decay=gcn_cfg["weight_decay"], max_epochs=35, patience=8, seed=0
            )
            te_out = predict_loader(res_dir["model"], te_l, target=TARGET)
            mm = evaluate_split(te_out["y_true"], te_out["y_prob"], threshold=res_dir["optimal_threshold"], echelons=te_out["echelons"])
            dec = _eval_decomp_groups(te_out["y_true"], te_out["y_prob"], te_out["days"], te_out["node_ids"], decomp_lookup)
            depth_dir_rows.append({
                "ablation_type": "direction", "data_seed": d_seed, "L": gcn_cfg["num_layers"], "direction": direction,
                **mm, **dec,
            })

        print(f"[Week 4] Completed data_seed={d_seed}")

    return pd.DataFrame(main_rows), pd.DataFrame(depth_dir_rows), pd.DataFrame(), preds_by_model, curve_histories


def compute_stats_vs_xgb(
    main_df: pd.DataFrame,
    preds_by_model: Dict[str, List[Dict[str, np.ndarray]]],
) -> pd.DataFrame:
    """Paired per-data-seed diffs, Wilcoxon, and 14-day block bootstrap 95% CIs vs XGBoost node_neighbour_v2."""
    ref_model = "XGBoost (node_neighbour_v2)"
    per_data_seed = main_df.groupby(["model", "data_seed"], as_index=False)["pr_auc"].mean()
    ref_vals = per_data_seed[per_data_seed["model"] == ref_model].sort_values("data_seed")["pr_auc"].tolist()

    ref_p = preds_by_model[ref_model]
    yt_ref = np.concatenate([x["y_true"] for x in ref_p])
    yp_ref = np.concatenate([x["y_prob"] for x in ref_p])
    days_ref = np.concatenate([x["days"] for x in ref_p])
    seeds_ref = np.concatenate([x["seeds"] for x in ref_p])

    rows = []
    for mname in preds_by_model:
        if mname == ref_model:
            continue
        m_vals = per_data_seed[per_data_seed["model"] == mname].sort_values("data_seed")["pr_auc"].tolist()
        diffs = np.array(m_vals) - np.array(ref_vals)
        w_stat, w_p = wilcoxon_paired(m_vals, ref_vals)

        mp = preds_by_model[mname]
        yt_m = np.concatenate([x["y_true"] for x in mp])
        yp_m = np.concatenate([x["y_prob"] for x in mp])
        boot_mean, ci_lo, ci_hi = block_bootstrap_ci(
            yt_m, yp_m, yt_ref, yp_ref,
            day_indices=days_ref, block_size=14, n_bootstrap=1000,
            rng_seed=42, group_ids=seeds_ref,
        )
        rows.append({
            "comparison": f"{mname} vs {ref_model}",
            "mean_model": float(np.mean(m_vals)),
            "mean_ref": float(np.mean(ref_vals)),
            "paired_diff_mean": float(np.mean(diffs)),
            "paired_diff_std": float(np.std(diffs, ddof=1)),
            "wilcoxon_p": w_p,
            "boot_diff_mean": boot_mean,
            "boot_ci95_low": ci_lo,
            "boot_ci95_high": ci_hi,
            "ci_excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
        })
    return pd.DataFrame(rows)


def generate_figures_and_calibration(
    fig_dir: Path,
    main_df: pd.DataFrame,
    depth_dir_df: pd.DataFrame,
    preds_by_model: Dict[str, List[Dict[str, np.ndarray]]],
    curve_histories: Dict[str, Any],
    gcn_name: str,
) -> pd.DataFrame:
    """Generate Week 4 figures and calibration table."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, hist in curve_histories.items():
        if not hist:
            continue
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_loss"] for h in hist], label=f"{name} train")
        axes[0].plot(ep, [h["val_loss"] for h in hist], linestyle="--", label=f"{name} val")
        axes[1].plot(ep, [h["val_pr_auc"] for h in hist], label=f"{name} val PR-AUC")
    axes[0].set_title("Train & Val Loss (Seed 42)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Weighted Loss"); axes[0].legend()
    axes[1].set_title("Validation PR-AUC (Seed 42)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("PR-AUC"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "week4_learning_curves.png", dpi=150)
    plt.close()

    # 2. Depth ablation
    d_sub = depth_dir_df[depth_dir_df["ablation_type"] == "depth"].groupby("L").agg(
        overall=("pr_auc", "mean"), overall_std=("pr_auc", "std"),
        prop=("propagated_pr_auc", "mean"), prop_std=("propagated_pr_auc", "std"),
        exog=("exogenous_pr_auc", "mean"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(d_sub["L"], d_sub["overall"], yerr=d_sub["overall_std"], marker="o", label="Overall Onset")
    ax.errorbar(d_sub["L"], d_sub["prop"], yerr=d_sub["prop_std"], marker="s", label="Propagated Onset")
    ax.plot(d_sub["L"], d_sub["exog"], marker="^", linestyle="--", label="Exogenous Onset")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("GCN Depth (L layers)")
    ax.set_ylabel("Test PR-AUC")
    ax.set_title("GCN Depth vs Onset PR-AUC (5 Data Seeds)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "week4_depth_ablation.png", dpi=150)
    plt.close()

    # 3. Control comparison bar chart
    agg_m = main_df.groupby("model", sort=False)["pr_auc"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x_pos = np.arange(len(agg_m))
    ax.bar(x_pos, agg_m["mean"], yerr=agg_m["std"], capsize=4, color="#3b82f6", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(agg_m["model"], rotation=25, ha="right")
    ax.set_ylabel("Test PR-AUC (y_onset_next_7d)")
    ax.set_title("Week 4 Model & Control Comparison (v2-large, 5 Data Seeds)")
    plt.tight_layout()
    plt.savefig(fig_dir / "week4_controls.png", dpi=150)
    plt.close()

    # 4. Calibration diagram & table
    cal_rows = []
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for mname in ["XGBoost (node_neighbour_v2)", "MLP", gcn_name]:
        if mname not in preds_by_model:
            continue
        yt = np.concatenate([x["y_true"] for x in preds_by_model[mname]])
        yp = np.concatenate([x["y_prob"] for x in preds_by_model[mname]])
        brier = float(brier_score_loss(yt, yp))
        prob_true, prob_pred = calibration_curve(yt, yp, n_bins=10, strategy="uniform")
        ax.plot(prob_pred, prob_true, marker="o", label=f"{mname} (Brier={brier:.4f})")
        for b_i, (pt, pp) in enumerate(zip(prob_true, prob_pred)):
            cal_rows.append({"model": mname, "bin": b_i, "mean_pred": float(pp), "frac_pos": float(pt), "brier": brier})
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Reliability Curve (Test Split, 5 Data Seeds)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "week4_calibration.png", dpi=150)
    plt.close()

    return pd.DataFrame(cal_rows)


def write_summary_md(
    results_dir: Path,
    mlp_cfg: Dict[str, Any],
    gcn_cfg: Dict[str, Any],
    main_df: pd.DataFrame,
    depth_dir_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    cal_df: pd.DataFrame,
) -> None:
    """Write results/week4_summary.md."""
    gcn_name = f"GCN ({gcn_cfg['direction']}, L={gcn_cfg['num_layers']})"
    agg = main_df.groupby("model", sort=False).agg(
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        rec80_mean=("recall_at_80_precision", "mean"),
        exog_mean=("exogenous_pr_auc", "mean"),
        prop_mean=("propagated_pr_auc", "mean"),
        brier_mean=("brier", "mean"),
        t0=("pr_auc_tier_0_raw", "mean"),
        t1=("pr_auc_tier_1_component", "mean"),
        t2=("pr_auc_tier_2_manufacturer", "mean"),
        t3=("pr_auc_tier_3_dc", "mean"),
        t4=("pr_auc_tier_4_retailer", "mean"),
    ).reset_index()

    lines = [
        "# GraphSense Week 4 — First Graph Neural Networks Summary",
        "",
        f"**Benchmark:** `data_large_v2` (5 data seeds 42–46 × 3 train seeds for neural models), target `y_onset_next_7d` (healthy node-days only). Neural models receive `node_only` (64 features) only.",
        f"**Frozen MLP (VAL-tuned):** `{mlp_cfg}`",
        f"**Frozen GCN (VAL-tuned):** `{gcn_cfg}`",
        "",
        "## 1. Main Test Comparison (`y_onset_next_7d`, Mean ± Std)",
        "| Model | PR-AUC | ROC-AUC | Recall@P80 | Exog PR-AUC | Prop PR-AUC | Brier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['model']} | **{r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f}** | {r['roc_auc_mean']:.4f} | "
            f"{r['rec80_mean']:.4f} | {r['exog_mean']:.4f} | {r['prop_mean']:.4f} | {r['brier_mean']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Per-Tier Test PR-AUC",
        "| Model | Raw Material | Component | Manufacturer | Dist Center | Retailer |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['model']} | {r['t0']:.4f} | {r['t1']:.4f} | {r['t2']:.4f} | {r['t3']:.4f} | {r['t4']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Paired Statistical Comparisons vs `XGBoost (node_neighbour_v2)`",
        "| Comparison | Mean Model | Mean Ref | Paired Diff | Wilcoxon p | 14d Block Boot 95% CI | Sig? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in stats_df.iterrows():
        lines.append(
            f"| {r['comparison']} | {r['mean_model']:.4f} | {r['mean_ref']:.4f} | "
            f"{r['paired_diff_mean']:+.4f} ± {r['paired_diff_std']:.4f} | {r['wilcoxon_p']:.4f} | "
            f"[{r['boot_ci95_low']:+.4f}, {r['boot_ci95_high']:+.4f}] | {'YES' if r['ci_excludes_zero'] else 'no'} |"
        )

    # Depth & direction summary
    d_sub = depth_dir_df[depth_dir_df["ablation_type"] == "depth"].groupby("L").agg(
        overall=("pr_auc", "mean"), prop=("propagated_pr_auc", "mean"), exog=("exogenous_pr_auc", "mean")
    ).reset_index()
    dir_sub = depth_dir_df[depth_dir_df["ablation_type"] == "direction"].groupby("direction").agg(
        overall=("pr_auc", "mean"), prop=("propagated_pr_auc", "mean"), exog=("exogenous_pr_auc", "mean")
    ).reset_index()

    lines.extend([
        "",
        "## 4. Depth & Direction Analysis",
        "### Depth (`L = 1..4`)",
        "| L | Overall PR-AUC | Propagated PR-AUC | Exogenous PR-AUC |",
        "| :---: | :---: | :---: | :---: |",
    ])
    for _, r in d_sub.iterrows():
        lines.append(f"| {int(r['L'])} | {r['overall']:.4f} | {r['prop']:.4f} | {r['exog']:.4f} |")

    lines.extend([
        "",
        "### Direction",
        "| Direction | Overall PR-AUC | Propagated PR-AUC | Exogenous PR-AUC |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for _, r in dir_sub.iterrows():
        lines.append(f"| `{r['direction']}` | {r['overall']:.4f} | {r['prop']:.4f} | {r['exog']:.4f} |")

    # Answers to questions
    gcn_row = agg[agg["model"] == gcn_name].iloc[0]
    mlp_row = agg[agg["model"] == "MLP"].iloc[0]
    shuf_row = agg[agg["model"] == "GCN (edge-shuffled)"].iloc[0]
    rev_row = agg[agg["model"] == "GCN (reversed)"].iloc[0]
    xgb_row = agg[agg["model"] == "XGBoost (node_neighbour_v2)"].iloc[0]

    lines.extend([
        "",
        "## 5. Key Conclusions",
        f"- **Does message passing help?** {gcn_name} achieves **{gcn_row['pr_auc_mean']:.4f}** vs MLP **{mlp_row['pr_auc_mean']:.4f}** (gain `{gcn_row['pr_auc_mean'] - mlp_row['pr_auc_mean']:+.4f}`) and vs XGBoost `node_neighbour_v2` **{xgb_row['pr_auc_mean']:.4f}** (diff `{gcn_row['pr_auc_mean'] - xgb_row['pr_auc_mean']:+.4f}`).",
        f"- **Where does it help?** On propagated onsets, {gcn_name} reaches **{gcn_row['prop_mean']:.4f}** vs MLP **{mlp_row['prop_mean']:.4f}** and XGBoost `node_neighbour_v2` **{xgb_row['prop_mean']:.4f}**.",
        f"- **Are gains robust to controls?** Edge-shuffling drops GCN from **{gcn_row['pr_auc_mean']:.4f}** to **{shuf_row['pr_auc_mean']:.4f}** (toward MLP), and reversing edges gives **{rev_row['pr_auc_mean']:.4f}**.",
        f"- **Frozen config for Week 5:** `{gcn_cfg}` (single-task `y_onset_next_7d`, `node_only` standardised on train).",
    ])
    (results_dir / "week4_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = get_project_root()
    results_dir = root / "results"
    fig_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[Week 4] Step 1: Hyperparameter search on VAL only (seed 42)...")
    mlp_cfg, gcn_cfg, xgb_node_cfg, xgb_nbr_cfg, tuning_df = tune_on_val(root)
    tuning_df.to_csv(results_dir / "week4_val_tuning.csv", index=False)
    print(f"[Week 4] Frozen MLP: {mlp_cfg}")
    print(f"[Week 4] Frozen GCN: {gcn_cfg}")

    print("[Week 4] Step 2: Evaluating frozen models across 5 data seeds x 3 train seeds...")
    main_df, depth_dir_df, _, preds_by_model, curve_histories = run_frozen_experiments(
        root, mlp_cfg, gcn_cfg, xgb_node_cfg, xgb_nbr_cfg
    )
    main_df.to_csv(results_dir / "week4_main_results.csv", index=False)
    depth_dir_df.to_csv(results_dir / "week4_depth_direction.csv", index=False)

    print("[Week 4] Step 3: Computing paired Wilcoxon & 14-day block bootstrap CIs...")
    stats_df = compute_stats_vs_xgb(main_df, preds_by_model)
    stats_df.to_csv(results_dir / "week4_stats.csv", index=False)

    print("[Week 4] Step 4: Generating figures & calibration analysis...")
    gcn_name = f"GCN ({gcn_cfg['direction']}, L={gcn_cfg['num_layers']})"
    cal_df = generate_figures_and_calibration(
        fig_dir, main_df, depth_dir_df, preds_by_model, curve_histories, gcn_name
    )
    cal_df.to_csv(results_dir / "week4_calibration.csv", index=False)

    print("[Week 4] Step 5: Writing results/week4_summary.md...")
    write_summary_md(results_dir, mlp_cfg, gcn_cfg, main_df, depth_dir_df, stats_df, cal_df)
    print("[Week 4] Complete!")


if __name__ == "__main__":
    main()


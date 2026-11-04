"""Runner and orchestrator for GraphSense Week 2 tabular baselines.

Executes:
1. Prevalence baseline
2. Oracle persistence (empirical simulator ground truth reference)
3. Logistic Regression (balanced, standardized, tuned C on val)
4. XGBoost (weighted, hyperparameter tuned on val, early stopping)

Across both targets ('y_disrupt_next_7d', 'y_onset_next_7d') and both feature sets
('node_only', 'node_neighbour') across seeds 42, 43, and 44.

Generates:
- results/baselines.csv
- results/baselines.md
- results/figures/baseline_pr_curves.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from graphsense.baselines import LogisticRegressionBaseline, OraclePersistenceBaseline, PrevalenceBaseline, XGBoostBaseline
from graphsense.data import load_dataset
from graphsense.eval import evaluate_split, find_optimal_threshold, format_results_markdown
from graphsense.features import build_tabular_splits
from graphsense.utils import get_project_root, set_seed

SEEDS = [42, 43, 44]
TARGETS = ["y_disrupt_next_7d", "y_onset_next_7d"]
FEATURE_SETS = ["node_only", "node_neighbour"]


def run_experiment_for_seed(
    seed: int,
    data_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, pd.DataFrame]]:
    """Run all baselines, targets, and feature sets for a single seed.

    Returns:
        split_records: List of result metric dictionaries for every model run.
        plot_data: Predictions and ground-truth stored for PR curve visualization.
        importances_map: Feature importance DataFrames for XGBoost models.
    """
    set_seed(seed)
    seed_path = data_dir / f"seed_{seed}"
    data = load_dataset(seed_path, purge_boundary_leakage=True)

    records: List[Dict[str, Any]] = []
    plot_data: Dict[str, Any] = {}
    importances_map: Dict[str, pd.DataFrame] = {}

    for fset in FEATURE_SETS:
        splits = build_tabular_splits(data, feature_set=fset)
        tr = splits["train"]
        va = splits["val"]
        te = splits["test"]
        feat_names = splits["feature_names"]

        for target in TARGETS:
            is_onset = "onset" in target
            target_key = "y_onset" if is_onset else "y_disrupt"

            # Onset evaluation is strictly evaluated on node-days where disrupted_now == 0
            if is_onset:
                tr_mask = (tr["disrupted_now"] == 0)
                va_mask = (va["disrupted_now"] == 0)
                te_mask = (te["disrupted_now"] == 0)
            else:
                tr_mask = np.ones(len(tr["y_disrupt"]), dtype=bool)
                va_mask = np.ones(len(va["y_disrupt"]), dtype=bool)
                te_mask = np.ones(len(te["y_disrupt"]), dtype=bool)

            X_tr, y_tr = tr["X"][tr_mask], tr[target_key][tr_mask]
            X_va, y_va = va["X"][va_mask], va[target_key][va_mask]
            X_te, y_te = te["X"][te_mask], te[target_key][te_mask]
            ech_te = te["echelons"][te_mask]
            dn_te = te["disrupted_now"][te_mask]
            dn_va = va["disrupted_now"][va_mask]

            run_key = f"{target}_{fset}"
            plot_data[f"{run_key}_y_true"] = y_te

            # -------------------------------------------------------------
            # 1. Prevalence Baseline
            # -------------------------------------------------------------
            prev_model = PrevalenceBaseline().fit(X_tr, y_tr)
            prev_val_prob = prev_model.predict_proba(X_va)[:, 1]
            prev_thr, _ = find_optimal_threshold(y_va, prev_val_prob)
            prev_test_prob = prev_model.predict_proba(X_te)[:, 1]
            prev_metrics = evaluate_split(y_te, prev_test_prob, threshold=prev_thr, echelons=ech_te)
            records.append({
                "seed": seed,
                "target": target,
                "feature_set": fset,
                "model": "Prevalence",
                **prev_metrics,
            })
            plot_data[f"{run_key}_Prevalence_prob"] = prev_test_prob

            # -------------------------------------------------------------
            # 2. Oracle Persistence (Reference Benchmark)
            # -------------------------------------------------------------
            # Only evaluate persistence once per target (does not use tabular features)
            if fset == "node_only":
                persist_model = OraclePersistenceBaseline()
                persist_val_prob = persist_model.predict_proba(dn_va)[:, 1]
                persist_thr, _ = find_optimal_threshold(y_va, persist_val_prob)
                persist_test_prob = persist_model.predict_proba(dn_te)[:, 1]
                persist_metrics = evaluate_split(y_te, persist_test_prob, threshold=persist_thr, echelons=ech_te)
                records.append({
                    "seed": seed,
                    "target": target,
                    "feature_set": "reference",
                    "model": "Oracle Persistence (Reference Only)",
                    **persist_metrics,
                })
                plot_data[f"{target}_Persistence_prob"] = persist_test_prob

            # -------------------------------------------------------------
            # 3. Logistic Regression
            # -------------------------------------------------------------
            lr = LogisticRegressionBaseline(random_state=seed)
            lr.fit_and_tune(X_tr, y_tr, X_va, y_va)
            lr_test_prob = lr.predict_proba(X_te)[:, 1]
            lr_metrics = evaluate_split(y_te, lr_test_prob, threshold=lr.optimal_threshold, echelons=ech_te)
            records.append({
                "seed": seed,
                "target": target,
                "feature_set": fset,
                "model": "Logistic Regression",
                "tuned_param": f"C={lr.best_c}",
                **lr_metrics,
            })
            plot_data[f"{run_key}_Logistic Regression_prob"] = lr_test_prob

            # -------------------------------------------------------------
            # 4. XGBoost
            # -------------------------------------------------------------
            xgb_clf = XGBoostBaseline(random_state=seed, n_jobs=2)
            xgb_clf.fit_and_tune(X_tr, y_tr, X_va, y_va)
            xgb_test_prob = xgb_clf.predict_proba(X_te)[:, 1]
            xgb_metrics = evaluate_split(y_te, xgb_test_prob, threshold=xgb_clf.optimal_threshold, echelons=ech_te)
            records.append({
                "seed": seed,
                "target": target,
                "feature_set": fset,
                "model": "XGBoost",
                "tuned_param": str(xgb_clf.best_params),
                **xgb_metrics,
            })
            plot_data[f"{run_key}_XGBoost_prob"] = xgb_test_prob

            # Feature importances
            imp_df = xgb_clf.get_feature_importances(feat_names)
            importances_map[f"seed_{seed}_{target}_{fset}"] = imp_df

    return records, plot_data, importances_map


def plot_baseline_pr_curves(
    plot_data_seed42: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot publication-grade Precision-Recall curves on the test set for seed 42."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=200)

    # 1. Target: y_disrupt_next_7d
    ax = axes[0]
    target = "y_disrupt_next_7d"
    y_true_dis = plot_data_seed42[f"{target}_node_only_y_true"]
    prev_dis = float(np.mean(y_true_dis))

    models_to_plot_dis = [
        ("XGBoost (node+neighbour)", plot_data_seed42[f"{target}_node_neighbour_XGBoost_prob"], "#2b5c8f", "-"),
        ("XGBoost (node-only)", plot_data_seed42[f"{target}_node_only_XGBoost_prob"], "#457b9d", "--"),
        ("Logistic Regression (node+nbr)", plot_data_seed42[f"{target}_node_neighbour_Logistic Regression_prob"], "#e76f51", "-"),
        ("Logistic Regression (node-only)", plot_data_seed42[f"{target}_node_only_Logistic Regression_prob"], "#f4a261", "--"),
        ("Oracle Persistence (Ref)", plot_data_seed42[f"{target}_Persistence_prob"], "#2a9d8f", ":"),
    ]

    for label, probs, color, ls in models_to_plot_dis:
        from sklearn.metrics import average_precision_score

        ap = average_precision_score(y_true_dis, probs)
        p, r, _ = precision_recall_curve(y_true_dis, probs)
        ax.plot(r, p, color=color, linestyle=ls, lw=2.2, label=f"{label} (AP={ap:.3f})")

    ax.axhline(prev_dis, color="#888888", linestyle=":", label=f"Prevalence Baseline ({prev_dis:.3f})")
    ax.set_title("Test PR Curve: $y_{\\text{disrupt\\_next\\_7d}}$ (Primary Target)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    # 2. Target: y_onset_next_7d
    ax = axes[1]
    target_on = "y_onset_next_7d"
    y_true_on = plot_data_seed42[f"{target_on}_node_only_y_true"]
    prev_on = float(np.mean(y_true_on))

    models_to_plot_on = [
        ("XGBoost (node+neighbour)", plot_data_seed42[f"{target_on}_node_neighbour_XGBoost_prob"], "#2b5c8f", "-"),
        ("XGBoost (node-only)", plot_data_seed42[f"{target_on}_node_only_XGBoost_prob"], "#457b9d", "--"),
        ("Logistic Regression (node+nbr)", plot_data_seed42[f"{target_on}_node_neighbour_Logistic Regression_prob"], "#e76f51", "-"),
        ("Logistic Regression (node-only)", plot_data_seed42[f"{target_on}_node_only_Logistic Regression_prob"], "#f4a261", "--"),
    ]

    for label, probs, color, ls in models_to_plot_on:
        from sklearn.metrics import average_precision_score

        ap = average_precision_score(y_true_on, probs)
        p, r, _ = precision_recall_curve(y_true_on, probs)
        ax.plot(r, p, color=color, linestyle=ls, lw=2.2, label=f"{label} (AP={ap:.3f})")

    ax.axhline(prev_on, color="#888888", linestyle=":", label=f"Prevalence Baseline ({prev_on:.3f})")
    ax.set_title("Test PR Curve: $y_{\\text{onset\\_next\\_7d}}$ (Evaluated on Healthy Nodes)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("GraphSense Non-GNN Baseline Benchmark (PR Curves, Seed 42)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphSense Baseline Evaluation Runner")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory containing seeds")
    parser.add_argument("--out_dir", type=str, default="results", help="Directory to save baselines.csv and .md")
    args = parser.parse_args()

    root = get_project_root()
    data_dir = (root / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    out_dir = (root / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("GRAPHSENSE BASELINE EVALUATION HARNESS")
    print(f"Seeds: {SEEDS} | Targets: {TARGETS} | Feature Sets: {FEATURE_SETS}")
    print("Evaluation Note: Target 'y_onset_next_7d' is evaluated strictly on currently-not-disrupted node-days.")
    print("=" * 80)

    all_records: List[Dict[str, Any]] = []
    seed42_plot_data: Dict[str, Any] = {}
    all_importances: Dict[str, pd.DataFrame] = {}

    for seed in SEEDS:
        print(f"\n---> Running Seed {seed}...")
        seed_records, plot_data, imp_map = run_experiment_for_seed(seed, data_dir)
        all_records.extend(seed_records)
        all_importances.update(imp_map)
        if seed == 42:
            seed42_plot_data = plot_data

    # Convert all records to DataFrame
    df_raw = pd.DataFrame(all_records)

    # Aggregate across seeds: compute mean and std
    metric_cols = [
        "pr_auc", "roc_auc", "f1", "precision", "recall", "recall_at_80_precision",
        "pr_auc_tier_0_raw", "pr_auc_tier_1_component", "pr_auc_tier_2_manufacturer",
        "pr_auc_tier_3_dc", "pr_auc_tier_4_retailer"
    ]

    group_keys = ["target", "model", "feature_set"]
    agg_funcs = {col: ["mean", "std"] for col in metric_cols}
    df_agg = df_raw.groupby(group_keys).agg(agg_funcs)

    # Flatten MultiIndex columns
    df_agg.columns = [f"{col}_{stat}" for col, stat in df_agg.columns]
    df_summary = df_agg.reset_index()

    # Sort logically
    df_summary = df_summary.sort_values(
        by=["target", "feature_set", "model"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    # Save to CSV
    csv_path = out_dir / "baselines.csv"
    df_summary.to_csv(csv_path, index=False)
    print(f"\n[Saved] Aggregated results saved to {csv_path}")

    # Also save raw per-seed records
    raw_csv_path = out_dir / "baselines_per_seed.csv"
    df_raw.to_csv(raw_csv_path, index=False)
    print(f"[Saved] Raw per-seed runs saved to {raw_csv_path}")

    # Generate Markdown Table and Save to baselines.md
    md_content = "# GraphSense: Non-GNN Baseline Performance (Test Set)\n\n"
    md_content += "> **Evaluation Note**: Target `y_onset_next_7d` is evaluated **strictly on currently-not-disrupted node-days** (`disrupted_now == 0`), capturing operational shock emergence rather than persistent failure states.\n\n"
    md_content += format_results_markdown(df_summary)
    md_content += "\n\n### Per-Tier PR-AUC Breakdown (Mean ± Std across Seeds 42, 43, 44)\n\n"

    tier_md_lines = [
        "| Target | Model | Feature Set | Raw Material (RM) | Component Supplier (CS) | Manufacturer (MF) | Distribution Center (DC) | Retailer (RT) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in df_summary.iterrows():
        tier_md_lines.append(
            f"| `{row['target']}` | {row['model']} | `{row['feature_set']}` | "
            f"{row['pr_auc_tier_0_raw_mean']:.4f} ± {row['pr_auc_tier_0_raw_std']:.4f} | "
            f"{row['pr_auc_tier_1_component_mean']:.4f} ± {row['pr_auc_tier_1_component_std']:.4f} | "
            f"{row['pr_auc_tier_2_manufacturer_mean']:.4f} ± {row['pr_auc_tier_2_manufacturer_std']:.4f} | "
            f"{row['pr_auc_tier_3_dc_mean']:.4f} ± {row['pr_auc_tier_3_dc_std']:.4f} | "
            f"{row['pr_auc_tier_4_retailer_mean']:.4f} ± {row['pr_auc_tier_4_retailer_std']:.4f} |"
        )
    md_content += "\n".join(tier_md_lines) + "\n"

    md_path = out_dir / "baselines.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[Saved] Formatted markdown table saved to {md_path}")

    # Generate PR Curves Plot
    plot_pr_path = figures_dir / "baseline_pr_curves.png"
    plot_baseline_pr_curves(seed42_plot_data, plot_pr_path)

    # Print summary and feature importances to console
    print("\n" + "=" * 80)
    print("FINAL SUMMARY RESULTS (Mean ± Std over Seeds 42, 43, 44)")
    print("=" * 80)
    print(df_summary[["target", "model", "feature_set", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "f1_mean", "recall_at_80_precision_mean"]].to_string(index=False))

    # Feature Importance Highlights
    print("\n" + "=" * 80)
    print("XGBOOST FEATURE IMPORTANCE (GAIN) ANALYSIS (Seed 42)")
    print("=" * 80)
    for target in TARGETS:
        print(f"\n--- Target: {target} ---")
        node_imp = all_importances.get(f"seed_42_{target}_node_only")
        nbr_imp = all_importances.get(f"seed_42_{target}_node_neighbour")

        if node_imp is not None:
            print("  Top 5 Features [node-only]:")
            for _, r in node_imp.head(5).iterrows():
                print(f"    - {r['feature']:<32}: {r['importance']:.4f}")

        if nbr_imp is not None:
            print("  Top 10 Features [node+neighbour]:")
            for rank, (_, r) in enumerate(nbr_imp.head(10).iterrows(), start=1):
                is_nbr = any(sub in r["feature"] for sub in ["upstream", "downstream", "2hop"])
                flag = " [NEIGHBOUR FEATURE]" if is_nbr else ""
                print(f"    {rank:2d}. {r['feature']:<36}: {r['importance']:.4f}{flag}")


if __name__ == "__main__":
    main()


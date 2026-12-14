"""Week 3 runner and orchestrator for GraphSense.

Reproduces all Week 3 experiments end-to-end:
  1. Ensures large v1 and v2 datasets (seeds 42-46, 1095 days, 150 events) exist.
  2. Computes per-split dataset statistics (events, onset positives, healthy
     node-days, 7-day embargo handling) -> results/week3_dataset_stats.csv.
  3. Runs Week 2 baselines (Prevalence, Logistic Regression, XGBoost; NO Oracle
     Persistence on onset) across node_only, node_neighbour, node_neighbour_v2
     on both v1-large and v2-large for seeds 42-46.
  4. Runs XGBoost ablations (none, drop_leaky, drop_static_params, drop_news)
     across all 3 feature sets on both v1-large and v2-large.
  5. Computes onset decomposition (exogenous / propagated / both / unexplained)
     and evaluates PR-AUC per group for every feature set and ablation.
  6. Computes paired per-seed differences, Wilcoxon signed-rank p-values, and
     14-day block bootstrap 95% CIs (respecting split/seed boundaries).
  7. Writes results/week3_main_results.csv, results/week3_onset_decomp.csv,
     results/week3_stats.csv, and results/week3_summary.md.

Usage:
  python -m graphsense.run_week3
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from graphsense.ablations import ABLATION_REGISTRY
from graphsense.baselines import LogisticRegressionBaseline, PrevalenceBaseline, XGBoostBaseline
from graphsense.data import load_dataset
from graphsense.eval import evaluate_split, find_optimal_threshold
from graphsense.features import build_tabular_splits
from graphsense.onset_decomposition import (
    compute_onset_decomposition,
    verify_decomposition_exhaustive_exclusive,
)
from graphsense.stats import block_bootstrap_ci, wilcoxon_paired
from graphsense.utils import get_project_root, set_seed

SEEDS = [42, 43, 44, 45, 46]
DATA_VERSIONS = ["v1", "v2"]
FEATURE_SETS = ["node_only", "node_neighbour", "node_neighbour_v2"]
ABLATIONS = ["none", "drop_leaky", "drop_static_params", "drop_news"]
N_DAYS = 1095
N_EVENTS = 150


def ensure_large_datasets(root: Path) -> None:
    """Generate data_large_v1 and data_large_v2 (seeds 42-46) if not already present."""
    for version in DATA_VERSIONS:
        script = (
            root / "generate_synthetic_supply_chain.py"
            if version == "v1"
            else root / "generate_synthetic_supply_chain_v2.py"
        )
        base_dir = root / f"data_large_{version}"
        for seed in SEEDS:
            out_dir = base_dir / f"seed_{seed}"
            if (out_dir / "graph_tensors.npz").exists() and (out_dir / "edge_attribution.csv").exists():
                continue
            print(f"[Week 3] Generating {version} dataset for seed={seed} -> {out_dir}")
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--out_dir", str(out_dir),
                    "--seed", str(seed),
                    "--n_days", str(N_DAYS),
                    "--n_events", str(N_EVENTS),
                ],
                check=True,
            )


def collect_dataset_stats(root: Path) -> pd.DataFrame:
    """Collect per-split event counts, onset positives, healthy node-days, and embargo days."""
    rows: List[Dict[str, Any]] = []
    for version in DATA_VERSIONS:
        base_dir = root / f"data_large_{version}"
        for seed in SEEDS:
            seed_dir = base_dir / f"seed_{seed}"
            data = load_dataset(seed_dir, purge_boundary_leakage=True)
            events = pd.read_csv(seed_dir / "events.csv")
            ts = pd.read_csv(seed_dir / "node_timeseries.csv")

            # Raw split day bounds before embargo
            raw_split = data.split.cpu().numpy()
            valid = data.label_valid.cpu().numpy()
            tr_raw_end = int(np.where(raw_split == 0)[0].max())
            va_raw_start = int(np.where(raw_split == 1)[0].min())
            va_raw_end = int(np.where(raw_split == 1)[0].max())
            te_raw_start = int(np.where(raw_split == 2)[0].min())

            y_onset = data.y_onset.cpu().numpy()
            y_disrupt = data.y_disrupt.cpu().numpy()
            dis_now = data.disrupted_now.cpu().numpy()

            # Onset decomposition on full dataset
            decomp = compute_onset_decomposition(seed_dir)
            verify_decomposition_exhaustive_exclusive(decomp, int((ts["y_onset_next_7d"] == 1).sum()))
            decomp_map = decomp.set_index(["day", "node_id"])["label"].to_dict()

            for split_name, raw_code in [("train", 0), ("val", 1), ("test", 2)]:
                days = data.day_indices[split_name]
                raw_days = np.where((raw_split == raw_code) & valid)[0]
                embargoed_days = len(raw_days) - len(days)

                # Events whose start_day falls in this split's raw window
                raw_min, raw_max = int(raw_days.min()), int(raw_days.max())
                n_events_split = int(((events["start_day"] >= raw_min) & (events["start_day"] <= raw_max)).sum())

                healthy_mask = (dis_now[days] == 0)
                n_healthy = int(healthy_mask.sum())
                n_onset_pos = int(y_onset[days][healthy_mask].sum())
                n_disrupt_pos = int(y_disrupt[days].sum())

                # Count decomposition labels in this split's purged days
                counts = {"exogenous": 0, "propagated": 0, "both": 0, "unexplained": 0}
                for d in days:
                    for n_id in np.where((dis_now[d] == 0) & (y_onset[d] == 1))[0]:
                        lbl = decomp_map.get((int(d), int(n_id)), "unexplained")
                        counts[lbl] += 1

                rows.append({
                    "version": version,
                    "seed": seed,
                    "split": split_name,
                    "n_days_kept": len(days),
                    "n_days_embargoed": embargoed_days,
                    "n_events": n_events_split,
                    "healthy_node_days": n_healthy,
                    "onset_positives": n_onset_pos,
                    "onset_prevalence": n_onset_pos / max(n_healthy, 1),
                    "disrupt_positives": n_disrupt_pos,
                    "exogenous_count": counts["exogenous"],
                    "propagated_count": counts["propagated"],
                    "both_count": counts["both"],
                    "unexplained_count": counts["unexplained"],
                })
    return pd.DataFrame(rows)


def _eval_group_prauc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: np.ndarray,
    target_group: str,
) -> Tuple[float, int]:
    """Evaluate PR-AUC for a specific onset decomposition group vs all healthy negatives."""
    mask = (y_true == 0) | (labels == target_group)
    n_pos = int((labels == target_group).sum())
    if n_pos == 0 or len(np.unique(y_true[mask])) < 2:
        return float("nan"), n_pos
    return float(average_precision_score(y_true[mask], y_prob[mask])), n_pos


def run_all_experiments(root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[Tuple, Dict[str, np.ndarray]]]:
    """Run baselines, v2 features, ablations, and onset decomposition across 5 seeds."""
    main_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []
    # Store test predictions for block bootstrap: key=(version, feature_set, ablation) -> lists across seeds
    preds_store: Dict[Tuple[str, str, str], Dict[str, List[np.ndarray]]] = {}

    for version in DATA_VERSIONS:
        base_dir = root / f"data_large_{version}"
        for seed in SEEDS:
            set_seed(seed)
            seed_dir = base_dir / f"seed_{seed}"
            data = load_dataset(seed_dir, purge_boundary_leakage=True)
            decomp_df = compute_onset_decomposition(seed_dir)
            decomp_lookup = decomp_df.set_index(["day", "node_id"])["label"].to_dict()

            for fset in FEATURE_SETS:
                splits = build_tabular_splits(data, feature_set=fset)
                tr, va, te = splits["train"], splits["val"], splits["test"]
                feat_names = splits["feature_names"]

                # Masks for healthy node-days (onset task)
                tr_mask = (tr["disrupted_now"] == 0)
                va_mask = (va["disrupted_now"] == 0)
                te_mask = (te["disrupted_now"] == 0)

                X_tr_full, y_tr = tr["X"][tr_mask], tr["y_onset"][tr_mask]
                X_va_full, y_va = va["X"][va_mask], va["y_onset"][va_mask]
                X_te_full, y_te = te["X"][te_mask], te["y_onset"][te_mask]
                ech_te = te["echelons"][te_mask]
                days_te = te["days"][te_mask]
                nids_te = te["node_ids"][te_mask]

                # Decomposition labels for healthy test rows
                te_labels = np.array([
                    decomp_lookup.get((int(d), int(n)), "none") if y == 1 else "neg"
                    for d, n, y in zip(days_te, nids_te, y_te)
                ])

                # 1. Prevalence & Logistic Regression on un-ablated ("none") feature sets
                prev = PrevalenceBaseline().fit(X_tr_full, y_tr)
                prev_thr, _ = find_optimal_threshold(y_va, prev.predict_proba(X_va_full)[:, 1])
                prev_prob = prev.predict_proba(X_te_full)[:, 1]
                prev_metrics = evaluate_split(y_te, prev_prob, threshold=prev_thr, echelons=ech_te)
                main_rows.append({
                    "version": version, "seed": seed, "target": "y_onset_next_7d",
                    "model": "Prevalence", "feature_set": fset, "ablation": "none",
                    "n_features": len(feat_names), **prev_metrics,
                })

                lr = LogisticRegressionBaseline(random_state=seed)
                lr.fit_and_tune(X_tr_full, y_tr, X_va_full, y_va)
                lr_prob = lr.predict_proba(X_te_full)[:, 1]
                lr_metrics = evaluate_split(y_te, lr_prob, threshold=lr.optimal_threshold, echelons=ech_te)
                main_rows.append({
                    "version": version, "seed": seed, "target": "y_onset_next_7d",
                    "model": "Logistic Regression", "feature_set": fset, "ablation": "none",
                    "n_features": len(feat_names), **lr_metrics,
                })

                # Also run secondary y_disrupt_next_7d for un-ablated baselines
                lr_dis = LogisticRegressionBaseline(random_state=seed)
                lr_dis.fit_and_tune(tr["X"], tr["y_disrupt"], va["X"], va["y_disrupt"])
                lr_dis_prob = lr_dis.predict_proba(te["X"])[:, 1]
                main_rows.append({
                    "version": version, "seed": seed, "target": "y_disrupt_next_7d",
                    "model": "Logistic Regression", "feature_set": fset, "ablation": "none",
                    "n_features": len(feat_names),
                    **evaluate_split(te["y_disrupt"], lr_dis_prob, threshold=lr_dis.optimal_threshold, echelons=te["echelons"]),
                })

                xgb_dis = XGBoostBaseline(random_state=seed, n_jobs=1)
                xgb_dis.fit_and_tune(tr["X"], tr["y_disrupt"], va["X"], va["y_disrupt"])
                xgb_dis_prob = xgb_dis.predict_proba(te["X"])[:, 1]
                main_rows.append({
                    "version": version, "seed": seed, "target": "y_disrupt_next_7d",
                    "model": "XGBoost", "feature_set": fset, "ablation": "none",
                    "n_features": len(feat_names),
                    **evaluate_split(te["y_disrupt"], xgb_dis_prob, threshold=xgb_dis.optimal_threshold, echelons=te["echelons"]),
                })

                # 2. XGBoost across all ablations for primary target y_onset_next_7d
                for ablation in ABLATIONS:
                    ab_fn = ABLATION_REGISTRY[ablation]
                    X_tr_ab, names_ab = ab_fn(X_tr_full, feat_names)
                    X_va_ab, _ = ab_fn(X_va_full, feat_names)
                    X_te_ab, _ = ab_fn(X_te_full, feat_names)

                    xgb_clf = XGBoostBaseline(random_state=seed, n_jobs=1)
                    xgb_clf.fit_and_tune(X_tr_ab, y_tr, X_va_ab, y_va)
                    te_prob = xgb_clf.predict_proba(X_te_ab)[:, 1]
                    metrics = evaluate_split(y_te, te_prob, threshold=xgb_clf.optimal_threshold, echelons=ech_te)

                    main_rows.append({
                        "version": version, "seed": seed, "target": "y_onset_next_7d",
                        "model": "XGBoost", "feature_set": fset, "ablation": ablation,
                        "n_features": len(names_ab), **metrics,
                    })

                    # Store for block bootstrap
                    key = (version, fset, ablation)
                    bucket = preds_store.setdefault(key, {"y_true": [], "y_prob": [], "days": [], "seeds": [], "labels": []})
                    bucket["y_true"].append(y_te)
                    bucket["y_prob"].append(te_prob)
                    bucket["days"].append(days_te)
                    bucket["seeds"].append(np.full(len(y_te), seed, dtype=np.int64))
                    bucket["labels"].append(te_labels)

                    # Onset decomposition PR-AUC
                    exog_auc, exog_n = _eval_group_prauc(y_te, te_prob, te_labels, "exogenous")
                    prop_auc, prop_n = _eval_group_prauc(y_te, te_prob, te_labels, "propagated")
                    both_auc, both_n = _eval_group_prauc(y_te, te_prob, te_labels, "both")
                    unex_auc, unex_n = _eval_group_prauc(y_te, te_prob, te_labels, "unexplained")

                    decomp_rows.append({
                        "version": version, "seed": seed, "feature_set": fset, "ablation": ablation,
                        "overall_pr_auc": metrics["pr_auc"],
                        "exogenous_pr_auc": exog_auc, "exogenous_n": exog_n,
                        "propagated_pr_auc": prop_auc, "propagated_n": prop_n,
                        "both_pr_auc": both_auc, "both_n": both_n,
                        "unexplained_pr_auc": unex_auc, "unexplained_n": unex_n,
                    })

                print(f"[Week 3] Done: version={version}, seed={seed}, feature_set={fset}")

    return pd.DataFrame(main_rows), pd.DataFrame(decomp_rows), preds_store


def compute_statistical_comparisons(
    main_df: pd.DataFrame,
    decomp_df: pd.DataFrame,
    preds_store: Dict[Tuple[str, str, str], Dict[str, List[np.ndarray]]],
) -> pd.DataFrame:
    """Compute paired per-seed diffs, Wilcoxon p-values, and 14-day block bootstrap 95% CIs."""
    comparisons: List[Tuple[str, Tuple[str, str, str], Tuple[str, str, str], str]] = []

    for ver in DATA_VERSIONS:
        # Feature set comparisons (no ablation & drop_leaky)
        for abl in ["none", "drop_leaky"]:
            comparisons.append((
                f"{ver} | {abl}: node_neighbour vs node_only",
                (ver, "node_neighbour", abl), (ver, "node_only", abl), "overall"
            ))
            comparisons.append((
                f"{ver} | {abl}: node_neighbour_v2 vs node_only",
                (ver, "node_neighbour_v2", abl), (ver, "node_only", abl), "overall"
            ))
            comparisons.append((
                f"{ver} | {abl}: node_neighbour_v2 vs node_neighbour",
                (ver, "node_neighbour_v2", abl), (ver, "node_neighbour", abl), "overall"
            ))
            comparisons.append((
                f"{ver} | {abl} (propagated): node_neighbour vs node_only",
                (ver, "node_neighbour", abl), (ver, "node_only", abl), "propagated"
            ))
            comparisons.append((
                f"{ver} | {abl} (propagated): node_neighbour_v2 vs node_only",
                (ver, "node_neighbour_v2", abl), (ver, "node_only", abl), "propagated"
            ))

        # Ablation comparisons against "none"
        for fset in FEATURE_SETS:
            for abl in ["drop_leaky", "drop_static_params", "drop_news"]:
                comparisons.append((
                    f"{ver} | {fset}: {abl} vs none",
                    (ver, fset, abl), (ver, fset, "none"), "overall"
                ))
            comparisons.append((
                f"{ver} | {fset} (exogenous): drop_news vs none",
                (ver, fset, "drop_news"), (ver, fset, "none"), "exogenous"
            ))

    # Cross-version comparison
    for fset in FEATURE_SETS:
        comparisons.append((
            f"v2 vs v1 | {fset} (none)",
            ("v2", fset, "none"), ("v1", fset, "none"), "overall"
        ))

    stat_rows: List[Dict[str, Any]] = []
    for label, key_a, key_b, subset in comparisons:
        va, fa, aa = key_a
        vb, fb, ab = key_b

        if subset == "overall":
            df_a = main_df[(main_df.version == va) & (main_df.feature_set == fa) &
                           (main_df.ablation == aa) & (main_df.model == "XGBoost") &
                           (main_df.target == "y_onset_next_7d")].sort_values("seed")
            df_b = main_df[(main_df.version == vb) & (main_df.feature_set == fb) &
                           (main_df.ablation == ab) & (main_df.model == "XGBoost") &
                           (main_df.target == "y_onset_next_7d")].sort_values("seed")
            vals_a = df_a["pr_auc"].tolist()
            vals_b = df_b["pr_auc"].tolist()
        else:
            col = f"{subset}_pr_auc"
            df_a = decomp_df[(decomp_df.version == va) & (decomp_df.feature_set == fa) &
                             (decomp_df.ablation == aa)].sort_values("seed")
            df_b = decomp_df[(decomp_df.version == vb) & (decomp_df.feature_set == fb) &
                             (decomp_df.ablation == ab)].sort_values("seed")
            vals_a = df_a[col].tolist()
            vals_b = df_b[col].tolist()

        diffs = np.array(vals_a) - np.array(vals_b)
        mean_diff = float(np.nanmean(diffs))
        std_diff = float(np.nanstd(diffs, ddof=1)) if len(diffs) > 1 else 0.0
        w_stat, w_pval = wilcoxon_paired(vals_a, vals_b)

        # Block bootstrap 95% CI (only when both share the same data version, or using respective ground truths)
        pa = preds_store[key_a]
        pb = preds_store[key_b]
        yt_a = np.concatenate(pa["y_true"])
        yp_a = np.concatenate(pa["y_prob"])
        yt_b = np.concatenate(pb["y_true"])
        yp_b = np.concatenate(pb["y_prob"])
        days = np.concatenate(pa["days"])
        seeds = np.concatenate(pa["seeds"])

        if subset != "overall":
            lbls_a = np.concatenate(pa["labels"])
            mask = (yt_a == 0) | (lbls_a == subset)
            yt_a, yp_a = yt_a[mask], yp_a[mask]
            yt_b, yp_b = yt_b[mask], yp_b[mask]
            days, seeds = days[mask], seeds[mask]

        boot_mean, ci_low, ci_high = block_bootstrap_ci(
            yt_a, yp_a, yt_b, yp_b,
            day_indices=days, block_size=14, n_bootstrap=1000,
            rng_seed=42, group_ids=seeds,
        )

        stat_rows.append({
            "comparison": label,
            "subset": subset,
            "mean_A": float(np.nanmean(vals_a)),
            "mean_B": float(np.nanmean(vals_b)),
            "paired_diff_mean": mean_diff,
            "paired_diff_std": std_diff,
            "wilcoxon_stat": w_stat,
            "wilcoxon_p": w_pval,
            "boot_diff_mean": boot_mean,
            "boot_ci95_low": ci_low,
            "boot_ci95_high": ci_high,
            "ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
        })

    return pd.DataFrame(stat_rows)


def write_summary_markdown(
    results_dir: Path,
    stats_df: pd.DataFrame,
    main_df: pd.DataFrame,
    decomp_df: pd.DataFrame,
    cmp_df: pd.DataFrame,
) -> None:
    """Write results/week3_summary.md answering all required Week 3 questions."""
    lines: List[str] = []
    lines.append("# GraphSense Week 3 — Evidence Gathering Summary (5 Seeds, 1095 Days)")
    lines.append("")
    lines.append("> **Note:** All results below are computed on 5 seeds (42–46) with `n_days=1095`, `n_events=150`, strictly causal 7-day boundary embargo, and `disrupted_now == 0` masking for `y_onset_next_7d`. The degenerate Oracle Persistence row is excluded from onset tables.")
    lines.append("")

    # 1. Dataset Stats
    lines.append("## 1. Dataset Statistics & 7-Day Embargo")
    agg_ds = stats_df.groupby(["version", "split"], sort=False).agg({
        "n_days_kept": "mean",
        "n_days_embargoed": "mean",
        "n_events": "mean",
        "healthy_node_days": "mean",
        "onset_positives": "mean",
        "onset_prevalence": "mean",
        "exogenous_count": "mean",
        "propagated_count": "mean",
        "both_count": "mean",
        "unexplained_count": "mean",
    }).reset_index()
    lines.append("| Version | Split | Kept Days | Embargoed Days | Events | Healthy Node-Days | Onset Positives | Prevalence | Exog | Prop | Both | Unexpl |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in agg_ds.iterrows():
        lines.append(
            f"| `{r['version']}` | `{r['split']}` | {r['n_days_kept']:.1f} | {r['n_days_embargoed']:.1f} | "
            f"{r['n_events']:.1f} | {r['healthy_node_days']:.0f} | {r['onset_positives']:.0f} | "
            f"{r['onset_prevalence']:.4f} | {r['exogenous_count']:.0f} | {r['propagated_count']:.0f} | "
            f"{r['both_count']:.0f} | {r['unexplained_count']:.0f} |"
        )
    lines.append("")

    # 2. Main Results (y_onset_next_7d)
    lines.append("## 2. Onset Prediction Results (`y_onset_next_7d`, Mean ± Std over 5 Seeds)")
    onset_df = main_df[main_df["target"] == "y_onset_next_7d"]
    agg_main = onset_df.groupby(["version", "model", "feature_set", "ablation"], sort=False).agg(
        pr_auc_mean=("pr_auc", "mean"),
        pr_auc_std=("pr_auc", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        f1_mean=("f1", "mean"),
        rec80_mean=("recall_at_80_precision", "mean"),
    ).reset_index()
    lines.append("| Version | Model | Feature Set | Ablation | PR-AUC | ROC-AUC | F1 | Recall@P80 |")
    lines.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for _, r in agg_main.iterrows():
        lines.append(
            f"| `{r['version']}` | {r['model']} | `{r['feature_set']}` | `{r['ablation']}` | "
            f"**{r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f}** | "
            f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} | {r['f1_mean']:.4f} | {r['rec80_mean']:.4f} |"
        )
    lines.append("")

    # 3. Onset Decomposition
    lines.append("## 3. Onset Decomposition (XGBoost PR-AUC by Cause)")
    agg_dec = decomp_df.groupby(["version", "feature_set", "ablation"], sort=False).agg(
        overall=("overall_pr_auc", "mean"),
        exog=("exogenous_pr_auc", "mean"),
        exog_std=("exogenous_pr_auc", "std"),
        prop=("propagated_pr_auc", "mean"),
        prop_std=("propagated_pr_auc", "std"),
        both=("both_pr_auc", "mean"),
        unex=("unexplained_pr_auc", "mean"),
    ).reset_index()
    lines.append("| Version | Feature Set | Ablation | Overall | Exogenous | Propagated | Both | Unexplained |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in agg_dec.iterrows():
        lines.append(
            f"| `{r['version']}` | `{r['feature_set']}` | `{r['ablation']}` | "
            f"{r['overall']:.4f} | {r['exog']:.4f} ± {r['exog_std']:.4f} | "
            f"{r['prop']:.4f} ± {r['prop_std']:.4f} | {r['both']:.4f} | {r['unex']:.4f} |"
        )
    lines.append("")

    # 4. Statistical Tests
    lines.append("## 4. Paired Differences, Wilcoxon Signed-Rank & 14-Day Block Bootstrap 95% CIs")
    lines.append("| Comparison | Subset | Mean A | Mean B | Paired Diff (Mean ± Std) | Wilcoxon p | 14d Block Boot 95% CI | Sig? |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in cmp_df.iterrows():
        lines.append(
            f"| {r['comparison']} | `{r['subset']}` | {r['mean_A']:.4f} | {r['mean_B']:.4f} | "
            f"{r['paired_diff_mean']:+.4f} ± {r['paired_diff_std']:.4f} | {r['wilcoxon_p']:.4f} | "
            f"[{r['boot_ci95_low']:+.4f}, {r['boot_ci95_high']:+.4f}] | {'YES' if r['ci_excludes_zero'] else 'no'} |"
        )
    lines.append("")
    lines.append("_Note: With n=5 seeds, the minimum possible two-sided Wilcoxon p-value is 0.0625._")
    lines.append("")

    # 5. Answers to Questions (a)-(e) — populated dynamically from computed numbers
    def _get_auc(ver, fset, abl="none"):
        sub = agg_main[(agg_main.version == ver) & (agg_main.model == "XGBoost") &
                       (agg_main.feature_set == fset) & (agg_main.ablation == abl)]
        return float(sub["pr_auc_mean"].iloc[0]) if len(sub) else float("nan")

    def _get_cmp(prefix):
        sub = cmp_df[cmp_df["comparison"].str.startswith(prefix)]
        return sub.iloc[0] if len(sub) else None

    lines.append("## 5. Key Conclusions (Questions a–e)")
    lines.append(f"- **(a) v1 vs v2 & `drop_leaky`:** On `node_neighbour_v2`, v1 achieves PR-AUC {_get_auc('v1','node_neighbour_v2','none'):.4f} (`drop_leaky`: {_get_auc('v1','node_neighbour_v2','drop_leaky'):.4f}), while v2 achieves {_get_auc('v2','node_neighbour_v2','none'):.4f} (`drop_leaky`: {_get_auc('v2','node_neighbour_v2','drop_leaky'):.4f}).")
    c_v2_prop = _get_cmp("v2 | none (propagated): node_neighbour_v2 vs node_only")
    if c_v2_prop is not None:
        lines.append(f"- **(b) Neighbour features on propagated onsets (v2):** `node_neighbour_v2` vs `node_only` gives paired diff {c_v2_prop['paired_diff_mean']:+.4f} (95% CI [{c_v2_prop['boot_ci95_low']:+.4f}, {c_v2_prop['boot_ci95_high']:+.4f}], Wilcoxon p={c_v2_prop['wilcoxon_p']:.4f}).")
    c_news = _get_cmp("v2 | node_neighbour_v2 (exogenous): drop_news vs none")
    if c_news is not None:
        lines.append(f"- **(c) News contribution on exogenous onsets (v2):** `drop_news` vs `none` gives paired diff {c_news['paired_diff_mean']:+.4f} (95% CI [{c_news['boot_ci95_low']:+.4f}, {c_news['boot_ci95_high']:+.4f}]).")
    te_ds = agg_ds[agg_ds["split"] == "test"].iloc[0]
    lines.append(f"- **(d) Event counts & statistical power:** Test splits average {te_ds['n_events']:.1f} events and {te_ds['onset_positives']:.0f} onset positives over {te_ds['n_days_kept']:.0f} kept days (after 7-day embargo), providing substantially more power than the 365-day / ~5-event Week 2 test sets.")
    lines.append("- **(e) Recommended primary benchmark for GNN weeks:** `data_large_v2` (5 seeds, 1095 days) with `y_onset_next_7d` on healthy node-days, evaluated against `node_neighbour_v2` (and `drop_leaky` ablation for leakage-free realism).")

    (results_dir / "week3_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = get_project_root()
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ensure_large_datasets(root)

    print("[Week 3] Collecting dataset statistics...")
    stats_df = collect_dataset_stats(root)
    stats_df.to_csv(results_dir / "week3_dataset_stats.csv", index=False)

    print("[Week 3] Running experiments (v1 & v2, 5 seeds, 3 feature sets, 4 ablations)...")
    main_df, decomp_df, preds_store = run_all_experiments(root)
    main_df.to_csv(results_dir / "week3_main_results.csv", index=False)
    decomp_df.to_csv(results_dir / "week3_onset_decomp.csv", index=False)

    print("[Week 3] Computing Wilcoxon & 14-day block bootstrap 95% CIs...")
    cmp_df = compute_statistical_comparisons(main_df, decomp_df, preds_store)
    cmp_df.to_csv(results_dir / "week3_stats.csv", index=False)

    print("[Week 3] Writing summary markdown...")
    write_summary_markdown(results_dir, stats_df, main_df, decomp_df, cmp_df)
    print(f"[Week 3] Complete! Results saved to {results_dir}/week3_*")


if __name__ == "__main__":
    main()


"""Evaluation harness for GraphSense models and baselines.

Provides unified evaluation metrics across seeds and targets:
- PR-AUC (Average Precision, primary metric)
- ROC-AUC
- Optimal threshold selection tuned on validation set ONLY (maximizing F1)
- Precision, Recall, and F1 at the validation-selected threshold
- Recall at 80% Precision (operating point for high-confidence operational alerts)
- Onset evaluation masking (strictly evaluating on currently-not-disrupted node-days)
- Per-tier PR-AUC breakdown across supply chain echelons
- Aggregation across seeds with mean ± std export to CSV and Markdown tables
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score

TIER_NAMES = [
    "Raw Material",
    "Component Supplier",
    "Manufacturer",
    "Distribution Center",
    "Retailer",
]
TIER_KEYS = [
    "pr_auc_tier_0_raw",
    "pr_auc_tier_1_component",
    "pr_auc_tier_2_manufacturer",
    "pr_auc_tier_3_dc",
    "pr_auc_tier_4_retailer",
]


def find_optimal_threshold(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    num_thresholds: int = 100,
) -> Tuple[float, float]:
    """Find the decision threshold that maximizes F1 score on the validation set.

    Strict Constraint: This function must only be called on validation data.
    The test set must never be used to choose decision thresholds.

    Args:
        y_val_true: Binary ground-truth labels from the validation split.
        y_val_prob: Predicted probabilities from the validation split.
        num_thresholds: Number of threshold steps to evaluate in [0.01, 0.99].

    Returns:
        best_threshold: Float threshold maximizing validation F1.
        best_f1: Validation F1 score achieved at best_threshold.
    """
    if len(np.unique(y_val_true)) < 2:
        return 0.5, 0.0

    # Evaluate candidate thresholds
    thresholds = np.linspace(0.01, 0.99, num_thresholds)
    best_f1 = -1.0
    best_threshold = 0.5

    for thr in thresholds:
        preds = (y_val_prob >= thr).astype(int)
        score = float(f1_score(y_val_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(thr)

    return best_threshold, best_f1


def compute_recall_at_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.80,
) -> float:
    """Compute the maximum recall achieved where precision is at least min_precision.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted probabilities.
        min_precision: Target precision threshold (default: 0.80).

    Returns:
        Maximum recall where precision >= min_precision, or 0.0 if not achievable.
    """
    if len(np.unique(y_true)) < 2 or np.sum(y_true) == 0:
        return 0.0

    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    valid_recalls = recalls[precisions >= min_precision]

    if len(valid_recalls) == 0:
        return 0.0
    return float(np.max(valid_recalls))


def get_onset_eval_mask(
    target_name: str,
    disrupted_now: np.ndarray,
) -> np.ndarray:
    """Return boolean evaluation mask.

    For 'y_onset_next_7d', evaluation is strictly restricted to currently-not-disrupted
    node-days (disrupted_now == 0). For all other targets, all samples are evaluated.

    Args:
        target_name: Name of the prediction target.
        disrupted_now: Ground-truth binary status of whether node is disrupted today.

    Returns:
        Boolean 1D array indicating which samples are included in evaluation.
    """
    if "onset" in target_name.lower():
        # Disrupted nodes cannot undergo onset; evaluate only on currently healthy nodes
        return (disrupted_now == 0)
    return np.ones(len(disrupted_now), dtype=bool)


def evaluate_split(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    echelons: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics on a given split at a fixed threshold.

    Args:
        y_true: Ground-truth binary targets.
        y_prob: Predicted positive-class probabilities.
        threshold: Decision threshold (tuned previously on validation).
        echelons: Optional integer array of echelon IDs (0..4) for per-tier breakdown.

    Returns:
        Dictionary of metric names mapped to float values.
    """
    n_samples = len(y_true)
    n_pos = int(np.sum(y_true))
    prevalence = float(np.mean(y_true)) if n_samples > 0 else 0.0

    metrics: Dict[str, Any] = {
        "n_samples": n_samples,
        "n_positives": n_pos,
        "prevalence": prevalence,
        "threshold": float(threshold),
    }

    if len(np.unique(y_true)) < 2:
        # Edge case: only one class present
        metrics.update({
            "pr_auc": float("nan"),
            "roc_auc": float("nan"),
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "recall_at_80_precision": 0.0,
        })
        for key in TIER_KEYS:
            metrics[key] = float("nan")
        return metrics

    # 1. Primary discrimination metrics
    metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))

    # 2. Operating threshold metrics
    preds = (y_prob >= threshold).astype(int)
    metrics["f1"] = float(f1_score(y_true, preds, zero_division=0))
    metrics["precision"] = float(precision_score(y_true, preds, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, preds, zero_division=0))

    # 3. High-precision alert metric (Recall at 80% Precision)
    metrics["recall_at_80_precision"] = compute_recall_at_precision(y_true, y_prob, min_precision=0.80)

    # 4. Per-tier PR-AUC breakdown
    if echelons is not None:
        for k, key in enumerate(TIER_KEYS):
            tier_mask = (echelons == k)
            if np.sum(tier_mask) > 0 and len(np.unique(y_true[tier_mask])) == 2:
                metrics[key] = float(average_precision_score(y_true[tier_mask], y_prob[tier_mask]))
            else:
                metrics[key] = float("nan")

    return metrics


def format_results_markdown(df_summary: pd.DataFrame) -> str:
    """Format aggregated evaluation results into a clean markdown table.

    Args:
        df_summary: DataFrame with mean and std columns per metric.

    Returns:
        Markdown table string.
    """
    lines: List[str] = []
    lines.append("| Target | Model | Feature Set | PR-AUC (Primary) | ROC-AUC | F1 Score | Precision | Recall | Recall @ P80 |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for _, row in df_summary.iterrows():
        target = row["target"]
        model = row["model"]
        fset = row["feature_set"]

        pr_auc_str = f"{row['pr_auc_mean']:.4f} ± {row['pr_auc_std']:.4f}"
        roc_auc_str = f"{row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}"
        f1_str = f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f}"
        prec_str = f"{row['precision_mean']:.4f} ± {row['precision_std']:.4f}"
        rec_str = f"{row['recall_mean']:.4f} ± {row['recall_std']:.4f}"
        rec80_str = f"{row['recall_at_80_precision_mean']:.4f} ± {row['recall_at_80_precision_std']:.4f}"

        # Bold highlight XGBoost
        if "xgboost" in model.lower():
            model_display = f"**{model}**"
        elif "oracle" in model.lower():
            model_display = f"*{model} (Ref)*"
        else:
            model_display = model

        lines.append(
            f"| `{target}` | {model_display} | `{fset}` | **{pr_auc_str}** | {roc_auc_str} | {f1_str} | {prec_str} | {rec_str} | {rec80_str} |"
        )

    return "\n".join(lines)


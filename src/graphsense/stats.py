"""Statistical utilities for GraphSense Week 3.

Implements:
  - block_bootstrap_ci: 95% CI on PR-AUC difference using non-overlapping
    time blocks within a single split (never straddles split boundaries).
  - wilcoxon_paired: Wilcoxon signed-rank test on paired per-seed metrics.
  - prauc_manual: Manual PR-AUC computation (sorted thresholds) for D4 audit.
  - rocauc_manual: Manual ROC-AUC computation (sorted thresholds) for D4 audit.

Block bootstrap note:
  - Units of blocks are TIME DAYS, not individual node-days.
  - Blocks are non-overlapping, contiguous within the test split.
  - Blocks must NOT straddle split boundaries (enforced by operating on
    test-split days only).
  - Within each sampled block, ALL node-days on those days are included.
  - This respects the temporal correlation structure: node-days on the same
    day during an event are correlated, so the block is the unit of resampling.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score


def prauc_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute PR-AUC from sorted thresholds without using sklearn average_precision_score.

    Uses the trapezoidal rule over the precision-recall curve. Close to, but not
    identical to, sklearn's average_precision_score (which uses a step-wise sum).

    Args:
        y_true: Binary labels.
        y_score: Predicted probabilities for positive class.

    Returns:
        PR-AUC (area under precision-recall curve, trapezoidal).
    """
    if len(np.unique(y_true)) < 2:
        return float("nan")

    # Sort by decreasing score
    desc_idx = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[desc_idx]
    y_score_sorted = y_score[desc_idx]

    # Compute cumulative TP and FP
    cum_tp = np.cumsum(y_true_sorted)
    cum_fp = np.cumsum(1 - y_true_sorted)

    n_pos = int(np.sum(y_true))
    precisions = cum_tp / (cum_tp + cum_fp)
    recalls = cum_tp / n_pos

    # Add sentinel (1, 0) at the start
    precisions = np.concatenate([[1.0], precisions])
    recalls = np.concatenate([[0.0], recalls])

    # Trapezoidal integration
    auc = float(np.trapz(precisions, recalls))
    return auc


def rocauc_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC from sorted thresholds without sklearn.

    Args:
        y_true: Binary labels.
        y_score: Predicted probabilities.

    Returns:
        ROC-AUC (trapezoidal).
    """
    if len(np.unique(y_true)) < 2:
        return float("nan")

    desc_idx = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[desc_idx]

    n_pos = int(np.sum(y_true))
    n_neg = len(y_true) - n_pos

    cum_tp = np.cumsum(y_true_sorted)
    cum_fp = np.cumsum(1 - y_true_sorted)

    tpr = cum_tp / n_pos
    fpr = cum_fp / n_neg

    # Add sentinel
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])

    auc = float(np.trapz(tpr, fpr))
    return auc


def build_non_overlapping_blocks(
    day_indices: np.ndarray,
    block_size: int = 14,
    group_ids: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Partition sample indices into non-overlapping contiguous time blocks.

    Blocks never straddle group boundaries (e.g., split or seed boundaries).
    Returns a list of index arrays (one array of sample positions per block).
    """
    if group_ids is None:
        group_ids = np.zeros(len(day_indices), dtype=np.int64)

    blocks: List[np.ndarray] = []
    for g in np.unique(group_ids):
        g_mask = (group_ids == g)
        g_days = np.sort(np.unique(day_indices[g_mask]))
        for i in range(0, len(g_days), block_size):
            chunk_days = g_days[i: i + block_size]
            sample_idx = np.where(g_mask & np.isin(day_indices, chunk_days))[0]
            if len(sample_idx) > 0:
                blocks.append(sample_idx)
    return blocks


def block_bootstrap_ci(
    y_true_A: np.ndarray,
    y_prob_A: np.ndarray,
    y_true_B: np.ndarray,
    y_prob_B: np.ndarray,
    day_indices: np.ndarray,
    n_nodes: int = 140,
    block_size: int = 14,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    rng_seed: int = 0,
    group_ids: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Block bootstrap 95% CI for PR-AUC(A) - PR-AUC(B) over time blocks.

    Args:
        y_true_A: Ground-truth labels for model A [n_samples].
        y_prob_A: Predicted probabilities for model A [n_samples].
        y_true_B: Ground-truth labels for model B [n_samples].
        y_prob_B: Predicted probabilities for model B [n_samples].
        day_indices: Day index for each sample [n_samples].
        n_nodes: Number of nodes (kept for API compatibility).
        block_size: Number of consecutive days per block (default 14).
        n_bootstrap: Number of bootstrap iterations.
        alpha: Significance level (CI is [alpha/2, 1-alpha/2]).
        rng_seed: Random seed for reproducibility.
        group_ids: Optional array [n_samples] (e.g. seed or split IDs); blocks
                   never straddle group boundaries.

    Returns:
        (mean_diff, ci_low, ci_high)
    """
    blocks = build_non_overlapping_blocks(day_indices, block_size=block_size, group_ids=group_ids)
    n_blocks = len(blocks)

    if n_blocks == 0 or n_bootstrap == 0:
        mean_diff = float(average_precision_score(y_true_A, y_prob_A) - average_precision_score(y_true_B, y_prob_B))
        return mean_diff, float("nan"), float("nan")

    rng = np.random.default_rng(rng_seed)
    diffs = np.zeros(n_bootstrap)

    for b_idx in range(n_bootstrap):
        sampled_block_indices = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[i] for i in sampled_block_indices])

        yt_A = y_true_A[idx]
        yp_A = y_prob_A[idx]
        yt_B = y_true_B[idx]
        yp_B = y_prob_B[idx]

        if len(np.unique(yt_A)) < 2 or len(np.unique(yt_B)) < 2:
            diffs[b_idx] = 0.0
        else:
            pa = float(average_precision_score(yt_A, yp_A))
            pb = float(average_precision_score(yt_B, yp_B))
            diffs[b_idx] = pa - pb

    mean_diff = float(np.mean(diffs))
    ci_low = float(np.percentile(diffs, 100 * alpha / 2))
    ci_high = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return mean_diff, ci_low, ci_high


def stratified_block_bootstrap_ci(
    y_true: np.ndarray,
    y_prob_A: np.ndarray,
    y_prob_B: np.ndarray,
    day_indices: np.ndarray,
    group_ids: np.ndarray,
    block_size: int = 14,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> Tuple[float, float, float]:
    """Block bootstrap CI for the MEAN PER-GROUP difference PR-AUC(A) - PR-AUC(B).

    `block_bootstrap_ci` pools all seeds into one ranking, so its interval is for a
    different quantity than the per-seed mean difference reported beside it (and can
    exclude it). Here blocks are resampled within each group (data seed), PR-AUC is
    computed per group, and differences are averaged, so interval and estimate match.
    The interval covers time-sampling noise for these graphs, not new graphs.

    Returns:
        (point_estimate, ci_low, ci_high); the estimate uses the original sample.
    """
    rng = np.random.default_rng(rng_seed)
    groups = np.unique(group_ids)
    point = []
    boot = np.full((n_bootstrap, len(groups)), np.nan)
    for gi, g in enumerate(groups):
        m = group_ids == g
        yt, pa, pb = y_true[m], y_prob_A[m], y_prob_B[m]
        point.append(average_precision_score(yt, pa) - average_precision_score(yt, pb))
        blocks = build_non_overlapping_blocks(day_indices[m], block_size=block_size)
        for b in range(n_bootstrap):
            idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
            if yt[idx].min() != yt[idx].max():
                boot[b, gi] = (average_precision_score(yt[idx], pa[idx])
                               - average_precision_score(yt[idx], pb[idx]))
    dist = np.nanmean(boot, axis=1)
    return (float(np.mean(point)), float(np.percentile(dist, 100 * alpha / 2)),
            float(np.percentile(dist, 100 * (1 - alpha / 2))))


def wilcoxon_paired(
    metric_A_per_seed: List[float],
    metric_B_per_seed: List[float],
) -> Tuple[float, float]:
    """Wilcoxon signed-rank test on paired per-seed metrics.

    Args:
        metric_A_per_seed: Metric values for model A, one per seed.
        metric_B_per_seed: Metric values for model B, one per seed.

    Returns:
        (statistic, p_value)
    """
    a = np.array(metric_A_per_seed)
    b = np.array(metric_B_per_seed)
    diffs = a - b

    if len(diffs) < 2:
        return float("nan"), float("nan")

    if np.all(diffs == 0):
        return 0.0, 1.0

    try:
        result = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        return float(result.statistic), float(result.pvalue)
    except Exception:
        return float("nan"), float("nan")


"""Leakage and realism ablations for GraphSense Week 3.

Three ablation functions that drop columns by name pattern:
  - drop_leaky: remove on_time_delivery, utilization, spot_price_index
    and all their derivatives (lags, rolling, diff, miss, neighbour variants).
  - drop_static_params: remove resilience, financial_health, base_reliability,
    base_utilization.
  - drop_news: remove news_risk_score and all derived columns.

Each function is pure: takes (X, feature_names) and returns (X_new, names_new).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

_LEAKY_ROOTS = ["on_time_delivery", "utilization", "spot_price_index"]
_STATIC_PARAMS = ["resilience", "financial_health", "base_reliability", "base_utilization"]
_NEWS_ROOTS = ["news_risk_score"]


def _drop_by_roots(
    X: np.ndarray,
    feature_names: List[str],
    roots: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Drop any column whose name contains any of the given root strings."""
    keep = [
        i for i, name in enumerate(feature_names)
        if not any(root in name for root in roots)
    ]
    return X[:, keep], [feature_names[i] for i in keep]


def drop_leaky(
    X: np.ndarray,
    feature_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Remove on_time_delivery, utilization, spot_price_index and all derivatives.

    This ablation tests realism: these features were identified as near-perfect
    readouts of current fill rate (single-feature AUC > 0.97 vs disrupted_now).
    In v1 data they leak the disruption state; in v2 they are partially corrected.
    Removing them shows what the model can achieve with truly observable features.
    """
    return _drop_by_roots(X, feature_names, _LEAKY_ROOTS)


def drop_static_params(
    X: np.ndarray,
    feature_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Remove resilience, financial_health, base_reliability, base_utilization.

    These are hidden simulator parameters that a real analyst would not observe.
    Dropping them tests whether performance depends on privileged static info.
    """
    return _drop_by_roots(X, feature_names, _STATIC_PARAMS)


def drop_news(
    X: np.ndarray,
    feature_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Remove news_risk_score and all derived columns.

    Tests how much the news signal contributes, particularly for exogenous onsets
    where early-warning news may precede the disruption.
    """
    return _drop_by_roots(X, feature_names, _NEWS_ROOTS)


ABLATION_REGISTRY = {
    "none": lambda X, names: (X, names),
    "drop_leaky": drop_leaky,
    "drop_static_params": drop_static_params,
    "drop_news": drop_news,
}


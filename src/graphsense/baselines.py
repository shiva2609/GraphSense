"""Baseline models for GraphSense supply chain disruption forecasting.

Includes:
1. PrevalenceBaseline: Predicts constant training set class prevalence.
2. OraclePersistenceBaseline: Reference benchmark predicting current disrupted status
   (uses simulator ground truth; labeled as reference in all outputs).
3. LogisticRegressionBaseline: Class-weighted, standardized L2-regularized logistic
   regression with validation-tuned regularization C and decision threshold.
4. XGBoostBaseline: Gradient boosted decision trees with positive class weighting,
   validation-guided hyperparameter tuning, and early stopping.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from graphsense.eval import evaluate_split, find_optimal_threshold, get_onset_eval_mask


class PrevalenceBaseline:
    """Predicts constant training positive rate."""

    def __init__(self) -> None:
        self.prevalence: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> PrevalenceBaseline:
        self.prevalence = float(np.mean(y)) if len(y) > 0 else 0.0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.prevalence
        probs = np.full((len(X), 2), [1.0 - p, p], dtype=np.float32)
        return probs

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class OraclePersistenceBaseline:
    """Reference persistence baseline using simulator ground truth (disrupted_now at day t).

    NOTE: This is NOT a deployable predictive model because disrupted_now is an internal
    simulation state not observable in production. It serves purely as an empirical benchmark.
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> OraclePersistenceBaseline:
        return self

    def predict_proba(self, disrupted_now: np.ndarray) -> np.ndarray:
        p = disrupted_now.astype(np.float32)
        probs = np.column_stack([1.0 - p, p]).astype(np.float32)
        return probs

    def predict(self, disrupted_now: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (disrupted_now >= threshold).astype(int)


class LogisticRegressionBaseline:
    """Class-balanced Logistic Regression with validation tuning and feature scaling."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.best_model: Optional[LogisticRegression] = None
        self.best_c: float = 1.0
        self.optimal_threshold: float = 0.5

    def fit_and_tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        c_candidates: Optional[List[float]] = None,
    ) -> LogisticRegressionBaseline:
        if c_candidates is None:
            c_candidates = [0.01, 0.1, 1.0, 10.0]

        # Fit scaler strictly on train split only (no val leakage)
        self.scaler.fit(X_train)
        X_tr_scaled = self.scaler.transform(X_train)
        X_va_scaled = self.scaler.transform(X_val)

        best_val_score = -1.0
        best_c = 1.0
        best_lr = None

        for c in c_candidates:
            lr = LogisticRegression(
                C=c,
                class_weight="balanced",
                max_iter=1000,
                solver="liblinear",
                random_state=self.random_state,
            )
            lr.fit(X_tr_scaled, y_train)
            val_probs = lr.predict_proba(X_va_scaled)[:, 1]
            from sklearn.metrics import average_precision_score

            score = float(average_precision_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.0
            if score > best_val_score:
                best_val_score = score
                best_c = c
                best_lr = lr

        self.best_c = best_c
        self.best_model = best_lr

        # Tune decision threshold on validation set (maximizing F1)
        val_probs = self.best_model.predict_proba(X_va_scaled)[:, 1]
        self.optimal_threshold, _ = find_optimal_threshold(y_val, val_probs)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.best_model is None:
            raise RuntimeError("Model must be fit before predict_proba.")
        X_scaled = self.scaler.transform(X)
        return self.best_model.predict_proba(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.optimal_threshold).astype(int)


class XGBoostBaseline:
    """XGBoost Classifier with validation-guided hyperparameter tuning and early stopping."""

    def __init__(self, random_state: int = 42, n_jobs: int = 2) -> None:
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.best_model: Optional[xgb.XGBClassifier] = None
        self.best_params: Dict[str, Any] = {}
        self.optimal_threshold: float = 0.5

    def fit_and_tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> XGBoostBaseline:
        n_pos = int(np.sum(y_train))
        n_neg = len(y_train) - n_pos
        scale_pos_weight = float(n_neg / max(n_pos, 1))

        # Small hyperparameter grid tuned strictly on validation set
        param_grid = [
            {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 5, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8},
        ]

        best_val_pr_auc = -1.0
        best_clf = None
        best_cfg = param_grid[0]

        for cfg in param_grid:
            clf = xgb.XGBClassifier(
                n_estimators=250,
                max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"],
                subsample=cfg["subsample"],
                colsample_bytree=cfg["colsample_bytree"],
                scale_pos_weight=scale_pos_weight,
                early_stopping_rounds=20,
                eval_metric="aucpr",
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbosity=0,
            )
            clf.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            val_probs = clf.predict_proba(X_val)[:, 1]
            from sklearn.metrics import average_precision_score

            score = float(average_precision_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.0
            if score > best_val_pr_auc:
                best_val_pr_auc = score
                best_clf = clf
                best_cfg = cfg

        self.best_model = best_clf
        self.best_params = best_cfg

        # Tune decision threshold on validation set (maximizing F1)
        val_probs = self.best_model.predict_proba(X_val)[:, 1]
        self.optimal_threshold, _ = find_optimal_threshold(y_val, val_probs)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.best_model is None:
            raise RuntimeError("Model must be fit before predict_proba.")
        return self.best_model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.optimal_threshold).astype(int)

    def get_feature_importances(self, feature_names: List[str]) -> pd.DataFrame:
        if self.best_model is None:
            raise RuntimeError("Model must be fit to extract feature importances.")
        importances = self.best_model.feature_importances_
        df = pd.DataFrame({"feature": feature_names, "importance": importances})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

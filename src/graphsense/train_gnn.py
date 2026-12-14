"""Training, validation tuning, and prediction utilities for GraphSense Week 4 GNNs.

Supports:
  - Weighted BCEWithLogitsLoss (pos_weight computed strictly from TRAIN split)
  - Binary Focal Loss on logits (with pos_weight)
  - AdamW optimizer + early stopping on VAL PR-AUC
  - Threshold selection strictly on VAL split via eval.find_optimal_threshold
  - Zero test-set access during training or tuning (test_loader is never passed
    to train_single_model or tune_on_validation)
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.loader import DataLoader

from graphsense.eval import find_optimal_threshold


class BinaryFocalLossWithLogits(nn.Module):
    """Binary focal loss on raw logits, optionally weighted by pos_weight."""

    def __init__(self, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1.0 - probs)
        focal_weight = (1.0 - pt).pow(self.gamma)
        return (focal_weight * bce).mean()


def compute_train_pos_weight(train_loader: DataLoader, target: str) -> float:
    """Compute n_neg / max(n_pos, 1) strictly from the train DataLoader."""
    n_pos = 0.0
    n_tot = 0.0
    is_onset = (target == "y_onset_next_7d")
    for batch in train_loader:
        y = batch.y_onset if is_onset else batch.y_disrupt
        if is_onset:
            mask = batch.mask_onset
            y = y[mask]
        n_pos += float(y.sum().item())
        n_tot += float(y.numel())
    n_neg = n_tot - n_pos
    return float(n_neg / max(n_pos, 1.0))


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    target: str,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, np.ndarray]:
    """Run inference on a DataLoader and return masked targets, probs, and metadata."""
    model.eval()
    is_onset = (target == "y_onset_next_7d")
    ys, probs, days, nids, echs = [], [], [], [], []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.edge_weight)
        p = torch.sigmoid(logits)
        y = batch.y_onset if is_onset else batch.y_disrupt

        if is_onset:
            mask = batch.mask_onset
            y = y[mask]
            p = p[mask]
            d = batch.day[batch.batch[mask]]
            n = batch.node_ids[mask]
            e = batch.echelons[mask]
        else:
            d = batch.day[batch.batch]
            n = batch.node_ids
            e = batch.echelons

        ys.append(y.cpu().numpy())
        probs.append(p.cpu().numpy())
        days.append(d.cpu().numpy())
        nids.append(n.cpu().numpy())
        echs.append(e.cpu().numpy())

    return {
        "y_true": np.concatenate(ys).astype(np.int64),
        "y_prob": np.concatenate(probs).astype(np.float32),
        "days": np.concatenate(days).astype(np.int64),
        "node_ids": np.concatenate(nids).astype(np.int64),
        "echelons": np.concatenate(echs).astype(np.int64),
    }


def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    target: str = "y_onset_next_7d",
    loss_type: str = "bce",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 35,
    patience: int = 8,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Train a neural model using train_loader and early-stop on val_loader PR-AUC.

    Never touches test data.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model.to(device)
    is_onset = (target == "y_onset_next_7d")

    pos_w = compute_train_pos_weight(train_loader, target)
    pos_w_t = torch.tensor([pos_w], dtype=torch.float32, device=device)

    if loss_type == "bce":
        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_w_t)
    elif loss_type == "focal":
        criterion = BinaryFocalLossWithLogits(gamma=2.0, pos_weight=pos_w_t)
    else:
        raise ValueError(f"Unknown loss_type '{loss_type}'. Must be 'bce' or 'focal'.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_pr_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_weight)
            y = batch.y_onset if is_onset else batch.y_disrupt
            if is_onset:
                mask = batch.mask_onset
                logits = logits[mask]
                y = y[mask]

            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        train_loss = total_loss / max(n_batches, 1)

        # Validation evaluation
        val_out = predict_loader(model, val_loader, target=target, device=device)
        val_y, val_p = val_out["y_true"], val_out["y_prob"]
        val_pr_auc = (
            float(average_precision_score(val_y, val_p))
            if len(np.unique(val_y)) > 1
            else 0.0
        )

        # Compute val loss for logging
        with torch.no_grad():
            val_loss_sum = 0.0
            val_nb = 0
            for batch in val_loader:
                batch = batch.to(device)
                logits = model(batch.x, batch.edge_index, batch.edge_weight)
                y = batch.y_onset if is_onset else batch.y_disrupt
                if is_onset:
                    mask = batch.mask_onset
                    logits = logits[mask]
                    y = y[mask]
                val_loss_sum += float(criterion(logits, y).item())
                val_nb += 1
            val_loss = val_loss_sum / max(val_nb, 1)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_pr_auc": val_pr_auc,
        })

        if val_pr_auc > best_val_pr_auc + 1e-5:
            best_val_pr_auc = val_pr_auc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    val_out = predict_loader(model, val_loader, target=target, device=device)
    opt_thr, opt_f1 = find_optimal_threshold(val_out["y_true"], val_out["y_prob"])

    return {
        "model": model,
        "history": history,
        "best_val_pr_auc": best_val_pr_auc,
        "optimal_threshold": opt_thr,
        "val_f1": opt_f1,
        "pos_weight": pos_w,
    }


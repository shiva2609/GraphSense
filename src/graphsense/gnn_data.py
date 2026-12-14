"""PyTorch Geometric snapshot data pipeline for GraphSense Week 4.

Constructs one graph snapshot per day t using strictly causal node_only features
(64 features: static + dynamic + causal lags/rolling/diff7 + missingness),
standardised using TRAIN split statistics only.

Guarantees:
  - Zero future leakage (uses build_all_day_features(..., include_neighbours=False)).
  - Zero train/val/test scaler leakage (mean & std computed on train days only).
  - Separate dataset objects per split with access counters so tests can verify
    test data is never touched during training or hyperparameter tuning.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from graphsense.features import build_all_day_features


def prepare_edge_index_and_weight(
    data: Data,
    edge_mode: str = "normal",
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare edge_index [2, E] and edge_weight [E] for a given graph mode.

    Args:
        data: GraphSense PyG Data object.
        edge_mode:
          - 'normal': original supplier -> customer edges with dependency_weight.
          - 'shuffled': randomly permute edge sources across edges while keeping
            both in-degrees, out-degrees, and per-buyer dependency_weight sums=1.
          - 'reversed': reverse every edge direction (customer -> supplier).
        seed: Random seed used when edge_mode == 'shuffled'.
    """
    edge_index = data.edge_index.clone().long()
    edge_feats = data.meta.get("edge_features", [])
    dep_w_idx = edge_feats.index("dependency_weight") if "dependency_weight" in edge_feats else 2
    edge_weight = data.edge_attr[:, dep_w_idx].clone().float()

    if edge_mode == "normal":
        return edge_index, edge_weight
    elif edge_mode == "shuffled":
        rng = np.random.default_rng(seed)
        src = edge_index[0].cpu().numpy()
        perm_src = torch.from_numpy(rng.permutation(src)).long()
        return torch.stack([perm_src, edge_index[1]], dim=0), edge_weight
    elif edge_mode == "reversed":
        return torch.stack([edge_index[1], edge_index[0]], dim=0), edge_weight
    else:
        raise ValueError(f"Unknown edge_mode '{edge_mode}'. Must be 'normal', 'shuffled', or 'reversed'.")


class GraphSnapshotDataset(Dataset):
    """Dataset of daily PyG graph snapshots for a single temporal split.

    Tracks `access_count` on every `__getitem__` call so tests can assert that
    test split snapshots are never accessed during training or tuning.
    """

    def __init__(
        self,
        x_norm: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        y_onset: torch.Tensor,
        y_disrupt: torch.Tensor,
        disrupted_now: torch.Tensor,
        echelons: torch.Tensor,
        days: np.ndarray,
        split_name: str,
    ) -> None:
        super().__init__()
        self.x_norm = x_norm          # [T, N, F]
        self.edge_index = edge_index  # [2, E]
        self.edge_weight = edge_weight  # [E]
        self.y_onset = y_onset        # [T, N]
        self.y_disrupt = y_disrupt    # [T, N]
        self.disrupted_now = disrupted_now  # [T, N]
        self.echelons = echelons      # [N]
        self.days = np.asarray(days, dtype=np.int64)
        self.split_name = split_name
        self.n_nodes = x_norm.shape[1]
        self.n_features = x_norm.shape[2]
        self.access_count = 0

    def __len__(self) -> int:
        return len(self.days)

    def __getitem__(self, idx: int) -> Data:
        self.access_count += 1
        t = int(self.days[idx])
        return Data(
            x=self.x_norm[t],
            edge_index=self.edge_index,
            edge_weight=self.edge_weight,
            y_onset=self.y_onset[t].float(),
            y_disrupt=self.y_disrupt[t].float(),
            disrupted_now=self.disrupted_now[t],
            mask_onset=(self.disrupted_now[t] == 0),
            echelons=self.echelons,
            day=torch.tensor(t, dtype=torch.long),
            node_ids=torch.arange(self.n_nodes, dtype=torch.long),
        )


def build_gnn_datasets(
    data: Data,
    edge_mode: str = "normal",
    edge_shuffle_seed: int = 42,
) -> Dict[str, Any]:
    """Build standardised train/val/test GraphSnapshotDataset objects.

    Uses strictly causal `node_only` features (64 features), standardised using
    TRAIN split mean and std only.
    """
    all_feats, feature_names = build_all_day_features(data, include_neighbours=False)  # [T, N, 64]
    tr_days = data.day_indices["train"]
    va_days = data.day_indices["val"]
    te_days = data.day_indices["test"]

    # Fit scaler strictly on TRAIN days only
    tr_flat = all_feats[tr_days].reshape(-1, all_feats.shape[-1]).astype(np.float64)
    mean = tr_flat.mean(axis=0)
    std = tr_flat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    x_norm = ((all_feats.astype(np.float64) - mean) / std).astype(np.float32)
    x_norm_t = torch.from_numpy(x_norm)

    edge_index, edge_weight = prepare_edge_index_and_weight(
        data, edge_mode=edge_mode, seed=edge_shuffle_seed
    )

    y_onset = data.y_onset.cpu()
    y_disrupt = data.y_disrupt.cpu()
    disrupted_now = data.disrupted_now.cpu()
    echelons = torch.argmax(data.x[:, :5], dim=1).cpu().long()

    datasets = {}
    for split_name, days in [("train", tr_days), ("val", va_days), ("test", te_days)]:
        datasets[split_name] = GraphSnapshotDataset(
            x_norm=x_norm_t,
            edge_index=edge_index,
            edge_weight=edge_weight,
            y_onset=y_onset,
            y_disrupt=y_disrupt,
            disrupted_now=disrupted_now,
            echelons=echelons,
            days=days,
            split_name=split_name,
        )

    return {
        "train": datasets["train"],
        "val": datasets["val"],
        "test": datasets["test"],
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "scaler_mean": mean,
        "scaler_std": std,
        "edge_mode": edge_mode,
    }


def make_dataloaders(
    datasets: Dict[str, Any],
    batch_size: int = 32,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyG DataLoaders for train, val, and test splits."""
    train_loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=shuffle_train)
    val_loader = DataLoader(datasets["val"], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


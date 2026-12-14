"""Neural network and GNN models for GraphSense Week 4.

Models:
  - NodeMLP: node-level MLP baseline (no graph message passing).
  - SupplyChainGCN: GCN with weighted edges (dependency_weight), supporting:
      * direction='upstream'      (suppliers -> customer, matching physical flow)
      * direction='downstream'    (customers -> supplier)
      * direction='bidirectional' (separate weights per direction, H//2 each)
      * num_layers in {0, 1, 2, 3, 4}

Design choices:
  - Single-task models (one model per target: y_onset_next_7d or y_disrupt_next_7d),
    because y_onset is trained/evaluated strictly on currently healthy nodes
    (disrupted_now == 0, ~8.9% prevalence) whereas y_disrupt is trained on all
    valid node-days (~40% prevalence, mostly nowcasting).
  - NodeMLP and SupplyChainGCN share the exact same input projection and output
    head so that SupplyChainGCN with num_layers=0 is mathematically identical
    to NodeMLP with num_layers=0 (zero-hop check).
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

Direction = Literal["upstream", "downstream", "bidirectional"]


class NodeMLP(nn.Module):
    """Node-only MLP baseline with matched hidden size and depth."""

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = F.relu(self.input_proj(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        for layer in self.layers:
            h = h + F.dropout(F.relu(layer(h)), p=self.dropout, training=self.training)
        return self.head(h).squeeze(-1)


class SupplyChainGCN(nn.Module):
    """Graph Convolutional Network for directed weighted supply-chain graphs.

    Supports upstream-only (src -> dst), downstream-only (dst -> src),
    and bidirectional (separate convs for each direction).
    With num_layers=0, reduces to input_proj -> head (identical to NodeMLP(num_layers=0)).
    """

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        direction: Direction = "upstream",
    ) -> None:
        super().__init__()
        if direction not in ("upstream", "downstream", "bidirectional"):
            raise ValueError(f"Unknown direction '{direction}'")
        if direction == "bidirectional" and hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be even for bidirectional GCN.")

        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.direction = direction

        self.input_proj = nn.Linear(in_dim, hidden_dim)

        if direction in ("upstream", "downstream"):
            self.convs = nn.ModuleList([
                GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
                for _ in range(num_layers)
            ])
        else:
            half_dim = hidden_dim // 2
            self.convs_up = nn.ModuleList([
                GCNConv(hidden_dim, half_dim, add_self_loops=True, normalize=True)
                for _ in range(num_layers)
            ])
            self.convs_down = nn.ModuleList([
                GCNConv(hidden_dim, half_dim, add_self_loops=True, normalize=True)
                for _ in range(num_layers)
            ])

        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = F.relu(self.input_proj(x))
        h = F.dropout(h, p=self.dropout, training=self.training)

        if self.num_layers == 0:
            return self.head(h).squeeze(-1)

        if self.direction == "upstream":
            for conv in self.convs:
                h_msg = F.relu(conv(h, edge_index, edge_weight=edge_weight))
                h = h + F.dropout(h_msg, p=self.dropout, training=self.training)
        elif self.direction == "downstream":
            rev_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
            for conv in self.convs:
                h_msg = F.relu(conv(h, rev_index, edge_weight=edge_weight))
                h = h + F.dropout(h_msg, p=self.dropout, training=self.training)
        else:
            rev_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
            for conv_up, conv_down in zip(self.convs_up, self.convs_down):
                h_up = conv_up(h, edge_index, edge_weight=edge_weight)
                h_dn = conv_down(h, rev_index, edge_weight=edge_weight)
                h_msg = F.relu(torch.cat([h_up, h_dn], dim=-1))
                h = h + F.dropout(h_msg, p=self.dropout, training=self.training)

        return self.head(h).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


from graphsense.models_w5 import SupplyChainGATv2, TemporalGATv2  # noqa: E402,F401


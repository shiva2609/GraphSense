"""GATv2 and Temporal GAT models for GraphSense Week 5.

Models added (Week 5):
  - SupplyChainGATv2: GATv2 with multi-head attention and full edge features
      (edge_dim = 8: distance_norm, lead_time_norm, dependency_weight,
       is_single_source, mode_road, mode_rail, mode_sea, mode_air).
      Direction = upstream (matches Week 4 winner). Layers L in {1, 2, 3, 4}.
      Returns per-layer, per-head attention weights for faithfulness eval.

  - TemporalGATv2: Causal GRU over the last K days of GATv2 node embeddings
      (K in {7, 14}). GAT encoder per snapshot day <= t, GRU aggregates the
      sequence, output head on GRU hidden state. Strictly causal: only uses
      days <= t from the history window.

Design choices (unchanged from Week 4):
  - Single-task models (onset vs disrupt trained separately).
  - Same hidden size, dropout, lr, weight_decay hyperparameters as GCN for
    fair comparison. Heads=4 by default.
  - Parameter budget within ~10% of GCN where possible (adjust hidden_dim).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

# Edge feature dimension from data.py (8 features)
EDGE_DIM = 8  # distance_norm, lead_time_norm, dependency_weight, is_single_source, mode_*


class SupplyChainGATv2(nn.Module):
    """GATv2 with edge features for directed supply-chain graphs (upstream direction).

    Upstream direction: messages flow supplier -> customer (matching the direction
    of disruption propagation, which is what won in Week 4).

    Args:
        in_dim: Number of node input features (64 node_only features).
        hidden_dim: Hidden dimension per attention head.
        num_layers: Number of GATv2 message-passing layers (1-4).
        heads: Number of attention heads per layer.
        dropout: Dropout probability (applied to input and between layers).
        edge_dim: Edge feature dimension (8 by default).
        concat_heads: Whether to concatenate heads (True) or average (False).
    """

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dim: int = 32,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        edge_dim: int = EDGE_DIM,
        concat_heads: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.concat_heads = concat_heads

        # Input projection to hidden_dim (before GATv2 layers)
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        # Build GATv2Conv layers
        # Each layer: in_channels = hidden_dim (after first proj or after concat/avg)
        # out_channels = hidden_dim per head; if concat: output is hidden_dim * heads
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = hidden_dim if i == 0 else (hidden_dim * heads if concat_heads else hidden_dim)
            out_ch = hidden_dim
            self.convs.append(
                GATv2Conv(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    heads=heads,
                    dropout=dropout,
                    edge_dim=edge_dim,
                    concat=concat_heads,
                    add_self_loops=True,
                )
            )

        # Projection to common hidden_dim before output head
        final_dim = hidden_dim * heads if concat_heads else hidden_dim
        self.post_conv_proj = nn.Linear(final_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

        # Store attention weights from last forward pass (for explainability)
        self._attn_weights: List[torch.Tensor] = []  # list[L] of [E, heads] tensors
        self._attn_edge_index: Optional[torch.Tensor] = None  # [2, E'] (may include self-loops)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [N, in_dim].
            edge_index: Edge index [2, E] (supplier -> customer for upstream).
            edge_attr: Edge features [E, edge_dim] or None.
            return_attention: If True, store attention weights in self._attn_weights.

        Returns:
            Logits [N] (unsqueezed to match other models).
        """
        h = F.relu(self.input_proj(x))
        h = F.dropout(h, p=self.dropout, training=self.training)

        self._attn_weights = []

        for i, conv in enumerate(self.convs):
            if return_attention or not self.training:
                h_new, (attn_ei, attn_w) = conv(
                    h, edge_index, edge_attr=edge_attr, return_attention_weights=True
                )
                self._attn_weights.append(attn_w.detach())  # [E', heads]
                self._attn_edge_index = attn_ei.detach()
            else:
                h_new = conv(h, edge_index, edge_attr=edge_attr)

            h_new = F.relu(h_new)
            # Residual: project h to same dim as h_new for skip connection
            if h.shape[-1] == h_new.shape[-1]:
                h = h + F.dropout(h_new, p=self.dropout, training=self.training)
            else:
                h = F.dropout(h_new, p=self.dropout, training=self.training)

        h = F.relu(self.post_conv_proj(h))
        return self.head(h).squeeze(-1)

    def get_attention_weights(self) -> Tuple[Optional[torch.Tensor], List[torch.Tensor]]:
        """Return (edge_index, [attn_weights_layer_0, ...]) from last forward pass."""
        return self._attn_edge_index, self._attn_weights

    def attention_rollout(self) -> Optional[torch.Tensor]:
        """Compute attention rollout across layers (mean over heads, product over layers).

        Returns:
            Rolled-out attention weights [E'] or None if not computed yet.
        """
        if not self._attn_weights:
            return None
        # Mean over heads for each layer: [E'] each
        per_layer = [w.mean(dim=-1) for w in self._attn_weights]  # list of [E']
        rolled = per_layer[0]
        for layer_w in per_layer[1:]:
            rolled = rolled * layer_w  # element-wise product (approximate rollout)
        return rolled


class TemporalGATv2(nn.Module):
    """Causal Temporal GATv2: GATv2 encoder per day + GRU over history window.

    For each prediction at day t, uses node embeddings from days t-K+1..t
    (strictly causal). The GATv2 encoder is applied to each snapshot; the GRU
    aggregates the K-step sequence; the final hidden state is fed to the output head.

    This model is called with the full x_history [K, N, F] tensor at inference.
    During training, the data pipeline pre-stacks the history window.
    """

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dim: int = 32,
        num_gat_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        edge_dim: int = EDGE_DIM,
        gru_hidden: int = 64,
        window_k: int = 7,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_gat_layers = num_gat_layers
        self.heads = heads
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.gru_hidden = gru_hidden
        self.window_k = window_k

        # Shared GAT encoder (same weights applied across all K days)
        self.gat_encoder = SupplyChainGATv2(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gat_layers,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_dim,
            concat_heads=True,
        )
        # Embedding dim out of GAT encoder (before post_conv_proj)
        gat_embed_dim = hidden_dim  # after post_conv_proj in SupplyChainGATv2

        # GRU: input is gat_embed_dim, hidden is gru_hidden
        self.gru = nn.GRU(
            input_size=gat_embed_dim,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,  # [N, K, gat_embed_dim]
        )
        self.head = nn.Linear(gru_hidden, 1)

    def encode_snapshot(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Encode a single snapshot to node embeddings [N, hidden_dim].

        Uses the GAT encoder but extracts the penultimate embedding (before head).
        """
        h = F.relu(self.gat_encoder.input_proj(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        for conv in self.gat_encoder.convs:
            h_new = conv(h, edge_index, edge_attr=edge_attr)
            h_new = F.relu(h_new)
            if h.shape[-1] == h_new.shape[-1]:
                h = h + F.dropout(h_new, p=self.dropout, training=self.training)
            else:
                h = F.dropout(h_new, p=self.dropout, training=self.training)
        h = F.relu(self.gat_encoder.post_conv_proj(h))  # [N, hidden_dim]
        return h

    def forward(
        self,
        x_history: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass over a history window (vectorized across K timesteps).

        Args:
            x_history: Node feature history [N, K, in_dim] (days t-K+1..t),
                or [B*N, K, in_dim] when batched by PyG DataLoader.
            edge_index: Edge index [2, E] (or [2, B*E] when batched).
            edge_attr: Edge features [E, edge_dim] (or [B*E, edge_dim]) or None.

        Returns:
            Logits [N] (or [B*N]).
        """
        total_N, K, F_in = x_history.shape

        # Flatten K snapshots into a single super-batch of K * total_N nodes
        x_flat = x_history.transpose(0, 1).reshape(K * total_N, F_in)
        offsets = (torch.arange(K, device=edge_index.device) * total_N).view(K, 1, 1)
        ei_k = (edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, K * edge_index.shape[1])
        ea_k = edge_attr.repeat(K, 1) if edge_attr is not None else None

        emb_flat = self.encode_snapshot(x_flat, ei_k, ea_k)  # [K * total_N, hidden_dim]
        embeddings_stack = emb_flat.view(K, total_N, -1).transpose(0, 1)  # [total_N, K, hidden_dim]

        # GRU over time dimension
        _, h_n = self.gru(embeddings_stack)  # h_n: [1, total_N, gru_hidden]
        h_final = h_n.squeeze(0)  # [total_N, gru_hidden]

        return self.head(h_final).squeeze(-1)  # [total_N]

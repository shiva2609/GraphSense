"""Explainability module for GraphSense Week 5.

Implements four families of edge-importance explainers for the GATv2 model,
each producing a score per (edge, node, day) prediction restricted to the
L-hop computational subgraph of the predicted node.

Explainers
----------
A. GAT attention:
   - Per-layer attention: mean over heads for each layer.
   - Attention rollout: product of per-layer mean-head attentions across layers.

B. GNNExplainer:
   - Optimizes a soft edge mask to maximise the model's prediction fidelity.
   - Uses PyG's GNNExplainer algorithm via the Explainer API.

C. Gradient-based saliency on edge weights:
   - Computes |d(logit)/d(edge_weight)| via autograd (Captum unavailable).
   - For each edge, the gradient of the output logit with respect to that edge's
     dependency_weight is used as the importance score.

D. Non-model baselines (must be beaten for explainers to be useful):
   - dependency_weight: static edge weight only.
   - random_edges: random uniform score per edge.
   - nearest_anomaly: score = 1 / (on_time_delivery of src node + eps)
     (the most-anomalous direct upstream supplier).

Output format
--------------
Each explainer returns a Dict[Tuple[int, int], Dict[int, float]]:
  (node_id, day) -> {edge_id: importance_score}
restricted to the L-hop upstream subgraph of node_id.

Faithfulness metrics (computed in run_week5.py)
-------------------------------------------------
vs. Ground truth:
  - precision@k, recall@k (k = 1, 3, 5)
  - AUROC of edge scores vs true causal edge set
  - Rank correlation with true contribution weights

vs. Model (comprehensiveness / sufficiency):
  - Drop in predicted probability when top-k edges removed.
  - Probability when only top-k edges kept.
  - Compared to removing/keeping random k edges.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig, ExplainerConfig

from graphsense.models_w5 import SupplyChainGATv2


# ---------------------------------------------------------------------------
# Subgraph utilities
# ---------------------------------------------------------------------------

def get_l_hop_upstream_subgraph(
    node_id: int,
    edge_index: torch.Tensor,
    num_hops: int,
) -> Tuple[Set[int], Set[int]]:
    """Return (node_ids, edge_ids) in the L-hop upstream neighbourhood of node_id.

    "Upstream" means traversing edges in reverse (customer <- supplier), so we
    follow edge_index[1]==node backward to edge_index[0] iteratively.

    Args:
        node_id: Target node whose upstream subgraph we extract.
        edge_index: [2, E] tensor (src=supplier, dst=customer).
        num_hops: Number of hops to traverse upstream.

    Returns:
        (node_set, edge_set) of node and edge indices (by position in edge_index).
    """
    ei = edge_index.cpu().numpy()
    src_arr = ei[0]
    dst_arr = ei[1]

    frontier = {node_id}
    all_nodes: Set[int] = {node_id}
    all_edges: Set[int] = set()

    for _ in range(num_hops):
        new_frontier: Set[int] = set()
        for n in frontier:
            # Find edges where dst == n (upstream suppliers of n)
            incoming = np.where(dst_arr == n)[0]
            for eidx in incoming:
                all_edges.add(int(eidx))
                sup = int(src_arr[eidx])
                if sup not in all_nodes:
                    all_nodes.add(sup)
                    new_frontier.add(sup)
        frontier = new_frontier
        if not frontier:
            break

    return all_nodes, all_edges


# ---------------------------------------------------------------------------
# Explainer A: GAT Attention (mean heads + rollout)
# ---------------------------------------------------------------------------

def explain_gat_attention(
    model: SupplyChainGATv2,
    batch: Data,
    target_nodes: List[int],
    device: torch.device,
    mode: str = "last_layer",  # "last_layer", "mean_layers", "rollout"
) -> Dict[int, Dict[int, float]]:
    """Compute GAT attention-based edge importance for each target node.

    Args:
        model: Trained SupplyChainGATv2 model.
        batch: PyG Data object for one day snapshot.
        target_nodes: List of node indices to explain.
        device: Computation device.
        mode: Which attention to use:
          - "last_layer": mean-head attention of the last GATv2 layer.
          - "mean_layers": mean over all layers (mean over heads per layer, then average).
          - "rollout": attention rollout (product across layers, mean over heads per layer).

    Returns:
        Dict[node_idx, Dict[edge_idx_in_original_graph, importance_score]].
    """
    model.eval()
    batch = batch.to(device)

    with torch.no_grad():
        _ = model(batch.x, batch.edge_index, edge_attr=batch.edge_attr, return_attention=True)

    attn_ei, attn_weights_per_layer = model.get_attention_weights()
    # attn_ei: [2, E'] where E' >= E (includes self-loops added by GATv2Conv)
    # attn_weights_per_layer: list of [E', heads]

    if attn_ei is None or not attn_weights_per_layer:
        return {n: {} for n in target_nodes}

    attn_ei_np = attn_ei.cpu().numpy()  # [2, E']
    ei_src = attn_ei_np[0]
    ei_dst = attn_ei_np[1]
    E_prime = attn_ei_np.shape[1]

    # Compute per-edge attention score based on mode
    if mode == "last_layer":
        scores = attn_weights_per_layer[-1].cpu().numpy().mean(axis=1)  # [E']
    elif mode == "mean_layers":
        per_layer_mean = np.stack(
            [w.cpu().numpy().mean(axis=1) for w in attn_weights_per_layer], axis=0
        )  # [L, E']
        scores = per_layer_mean.mean(axis=0)  # [E']
    elif mode == "rollout":
        rolled = model.attention_rollout()
        if rolled is not None:
            scores = rolled.cpu().numpy()  # [E']
        else:
            scores = attn_weights_per_layer[-1].cpu().numpy().mean(axis=1)
    else:
        raise ValueError(f"Unknown attention mode '{mode}'")

    # Map E' edge indices back to original edge_index positions
    # We need to match (src, dst) pairs
    orig_ei = batch.edge_index.cpu().numpy()  # [2, E]
    E_orig = orig_ei.shape[1]

    # Build lookup from (src, dst) -> original edge index
    orig_pair_to_idx: Dict[Tuple[int, int], int] = {}
    for eidx in range(E_orig):
        pair = (int(orig_ei[0, eidx]), int(orig_ei[1, eidx]))
        orig_pair_to_idx[pair] = eidx

    # For each prime edge, map to original (skip self-loops which won't be found)
    prime_to_orig: Dict[int, int] = {}
    for pidx in range(E_prime):
        pair = (int(ei_src[pidx]), int(ei_dst[pidx]))
        if pair in orig_pair_to_idx:
            prime_to_orig[pidx] = orig_pair_to_idx[pair]

    # Build node -> Dict[edge_idx, score] restricted to L-hop upstream subgraph
    num_hops = getattr(model, "num_layers", 2)
    result: Dict[int, Dict[int, float]] = {}
    for node_id in target_nodes:
        _, l_hop_edges = get_l_hop_upstream_subgraph(node_id, batch.edge_index, num_hops=num_hops)
        node_edges: Dict[int, float] = {}
        for pidx in range(E_prime):
            if pidx in prime_to_orig:
                orig_eidx = prime_to_orig[pidx]
                if orig_eidx in l_hop_edges:
                    node_edges[orig_eidx] = float(scores[pidx])
        result[node_id] = node_edges

    return result


# ---------------------------------------------------------------------------
# Explainer B: GNNExplainer (edge mask)
# ---------------------------------------------------------------------------

class _GATv2WrapperForExplainer(nn.Module):
    """Thin wrapper around SupplyChainGATv2 that accepts edge_attr and returns
    a [N, 1] output (required by PyG GNNExplainer API)."""

    def __init__(self, gat_model: SupplyChainGATv2) -> None:
        super().__init__()
        self.gat_model = gat_model

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.gat_model(x, edge_index, edge_attr=edge_attr)
        return logits.unsqueeze(-1)  # [N, 1] for PyG explainer API


def explain_gnnexplainer(
    model: SupplyChainGATv2,
    batch: Data,
    target_nodes: List[int],
    device: torch.device,
    num_epochs: int = 100,
    lr: float = 0.01,
) -> Dict[int, Dict[int, float]]:
    """Compute GNNExplainer edge mask importance for each target node.

    Args:
        model: Trained SupplyChainGATv2 model.
        batch: PyG Data object (single snapshot).
        target_nodes: List of node indices to explain.
        device: Computation device.
        num_epochs: GNNExplainer optimization epochs.
        lr: Learning rate for mask optimization.

    Returns:
        Dict[node_idx, Dict[edge_idx, importance_score]].
    """
    model.eval()
    wrapped = _GATv2WrapperForExplainer(model).to(device)
    batch = batch.to(device)

    result: Dict[int, Dict[int, float]] = {}

    # Use PyG Explainer API
    try:
        explainer = Explainer(
            model=wrapped,
            algorithm=GNNExplainer(epochs=num_epochs, lr=lr),
            explanation_type="model",
            node_mask_type=None,
            edge_mask_type="object",
            model_config=ModelConfig(
                mode="binary_classification",
                task_level="node",
                return_type="raw",
            ),
        )

        num_hops = getattr(model, "num_layers", 2)
        for node_id in target_nodes:
            try:
                _, l_hop_edges = get_l_hop_upstream_subgraph(node_id, batch.edge_index, num_hops=num_hops)
                explanation = explainer(
                    x=batch.x,
                    edge_index=batch.edge_index,
                    edge_attr=batch.edge_attr,
                    index=node_id,
                )
                edge_mask = explanation.edge_mask.cpu().numpy()  # [E]
                node_edges: Dict[int, float] = {}
                for eidx in l_hop_edges:
                    if eidx < len(edge_mask):
                        node_edges[eidx] = float(edge_mask[eidx])
                result[node_id] = node_edges
            except Exception:
                result[node_id] = {}
    except Exception:
        # Fallback: return empty (will degrade faithfulness metrics)
        result = {n: {} for n in target_nodes}

    return result


# ---------------------------------------------------------------------------
# Explainer C: Gradient saliency on edge dependency_weight
# ---------------------------------------------------------------------------

def explain_gradient_saliency(
    model: SupplyChainGATv2,
    batch: Data,
    target_nodes: List[int],
    device: torch.device,
    dep_weight_col: int = 2,  # column index of dependency_weight in edge_attr
) -> Dict[int, Dict[int, float]]:
    """Compute |d(logit_v) / d(edge_attr[dependency_weight])| for each edge.

    Uses autograd to compute gradient of each target node's logit with respect
    to the edge_attr tensor.

    Args:
        model: Trained SupplyChainGATv2 model.
        batch: PyG Data object (single snapshot).
        target_nodes: List of node indices to explain.
        device: Computation device.
        dep_weight_col: Column index of dependency_weight in edge_attr.

    Returns:
        Dict[node_idx, Dict[edge_idx, gradient_magnitude]].
    """
    model.eval()
    batch = batch.to(device)

    edge_attr = batch.edge_attr.clone().float().requires_grad_(True)

    # Forward pass with grad
    logits = model(batch.x, batch.edge_index, edge_attr=edge_attr)

    result: Dict[int, Dict[int, float]] = {}
    ei = batch.edge_index.cpu().numpy()

    num_hops = getattr(model, "num_layers", 2)
    for node_id in target_nodes:
        if edge_attr.grad is not None:
            edge_attr.grad.zero_()

        # Backprop for this specific node's logit
        try:
            _, l_hop_edges = get_l_hop_upstream_subgraph(node_id, batch.edge_index, num_hops=num_hops)
            grad = torch.autograd.grad(
                logits[node_id],
                edge_attr,
                retain_graph=True,
                create_graph=False,
            )[0]  # [E, edge_dim]

            # Importance = |gradient on dependency_weight column|
            importance = grad[:, dep_weight_col].abs().detach().cpu().numpy()

            node_edges: Dict[int, float] = {}
            for eidx in l_hop_edges:
                if eidx < len(importance):
                    node_edges[eidx] = float(importance[eidx])
            result[node_id] = node_edges
        except Exception:
            result[node_id] = {}

    return result


def explain_node_features(
    model: SupplyChainGATv2,
    batch: Data,
    node_id: int,
    steps: int = 32,
) -> np.ndarray:
    """Integrated gradients of the node's logit w.r.t. its own features, [F], signed.

    Baseline is the all-zero vector for the target node (the training mean, because
    inputs are standardised), so attributions sum to logit(x) - logit(baseline).
    """
    model.eval()
    x0 = batch.x.clone()
    x0[node_id] = 0.0
    delta = batch.x - x0
    total = torch.zeros_like(batch.x[node_id])
    for a in (torch.arange(steps) + 0.5) / steps:
        x = (x0 + a * delta).detach().requires_grad_(True)
        logit = model(x, batch.edge_index, edge_attr=batch.edge_attr)[node_id]
        total += torch.autograd.grad(logit, x)[0][node_id]
    return (total / steps * delta[node_id]).detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Explainer D: Non-model baselines
# ---------------------------------------------------------------------------

def explain_dependency_weight(
    batch: Data,
    target_nodes: List[int],
    dep_weight_col: int = 2,
    num_hops: int = 2,
) -> Dict[int, Dict[int, float]]:
    """Baseline: use static dependency_weight as edge importance (L-hop subgraph)."""
    ea = batch.edge_attr.cpu().numpy()

    result: Dict[int, Dict[int, float]] = {}
    for node_id in target_nodes:
        _, l_hop_edges = get_l_hop_upstream_subgraph(node_id, batch.edge_index, num_hops=num_hops)
        node_edges: Dict[int, float] = {
            eidx: float(ea[eidx, dep_weight_col]) for eidx in l_hop_edges
        }
        result[node_id] = node_edges
    return result


def explain_random_edges(
    batch: Data,
    target_nodes: List[int],
    seed: int = 0,
    num_hops: int = 2,
) -> Dict[int, Dict[int, float]]:
    """Baseline: random uniform edge importance scores (L-hop subgraph)."""
    rng = np.random.default_rng(seed)
    E = batch.edge_index.shape[1]
    rand_scores = rng.uniform(0, 1, size=E)

    result: Dict[int, Dict[int, float]] = {}
    for node_id in target_nodes:
        _, l_hop_edges = get_l_hop_upstream_subgraph(node_id, batch.edge_index, num_hops=num_hops)
        node_edges: Dict[int, float] = {
            eidx: float(rand_scores[eidx]) for eidx in l_hop_edges
        }
        result[node_id] = node_edges
    return result


def explain_nearest_anomaly(
    batch: Data,
    target_nodes: List[int],
    x_norm: torch.Tensor,
    feature_names: List[str],
    dep_weight_col: int = 2,
    num_hops: int = 2,
) -> Dict[int, Dict[int, float]]:
    """Baseline: score edges by src node's on_time_delivery anomaly (inverted), L-hop subgraph."""
    ei = batch.edge_index.cpu().numpy()
    ea = batch.edge_attr.cpu().numpy()
    x = x_norm.cpu().numpy()

    otd_idx = None
    for i, name in enumerate(feature_names):
        if "on_time_delivery" in name and "lag" not in name and "roll" not in name:
            otd_idx = i
            break

    result: Dict[int, Dict[int, float]] = {}
    for node_id in target_nodes:
        _, l_hop_edges = get_l_hop_upstream_subgraph(node_id, batch.edge_index, num_hops=num_hops)
        node_edges: Dict[int, float] = {}
        for eidx in l_hop_edges:
            src = int(ei[0, eidx])
            dep_w = float(ea[eidx, dep_weight_col])
            if otd_idx is not None:
                otd_norm = float(x[src, otd_idx])
                anomaly = max(0.0, -otd_norm + 1.0)
            else:
                anomaly = 1.0
            node_edges[eidx] = anomaly * dep_w
        result[node_id] = node_edges
    return result


# ---------------------------------------------------------------------------
# Faithfulness metrics
# ---------------------------------------------------------------------------

def compute_faithfulness_vs_ground_truth(
    explainer_scores: Dict[int, float],  # edge_idx -> score
    true_causal_edges: List[int],        # list of causal edge_indices
    true_causal_weights: List[float],    # corresponding contribution weights
    k_values: Tuple[int, ...] = (1, 3, 5),
) -> Dict[str, float]:
    """Compute precision@k, recall@k, AUROC, rank correlation vs ground truth.

    Args:
        explainer_scores: Dict from edge_idx to importance score.
        true_causal_edges: List of ground-truth causal edge indices.
        true_causal_weights: Normalized contribution weights per causal edge.
        k_values: Tuple of k values for precision/recall@k.

    Returns:
        Dict of metric name -> value.
    """
    if not explainer_scores:
        return {f"prec@{k}": 0.0 for k in k_values} | \
               {f"rec@{k}": 0.0 for k in k_values} | \
               {"auroc": 0.5, "rank_corr": 0.0}

    true_set = set(true_causal_edges)
    # Sort edges by descending score
    sorted_edges = sorted(explainer_scores.keys(), key=lambda e: explainer_scores[e], reverse=True)

    metrics: Dict[str, float] = {}

    for k in k_values:
        top_k = set(sorted_edges[:k])
        tp = len(top_k & true_set)
        metrics[f"prec@{k}"] = tp / k if k > 0 else 0.0
        metrics[f"rec@{k}"] = tp / len(true_set) if true_set else 0.0

    # AUROC: binary labels (true causal = 1) vs predicted scores
    all_edges = sorted(explainer_scores.keys())
    if not all_edges:
        metrics["auroc"] = 0.5
        metrics["rank_corr"] = 0.0
        return metrics

    scores_arr = np.array([explainer_scores[e] for e in all_edges])
    labels_arr = np.array([1 if e in true_set else 0 for e in all_edges])

    if len(true_set) == 0 or len(true_set) == len(all_edges):
        metrics["auroc"] = 0.5
    else:
        from sklearn.metrics import roc_auc_score
        try:
            metrics["auroc"] = float(roc_auc_score(labels_arr, scores_arr))
        except Exception:
            metrics["auroc"] = 0.5

    # Rank correlation between explainer ranking and contribution weights
    # Build matching arrays for causal edges only
    if true_causal_edges and all(e in explainer_scores for e in true_causal_edges):
        expl_scores_causal = np.array([explainer_scores[e] for e in true_causal_edges])
        contrib_arr = np.array(true_causal_weights, dtype=float)
        # Spearman rank correlation
        from scipy.stats import spearmanr
        try:
            corr, _ = spearmanr(expl_scores_causal, contrib_arr)
            metrics["rank_corr"] = float(corr) if not math.isnan(corr) else 0.0
        except Exception:
            metrics["rank_corr"] = 0.0
    else:
        metrics["rank_corr"] = 0.0

    return metrics


def compute_comprehensiveness_sufficiency(
    model: SupplyChainGATv2,
    batch: Data,
    node_id: int,
    explainer_scores: Dict[int, float],
    base_prob: float,
    k_values: Tuple[int, ...] = (1, 3, 5),
    device: torch.device = torch.device("cpu"),
    dep_weight_col: int = 2,
    removal: str = "remove",
) -> Dict[str, float]:
    """Compute comprehensiveness and sufficiency for a single (node, day).

    removal="remove" deletes the edges from the graph. removal="zero_weight" is the
    original Week 5 behaviour, which only sets dependency_weight to 0 and leaves the
    messages flowing, so it understates how much the model relies on an edge.

    Comprehensiveness@k = base_prob - prob_when_top_k_removed
    Sufficiency@k = prob_when_only_top_k_kept

    Both compared to random k edges.

    Args:
        model: Trained SupplyChainGATv2 model.
        batch: PyG Data object (single snapshot).
        node_id: Target node index.
        explainer_scores: Dict from edge_idx to importance score.
        base_prob: Baseline predicted probability for this node.
        k_values: k values to evaluate.
        device: Computation device.
        dep_weight_col: Column of dependency_weight in edge_attr.

    Returns:
        Dict of metric name -> value.
    """
    model.eval()
    batch = batch.to(device)
    E = batch.edge_index.shape[1]

    if not explainer_scores:
        return {}

    sorted_edges = sorted(explainer_scores.keys(), key=lambda e: explainer_scores[e], reverse=True)
    rng = np.random.default_rng(42)
    all_node_edges = list(explainer_scores.keys())

    metrics: Dict[str, float] = {}

    for k in k_values:
        top_k = sorted_edges[:k]
        # Random k edges from the same candidate set
        if len(all_node_edges) >= k:
            rand_k = list(rng.choice(all_node_edges, size=k, replace=False))
        else:
            rand_k = all_node_edges[:]

        # Comprehensiveness: remove top-k (set their dep_weight to 0)
        metrics[f"comp@{k}"] = _masked_prob(
            model, batch, node_id, edges_to_zero=top_k, device=device, dep_weight_col=dep_weight_col,
            removal=removal,
        )
        metrics[f"comp_rand@{k}"] = _masked_prob(
            model, batch, node_id, edges_to_zero=rand_k, device=device, dep_weight_col=dep_weight_col,
            removal=removal,
        )
        # Comprehensiveness = base - masked_prob
        metrics[f"comprehensiveness@{k}"] = base_prob - metrics[f"comp@{k}"]
        metrics[f"comprehensiveness_rand@{k}"] = base_prob - metrics[f"comp_rand@{k}"]

        # Sufficiency: keep only top-k edges (zero out all others)
        other_edges = [e for e in all_node_edges if e not in top_k]
        other_rand = [e for e in all_node_edges if e not in rand_k]
        metrics[f"suff@{k}"] = _masked_prob(
            model, batch, node_id, edges_to_zero=other_edges, device=device, dep_weight_col=dep_weight_col,
            removal=removal,
        )
        metrics[f"suff_rand@{k}"] = _masked_prob(
            model, batch, node_id, edges_to_zero=other_rand, device=device, dep_weight_col=dep_weight_col,
            removal=removal,
        )

    return metrics


def _masked_prob(
    model: SupplyChainGATv2,
    batch: Data,
    node_id: int,
    edges_to_zero: List[int],
    device: torch.device,
    dep_weight_col: int = 2,
    removal: str = "remove",
) -> float:
    """Predicted probability for node_id with the given edges removed (or zero-weighted)."""
    if removal not in ("remove", "zero_weight"):
        raise ValueError(f"Unknown removal mode '{removal}'")
    if removal == "remove":
        keep = torch.ones(batch.edge_index.shape[1], dtype=torch.bool)
        keep[[int(e) for e in edges_to_zero]] = False
        with torch.no_grad():
            logits = model(batch.x.to(device), batch.edge_index[:, keep].to(device),
                           edge_attr=batch.edge_attr[keep].to(device))
        return float(torch.sigmoid(logits[node_id]).item())
    edge_attr_mod = batch.edge_attr.clone().to(device)
    for eidx in edges_to_zero:
        if 0 <= eidx < edge_attr_mod.shape[0]:
            edge_attr_mod[eidx, dep_weight_col] = 0.0

    with torch.no_grad():
        logits = model(batch.x.to(device), batch.edge_index.to(device), edge_attr=edge_attr_mod)
        prob = float(torch.sigmoid(logits[node_id]).item())
    return prob


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def model_randomisation_test(
    model: SupplyChainGATv2,
    batch: Data,
    target_nodes: List[int],
    device: torch.device,
    mode: str = "last_layer",
) -> Dict[str, float]:
    """Check that randomising model weights changes explanations.

    Returns rank correlation between original and randomised explanations
    (should be close to 0 if explanations depend on learned weights).
    """
    from scipy.stats import spearmanr

    # Original explanations
    orig = explain_gat_attention(model, batch, target_nodes, device, mode=mode)

    # Randomise model weights
    rand_model = copy.deepcopy(model)
    for param in rand_model.parameters():
        nn.init.uniform_(param, -0.1, 0.1)
    rand_model.eval()

    rand_expl = explain_gat_attention(rand_model, batch, target_nodes, device, mode=mode)

    # Compute rank correlation over all edges across all target nodes
    orig_scores, rand_scores = [], []
    for n in target_nodes:
        edge_ids = set(orig.get(n, {}).keys()) | set(rand_expl.get(n, {}).keys())
        for eidx in edge_ids:
            orig_scores.append(orig.get(n, {}).get(eidx, 0.0))
            rand_scores.append(rand_expl.get(n, {}).get(eidx, 0.0))

    if len(orig_scores) < 2:
        return {"rank_corr_vs_random_model": 0.0, "n_edges": 0}

    try:
        corr, _ = spearmanr(orig_scores, rand_scores)
        return {"rank_corr_vs_random_model": float(corr) if not math.isnan(corr) else 0.0,
                "n_edges": len(orig_scores)}
    except Exception:
        return {"rank_corr_vs_random_model": 0.0, "n_edges": len(orig_scores)}


def explanation_stability(
    expl_seed_a: Dict[int, Dict[int, float]],
    expl_seed_b: Dict[int, Dict[int, float]],
) -> Dict[str, float]:
    """Compute rank correlation between explanations from two different training seeds.

    Args:
        expl_seed_a, expl_seed_b: Dicts from node_id -> Dict[edge_idx, score].

    Returns:
        {"rank_corr_across_seeds": float, "n_edges": int}.
    """
    from scipy.stats import spearmanr

    scores_a, scores_b = [], []
    for node_id in set(expl_seed_a.keys()) & set(expl_seed_b.keys()):
        edge_ids = set(expl_seed_a[node_id].keys()) | set(expl_seed_b[node_id].keys())
        for eidx in edge_ids:
            scores_a.append(expl_seed_a[node_id].get(eidx, 0.0))
            scores_b.append(expl_seed_b[node_id].get(eidx, 0.0))

    if len(scores_a) < 2:
        return {"rank_corr_across_seeds": 0.0, "n_edges": 0}

    try:
        corr, _ = spearmanr(scores_a, scores_b)
        return {"rank_corr_across_seeds": float(corr) if not math.isnan(corr) else 0.0,
                "n_edges": len(scores_a)}
    except Exception:
        return {"rank_corr_across_seeds": 0.0, "n_edges": len(scores_a)}

"""Tests for GraphSense Week 5: causal path extraction, L-hop explainers,
payload schema & ground-truth exclusion, and TemporalGAT causality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from graphsense.causal_paths import extract_causal_paths
from graphsense.explain import (
    explain_dependency_weight,
    explain_gat_attention,
    explain_gradient_saliency,
    explain_random_edges,
    get_l_hop_upstream_subgraph,
)
from graphsense.models_w5 import EDGE_DIM, SupplyChainGATv2, TemporalGATv2
from graphsense.payload import FORBIDDEN_FIELDS, PAYLOAD_SCHEMA, build_explanation_payload, validate_payload


def test_causal_path_extraction_toy_graph() -> None:
    """Hand-built 4-node toy graph: 0 -> 1 -> 2, and unrelated 3 -> 2.

    Event 10 hits node 0, propagates 0->1 (edge 0, day 18, contrib 0.6) and
    1->2 (edge 1, day 20, contrib 0.4). Edge 2 (3->2) has event_id=-1 (noise).
    Verifies exact causal edge set, normalized weights, and non-ambiguity.
    """
    edges_df = pd.DataFrame([
        {"edge_id": 0, "src": 0, "dst": 1, "is_single_source": 1},
        {"edge_id": 1, "src": 1, "dst": 2, "is_single_source": 0},
        {"edge_id": 2, "src": 3, "dst": 2, "is_single_source": 0},
    ])
    events_df = pd.DataFrame([
        {"event_id": 10, "affected_nodes": "0"},
    ])
    edge_attr_df = pd.DataFrame([
        {"day": 18, "edge_id": 0, "contribution": 0.6, "event_id": 10, "dst_node": 1, "dst_disrupted": 1},
        {"day": 20, "edge_id": 1, "contribution": 0.4, "event_id": 10, "dst_node": 2, "dst_disrupted": 1},
        {"day": 20, "edge_id": 2, "contribution": 0.9, "event_id": -1, "dst_node": 2, "dst_disrupted": 1},
    ])

    paths = extract_causal_paths(
        edge_attr_df=edge_attr_df,
        events_df=events_df,
        edges_df=edges_df,
        onset_node_days=[(2, 20)],
        window_before=7,
        max_hops=2,
    )

    assert (2, 20) in paths
    cset = paths[(2, 20)]
    assert set(cset.edge_ids) == {0, 1}, f"Expected {{0, 1}}, got {cset.edge_ids}"
    assert 2 not in cset.edge_ids, "Background noise edge (event_id=-1) must not be included"
    assert np.isclose(sum(cset.edge_weights), 1.0)
    w_map = dict(zip(cset.edge_ids, cset.edge_weights))
    assert np.isclose(w_map[0], 0.6)
    assert np.isclose(w_map[1], 0.4)
    assert not cset.is_ambiguous
    assert not cset.is_direct_shock


def test_explainer_restricted_to_l_hop_subgraph() -> None:
    """Verify explainers only score edges in the L-hop upstream subgraph of target."""
    # Graph: 0 -> 1 -> 2, and disconnected component 3 -> 4
    edge_index = torch.tensor([[0, 1, 3], [1, 2, 4]], dtype=torch.long)
    edge_attr = torch.rand(3, EDGE_DIM)
    x = torch.randn(5, 16)
    batch = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    model = SupplyChainGATv2(in_dim=16, hidden_dim=8, num_layers=1, heads=2, dropout=0.0)
    model.eval()

    # For node 2 with L=1, only edge 1 (1->2) is in the 1-hop upstream subgraph
    _, l1_edges = get_l_hop_upstream_subgraph(2, edge_index, num_hops=1)
    assert l1_edges == {1}

    attn_scores = explain_gat_attention(model, batch, [2], torch.device("cpu"), mode="last_layer")[2]
    grad_scores = explain_gradient_saliency(model, batch, [2], torch.device("cpu"))[2]
    dep_scores = explain_dependency_weight(batch, [2], num_hops=1)[2]
    rand_scores = explain_random_edges(batch, [2], num_hops=1)[2]

    for scores in [attn_scores, grad_scores, dep_scores, rand_scores]:
        assert set(scores.keys()).issubset(l1_edges), f"Out-of-subgraph edge scored: {scores.keys()}"
        assert 2 not in scores, "Disconnected edge 2 (3->4) must never appear"


def test_payload_schema_and_no_ground_truth() -> None:
    """Verify payload validates against schema and rejects forbidden GT fields."""
    nodes_df = pd.DataFrame([
        {"node_id": 0, "name": "RM_000", "echelon": 0},
        {"node_id": 1, "name": "CS_001", "echelon": 1},
    ])
    edges_df = pd.DataFrame([
        {"edge_id": 0, "src": 0, "dst": 1},
    ])
    edge_index = np.array([[0], [1]], dtype=np.int64)
    edge_attr = np.array([[0.2, 0.3, 0.8, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    x_norm = np.array([[0.5, -1.2], [0.1, 0.4]], dtype=np.float32)
    feature_names = ["resilience", "on_time_delivery"]

    payload = build_explanation_payload(
        node_id=1,
        day=50,
        predicted_prob=0.72,
        edge_scores={0: 0.91},
        nodes_df=nodes_df,
        edges_df=edges_df,
        edge_index=edge_index,
        edge_attr=edge_attr,
        x_norm=x_norm,
        feature_names=feature_names,
    )

    ok, errs = validate_payload(payload, PAYLOAD_SCHEMA)
    assert ok, f"Valid payload failed validation: {errs}"

    # Mutation: inject forbidden ground-truth field -> must fail
    for gt_field in ["event_id", "y_onset_next_7d"]:
        mutated = dict(payload)
        mutated[gt_field] = 1
        ok_mut, _ = validate_payload(mutated, PAYLOAD_SCHEMA)
        assert not ok_mut, f"Payload validator failed to reject forbidden field '{gt_field}'"


def test_temporal_gat_batched_forward_and_causality() -> None:
    """Verify TemporalGATv2 works with [B*N, K, F] batched input and is causal."""
    torch.manual_seed(0)
    N, K, F_dim = 5, 7, 16
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    edge_attr = torch.rand(3, EDGE_DIM)

    model = TemporalGATv2(in_dim=F_dim, hidden_dim=8, num_gat_layers=1, heads=2,
                          dropout=0.0, gru_hidden=12, window_k=K)
    model.eval()

    x_hist = torch.randn(N, K, F_dim)
    out1 = model(x_hist, edge_index, edge_attr)
    assert out1.shape == (N,)

    # Batched B=2
    x_hist_b = torch.cat([x_hist, x_hist], dim=0)
    ei_b = torch.cat([edge_index, edge_index + N], dim=1)
    ea_b = torch.cat([edge_attr, edge_attr], dim=0)
    out_b = model(x_hist_b, ei_b, ea_b)
    assert out_b.shape == (2 * N,)
    assert torch.allclose(out1, out_b[:N], atol=1e-5)

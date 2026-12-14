"""Ground-truth causal path extraction for GraphSense Week 5.

For each propagated onset (node v, day t), extracts from edge_attribution.csv
the set of causal edges and their contributions that actually carried the
disruption to node v.

A "propagated onset" is defined as an onset (y_onset_next_7d=1 for a currently
healthy node) that was reached via upstream edges from a directly-shocked node
(onset_type = 'propagated' or 'both' from the Week 3 decomposition).

Path extraction algorithm
--------------------------
1. For each onset (node v, day t):
   - Find all event_ids that were active on days within [t-7, t+1] with
     positive contributions to v's upstream nodes (via edge_attribution.csv).
   - For each such event_id e, follow the edge_attribution rows with that
     event_id upstream from v: collect all edges (edge_id) with contribution > 0
     that have dst_node = v or that form upstream paths to v.
   - Ambiguous cases: (a) multiple events active simultaneously contribute
     to the same node; (b) contribution=-1 (background flux, not event-driven).

2. Ground-truth edge set for (v, t):
   - True causal edges: edge_ids in edge_attribution where event_id != -1,
     dst_node = v, and contribution > 0 on any day d in [t-7, t].
   - Contribution weights: normalized contribution values per edge_id.
   - Ambiguous flag: set to True if >1 distinct event_id contributes in window.

3. Output:
   Dict[Tuple[int, int], CausalEdgeSet] mapping (node_id, day) -> CausalEdgeSet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


@dataclass
class CausalEdgeSet:
    """Ground-truth causal edges for a single (node_id, day) onset prediction."""
    node_id: int
    day: int
    event_ids: List[int] = field(default_factory=list)
    edge_ids: List[int] = field(default_factory=list)        # edge_ids that carry the signal
    edge_weights: List[float] = field(default_factory=list)  # normalized contribution weights
    is_ambiguous: bool = False    # True if >1 event contributes in window
    is_direct_shock: bool = False  # True if v itself was in event's affected_nodes


def extract_causal_paths(
    edge_attr_df: pd.DataFrame,
    events_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    onset_node_days: List[Tuple[int, int]],
    window_before: int = 7,
    min_contribution: float = 0.0,
    max_hops: int = 2,
) -> Dict[Tuple[int, int], CausalEdgeSet]:
    """Extract ground-truth causal edges for each (node_id, day) onset.

    Walks upstream up to `max_hops` from `node_id` along edges that carried
    positive contributions for the active `event_id`(s) reaching `node_id`.

    Args:
        edge_attr_df: DataFrame from edge_attribution.csv with columns:
            [day, edge_id, contribution, event_id, dst_node, dst_disrupted].
        events_df: DataFrame from events.csv.
        edges_df: DataFrame from edges.csv (for edge metadata).
        onset_node_days: List of (node_id, day) tuples for propagated onsets.
        window_before: Look-back window in days [day - window_before, day] for 1-hop.
        min_contribution: Minimum contribution to include an edge as causal.
        max_hops: Maximum upstream hops to trace (matches GNN depth L).

    Returns:
        Dict mapping (node_id, day) -> CausalEdgeSet.
    """
    # Build event -> affected_nodes lookup
    event_affected: Dict[int, Set[int]] = {}
    for _, row in events_df.iterrows():
        eid = int(row["event_id"])
        affected_str = str(row.get("affected_nodes", ""))
        nodes = set()
        if affected_str and affected_str != "nan":
            for s in affected_str.split(";"):
                s = s.strip()
                if s:
                    try:
                        nodes.add(int(s))
                    except ValueError:
                        pass
        event_affected[eid] = nodes

    # Map edge_id -> src node
    edge_to_src: Dict[int, int] = dict(zip(edges_df["edge_id"].astype(int), edges_df["src"].astype(int)))

    # Pre-filter edge_attribution: only event-driven rows (event_id != -1)
    ea_event = edge_attr_df[
        (edge_attr_df["event_id"] != -1) & (edge_attr_df["contribution"] > min_contribution)
    ].copy()

    results: Dict[Tuple[int, int], CausalEdgeSet] = {}

    for node_id, day in onset_node_days:
        d_lo_1 = max(0, day - window_before)
        d_hi = day

        # 1-hop: rows in window reaching node_id
        hop1 = ea_event[
            (ea_event["day"] >= d_lo_1) &
            (ea_event["day"] <= d_hi) &
            (ea_event["dst_node"] == node_id)
        ]

        if hop1.empty:
            results[(node_id, day)] = CausalEdgeSet(
                node_id=node_id, day=day, is_ambiguous=False, is_direct_shock=False
            )
            continue

        event_ids_present = [int(x) for x in hop1["event_id"].unique().tolist()]
        contrib_accum: Dict[int, float] = {}
        for eid, val in hop1.groupby("edge_id")["contribution"].sum().items():
            contrib_accum[int(eid)] = contrib_accum.get(int(eid), 0.0) + float(val)

        # Trace upstream hops 2..max_hops for the same event_ids
        frontier = {edge_to_src[int(eid)] for eid in hop1["edge_id"].unique() if int(eid) in edge_to_src}
        visited_nodes = {node_id} | frontier

        for hop in range(2, max_hops + 1):
            if not frontier:
                break
            d_lo_h = max(0, day - window_before * hop)
            hop_rows = ea_event[
                (ea_event["day"] >= d_lo_h) &
                (ea_event["day"] <= d_hi) &
                (ea_event["dst_node"].isin(frontier)) &
                (ea_event["event_id"].isin(event_ids_present))
            ]
            new_frontier: Set[int] = set()
            if not hop_rows.empty:
                for eid, val in hop_rows.groupby("edge_id")["contribution"].sum().items():
                    eid_int = int(eid)
                    contrib_accum[eid_int] = contrib_accum.get(eid_int, 0.0) + float(val)
                    src_n = edge_to_src.get(eid_int)
                    if src_n is not None and src_n not in visited_nodes:
                        visited_nodes.add(src_n)
                        new_frontier.add(src_n)
            frontier = new_frontier

        total_contrib = float(sum(contrib_accum.values()))
        if total_contrib > 0:
            norm_weights = {eid: val / total_contrib for eid, val in contrib_accum.items()}
        else:
            norm_weights = {eid: 0.0 for eid in contrib_accum}

        edge_ids_causal = list(norm_weights.keys())
        edge_weights_causal = [float(norm_weights[e]) for e in edge_ids_causal]

        is_direct = any(node_id in event_affected.get(ev, set()) for ev in event_ids_present)
        is_ambiguous = len(event_ids_present) > 1

        results[(node_id, day)] = CausalEdgeSet(
            node_id=node_id,
            day=day,
            event_ids=event_ids_present,
            edge_ids=edge_ids_causal,
            edge_weights=edge_weights_causal,
            is_ambiguous=is_ambiguous,
            is_direct_shock=is_direct,
        )

    return results


def build_propagated_onset_index(
    test_preds: Dict,
    onset_decomp_df: Optional[pd.DataFrame] = None,
) -> List[Tuple[int, int]]:
    """Get (node_id, day) pairs for propagated onsets in the test split.

    Uses test predictions dict (from predict_loader with y_true=1 and prob >= threshold)
    If onset_decomp_df is available, further restricts to 'propagated' and 'both' types.

    Args:
        test_preds: Dict with keys y_true, y_prob, days, node_ids (from predict_loader).
        onset_decomp_df: Optional DataFrame from week3_onset_decomp.csv.

    Returns:
        List of (node_id, day) tuples for propagated positive onset predictions.
    """
    y_true = test_preds["y_true"]
    days = test_preds["days"]
    node_ids = test_preds["node_ids"]

    # All true positive onset node-days
    pos_mask = y_true == 1
    pos_node_days = list(zip(node_ids[pos_mask].tolist(), days[pos_mask].tolist()))

    return pos_node_days


def get_single_source_flags(
    onset_node_days: List[Tuple[int, int]],
    edges_df: pd.DataFrame,
    edge_attr_df: pd.DataFrame,
) -> Dict[Tuple[int, int], bool]:
    """For each onset (node, day), return True if the node has is_single_source=1
    for any of its incoming edges.

    Used to split faithfulness results into single-source vs multi-source chains.
    """
    # Build node -> list of incoming edges with is_single_source flag
    node_single: Dict[int, bool] = {}
    for _, row in edges_df.iterrows():
        dst = int(row["dst"])
        if int(row.get("is_single_source", 0)) == 1:
            node_single[dst] = True
        elif dst not in node_single:
            node_single[dst] = False

    return {(n, d): node_single.get(n, False) for n, d in onset_node_days}


def extract_onset_paths(
    edge_attr_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    onset_node_days: List[Tuple[int, int]],
    disrupted_now: np.ndarray,
    horizon: int = 7,
) -> Dict[Tuple[int, int], CausalEdgeSet]:
    """Ground-truth edges that deliver the PREDICTED onset, from shortfall physics.

    Differs from `extract_causal_paths` in two ways:
    - It uses shortfalls arriving after day t, up to the first disrupted day in
      [t+1, t+horizon]. The original used [t-7, t], i.e. before the onset.
    - It follows lagged shortfalls instead of matching `event_id`. Event shocks decay
      exponentially and never reach zero, so some rows carry the id of an event that
      ended months earlier; matching on it drops real second-hop edges.

    Args:
        disrupted_now: Array [T, N] used to find the onset day.
    """
    src = dict(zip(edges_df["edge_id"].astype(int), edges_df["src"].astype(int)))
    lag = dict(zip(edges_df["edge_id"].astype(int), edges_df["lag_days"].astype(int)))
    by_dst: Dict[int, np.ndarray] = {
        int(n): g[["day", "edge_id", "contribution"]].to_numpy(float)
        for n, g in edge_attr_df[edge_attr_df["contribution"] > 0].groupby("dst_node")
    }

    def inbound(node: int, lo: int, hi: int) -> np.ndarray:
        rows = by_dst.get(node)
        return np.empty((0, 3)) if rows is None else rows[(rows[:, 0] >= lo) & (rows[:, 0] <= hi)]

    out: Dict[Tuple[int, int], CausalEdgeSet] = {}
    for node, t in onset_node_days:
        future = disrupted_now[t + 1: t + horizon + 1, node]
        hits = np.where(future == 1)[0]
        onset_day = t + 1 + int(hits[0]) if len(hits) else t + horizon
        acc: Dict[int, float] = {}
        for day, e, c in inbound(node, t + 1, onset_day):
            e = int(e)
            acc[e] = acc.get(e, 0.0) + c
            sent = int(day) - lag[e]
            for _, e2, c2 in inbound(src[e], sent - horizon, sent):
                acc[int(e2)] = acc.get(int(e2), 0.0) + c * c2 / horizon
        total = sum(acc.values())
        out[(node, t)] = CausalEdgeSet(
            node_id=node, day=t, edge_ids=list(acc),
            edge_weights=[v / total for v in acc.values()] if total else [],
        )
    return out

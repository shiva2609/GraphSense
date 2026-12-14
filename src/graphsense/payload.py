"""Explanation payload builder for GraphSense Week 5 (bridge to Week 6 LLM).

For every high-risk prediction (prob >= threshold), builds a structured JSON
payload that the LLM can be conditioned on in Week 6. The payload contains
ONLY observable/model-derived information — no simulator ground truth.

Payload schema: src/graphsense/payload_schema.json

Each payload:
{
  "node_id": int,
  "node_name": str,
  "tier": str,
  "day": int,
  "predicted_prob": float,
  "top_edges": [
    {
      "src_node_id": int,
      "src_name": str,
      "dst_node_id": int,
      "dst_name": str,
      "edge_id": int,
      "importance": float,
      "edge_features": {
        "distance_norm": float,
        "lead_time_norm": float,
        "dependency_weight": float,
        "is_single_source": int,
        "transport_mode": str
      }
    }
  ],
  "top_features": [
    {
      "name": str,
      "value": float,
      "contribution": float
    }
  ],
  "upstream_chain": [
    {"node_id": int, "node_name": str, "tier": str, "hops": int}
  ]
}

Forbidden fields (simulator ground truth — must NOT appear in payload):
  event_id, event_type, true_causal_edges, disruption_threshold,
  onset_type, y_onset_next_7d, y_disrupt_next_7d.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch

TIER_NAMES = ["Raw Material", "Component Supplier", "Manufacturer", "Distribution Center", "Retailer"]

# Fields that must NOT appear in payload (ground-truth contamination)
FORBIDDEN_FIELDS = {
    "event_id", "event_type", "true_causal_edges", "disruption_threshold",
    "onset_type", "y_onset_next_7d", "y_disrupt_next_7d", "label_valid",
    "y_disrupt", "y_onset",
}

PAYLOAD_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "GraphSense Explanation Payload",
    "description": "Explanation payload for high-risk supply chain disruption predictions. Contains NO simulator ground truth.",
    "type": "object",
    "required": ["node_id", "node_name", "tier", "day", "predicted_prob", "top_edges", "top_features", "upstream_chain"],
    "additionalProperties": False,
    "properties": {
        "node_id": {"type": "integer", "minimum": 0},
        "node_name": {"type": "string"},
        "tier": {"type": "string", "enum": TIER_NAMES},
        "day": {"type": "integer", "minimum": 0},
        "predicted_prob": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "top_edges": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["src_node_id", "src_name", "dst_node_id", "dst_name", "edge_id", "importance", "edge_features"],
                "additionalProperties": False,
                "properties": {
                    "src_node_id": {"type": "integer"},
                    "src_name": {"type": "string"},
                    "dst_node_id": {"type": "integer"},
                    "dst_name": {"type": "string"},
                    "edge_id": {"type": "integer"},
                    "importance": {"type": "number"},
                    "edge_features": {
                        "type": "object",
                        "required": ["distance_norm", "lead_time_norm", "dependency_weight", "is_single_source", "transport_mode"],
                        "additionalProperties": False,
                        "properties": {
                            "distance_norm": {"type": "number"},
                            "lead_time_norm": {"type": "number"},
                            "dependency_weight": {"type": "number"},
                            "is_single_source": {"type": "integer", "enum": [0, 1]},
                            "transport_mode": {"type": "string"},
                        }
                    }
                }
            }
        },
        "top_features": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "value", "contribution"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                    "contribution": {"type": "number"},
                }
            }
        },
        "upstream_chain": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["node_id", "node_name", "tier", "hops"],
                "additionalProperties": False,
                "properties": {
                    "node_id": {"type": "integer"},
                    "node_name": {"type": "string"},
                    "tier": {"type": "string"},
                    "hops": {"type": "integer", "minimum": 1},
                }
            }
        }
    }
}


def _node_name(nodes_df: pd.DataFrame, node_id: int) -> str:
    row = nodes_df[nodes_df["node_id"] == node_id]
    return str(row.iloc[0]["name"]) if not row.empty else f"node_{node_id}"


def _get_transport_mode(edge_attr_row: np.ndarray) -> str:
    """Decode one-hot transport mode from edge_attr row [mode_road, mode_rail, mode_sea, mode_air]."""
    modes = ["road", "rail", "sea", "air"]
    # Columns 4-7 are mode one-hots
    if len(edge_attr_row) >= 8:
        mode_vec = edge_attr_row[4:8]
        idx = int(np.argmax(mode_vec))
        return modes[idx] if 0 <= idx < len(modes) else "unknown"
    return "unknown"


def _get_upstream_chain(
    node_id: int,
    edge_index: np.ndarray,  # [2, E]
    nodes_df: pd.DataFrame,
    max_hops: int = 4,
) -> List[Dict[str, Any]]:
    """Walk upstream from node_id up to max_hops, returning the upstream chain."""
    chain = []
    frontier = {node_id}
    visited = {node_id}
    src_arr = edge_index[0]
    dst_arr = edge_index[1]

    for hop in range(1, max_hops + 1):
        new_frontier: Set[int] = set()
        for n in frontier:
            incoming = np.where(dst_arr == n)[0]
            for eidx in incoming:
                sup = int(src_arr[eidx])
                if sup not in visited:
                    visited.add(sup)
                    new_frontier.add(sup)
                    row = nodes_df[nodes_df["node_id"] == sup]
                    if not row.empty:
                        echelon = int(row.iloc[0]["echelon"])
                        chain.append({
                            "node_id": sup,
                            "node_name": str(row.iloc[0]["name"]),
                            "tier": TIER_NAMES[echelon] if echelon < len(TIER_NAMES) else str(echelon),
                            "hops": hop,
                        })
        frontier = new_frontier
        if not frontier:
            break

    return chain


def build_explanation_payload(
    node_id: int,
    day: int,
    predicted_prob: float,
    edge_scores: Dict[int, float],  # edge_idx -> importance
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    edge_index: np.ndarray,  # [2, E]
    edge_attr: np.ndarray,   # [E, 8]
    x_norm: np.ndarray,      # [N, F] normalised features for the day
    feature_names: List[str],
    top_k_edges: int = 5,
    top_k_features: int = 10,
    xgb_model: Optional[Any] = None,  # for SHAP feature contributions
    xgb_node_day_x: Optional[np.ndarray] = None,
    feature_attributions: Optional[np.ndarray] = None,  # [F] signed model attributions
) -> Dict[str, Any]:
    """Build a single explanation payload for a (node, day) prediction.

    Args:
        node_id: Target node index.
        day: Day index.
        predicted_prob: Model's predicted probability (>= threshold triggers payload).
        edge_scores: Dict from edge_idx -> importance score (from best explainer).
        nodes_df: nodes.csv DataFrame.
        edges_df: edges.csv DataFrame.
        edge_index: np.array [2, E].
        edge_attr: np.array [E, 8].
        x_norm: Normalised node features [N, F] for this day.
        feature_names: List of feature names.
        top_k_edges: Number of top edges to include.
        top_k_features: Number of top features to include.
        xgb_model: Optional XGBoost model for SHAP contributions.
        xgb_node_day_x: Optional [1, F] feature array for SHAP.

    Returns:
        Payload dict (no forbidden fields).
    """
    node_row = nodes_df[nodes_df["node_id"] == node_id]
    if node_row.empty:
        node_name = f"node_{node_id}"
        tier_str = "Unknown"
    else:
        r = node_row.iloc[0]
        node_name = str(r["name"])
        echelon = int(r["echelon"])
        tier_str = TIER_NAMES[echelon] if echelon < len(TIER_NAMES) else str(echelon)

    # --- Top edges ---
    sorted_edges = sorted(edge_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k_edges]
    top_edges = []
    for eidx, imp in sorted_edges:
        if eidx >= edge_index.shape[1]:
            continue
        src_id = int(edge_index[0, eidx])
        dst_id = int(edge_index[1, eidx])
        src_row = nodes_df[nodes_df["node_id"] == src_id]
        src_name = str(src_row.iloc[0]["name"]) if not src_row.empty else f"node_{src_id}"

        # Edge features from edge_attr
        ea_row = edge_attr[eidx]
        # Also get edge_id from edges_df
        edge_row = edges_df[(edges_df["src"] == src_id) & (edges_df["dst"] == dst_id)]
        edge_id_val = int(edge_row.iloc[0]["edge_id"]) if not edge_row.empty else eidx

        top_edges.append({
            "src_node_id": src_id,
            "src_name": src_name,
            "dst_node_id": dst_id,
            "dst_name": _node_name(nodes_df, dst_id),
            "edge_id": edge_id_val,
            "importance": round(float(imp), 6),
            "edge_features": {
                "distance_norm": round(float(ea_row[0]), 6),
                "lead_time_norm": round(float(ea_row[1]), 6),
                "dependency_weight": round(float(ea_row[2]), 6),
                "is_single_source": int(round(float(ea_row[3]))),
                "transport_mode": _get_transport_mode(ea_row),
            }
        })

    # --- Top features (by absolute value of normalised feature) ---
    node_features = x_norm[node_id]  # [F]
    # Feature contributions: use |normalised value| as a proxy when no SHAP
    feature_contribs: List[Tuple[str, float, float]] = []

    if feature_attributions is None and xgb_model is not None and xgb_node_day_x is not None:
        try:
            import shap  # type: ignore
            explainer_shap = shap.TreeExplainer(xgb_model)
            shap_vals = explainer_shap.shap_values(xgb_node_day_x)[0]  # [F]
            for i, name in enumerate(feature_names[:len(shap_vals)]):
                val = float(node_features[i]) if i < len(node_features) else 0.0
                feature_contribs.append((name, val, float(shap_vals[i])))
        except Exception:
            xgb_model = None  # fallback

    if feature_attributions is not None:
        feature_contribs = [(n, float(node_features[i]), float(feature_attributions[i]))
                            for i, n in enumerate(feature_names)]
    elif xgb_model is None:
        # WARNING: |normalised value| is how unusual a feature is, NOT its effect on the model.
        # Pass feature_attributions (see explain.explain_node_features) for real contributions.
        for i, name in enumerate(feature_names):
            if i < len(node_features):
                val = float(node_features[i])
                feature_contribs.append((name, val, abs(val)))

    # Sort by |contribution|, take top-k, exclude forbidden fields
    feature_contribs.sort(key=lambda t: abs(t[2]), reverse=True)
    top_features = []
    for name, val, contrib in feature_contribs:
        if any(f in name for f in FORBIDDEN_FIELDS):
            continue
        top_features.append({
            "name": name,
            "value": round(val, 6),
            "contribution": round(contrib, 6),
        })
        if len(top_features) >= top_k_features:
            break

    # --- Upstream chain ---
    upstream_chain = _get_upstream_chain(node_id, edge_index, nodes_df, max_hops=4)

    payload = {
        "node_id": node_id,
        "node_name": node_name,
        "tier": tier_str,
        "day": day,
        "predicted_prob": round(float(predicted_prob), 6),
        "top_edges": top_edges,
        "top_features": top_features,
        "upstream_chain": upstream_chain,
    }

    return payload


def validate_payload(payload: Dict[str, Any], schema: Dict[str, Any] = PAYLOAD_SCHEMA) -> Tuple[bool, List[str]]:
    """Validate a payload against the JSON schema and check for forbidden fields.

    Args:
        payload: Payload dict to validate.
        schema: JSON schema dict (defaults to PAYLOAD_SCHEMA).

    Returns:
        (is_valid, list_of_errors).
    """
    errors: List[str] = []

    try:
        import jsonschema  # type: ignore
        try:
            jsonschema.validate(instance=payload, schema=schema)
        except jsonschema.ValidationError as e:
            errors.append(f"Schema validation error: {e.message}")
    except ImportError:
        # Manual validation of required fields and types
        required = schema.get("required", [])
        for field in required:
            if field not in payload:
                errors.append(f"Missing required field: '{field}'")

        if "predicted_prob" in payload:
            p = payload["predicted_prob"]
            if not isinstance(p, (int, float)) or not (0.0 <= p <= 1.0):
                errors.append(f"predicted_prob out of range: {p}")

    # Check for forbidden fields (deep check)
    def _check_forbidden(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in FORBIDDEN_FIELDS:
                    errors.append(f"Forbidden field '{k}' found at path '{path}.{k}'")
                _check_forbidden(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _check_forbidden(item, f"{path}[{i}]")

    _check_forbidden(payload)

    return len(errors) == 0, errors


def save_payload_examples(
    payloads: List[Dict[str, Any]],
    out_path: Path,
    n_examples: int = 20,
) -> None:
    """Save up to n_examples payloads to a JSONL file (one per line)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for payload in payloads[:n_examples]:
            f.write(json.dumps(payload) + "\n")


def save_payload_schema(out_path: Path) -> None:
    """Save the JSON schema to a file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(PAYLOAD_SCHEMA, f, indent=2)

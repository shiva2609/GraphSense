"""Onset decomposition for GraphSense Week 3.

Labels each onset node-day (y_onset_next_7d == 1, i.e., currently healthy at day t
and becoming disrupted at some day in [t+1, t+7]) into mutually exclusive and
exhaustive categories using events.csv and edge_attribution.csv:

  - "exogenous":   node n is in events.csv `affected_nodes` for at least one event
                   whose active window [start_day, start_day + duration_days - 1]
                   overlaps [t + 1, t + 7], AND node n has no upstream propagation
                   in edge_attribution.csv during [t, t + 7].
  - "propagated":  node n appears as `dst_node` in edge_attribution.csv with
                   contribution > CONTRIB_THRESHOLD on at least one day in [t, t + 7],
                   AND is not directly shocked (not exogenous).
  - "both":        satisfies BOTH exogenous and propagated criteria simultaneously
                   (ambiguous: directly shocked and also receiving upstream shock).
  - "unexplained": satisfies NEITHER criterion (e.g., background random hiccups
                   from `background_rate` in the simulator).

For group evaluation:
  - "exogenous" group evaluates exogenous-only (and we also report "both" count).
  - "propagated" group evaluates propagated-only.
  - All 4 labels ("exogenous", "propagated", "both", "unexplained") are mutually
    exclusive and exhaustive over all onset node-days.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

CONTRIB_THRESHOLD = 0.05
HORIZON = 7


def load_decomposition_inputs(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load events.csv, edge_attribution.csv, and node_timeseries.csv."""
    events = pd.read_csv(data_dir / "events.csv")
    ea = pd.read_csv(data_dir / "edge_attribution.csv")
    ts = pd.read_csv(data_dir / "node_timeseries.csv")
    return events, ea, ts


def _parse_affected_nodes(events: pd.DataFrame) -> List[Tuple[int, int, int, Set[int]]]:
    """Parse events.csv into list of (event_id, start_day, end_day, affected_node_set)."""
    parsed: List[Tuple[int, int, int, Set[int]]] = []
    for _, ev in events.iterrows():
        eid = int(ev["event_id"])
        t0 = int(ev["start_day"])
        dur = int(ev["duration_days"])
        end_day = t0 + dur - 1
        raw_aff = str(ev.get("affected_nodes", ""))
        if raw_aff and raw_aff != "nan":
            aff_set = {int(x) for x in raw_aff.split(";") if x.strip()}
        else:
            aff_set = {int(ev["epicenter_node"])}
        parsed.append((eid, t0, end_day, aff_set))
    return parsed


def compute_onset_decomposition(
    data_dir: Path,
    split_days: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Compute onset decomposition for all onset node-days in data_dir.

    Args:
        data_dir: Directory containing events.csv, edge_attribution.csv,
                  and node_timeseries.csv.
        split_days: If provided, only process onset rows in these days.

    Returns:
        DataFrame with columns:
          day, node_id, split, label (exogenous/propagated/both/unexplained),
          is_exogenous, is_propagated
    """
    events, ea, ts = load_decomposition_inputs(data_dir)
    parsed_events = _parse_affected_nodes(events)

    # Map each node -> list of (start_day, end_day) for events that directly shock it
    node_event_windows: Dict[int, List[Tuple[int, int]]] = {}
    for _eid, t0, end_day, aff_set in parsed_events:
        for n in aff_set:
            node_event_windows.setdefault(n, []).append((t0, end_day))

    # Map each dst_node -> set of days where edge_attribution contribution > threshold
    ea_valid = ea[ea["contribution"] > CONTRIB_THRESHOLD]
    node_prop_days: Dict[int, Set[int]] = {}
    for dst_n, day_val in zip(ea_valid["dst_node"].astype(int), ea_valid["day"].astype(int)):
        node_prop_days.setdefault(dst_n, set()).add(day_val)

    # Filter to onset node-days (y_onset_next_7d == 1)
    onset_rows = ts[ts["y_onset_next_7d"] == 1].copy()
    if split_days is not None:
        onset_rows = onset_rows[onset_rows["day"].isin(split_days)]

    records = []
    for t, n, split in zip(
        onset_rows["day"].astype(int),
        onset_rows["node_id"].astype(int),
        onset_rows["split"].astype(str),
    ):
        # Exogenous: active event window overlaps [t + 1, t + HORIZON]
        is_exogenous = False
        for t0, end_day in node_event_windows.get(n, ()):
            if t0 <= t + HORIZON and end_day >= t + 1:
                is_exogenous = True
                break

        # Propagated: upstream edge attribution hits node n in [t, t + HORIZON]
        prop_days = node_prop_days.get(n)
        is_propagated = False
        if prop_days:
            for d_check in range(t, t + HORIZON + 1):
                if d_check in prop_days:
                    is_propagated = True
                    break

        if is_exogenous and is_propagated:
            label = "both"
        elif is_exogenous:
            label = "exogenous"
        elif is_propagated:
            label = "propagated"
        else:
            label = "unexplained"

        records.append({
            "day": t,
            "node_id": n,
            "split": split,
            "label": label,
            "is_exogenous": is_exogenous,
            "is_propagated": is_propagated,
        })

    return pd.DataFrame(records)


def verify_decomposition_exhaustive_exclusive(decomp_df: pd.DataFrame, onset_count: int) -> bool:
    """Verify that every onset node-day has exactly one label (exhaustive & mutually exclusive).

    Returns True if valid, raises AssertionError otherwise.
    """
    assert len(decomp_df) == onset_count, (
        f"Decomposition has {len(decomp_df)} rows but {onset_count} onset node-days."
    )
    if onset_count > 0:
        assert not decomp_df[["day", "node_id"]].duplicated().any(), (
            "Duplicate (day, node_id) entries in onset decomposition!"
        )
    valid_labels = {"exogenous", "propagated", "both", "unexplained"}
    bad = decomp_df[~decomp_df["label"].isin(valid_labels)]
    assert len(bad) == 0, f"Invalid labels found: {bad['label'].unique()}"
    return True

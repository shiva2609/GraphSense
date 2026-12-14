"""Unit tests for GraphSense Week 3 components.

Covers:
  1. Onset decomposition labels are mutually exclusive and exhaustive.
  2. v2 neighbour features (node_neighbour_v2) are strictly causal.
  3. Block bootstrap blocks respect split/group boundaries and never straddle them.
  4. v1 generator output via v2 script (--version v1) is byte-identical to v1.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from graphsense.data import load_dataset
from graphsense.features import build_all_day_features, _extend_v2_neighbour_features, build_tabular_splits
from graphsense.onset_decomposition import (
    compute_onset_decomposition,
    verify_decomposition_exhaustive_exclusive,
)
from graphsense.stats import build_non_overlapping_blocks
from graphsense.utils import get_project_root, set_seed


@pytest.fixture(autouse=True)
def run_around_tests():
    set_seed(42)
    yield


def get_seed42_dir() -> Path:
    root = get_project_root()
    seed_dir = root / "data" / "seed_42"
    if not seed_dir.exists():
        pytest.skip(f"Data directory {seed_dir} does not exist.")
    return seed_dir


def test_decomposition_labels_exhaustive_exclusive():
    """Verify every onset node-day receives exactly one valid decomposition label."""
    seed_dir = get_seed42_dir()
    ts = pd.read_csv(seed_dir / "node_timeseries.csv")
    onset_count = int((ts["y_onset_next_7d"] == 1).sum())

    decomp = compute_onset_decomposition(seed_dir)
    assert verify_decomposition_exhaustive_exclusive(decomp, onset_count)

    # Verify mutually exclusive boolean flags vs assigned label
    for _, row in decomp.iterrows():
        if row["is_exogenous"] and row["is_propagated"]:
            assert row["label"] == "both"
        elif row["is_exogenous"]:
            assert row["label"] == "exogenous"
        elif row["is_propagated"]:
            assert row["label"] == "propagated"
        else:
            assert row["label"] == "unexplained"


def test_v2_neighbour_features_causal():
    """Verify node_neighbour_v2 features at day t are unaffected by mutating days > t."""
    seed_dir = get_seed42_dir()
    data = load_dataset(seed_dir)
    t_cutoff = 50

    base_orig, base_names = build_all_day_features(data, include_neighbours=True)
    v2_orig, v2_names = _extend_v2_neighbour_features(data, base_orig, base_names)
    assert v2_orig.shape[2] == 166
    assert len(v2_names) == 166

    data_pert = data.clone()
    data_pert.x_dyn = data.x_dyn.clone()
    data_pert.x_dyn[t_cutoff + 1:] = 9999.0

    base_pert, _ = build_all_day_features(data_pert, include_neighbours=True)
    v2_pert, _ = _extend_v2_neighbour_features(data_pert, base_pert, base_names)

    np.testing.assert_allclose(
        v2_orig[t_cutoff],
        v2_pert[t_cutoff],
        rtol=1e-5,
        atol=1e-5,
        err_msg="node_neighbour_v2 features at day t leaked future observations!",
    )


def test_bootstrap_blocks_respect_boundaries():
    """Verify bootstrap blocks never straddle split or seed/group boundaries."""
    # Simulate 2 groups (e.g. val/test or seed 42/43) with non-divisible day counts
    days_g0 = np.repeat(np.arange(0, 20), 5)   # 20 days -> 14 + 6
    days_g1 = np.repeat(np.arange(20, 45), 5)  # 25 days -> 14 + 11
    days = np.concatenate([days_g0, days_g1])
    groups = np.concatenate([np.zeros(len(days_g0), dtype=int), np.ones(len(days_g1), dtype=int)])

    blocks = build_non_overlapping_blocks(days, block_size=14, group_ids=groups)
    assert len(blocks) == 4  # 2 blocks from group 0, 2 blocks from group 1

    seen = set()
    for blk in blocks:
        # Every sample in a block must belong to the same group
        assert len(np.unique(groups[blk])) == 1, "Bootstrap block straddled group/split boundary!"
        # Blocks must be non-overlapping
        blk_set = set(blk.tolist())
        assert seen.isdisjoint(blk_set), "Bootstrap blocks overlapped!"
        seen.update(blk_set)
    assert len(seen) == len(days), "Blocks did not cover all samples!"


def test_v1_generator_unchanged(tmp_path: Path):
    """Verify v2 script with --version v1 produces byte-identical output to data/seed_42."""
    root = get_project_root()
    ref_dir = get_seed42_dir()
    out_dir = tmp_path / "v1_check"

    subprocess.run(
        [
            sys.executable,
            str(root / "generate_synthetic_supply_chain_v2.py"),
            "--version", "v1",
            "--out_dir", str(out_dir),
            "--seed", "42",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    for fname in ["nodes.csv", "edges.csv", "events.csv", "news.csv",
                  "edge_attribution.csv", "node_timeseries.csv", "meta.json"]:
        h_ref = hashlib.sha256((ref_dir / fname).read_bytes()).hexdigest()
        h_new = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert h_ref == h_new, f"v1 output mismatch for {fname}!"

    a = np.load(ref_dir / "graph_tensors.npz")
    b = np.load(out_dir / "graph_tensors.npz")
    for k in a.files:
        assert np.array_equal(a[k], b[k], equal_nan=True), f"NPZ mismatch for key {k}!"


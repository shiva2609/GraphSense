"""Week 7: stress corruption touches only test days, and the loop never uses open outcomes."""

import numpy as np
import pytest

from graphsense.data import load_dataset
from graphsense.run_week7 import corrupt
from graphsense.utils import get_project_root

SEED_DIR = get_project_root() / "data" / "seed_42"


@pytest.mark.parametrize("kind,level", [("noise", 1.0), ("missing", 0.5), ("dead_sites", 0.2), ("delay", 3)])
def test_corruption_is_test_only_and_keeps_labels(kind, level):
    if not SEED_DIR.exists():
        pytest.skip("dataset not generated")
    a = load_dataset(SEED_DIR)
    before = a.x_dyn.clone()
    b = corrupt(a, kind, level, np.random.default_rng(0))
    t0 = int(a.day_indices["test"][0])
    assert np.array_equal(b.x_dyn[:t0], a.x_dyn[:t0])
    assert not np.array_equal(b.x_dyn[t0:], a.x_dyn[t0:])
    assert np.array_equal(b.y_onset, a.y_onset)
    assert np.array_equal(before, a.x_dyn), "original data was modified in place"


def test_delay_shifts_signals_by_whole_days():
    if not SEED_DIR.exists():
        pytest.skip("dataset not generated")
    a = load_dataset(SEED_DIR)
    b = corrupt(a, "delay", 3, np.random.default_rng(0))
    t = int(a.day_indices["test"][0]) + 10
    np.testing.assert_array_equal(b.x_dyn_raw[t].numpy(), a.x_dyn_raw[t - 3].numpy())


def test_feedback_uses_only_closed_outcome_windows(monkeypatch):
    import graphsense.closed_loop as cl

    days = np.repeat(np.arange(100, 190), 12)
    rng = np.random.default_rng(0)
    X = np.column_stack([days, rng.random(len(days))]).astype(float)
    split = {"X": X, "y_onset": (rng.random(len(days)) < .2).astype(int), "disrupted_now": np.zeros(len(days)), "days": days}
    old = {**split, "X": X - [1000, 0]}
    data = {"train": old, "val": old, "test": split}

    class Model:
        best_iteration = 4

        def __init__(self, latest=-1):
            self.latest = latest

        def predict_proba(self, x):
            if self.latest >= 0 and len(x) < len(days):  # scoring one live window
                assert self.latest + cl.H < x[:, 0].min(), "trained on an outcome that was still open"
            return np.column_stack([1 - x[:, 1], x[:, 1]])

    monkeypatch.setattr(cl, "build_tabular_splits", lambda d, f: data)
    monkeypatch.setattr(cl, "fit_xgb", lambda *a: Model())
    monkeypatch.setattr(cl, "fit_fixed", lambda x, y, t, s: Model(x[:, 0].max()))
    r = cl.replay(None, None, 0)
    assert set(r["P"]) == {"static", "refit", "feedback", "full"}

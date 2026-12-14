"""Regression tests for defects found in the December 2026 status audit."""

import inspect
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score as ap
from torch_geometric.data import Data

import graphsense.run_week5 as run_week5
from graphsense.explain import _masked_prob, explain_node_features
from graphsense.models_w5 import EDGE_DIM, SupplyChainGATv2
from graphsense.stats import stratified_block_bootstrap_ci


def _toy():
    torch.manual_seed(0)
    g = Data(x=torch.randn(4, 6), edge_index=torch.tensor([[0, 1, 3], [1, 2, 2]]),
             edge_attr=torch.rand(3, EDGE_DIM))
    m = SupplyChainGATv2(in_dim=6, hidden_dim=8, num_layers=2, heads=2, dropout=0.0)
    return m.eval(), g


def test_stratified_ci_matches_per_seed_estimate():
    rng = np.random.default_rng(0)
    n, groups = 1400, np.repeat([0, 1, 2], 1400)
    days = np.tile(np.repeat(np.arange(140), 10), 3)
    y = (rng.random(3 * n) < np.repeat([0.05, 0.1, 0.3], n)).astype(int)
    a, b = y * 0.5 + rng.random(3 * n), y * 0.2 + rng.random(3 * n)
    est, lo, hi = stratified_block_bootstrap_ci(y, a, b, days, groups, n_bootstrap=200)
    want = np.mean([ap(y[groups == g], a[groups == g]) - ap(y[groups == g], b[groups == g]) for g in range(3)])
    assert np.isclose(est, want)
    assert lo < est < hi


def test_removing_an_edge_equals_a_graph_without_it():
    m, g = _toy()
    with torch.no_grad():
        want = torch.sigmoid(m(g.x, g.edge_index[:, 1:], edge_attr=g.edge_attr[1:]))[2].item()
    assert np.isclose(_masked_prob(m, g, 2, [0], torch.device("cpu")), want, atol=1e-6)


def test_feature_attributions_sum_to_logit_change():
    m, g = _toy()
    attr = explain_node_features(m, g, 2, steps=400)
    x0 = g.x.clone()
    x0[2] = 0
    with torch.no_grad():
        diff = (m(g.x, g.edge_index, edge_attr=g.edge_attr) - m(x0, g.edge_index, edge_attr=g.edge_attr))[2].item()
    assert np.isclose(attr.sum(), diff, atol=2e-2)


def test_week5_bootstrap_call_matches_signature():
    src = inspect.getsource(run_week5.main)
    assert "stratified_block_bootstrap_ci(" in src and "n_boot=" not in src
    assert "copy.deepcopy(gat_a)" not in src


def test_audit_runner_does_not_overwrite_reconciled_report():
    src = (Path(__file__).resolve().parent.parent / "audit" / "run_all.py").read_text()
    assert 'report_file = ROOT / "audit" / "REPORT.md"' not in src

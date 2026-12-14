"""Week 7: stress tests. Models are trained once on clean `data_large_v2` and then
evaluated, without retraining, on damaged telemetry and on unfamiliar shock patterns.

Telemetry tests change only the observed signals from the first test day onward; labels
stay the same, so PR-AUC is directly comparable with the clean run.
Shock tests re-simulate the same supply network with different events. Prevalence
changes, so PR-AUC is not comparable across worlds: compare with `native` (the same
model trained in that world) and use ROC-AUC.

Usage: python -m graphsense.run_week7
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from graphsense.data import impute_dynamic_features, load_dataset
from graphsense.features import build_tabular_splits
from graphsense.gnn_data import build_gnn_datasets, make_dataloaders
from graphsense.models import NodeMLP, SupplyChainGCN
from graphsense.train_gnn import predict_loader, train_single_model
from graphsense.utils import get_project_root, set_seed

ROOT = get_project_root()
RES = ROOT / "results"
SEEDS = [42, 43, 44, 45, 46]
TRAIN_SEEDS = [0, 1, 2]
# Frozen in Week 4 on the validation split of seed 42.
XGB_CFG = {
    "node_only": dict(max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5),
    "node_neighbour_v2": dict(max_depth=3, learning_rate=0.03, subsample=0.9, colsample_bytree=0.9, min_child_weight=1),
}

SHOCK_WORLDS: Dict[str, Dict[str, Any]] = {
    # wide, severe events only
    "severe_macro": dict(types=["natural_disaster", "port_congestion", "geopolitical"], sev=1.5, radius=2.0),
    # single-facility events only
    "node_only_shocks": dict(types=["labor_strike", "cyberattack", "supplier_bankruptcy"], sev=1.0, radius=1.0),
}


def healthy(split: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    ok = split["disrupted_now"] == 0
    return split["X"][ok], split["y_onset"][ok]


def fit_xgb(data, fset: str, seed: int) -> xgb.XGBClassifier:
    sp = build_tabular_splits(data, fset)
    X, y = healthy(sp["train"])
    m = xgb.XGBClassifier(n_estimators=250, early_stopping_rounds=20, eval_metric="aucpr", n_jobs=4, random_state=seed,
                          scale_pos_weight=float((len(y) - y.sum()) / y.sum()), **XGB_CFG[fset])
    return m.fit(X, y, eval_set=[healthy(sp["val"])], verbose=False)


def corrupt(data, kind: str, level: float, rng: np.random.Generator):
    """Copy of `data` whose dynamic signals are damaged from the first test day onward."""
    raw = data.x_dyn_raw.numpy().copy()
    t0 = int(data.day_indices["test"][0])
    train = data.day_indices["train"]
    if kind == "noise":
        raw[t0:] += rng.normal(0, 1, raw[t0:].shape) * level * np.nanstd(raw[train], axis=(0, 1))
    elif kind == "missing":
        raw[t0:][rng.random(raw[t0:].shape) < level] = np.nan
    elif kind == "dead_sites":
        dead = rng.choice(raw.shape[1], int(level * raw.shape[1]), replace=False)
        raw[t0:, dead] = np.nan
    elif kind == "delay":
        k = int(level)
        raw[t0:] = data.x_dyn_raw.numpy()[t0 - k: raw.shape[0] - k]
    else:
        raise ValueError(kind)
    d = copy.copy(data)
    x, miss, _ = impute_dynamic_features(raw, train)
    d.x_dyn, d.x_dyn_missing = torch.from_numpy(x).float(), torch.from_numpy(miss).bool()
    d.x_dyn_raw = torch.from_numpy(raw).float()
    return d


def make_world(seed: int, name: str) -> Path:
    """Re-simulate the seed's network under different shocks (v2 observation model)."""
    out = ROOT / "data_stress" / name / f"seed_{seed}"
    if (out / "graph_tensors.npz").exists():
        return out
    spec = importlib.util.spec_from_file_location("gen_v2", ROOT / "generate_synthetic_supply_chain_v2.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    w = SHOCK_WORLDS[name]
    total = sum(gen.EVENT_TYPES[t]["p"] for t in w["types"])
    for t, e in gen.EVENT_TYPES.items():
        e["p"] = e["p"] / total if t in w["types"] else 0.0
        e["sev"] = tuple(min(1.0, v * w["sev"]) for v in e["sev"])
        e["radius"] = tuple(v * w["radius"] for v in e["radius"])
    argv = sys.argv
    sys.argv = ["gen", "--out_dir", str(out), "--seed", str(seed), "--n_days", "1095", "--n_events", "150"]
    try:
        gen.main()
    finally:
        sys.argv = argv
    return out


def apply_scaler(data, clean_ds: Dict[str, Any]):
    """GNN test loader for `data`, normalised with the scaler fitted on clean training days."""
    ds = build_gnn_datasets(data)
    x = ds["test"].x_norm * torch.tensor(ds["scaler_std"]).float() + torch.tensor(ds["scaler_mean"]).float()
    ds["test"].x_norm = ((x - torch.tensor(clean_ds["scaler_mean"]).float()) /
                         torch.tensor(clean_ds["scaler_std"]).float())
    return make_dataloaders(ds)[2]


def evaluate(models: Dict[str, Any], clean_ds, data) -> Dict[str, Tuple[float, float]]:
    out = {}
    loader = apply_scaler(data, clean_ds)
    for name, m in models.items():
        if name.startswith("XGBoost"):
            X, y = healthy(build_tabular_splits(data, name[9:-1])["test"])
            s = [(average_precision_score(y, p), roc_auc_score(y, p)) for p in [m.predict_proba(X)[:, 1]]]
        else:
            s = []
            for net in m:
                o = predict_loader(net, loader, "y_onset_next_7d")
                s.append((average_precision_score(o["y_true"], o["y_prob"]), roc_auc_score(o["y_true"], o["y_prob"])))
        out[name] = tuple(np.mean(s, axis=0))
    return out


def main() -> None:
    tests = [("clean", None, 0), ("noise 0.5 SD", "noise", .5), ("noise 1 SD", "noise", 1.), ("missing 20%", "missing", .2),
             ("missing 50%", "missing", .5), ("dead sites 20%", "dead_sites", .2), ("delay 3 days", "delay", 3),
             ("delay 7 days", "delay", 7)]
    rows = []
    for seed in SEEDS:
        data = load_dataset(ROOT / "data_large_v2" / f"seed_{seed}")
        ds = build_gnn_datasets(data)
        tr, va, _ = make_dataloaders(ds)
        models: Dict[str, Any] = {f"XGBoost ({f})": fit_xgb(data, f, seed) for f in XGB_CFG}
        build: Dict[str, Callable[[], torch.nn.Module]] = {
            "MLP": lambda: NodeMLP(ds["num_features"], 64, 1, .1),
            "GCN (upstream, L=2)": lambda: SupplyChainGCN(ds["num_features"], 32, 2, .1, "upstream"),
        }
        for name, f in build.items():
            models[name] = []
            for ts in TRAIN_SEEDS:
                set_seed(ts)
                models[name].append(train_single_model(f(), tr, va, seed=ts)["model"])
        assert ds["test"].access_count == 0
        for label, kind, lvl in tests:
            d = data if kind is None else corrupt(data, kind, lvl, np.random.default_rng(seed))
            for m, (pr, roc) in evaluate(models, ds, d).items():
                rows.append(dict(group="telemetry", test=label, seed=seed, model=m, pr_auc=pr, roc_auc=roc, prevalence=np.nan))
        for world in SHOCK_WORLDS:
            d = load_dataset(make_world(seed, world))
            assert torch.equal(d.edge_index, data.edge_index) and torch.equal(d.edge_attr, data.edge_attr)
            X, y = healthy(build_tabular_splits(d, "node_neighbour_v2")["test"])
            res = evaluate(models, ds, d)
            p = fit_xgb(d, "node_neighbour_v2", seed).predict_proba(X)[:, 1]
            res["native XGBoost (node_neighbour_v2)"] = (average_precision_score(y, p), roc_auc_score(y, p))
            for m, (pr, roc) in res.items():
                rows.append(dict(group="shocks", test=world, seed=seed, model=m, pr_auc=pr, roc_auc=roc, prevalence=y.mean()))
        print("seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "week7_stress.csv", index=False)

    L = ["# Week 7a: stress tests", "", "Trained on clean `data_large_v2`, 5 data seeds (neural models: 3 training seeds each). "
         "Nothing is retrained unless marked native.", "", "## Damaged telemetry (test PR-AUC, mean over seeds)", ""]
    t = df[df.group == "telemetry"]
    piv = t.groupby(["test", "model"], sort=False)["pr_auc"].mean().unstack()
    L += ["| Test | " + " | ".join(piv.columns) + " |", "|---|" + "---:|" * len(piv.columns)]
    for k, r in piv.iterrows():
        L.append(f"| {k} | " + " | ".join(f"{v:.4f}" + ("" if k == "clean" else f" ({100 * (v / piv.loc['clean', c] - 1):+.0f}%)") for c, v in r.items()) + " |")
    L += ["", "## Unfamiliar shocks (same network, different events)", "",
          "| World | Onset prevalence | Model | PR-AUC | ROC-AUC |", "|---|---:|---|---:|---:|"]
    for (w, m), g in df[df.group == "shocks"].groupby(["test", "model"], sort=False):
        L.append(f"| {w} | {g.prevalence.mean():.3f} | {m} | {g.pr_auc.mean():.4f} | {g.roc_auc.mean():.4f} |")
    L.append("")
    (RES / "week7_stress_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

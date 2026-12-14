"""Corrected Week 5 evaluation. Writes results/week5c_*; the originals are kept.

What changed relative to run_week5.py, and why:
  1. GATv2 is tuned on VAL (seed 42). It previously used a hand-set config while MLP,
     GCN and XGBoost were tuned.
  2. Confidence intervals are for the per-seed mean difference actually reported.
  3. "Removing" an edge deletes it, instead of zeroing one of its eight features.
  4. Explainers are scored on all 5 data seeds, not one model on seed 46.
  5. Ground truth is the set of edges delivering the predicted onset.
  6. Stability compares independently initialised models, within each node.
It also writes the evidence packs used by Week 6.

Usage: python -m graphsense.run_week5_corrected [--workers 4]
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import graphsense.run_week5 as w5
from graphsense.causal_paths import extract_onset_paths
from graphsense.explain import (
    _masked_prob,
    compute_faithfulness_vs_ground_truth,
    explain_dependency_weight,
    explain_gat_attention,
    explain_gnnexplainer,
    explain_gradient_saliency,
    explain_nearest_anomaly,
    explain_node_features,
)
from graphsense.onset_decomposition import compute_onset_decomposition
from graphsense.payload import build_explanation_payload, validate_payload
from graphsense.stats import stratified_block_bootstrap_ci, wilcoxon_paired
from graphsense.utils import get_project_root, set_seed

ROOT = get_project_root()
RES = ROOT / "results"
WORK = RES / "week5c_work"
CPU = torch.device("cpu")
N_EXPLAIN = 80
N_PACKS = 12
REMOVE_K = 3

GAT_GRID = [
    dict(hidden_dim=h, num_layers=l, dropout=d, lr=lr)
    for h, l, d, lr in [(16, 2, .1, 1e-3), (8, 2, .1, 1e-3), (32, 2, .1, 1e-3), (16, 1, .1, 1e-3),
                        (16, 3, .1, 1e-3), (16, 2, .3, 1e-3), (16, 2, .1, 3e-4), (8, 2, .3, 3e-3)]
]


def _loader(ds, split, shuffle=False):
    return w5.PyGDataLoader(ds[split], batch_size=w5.BATCH_SIZE, shuffle=shuffle)


def train_gat(ds: Dict[str, Any], cfg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    set_seed(1000 + seed)
    m = w5.SupplyChainGATv2(in_dim=ds["num_features"], hidden_dim=cfg["hidden_dim"],
                            num_layers=cfg["num_layers"], heads=cfg["heads"], dropout=cfg["dropout"])
    return w5._train_gat(m, _loader(ds, "train", True), _loader(ds, "val"), cfg, seed)


def tune() -> Dict[str, Any]:
    ds = w5.build_gnn_datasets_with_edge_attr(w5.load_data_with_edge_attr(42))
    rows = []
    for g in GAT_GRID:
        cfg = {**w5.FROZEN_GAT, **g}
        rows.append({**g, "val_pr_auc": train_gat(ds, cfg, 0)["best_val_pr_auc"]})
    assert ds["test"].access_count == 0, "test split read during tuning"
    df = pd.DataFrame(rows)
    df.to_csv(RES / "week5c_gat_tuning.csv", index=False)
    return {**w5.FROZEN_GAT, **GAT_GRID[int(df["val_pr_auc"].idxmax())]}


def _prob(model, snap, n) -> float:
    with torch.no_grad():
        return float(torch.sigmoid(model(snap.x, snap.edge_index, edge_attr=snap.edge_attr)[n]))


def occlusion(model, snap, n: int, edges: List[int], base: float) -> Dict[int, float]:
    """Signed drop in predicted probability when each edge alone is deleted."""
    return {e: base - _masked_prob(model, snap, n, [e], CPU) for e in edges}


def _within_node_corr(a, b) -> float:
    cs = []
    for n in a:
        ks = sorted(a[n])
        if len(ks) >= 4:
            c = spearmanr([a[n][k] for k in ks], [b[n][k] for k in ks])[0]
            if np.isfinite(c):
                cs.append(c)
    return float(np.mean(cs)) if cs else np.nan


def run_seed(seed: int, cfg: Dict[str, Any]) -> None:
    torch.set_num_threads(2)
    WORK.mkdir(parents=True, exist_ok=True)
    w5.SEEDS, w5.FROZEN_GAT = [seed], cfg
    df, art = w5.run_gat_experiments()
    df.to_csv(WORK / f"main_{seed}.csv", index=False)
    with open(WORK / f"preds_{seed}.pkl", "wb") as f:
        pickle.dump({m: p[seed] for m, p in art["per_seed_preds"].items()}, f)

    d = art["last_gat_data"]
    ds = w5.build_gnn_datasets_with_edge_attr(d)
    runs = [train_gat(ds, cfg, s) for s in range(3)]
    model, thr = runs[0]["model"].eval(), runs[0]["optimal_threshold"]
    te = ds["test"]
    day_ix = {int(x): i for i, x in enumerate(te.days)}
    nodes_with_in = sorted(set(d.edge_index[1].tolist()))

    # stability between independently initialised models
    stab = []
    for i in np.linspace(0, len(te) - 1, 8).astype(int):
        r = [explain_gat_attention(q["model"], te[i], nodes_with_in, CPU, mode="rollout") for q in runs]
        stab += [_within_node_corr(x, y) for x, y in itertools.combinations(r, 2)]

    # explainers
    folder = w5.DATA_DIR_V2 / f"seed_{seed}"
    ea, edges, nodes = (pd.read_csv(folder / f) for f in ("edge_attribution.csv", "edges.csv", "nodes.csv"))
    news = pd.read_csv(folder / "news.csv")
    out = w5.predict_gat_loader(model, _loader(ds, "test"), w5.TARGET, CPU)
    label = compute_onset_decomposition(folder).set_index(["node_id", "day"])["label"].to_dict()
    pos = [(int(n), int(t)) for n, t, y in zip(out["node_ids"], out["days"], out["y_true"])
           if y == 1 and label.get((int(n), int(t))) in ("propagated", "both")]
    gt = extract_onset_paths(ea, edges, pos, d.disrupted_now.numpy())
    eid_ix = {int(e): i for i, e in enumerate(edges["edge_id"])}  # edges.csv order == edge_index order
    assert np.array_equal(edges["src"].to_numpy(), d.edge_index[0].numpy())
    rng = np.random.default_rng(seed)
    pos = [p for p in pos if gt[p].edge_ids]
    rows = []
    for j in rng.choice(len(pos), min(N_EXPLAIN, len(pos)), replace=False):
        n, t = pos[j]
        s = te[day_ix[t]]
        base = _prob(model, s, n)
        dep = explain_dependency_weight(s, [n], num_hops=cfg["num_layers"])[n]
        cand = sorted(dep)
        true = [eid_ix[e] for e in gt[(n, t)].edge_ids if eid_ix[e] in dep]
        if not true or len(true) == len(cand) or len(cand) < 3:
            continue  # ranking is undefined when every or no candidate edge is causal
        occ = occlusion(model, s, n, cand, base)
        ex = {
            "attn_last": explain_gat_attention(model, s, [n], CPU, mode="last_layer")[n],
            "attn_rollout": explain_gat_attention(model, s, [n], CPU, mode="rollout")[n],
            "gnnexplainer": explain_gnnexplainer(model, s, [n], CPU, num_epochs=50)[n],
            "gradient": explain_gradient_saliency(model, s, [n], CPU)[n],
            "occlusion": {e: abs(v) for e, v in occ.items()},
            "dep_weight": dep,
            "nearest_anomaly": explain_nearest_anomaly(s, [n], s.x, ds["feature_names"],
                                                       num_hops=cfg["num_layers"])[n],
        }
        k = min(REMOVE_K, len(cand) - 1)
        rnd_abs = np.mean([abs(base - _masked_prob(model, s, n, list(rng.choice(cand, k, replace=False)), CPU))
                           for _ in range(8)])
        for name, sc in ex.items():
            m = compute_faithfulness_vs_ground_truth(sc, true, [1.0] * len(true))
            top = sorted(sc, key=sc.get, reverse=True)[:k]
            rows.append(dict(seed=seed, node_id=n, day=t, explainer=name, n_cand=len(cand), n_true=len(true),
                             auroc=m["auroc"], prec1=m["prec@1"], base_prob=base,
                             abs_change_top=abs(base - _masked_prob(model, s, n, top, CPU)),
                             abs_change_random=rnd_abs))
        rows.append(dict(seed=seed, node_id=n, day=t, explainer="random", n_cand=len(cand), n_true=len(true),
                         auroc=0.5, prec1=len(true) / len(cand), base_prob=base,
                         abs_change_top=rnd_abs, abs_change_random=rnd_abs))
    pd.DataFrame(rows).to_csv(WORK / f"faith_{seed}.csv", index=False)
    (WORK / f"stab_{seed}.json").write_text(json.dumps({"within_node_rollout": float(np.nanmean(stab))}))
    write_packs(seed, model, thr, d, ds, te, day_ix, out, label, gt, edges, nodes, news, cfg, rng)


def write_packs(seed, model, thr, d, ds, te, day_ix, out, label, gt, edges, nodes, news, cfg, rng) -> None:
    """Evidence packs for high-risk alerts: spread over nodes, at most one per node.

    Outcome and ground truth go to a SEPARATE file that is never sent to the LLM.
    """
    alerts = [i for i in np.where(out["y_prob"] >= thr)[0] if d.edge_index[1].eq(int(out["node_ids"][i])).any()]
    rng.shuffle(alerts)
    packs, truth, seen = [], [], set()
    for i in alerts:
        n, t = int(out["node_ids"][i]), int(out["days"][i])
        if n in seen:
            continue
        seen.add(n)
        s = te[day_ix[t]]
        base = _prob(model, s, n)
        cand = sorted(explain_dependency_weight(s, [n], num_hops=cfg["num_layers"])[n])
        occ = occlusion(model, s, n, cand, base)
        pay = build_explanation_payload(
            node_id=n, day=t, predicted_prob=base, edge_scores={e: v for e, v in occ.items() if v > 0},
            nodes_df=nodes, edges_df=edges, edge_index=d.edge_index.numpy(), edge_attr=d.edge_attr.numpy(),
            x_norm=s.x.numpy(), feature_names=ds["feature_names"], top_k_edges=4, top_k_features=6,
            feature_attributions=explain_node_features(model, s, n))
        ok, errs = validate_payload(pay)
        assert ok, errs
        near = {n} | {int(d.edge_index[0, e]) for e in cand}
        art = news[(news.day > t - 7) & (news.day <= t) & news.node_id.isin(near)].tail(8)
        pay["threshold"] = float(thr)
        pay["news"] = [dict(news_id=int(r.news_id), day=int(r.day), headline=r.headline, body=r.body)
                       for r in art.itertuples()]
        pay["pack_id"] = f"s{seed}_n{n}_d{t}"
        packs.append(pay)
        g = gt.get((n, t))
        truth.append(dict(pack_id=pay["pack_id"], onset=int(out["y_true"][i]), cause=label.get((n, t), "none"),
                          true_edge_ids=g.edge_ids if g else [],
                          true_direct_suppliers=sorted({str(nodes.name[edges.src[e]]) for e in g.edge_ids
                                                        if edges.dst[e] == n}) if g else [],
                          true_news_ids=[int(r.news_id) for r in art.itertuples() if r.is_true_event]))
        if len(packs) >= N_PACKS:
            break
    for name, rows in (("packs", packs), ("truth", truth)):
        (WORK / f"{name}_{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def cluster_ci(v: np.ndarray, clusters: np.ndarray, n_boot: int = 2000) -> List[float]:
    """95% CI resampling whole (seed, node) clusters: node-days of one node are not independent."""
    rng = np.random.default_rng(0)
    u, inv = np.unique(clusters, return_inverse=True)
    s, c = np.bincount(inv, v), np.bincount(inv)
    ix = rng.integers(0, len(u), (n_boot, len(u)))
    return list(np.percentile(s[ix].sum(1) / c[ix].sum(1), [2.5, 97.5]))


def summarise(cfg: Dict[str, Any]) -> None:
    seeds = [42, 43, 44, 45, 46]
    (RES / "week5c_gat_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    main = pd.concat([pd.read_csv(WORK / f"main_{s}.csv") for s in seeds])
    main.to_csv(RES / "week5c_main_results.csv", index=False)
    preds = {s: pickle.load(open(WORK / f"preds_{s}.pkl", "rb")) for s in seeds}
    per = main.groupby(["model", "seed"])["pr_auc"].mean().unstack()
    xgb = "XGBoost (node_neighbour_v2)"
    gcn = "GCN (upstream, L=2)"
    rows = []
    for a, b in [(gcn, "MLP"), ("GATv2 (L=2)", "MLP"), ("GATv2 (L=2)", gcn), ("TemporalGAT (K=7)", gcn),
                 ("TemporalGAT (K=14)", gcn), (gcn, xgb), ("GATv2 (L=2)", xgb), ("TemporalGAT (K=7)", xgb),
                 (xgb, "XGBoost (node_only)"), (gcn, "XGBoost (node_only)")]:
        cat = lambda m, k: np.concatenate([preds[s][m][k] for s in seeds])
        for s in seeds:
            assert np.array_equal(preds[s][a]["y_true"], preds[s][b]["y_true"])
        grp = np.concatenate([np.full(len(preds[s][a]["y_true"]), s) for s in seeds])
        est, lo, hi = stratified_block_bootstrap_ci(cat(a, "y_true"), cat(a, "y_prob"), cat(b, "y_prob"),
                                                    cat(a, "days"), grp, n_bootstrap=1000)
        diff = per.loc[a] - per.loc[b]
        rows.append(dict(model_a=a, model_b=b, per_run_diff=diff.mean(), seeds_favouring_a=int((diff > 0).sum()),
                         wilcoxon_p=wilcoxon_paired(per.loc[a], per.loc[b])[1],
                         ensemble_diff=est, ci_lo=lo, ci_hi=hi))
    st = pd.DataFrame(rows)
    st.to_csv(RES / "week5c_stats.csv", index=False)

    f = pd.concat([pd.read_csv(WORK / f"faith_{s}.csv") for s in seeds])
    f.to_csv(RES / "week5c_faithfulness.csv", index=False)
    f["cl"] = f["seed"] * 1000 + f["node_id"]
    f["gain"] = f["abs_change_top"] - f["abs_change_random"]
    key = ["seed", "node_id", "day"]
    dep = f[f.explainer == "dep_weight"].set_index(key)["auroc"]
    fr = []
    for name, g in f.groupby("explainer"):
        dd = g.set_index(key)["auroc"] - dep
        cl = g["cl"].to_numpy()
        fr.append(dict(explainer=name, n=len(g), auroc=g.auroc.mean(), auroc_ci=cluster_ci(g.auroc.to_numpy(), cl),
                       vs_dep_weight=dd.mean(), vs_dep_ci=cluster_ci(dd.to_numpy(), cl), prec1=g.prec1.mean(),
                       abs_change=g.abs_change_top.mean(), gain_over_random=g.gain.mean(),
                       gain_ci=cluster_ci(g.gain.to_numpy(), cl)))
    fr = pd.DataFrame(fr).sort_values("auroc", ascending=False)
    fr.to_csv(RES / "week5c_explainers.csv", index=False)
    stab = {s: json.loads((WORK / f"stab_{s}.json").read_text())["within_node_rollout"] for s in seeds}

    (RES / "payloads").mkdir(exist_ok=True)
    for name in ("packs", "truth"):
        (RES / "payloads" / f"evidence_{name}.jsonl").write_text(
            "".join((WORK / f"{name}_{s}.jsonl").read_text() for s in seeds))

    ci = lambda c, p=3: f"[{c[0]:+.{p}f}, {c[1]:+.{p}f}]"
    L = ["# Week 5 (corrected)", "",
         "`data_large_v2`, 5 data seeds x 3 training seeds, target `y_onset_next_7d`. "
         "Replaces the conclusions in `week5_summary.md`; that file is kept for the record.", "",
         f"GATv2 config chosen on validation (seed 42): `{ {k: cfg[k] for k in ('hidden_dim', 'num_layers', 'dropout', 'lr')} }`", "",
         "## Models (test PR-AUC)", "", "| Model | Mean | SD over data seeds |", "|---|---:|---:|"]
    L += [f"| {m} | {r.mean():.4f} | {r.std():.4f} |" for m, r in per.loc[per.mean(axis=1).sort_values(ascending=False).index].iterrows()]
    L += ["", "## Paired comparisons", "",
          "Difference and 95% CI are for the 3-run ensemble, averaged over data seeds (14-day blocks). "
          "With 5 seeds the smallest possible two-sided Wilcoxon p is 0.0625. CIs are not corrected for multiple comparisons.", "",
          "| A | B | A - B | 95% CI | Seeds favouring A | Wilcoxon p |", "|---|---|---:|---|---:|---:|"]
    L += [f"| {r.model_a} | {r.model_b} | {r.ensemble_diff:+.4f} | {ci([r.ci_lo, r.ci_hi], 4)} | {r.seeds_favouring_a}/5 | {r.wilcoxon_p:.4f} |" for r in st.itertuples()]
    L += ["", "## Explainers", "",
          f"Node-days per explainer: {fr.n.iloc[0]}. CIs resample whole nodes. 'Change' is the absolute change in predicted "
          f"probability after deleting the top {REMOVE_K} edges; 'gain' is that minus deleting random edges.", "",
          "| Explainer | AUROC vs true edges | 95% CI | vs dependency weight (95% CI) | Precision@1 | Change | Gain over random (95% CI) |",
          "|---|---:|---|---|---:|---:|---|"]
    L += [f"| {r.explainer} | {r.auroc:.3f} | [{r.auroc_ci[0]:.3f}, {r.auroc_ci[1]:.3f}] | {r.vs_dep_weight:+.3f} {ci(r.vs_dep_ci)} | {r.prec1:.3f} | {r.abs_change:.3f} | {r.gain_over_random:+.3f} {ci(r.gain_ci)} |" for r in fr.itertuples()]
    L += ["", f"Attention-rollout stability between independently initialised models (Spearman within node): "
          f"{np.mean(list(stab.values())):.3f} (range {min(stab.values()):.3f} to {max(stab.values()):.3f}).", ""]
    (RES / "week5c_summary.md").write_text("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int)
    p.add_argument("--cfg")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    if a.seed:
        return run_seed(a.seed, json.loads(a.cfg))
    cfg_path = WORK / "gat_cfg.json"
    if a.summary_only:
        return summarise(json.loads(cfg_path.read_text()))
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = tune()
    cfg_path.write_text(json.dumps(cfg))
    print("GATv2 config:", cfg, flush=True)

    def go(s):
        with open(WORK / f"log_{s}.txt", "w") as f:
            subprocess.run([sys.executable, "-m", "graphsense.run_week5_corrected", "--seed", str(s),
                            "--cfg", json.dumps(cfg)], check=True, stdout=f, stderr=subprocess.STDOUT)
        print("done seed", s, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, [42, 43, 44, 45, 46]))
    summarise(cfg)


if __name__ == "__main__":
    main()

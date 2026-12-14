"""Week 7: a minimal closed loop, replayed over the test period.

Three feedback paths from the project objectives, each with a control:

1. Outcomes retrain the model. Every 30 days the model is refitted using outcomes that
   are already known (an alert raised on day t is only resolved on day t+7).
     static     trained once on the training split
     refit      trained once on training + validation (control: more data, no feedback)
     feedback   refit + outcomes of the 10 highest-ranked facilities reviewed each day
     full       refit + outcomes of every facility (upper reference)
   Replayed in the original world and after the world changes to severe macro shocks.

2. Model risk tells the LLM which articles to read first when it can only read 20%.

3. Analyst corrections improve the LLM prompt: its mistakes on half of the paraphrased
   headlines become examples, and the other half is used for testing.

Usage: python -m graphsense.closed_loop   (run run_week7 first; it builds the shock world)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from graphsense.data import load_dataset
from graphsense.features import build_tabular_splits
from graphsense.llm import LocalLLM
from graphsense.news_extraction import MODELS, SCHEMA, SYSTEM
from graphsense.run_week7 import SEEDS, XGB_CFG, fit_xgb, healthy, make_world
from graphsense.stats import stratified_block_bootstrap_ci
from graphsense.utils import get_project_root

ROOT = get_project_root()
RES = ROOT / "results"
H, EVERY, TOP = 7, 30, 10
FSET = "node_neighbour_v2"


def fit_fixed(X: np.ndarray, y: np.ndarray, trees: int, seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(n_estimators=trees, n_jobs=4, random_state=seed,
                             scale_pos_weight=float((len(y) - y.sum()) / max(y.sum(), 1)), **XGB_CFG[FSET]).fit(X, y)


def replay(train_data, live_data, seed: int) -> dict:
    """Scores for each policy on the healthy test node-days of `live_data`."""
    static = fit_xgb(train_data, FSET, seed)
    trees = static.best_iteration + 1
    sp = build_tabular_splits(train_data, FSET)
    (Xa, ya), (Xb, yb) = healthy(sp["train"]), healthy(sp["val"])
    X0, y0 = np.vstack([Xa, Xb]), np.concatenate([ya, yb])
    te = build_tabular_splits(live_data, FSET)["test"]
    ok = te["disrupted_now"] == 0
    X, y, day = te["X"][ok], te["y_onset"][ok], te["days"][ok]
    refit = fit_fixed(X0, y0, trees, seed)
    P = {"static": static.predict_proba(X)[:, 1], "refit": refit.predict_proba(X)[:, 1]}
    start = int(day.min())
    for policy in ("feedback", "full"):
        model, p, reviewed = refit, np.zeros(len(y)), np.zeros(len(y), bool)
        for a in range(start, int(day.max()) + 1, EVERY):
            if a > start:
                known = day + H < a  # the 7-day outcome window closed before today
                use = known & reviewed if policy == "feedback" else known
                model = fit_fixed(np.vstack([X0, X[use]]), np.concatenate([y0, y[use]]), trees, seed)
            now = (day >= a) & (day < a + EVERY)
            p[now] = model.predict_proba(X[now])[:, 1]
            for d in np.unique(day[now]):
                i = np.where(day == d)[0]
                reviewed[i[np.argsort(-p[i])[:TOP]]] = True
        P[policy] = p
    return {"y": y, "day": day, "after": day >= start + EVERY, "P": P}


def window_pr_auc(r: dict, p: np.ndarray) -> float:
    """Mean PR-AUC inside each 30-day window, so score scales of different refits are never mixed."""
    win = (r["day"] - r["day"].min()) // EVERY
    return float(np.mean([average_precision_score(r["y"][win == w], p[win == w])
                          for w in np.unique(win[r["after"]]) if r["y"][win == w].any()]))


def triage(seed: int, share: float = 0.2) -> dict:
    """Share of articles about real problems among those read first, per 30-day window."""
    folder = ROOT / "data_large_v2" / f"seed_{seed}"
    data = load_dataset(folder)
    te = build_tabular_splits(data, FSET)["test"]
    risk = fit_xgb(data, FSET, seed).predict_proba(te["X"])[:, 1].reshape(-1, data.num_nodes)
    days = data.day_indices["test"]
    src, dst = data.edge_index.numpy()
    news = pd.read_csv(folder / "news.csv")
    news = news[news.day.isin(days)].copy()
    news["useful"] = news.phase.isin(["warning", "onset"])
    news["win"] = (news.day - days[0]) // EVERY
    # risk of the named facility or any of its direct customers, on the article's day
    news["risk"] = [risk[d - days[0], [n, *dst[src == n]]].max() for d, n in zip(news.day, news.node_id)]
    top = news.sort_values("risk", ascending=False).groupby("win", group_keys=False).apply(
        lambda g: g.head(max(1, int(round(share * len(g))))), include_groups=False)
    return dict(seed=seed, articles=len(news), base_rate=news.useful.mean(), risk_first=top.useful.mean(),
                recall=top.useful.sum() / news.useful.sum())


def prompt_feedback(model: str) -> dict:
    """Two-fold: errors on one half of the paraphrases become examples for the other half."""
    df = pd.read_csv(ROOT / "configs" / "news_paraphrases.csv", keep_default_na=False)
    text = [t.format(entity="Acme Ltd", country="the country") for t in df.text]
    gold = list(zip(df.event_type, df.phase))
    llm = LocalLLM(model, num_predict=60)

    def ask(system, t):
        d = llm.json(system, f"News: {t}", SCHEMA)["data"] or {}
        return d.get("event_type"), d.get("phase")

    before = [ask(SYSTEM, t) == g for t, g in zip(text, gold)]
    after = [False] * len(text)
    for fold in (0, 1):
        ex = [i for i in range(len(text)) if i % 2 == fold and not before[i]]
        shots = "\n".join(f'News: {text[i]}\n{{"event_type": "{gold[i][0]}", "phase": "{gold[i][1]}"}}' for i in ex)
        system = SYSTEM + ("\n\nCorrections from analysts:\n" + shots if ex else "")
        for i in range(len(text)):
            if i % 2 != fold:
                after[i] = ask(system, text[i]) == gold[i]
    b, a = np.array(before), np.array(after)
    return dict(model=model, n=len(b), before=b.mean(), after=a.mean(), fixed=int((~b & a).sum()), broken=int((b & ~a).sum()))


def main() -> None:
    rows, store = [], {}
    for seed in SEEDS:
        base = load_dataset(ROOT / "data_large_v2" / f"seed_{seed}")
        for world, live in (("unchanged", base), ("severe_macro", load_dataset(make_world(seed, "severe_macro")))):
            r = store[(world, seed)] = replay(base, live, seed)
            m = r["after"]
            for k, p in r["P"].items():
                rows.append(dict(world=world, seed=seed, policy=k, pr_auc=average_precision_score(r["y"][m], p[m]),
                                 window_pr_auc=window_pr_auc(r, p)))
        print("seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "week7_closed_loop.csv", index=False)
    tri = pd.DataFrame([triage(s) for s in SEEDS])
    tri.to_csv(RES / "week7_triage.csv", index=False)
    pf = pd.DataFrame([prompt_feedback(m) for m in MODELS])
    pf.to_csv(RES / "week7_prompt_feedback.csv", index=False)

    L = ["# Week 7b: minimal closed loop", "", "## 1. Outcomes retrain the model", "",
         f"XGBoost `{FSET}`, retrained every {EVERY} days. Scored from the first retraining onward. "
         "Differences are against `refit`, which has the same starting data but no feedback. The last two columns average "
         "PR-AUC within each 30-day window. They were added after seeing the first results, to check that mixing scores from "
         "different refits was not hiding a gain.", "",
         "| World | Policy | PR-AUC | Difference vs refit | 95% CI | Seeds better | Within-window PR-AUC | Seeds better |",
         "|---|---|---:|---:|---|---:|---:|---:|"]
    for world in ("unchanged", "severe_macro"):
        per = df[df.world == world].pivot(index="policy", columns="seed", values="pr_auc")
        win = df[df.world == world].pivot(index="policy", columns="seed", values="window_pr_auc")
        for k in ("static", "refit", "feedback", "full"):
            if k == "refit":
                L.append(f"| {world} | refit | {per.loc[k].mean():.4f} | | | | {win.loc[k].mean():.4f} | |")
                continue
            c = lambda f: np.concatenate([f(store[(world, s)])[store[(world, s)]["after"]] for s in SEEDS])
            g = np.concatenate([np.full(int(store[(world, s)]["after"].sum()), s) for s in SEEDS])
            est, lo, hi = stratified_block_bootstrap_ci(c(lambda r: r["y"]), c(lambda r: r["P"][k]),
                                                        c(lambda r: r["P"]["refit"]), c(lambda r: r["day"]), g)
            L.append(f"| {world} | {k} | {per.loc[k].mean():.4f} | {est:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {int((per.loc[k] > per.loc['refit']).sum())}/5 | "
                     f"{win.loc[k].mean():.4f} | {int((win.loc[k] > win.loc['refit']).sum())}/5 |")
    L += ["", "## 2. Model risk decides what the LLM reads", "",
          f"Reading 20% of articles, highest-risk first. Useful means a warning or onset article about a real event. "
          f"Averages over 5 seeds (about {tri.articles.mean():.0f} articles each).", "",
          "| | Share useful |", "|---|---:|", f"| Random order | {tri.base_rate.mean():.1%} |",
          f"| Highest risk first | {tri.risk_first.mean():.1%} (better in {int((tri.risk_first > tri.base_rate).sum())}/5 seeds) |", "",
          f"Reading 20% this way finds {tri.recall.mean():.1%} of the useful articles.", "",
          "## 3. Analyst corrections improve the prompt", "",
          "| Model | Headlines | Before | After | Fixed | Broken |", "|---|---:|---:|---:|---:|---:|"]
    L += [f"| `{r.model}` | {r.n} | {r.before:.1%} | {r.after:.1%} | {r.fixed} | {r.broken} |" for r in pf.itertuples()]
    L += ["", "Feedback here is simulated: reviewers are assumed to record outcomes correctly. No real users were involved.", ""]
    (RES / "week7_closed_loop_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

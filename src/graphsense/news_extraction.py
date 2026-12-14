"""Week 6: turn news text into structured events, and test whether that helps.

Pipeline: entity and country are linked by exact match against the node list; a local
LLM classifies event type and phase. Text is masked before classification, so each
distinct wording is classified once.

Only `headline` and `body` are read. The simulator's phase, event_type, sentiment,
source_reliability, event_id and is_true_event columns are used only for scoring.

Two test sets:
  templates    the simulator's own wording (only 28 distinct texts)
  paraphrases  configs/news_paraphrases.csv: 58 hand-written headlines in other words.
               They were written alongside this code, so treat them as a robustness
               check, not an independent benchmark.

Usage: python -m graphsense.news_extraction
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score

from graphsense.ablations import drop_news
from graphsense.data import load_dataset
from graphsense.features import build_tabular_splits
from graphsense.llm import LocalLLM
from graphsense.stats import stratified_block_bootstrap_ci, wilcoxon_paired
from graphsense.utils import get_project_root

ROOT = get_project_root()
RES = ROOT / "results"
TYPES = ["natural_disaster", "port_congestion", "labor_strike", "geopolitical", "cyberattack",
         "supplier_bankruptcy", "none"]
PHASES = ["warning", "onset", "recovery", "rumor", "noise"]
MODELS = ["qwen2.5:3b", "llama3.2:3b"]
SEEDS = [42, 43, 44, 45, 46]
ENTITY = re.compile(r"\b(?:RM|CS|MF|DC|RT)_\d{3}\b")

SCHEMA = {"type": "object", "required": ["event_type", "phase"], "additionalProperties": False,
          "properties": {"event_type": {"type": "string", "enum": TYPES},
                         "phase": {"type": "string", "enum": PHASES}}}
SYSTEM = """You classify supply-chain news. Return JSON with event_type and phase.

event_type: what kind of problem the text is about.
- natural_disaster: weather, flood, fire, earthquake
- port_congestion: ports, ships or containers delayed
- labor_strike: workers or unions stopping work
- geopolitical: government trade rules, sanctions, borders
- cyberattack: hacking, malware, IT systems
- supplier_bankruptcy: a company's debts, insolvency, credit
- none: ordinary business news with no supply problem

phase: the status of that problem.
- warning: credible sign it may happen, but it has not happened yet
- onset: it is happening now and operations are affected
- recovery: it is ending and operations are returning to normal
- rumor: the claim is unverified or from an unnamed source
- noise: there is no supply problem (use with event_type none)"""

_TYPE_RULES = [
    ("natural_disaster", r"storm|weather|flood|disaster"),
    ("port_congestion", r"\bport\b|backlogs? building|congestion"),
    ("labor_strike", r"strike|union|walk out"),
    ("geopolitical", r"trade restriction|export curb|sanction"),
    ("cyberattack", r"cyber|threat campaign|data breach"),
    ("supplier_bankruptcy", r"insolvency|credit agenc|financial trouble|liquidity"),
]
_PHASE_RULES = [
    ("rumor", r"unconfirmed|unverified|rumou?r|speculation|could not be independently"),
    ("recovery", r"returning to normal|restor|eases|ends|lifted|resumes|secure alternate"),
    ("warning", r"early indications|threatens|warn|under discussion|downgrade"),
]


def rule_classify(text: str) -> Dict[str, str]:
    """Keyword baseline, written by looking at the simulator's templates."""
    t = text.lower()
    etype = next((k for k, p in _TYPE_RULES if re.search(p, t)), "none")
    if etype == "none":
        return {"event_type": "none", "phase": "noise"}
    return {"event_type": etype, "phase": next((k for k, p in _PHASE_RULES if re.search(p, t)), "onset")}


def llm_classifier(llm: LocalLLM) -> Callable[[str], Dict[str, str]]:
    def f(text: str) -> Dict[str, str]:
        d = llm.json(SYSTEM, f"News: {text}", SCHEMA)["data"]
        if not d or d.get("event_type") not in TYPES or d.get("phase") not in PHASES:
            return {"event_type": "invalid", "phase": "invalid"}
        return d
    return f


def mask(text: str, countries: List[str]) -> str:
    text = ENTITY.sub("Acme Ltd", text)
    for c in sorted(countries, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(c)}\b", "the country", text)
    return text


def link(text: str, name_to_id: Dict[str, int]) -> int:
    """First node named in the text, or -1."""
    return next((name_to_id[m] for m in ENTITY.findall(text) if m in name_to_id), -1)


def score(df: pd.DataFrame) -> Dict[str, float]:
    return dict(n=len(df), type_acc=(df.event_type == df.p_type).mean(), phase_acc=(df.phase == df.p_phase).mean(),
                both_acc=((df.event_type == df.p_type) & (df.phase == df.p_phase)).mean(),
                phase_macro_f1=f1_score(df.phase, df.p_phase, labels=PHASES, average="macro", zero_division=0),
                invalid=(df.p_type == "invalid").mean())


def news_features(node: np.ndarray, day: np.ndarray, phase: np.ndarray, T: int, N: int,
                  edge_index: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Trailing 7-day article counts by phase, for the node and its 1- and 2-hop suppliers. [T, N, 12]."""
    A = np.zeros((N, N), np.float32)
    A[edge_index[1], edge_index[0]] = 1
    A2 = ((A @ A) > 0).astype(np.float32)
    cols, names = [], []
    for ph in PHASES[:4]:
        c = np.zeros((T, N), np.float32)
        ok = (phase == ph) & (node >= 0)
        np.add.at(c, (day[ok], node[ok]), 1)
        roll = pd.DataFrame(c).rolling(7, min_periods=1).sum().to_numpy(np.float32)
        for nm, v in (("own", roll), ("sup1", roll @ A.T), ("sup2", roll @ A2.T)):
            cols.append(v)
            names.append(f"text_{ph}_{nm}_7d")
    return np.stack(cols, -1), names


def downstream(classify: Dict[str, Callable[[str], Dict[str, str]]]) -> pd.DataFrame:
    """Does text-derived news help onset prediction? Same XGBoost config for every variant."""
    cfg = dict(max_depth=3, learning_rate=0.03, subsample=0.9, colsample_bytree=0.9, min_child_weight=1)
    rows, store = [], {}
    for seed in SEEDS:
        folder = ROOT / "data_large_v2" / f"seed_{seed}"
        d = load_dataset(folder)
        T, N = d.y_onset.shape
        news, nodes = pd.read_csv(folder / "news.csv"), pd.read_csv(folder / "nodes.csv")
        ids = dict(zip(nodes["name"], nodes["node_id"]))
        text = news.headline + ". " + news.body
        node = text.map(lambda t: link(t, ids)).to_numpy()
        masked = text.map(lambda t: mask(t, list(nodes.country.unique())))
        sp = build_tabular_splits(d, "node_neighbour_v2")
        names = sp["feature_names"]
        extra = {}
        for k, f in classify.items():
            table = {m: f(m)["phase"] for m in masked.unique()}
            extra[k] = news_features(node, news.day.to_numpy(), masked.map(table).to_numpy(), T, N,
                                     d.edge_index.numpy())[0]
        variants = {"no news": None, "simulator risk score": "sim", **{f"text: {k}": k for k in classify}}
        for v, k in variants.items():
            X = {}
            for s in ("train", "val", "test"):
                q = sp[s]
                ok = q["disrupted_now"] == 0
                x = q["X"] if k == "sim" else drop_news(q["X"], names)[0]
                if k not in (None, "sim"):
                    x = np.hstack([x, extra[k][q["days"], q["node_ids"]]])
                X[s] = (x[ok], q["y_onset"][ok], q["days"][ok])
            y = X["train"][1]
            m = xgb.XGBClassifier(n_estimators=250, early_stopping_rounds=20, eval_metric="aucpr", n_jobs=4,
                                  scale_pos_weight=float((len(y) - y.sum()) / y.sum()), random_state=seed, **cfg)
            m.fit(*X["train"][:2], eval_set=[X["val"][:2]], verbose=False)
            p = m.predict_proba(X["test"][0])[:, 1]
            rows.append(dict(seed=seed, variant=v, pr_auc=average_precision_score(X["test"][1], p)))
            store[(seed, v)] = (X["test"][1], p, X["test"][2])
    df = pd.DataFrame(rows)
    df.to_csv(RES / "week6_news_downstream.csv", index=False)
    per = df.pivot(index="variant", columns="seed", values="pr_auc")
    out = []
    for v in per.index:
        r = dict(variant=v, pr_auc=per.loc[v].mean(), sd=per.loc[v].std())
        if v != "no news":
            c = lambda vv, i: np.concatenate([store[(s, vv)][i] for s in SEEDS])
            g = np.concatenate([np.full(len(store[(s, v)][0]), s) for s in SEEDS])
            r["diff"], r["lo"], r["hi"] = stratified_block_bootstrap_ci(c(v, 0), c(v, 1), c("no news", 1), c(v, 2), g)
            r["wins"] = int((per.loc[v] > per.loc["no news"]).sum())
            r["p"] = wilcoxon_paired(per.loc[v], per.loc["no news"])[1]
        out.append(r)
    return pd.DataFrame(out)


def main() -> None:
    classify = {"rules": rule_classify}
    llms = {m: LocalLLM(m, num_predict=60) for m in MODELS}
    classify.update({m: llm_classifier(l) for m, l in llms.items()})

    folder = ROOT / "data_large_v2" / "seed_42"
    news, nodes = pd.read_csv(folder / "news.csv"), pd.read_csv(folder / "nodes.csv")
    countries = list(nodes.country.unique())
    news["text"] = (news.headline + ". " + news.body).map(lambda t: mask(t, countries))
    link_acc = ((news.headline + " " + news.body).map(
        lambda t: link(t, dict(zip(nodes["name"], nodes["node_id"])))) == news.node_id).mean()
    tmpl = news.drop_duplicates("text")[["text", "event_type", "phase"]]
    par = pd.read_csv(ROOT / "configs" / "news_paraphrases.csv", keep_default_na=False)
    par["text"] = [t.format(entity="Acme Ltd", country="the country") for t in par.text]

    rows, preds = [], []
    for name, f in classify.items():
        for ds, t in (("templates", tmpl), ("paraphrases", par)):
            p = t.text.map(f)
            t = t.assign(p_type=p.map(lambda x: x["event_type"]), p_phase=p.map(lambda x: x["phase"]),
                         method=name, dataset=ds)
            rows.append(dict(method=name, dataset=ds, **score(t)))
            preds.append(t)
        print(name, "classified", flush=True)
    sc = pd.DataFrame(rows)
    sc.to_csv(RES / "week6_news_extraction.csv", index=False)
    pr = pd.concat(preds)
    pr.to_csv(RES / "week6_news_predictions.csv", index=False)
    dn = downstream(classify)
    dn.to_csv(RES / "week6_news_downstream_summary.csv", index=False)

    L = ["# Week 6a: LLM news extraction", "",
         f"Models run locally through Ollama at temperature 0: {', '.join(f'`{m}` ({l.digest[:12]})' for m, l in llms.items())}.", "",
         f"Entity linking (exact match, seed 42, {len(news)} articles): {link_acc:.1%}.", "",
         "| Method | Test set | Texts | Event type | Phase | Both correct | Phase macro-F1 |", "|---|---|---:|---:|---:|---:|---:|"]
    L += [f"| {r.method} | {r.dataset} | {r.n} | {r.type_acc:.1%} | {r.phase_acc:.1%} | {r.both_acc:.1%} | {r.phase_macro_f1:.3f} |" for r in sc.itertuples()]
    L += ["", "The simulator has only 28 distinct news texts, and the keyword rules were written from them, so the template rows "
          "say little. The paraphrases were written alongside this code and deliberately avoid the template wording, which is hard on the "
          "rules by design; they are a robustness check, not an independent benchmark.", "",
          "## Does text-derived news help onset prediction?", "",
          "XGBoost, `node_neighbour_v2`, `data_large_v2`, 5 seeds, one fixed config. Differences are against the same model with no news.", "",
          "| News input | PR-AUC | SD | Difference | 95% CI | Seeds better | Wilcoxon p |", "|---|---:|---:|---:|---|---:|---:|"]
    for r in dn.sort_values("pr_auc", ascending=False).itertuples():
        tail = "| | | | |" if r.variant == "no news" else f"| {r.diff:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {int(r.wins)}/5 | {r.p:.4f} |"
        L.append(f"| {r.variant} | {r.pr_auc:.4f} | {r.sd:.4f} {tail}")
    L += ["", "The simulator's risk score is computed from its hidden sentiment and reliability values; the text variants use only the article text.", ""]
    (RES / "week6_news_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

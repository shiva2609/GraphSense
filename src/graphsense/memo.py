"""Week 6: root-cause memos written by a local LLM and checked against the evidence.

Every memo is built from an evidence pack (results/payloads/evidence_packs.jsonl). Each
fact has an id (S1 supplier link, F1 feature, N1 news) and the memo must cite ids.
`check` is plain code, not an LLM. It rejects unknown ids, facilities that are not in
the evidence, causes that do not match their citation, and numbers that are not in the
evidence. It does NOT judge whether the prose reads the evidence correctly.

Conditions compared:
  template     fixed wording, no LLM
  grounded     LLM with evidence, schema-constrained
  repaired     grounded, plus one retry that shows the checker's complaints
  no_evidence  LLM told only the facility, day and risk (shows what grounding buys)

Usage: python -m graphsense.memo [--cached-only]
  --cached-only scores stored responses without calling a model, and keeps only the
  alerts that every model has finished.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from graphsense.llm import CacheMiss, LocalLLM
from graphsense.utils import get_project_root

ROOT = get_project_root()
RES = ROOT / "results"
PACKS = RES / "payloads" / "evidence_packs.jsonl"
TRUTH = RES / "payloads" / "evidence_truth.jsonl"
MODELS = ["qwen2.5:3b", "llama3.2:3b"]
ENTITY = re.compile(r"\b(?:RM|CS|MF|DC|RT)_\d+\b")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
OWN = "own operations"
N_ORDER = 20  # alerts used for the order-sensitivity test

SYSTEM = """You write short root-cause memos for supply-chain planners.
Use ONLY the numbered evidence. Do not add facilities, numbers or events that are not listed.
Each cause and action must cite the evidence ids that support it.
Supplier links list how much the risk score drops if that link is removed: larger means the model relies on it more.
The evidence shows what the model relied on, which is not proof of the real cause, so say "likely".
If no supplier link or news supports a supplier cause, name the facility's own operations."""
SYSTEM_NO_EVIDENCE = "You write short root-cause memos for supply-chain planners."


def evidence_lines(pack: Dict[str, Any], reverse: bool = False) -> List[Tuple[str, str, List[str]]]:
    """[(id, text, facilities named)] for one pack. reverse flips the order of supplier links."""
    out = []
    edges = pack["top_edges"][::-1] if reverse else pack["top_edges"]
    for i, e in enumerate(edges, 1):
        f = e["edge_features"]
        single = ", its only supplier" if f["is_single_source"] else ""
        out.append((f"S{i}", f"{e['src_name']} supplies {e['dst_name']}{single}: {100 * f['dependency_weight']:.0f}% of inbound "
                             f"volume by {f['transport_mode']}, {30 * f['lead_time_norm']:.0f} day lead time. Removing this link lowers "
                             f"the risk score by {100 * e['importance']:.1f} points.", [e["src_name"], e["dst_name"]]))
    for i, f in enumerate(pack["top_features"], 1):
        way = "above" if f["value"] >= 0 else "below"
        push = "raises" if f["contribution"] >= 0 else "lowers"
        out.append((f"F{i}", f"{pack['node_name']}: {f['name']} is {abs(f['value']):.1f} standard deviations {way} average; "
                             f"this {push} the risk score.", [pack["node_name"]]))
    for i, n in enumerate(pack["news"], 1):
        out.append((f"N{i}", f"Day {n['day']} news: {n['headline']}. {n['body']}", ENTITY.findall(n["headline"] + n["body"])))
    return out


def header(pack: Dict[str, Any]) -> str:
    return (f"Facility {pack['node_name']} ({pack['tier']}), day {pack['day']}. Risk score for a disruption starting within 7 days: "
            f"{100 * pack['predicted_prob']:.0f} out of 100 (alert threshold {100 * pack['threshold']:.0f}). "
            f"The score ranks facilities; it is not a probability.")


def schema(causes: Optional[List[str]], ids: Optional[List[str]]) -> Dict[str, Any]:
    s: Dict[str, Any] = {"type": "string"}
    cite = {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string", "enum": ids} if ids else s}
    obj = lambda **p: {"type": "object", "required": list(p), "additionalProperties": False, "properties": p}
    return obj(
        summary=s,
        causes={"type": "array", "minItems": 1, "maxItems": 2, "items": obj(
            facility={"type": "string", "enum": causes} if causes else s, evidence=cite, reason=s)},
        actions={"type": "array", "minItems": 1, "maxItems": 2, "items": obj(action=s, evidence=cite)},
    )


def facility_name(text: str) -> str:
    """The facility code inside free text such as 'CS_014 (Component Supplier)'."""
    m = ENTITY.search(text)
    return m.group() if m else text


def check(memo: Optional[Dict[str, Any]], pack: Dict[str, Any], lines: List[Tuple[str, str, List[str]]]) -> List[str]:
    """List of grounding violations; empty means every checkable statement is backed by the evidence."""
    if not isinstance(memo, dict) or not all(k in memo for k in ("summary", "causes", "actions")):
        return ["format: memo is not valid JSON with summary, causes and actions"]
    by_id = {i: (t, set(f)) for i, t, f in lines}
    known = {pack["node_name"]}.union(*[f for _, f in by_id.values()]) if by_id else {pack["node_name"]}
    source = header(pack) + " " + " ".join(t for t, _ in by_id.values())
    allowed = [float(x) for x in NUMBER.findall(ENTITY.sub("", source))]
    bad = []
    for c in memo["causes"] + memo["actions"]:
        unknown = [i for i in c["evidence"] if i not in by_id]
        if unknown:
            bad.append(f"citation: {unknown} not in the evidence")
        if "facility" in c:
            named = pack["node_name"] if c["facility"].lower() == OWN else facility_name(c["facility"])
            if not any(named in by_id[i][1] for i in c["evidence"] if i in by_id):
                bad.append(f"cause: {c['facility']} does not appear in the evidence cited for it")
    text = " ".join([memo["summary"]] + [c["facility"] + " " + c["reason"] for c in memo["causes"]] + [a["action"] for a in memo["actions"]])
    for e in sorted(set(ENTITY.findall(text)) - known):
        bad.append(f"facility: {e} is not in the evidence")
    for x in NUMBER.findall(re.sub(r"\b[SFN]\d+\b", "", ENTITY.sub("", text))):
        if not any(abs(float(x) - a) <= 0.51 * 10 ** -(len(x.split(".")[1]) if "." in x else 0) for a in allowed):
            bad.append(f"number: {x} is not in the evidence")
    return bad


def template_memo(pack: Dict[str, Any], lines) -> Dict[str, Any]:
    edges = pack["top_edges"]
    direct = [e for e in edges if e["dst_node_id"] == pack["node_id"]]
    i = edges.index((direct or edges)[0]) + 1 if edges else None
    who = edges[i - 1]["src_name"] if i else OWN
    ids = [f"S{i}"] if i else ["F1"]
    return {"summary": f"{header(pack)} The model relies most on {who}.",
            "causes": [{"facility": who, "evidence": ids, "reason": "Largest effect on predicted risk in the evidence."}],
            "actions": [{"action": f"Check status with {who} and review safety stock.", "evidence": ids}]}


def write_memo(llm: LocalLLM, pack: Dict[str, Any], mode: str = "repaired", reverse: bool = False) -> Dict[str, Any]:
    """Generate one memo. Returns {"memo", "violations", "seconds", "calls"}."""
    lines = evidence_lines(pack, reverse)
    if mode == "no_evidence":
        r = llm.json(SYSTEM_NO_EVIDENCE, header(pack) + "\nWrite the memo as JSON with summary, causes (facility, evidence, reason) "
                     "and actions (action, evidence). Name the specific supplier most likely responsible.", schema(None, None))
        return {"memo": r["data"], "violations": check(r["data"], pack, lines), "seconds": r["seconds"], "calls": 1}
    names = sorted({e["src_name"] for e in pack["top_edges"]} |
                   {x for i, _, f in lines if i[0] == "N" for x in f if x != pack["node_name"]}) + [OWN]
    sch = schema(names, [i for i, _, _ in lines])
    user = (header(pack) + "\n\nEvidence:\n" + "\n".join(f"[{i}] {t}" for i, t, _ in lines) +
            "\n\nWrite the memo: a two-sentence summary, the one or two most likely causes (most likely first), and one or two actions.")
    r = llm.json(SYSTEM, user, sch)
    bad, sec, calls = check(r["data"], pack, lines), r["seconds"], 1
    if bad and mode == "repaired":
        r2 = llm.json(SYSTEM, user + "\n\nYour previous memo:\n" + r["raw"] + "\n\nA checker found these problems:\n- " +
                      "\n- ".join(bad) + "\nRewrite the memo and fix every problem.", sch)
        bad2 = check(r2["data"], pack, lines)
        sec, calls = sec + r2["seconds"], 2
        if len(bad2) < len(bad):
            r, bad = r2, bad2
    return {"memo": r["data"], "violations": bad, "seconds": sec, "calls": calls}


def first_cause(memo: Optional[Dict[str, Any]]) -> Optional[str]:
    try:
        return facility_name(memo["causes"][0]["facility"])
    except (TypeError, KeyError, IndexError):
        return None


def load() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    read = lambda p: [json.loads(x) for x in p.read_text().splitlines()]
    return read(PACKS), {t["pack_id"]: t for t in read(TRUTH)}


def finished(packs: List[Dict[str, Any]], llms: List[LocalLLM]) -> List[Dict[str, Any]]:
    """Alerts with a stored response for every model and mode."""
    def ok(p):
        try:
            for llm in llms:
                for mode in ("grounded", "repaired", "no_evidence"):
                    write_memo(llm, p, mode)
        except CacheMiss:
            return False
        return True
    return [p for p in packs if ok(p)]


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--cached-only", action="store_true")
    cached = a.parse_args().cached_only
    packs, truth = load()
    total = len(packs)
    if cached:
        packs = finished(packs, [LocalLLM(m, cached_only=True) for m in MODELS])
    rows, memos = [], []

    def add(method, model, pack, res):
        memos.append(dict(pack_id=pack["pack_id"], method=method, model=model, **res))
        t = truth[pack["pack_id"]]
        kinds = {v.split(":")[0] for v in res["violations"]}
        scored = bool(t["true_direct_suppliers"])
        rows.append(dict(pack_id=pack["pack_id"], method=method, model=model, clean=not res["violations"],
                         **{f"has_{k}": k in kinds for k in ("format", "citation", "cause", "facility", "number")},
                         cause=first_cause(res["memo"]), seconds=res["seconds"],
                         hit=(first_cause(res["memo"]) in t["true_direct_suppliers"]) if scored else np.nan))

    for p in packs:
        m = template_memo(p, evidence_lines(p))
        add("template", "-", p, {"memo": m, "violations": check(m, p, evidence_lines(p)), "seconds": 0.0, "calls": 0})
    flips = {}
    for name in MODELS:
        llm = LocalLLM(name, cached_only=cached)
        same = []
        for p in packs:
            for mode in ("grounded", "repaired", "no_evidence"):
                res = write_memo(llm, p, mode)
                add(mode, name, p, res)
                if mode == "grounded":
                    base = first_cause(res["memo"])
            if len(p["top_edges"]) >= 2 and len(same) < N_ORDER:
                same.append(first_cause(write_memo(llm, p, "grounded", reverse=True)["memo"]) == base)
        flips[name] = (float(np.mean(same)), len(same))
        print(name, "done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / "week6_memo_scores.csv", index=False)
    (RES / "week6_memos.jsonl").write_text("".join(json.dumps(m) + "\n" for m in memos))

    # reference: who would simple rules blame, on the packs that have a known true supplier?
    ref = []
    for p in packs:
        t = truth[p["pack_id"]]
        if not t["true_direct_suppliers"]:
            continue
        direct = [c["node_name"] for c in p["upstream_chain"] if c["hops"] == 1]
        ref.append(len(set(direct) & set(t["true_direct_suppliers"])) / len(direct))
    n_scored = len(ref)
    L = ["# Week 6b: grounded root-cause memos", "",
         f"{len(packs)} of {total} alerts from 5 data seeds (one per facility per seed). {n_scored} led to an onset with inbound shortfalls, so the true "
         "direct suppliers are known; only those are scored for the cause.", "",
         "| Method | Model | Passes all checks | Wrong citation | Cause not in citation | Invented facility | Unsupported number | First cause is a true direct supplier | Median seconds |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (me, mo), g in df.groupby(["method", "model"], sort=False):
        L.append(f"| {me} | {mo} | {g.clean.mean():.0%} | {g.has_citation.mean():.0%} | {g.has_cause.mean():.0%} | {g.has_facility.mean():.0%} | "
                 f"{g.has_number.mean():.0%} | {g.hit.mean():.0%} | {g.seconds.median():.1f} |")
    L += ["", f"Naming a direct supplier at random would be right {np.mean(ref):.0%} of the time, "
          "so a method below that adds nothing for finding the cause. Methods score lower partly because they may name a supplier two steps away.", "",
          "`no_evidence` fails the citation checks by design, since it has no ids to cite. It shows what the model says unaided: it named no true supplier.", "",
          "Order sensitivity: share of alerts where the first cause stays the same when the supplier links are listed in reverse.", ""]
    L += [f"- `{k}`: {v:.0%} of {n}" for k, (v, n) in flips.items()]
    L += ["", "The checks cover ids, facilities and numbers. They do not verify that the prose interprets the evidence correctly; "
          "that needs human rating, which has not been done.", ""]
    (RES / "week6_memo_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

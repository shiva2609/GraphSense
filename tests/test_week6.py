"""Week 6: news linking, rule baseline, feature causality, and the memo checker."""

import numpy as np

from graphsense.memo import check, evidence_lines, template_memo
from graphsense.news_extraction import link, mask, news_features, rule_classify

PACK = {
    "pack_id": "x", "node_id": 2, "node_name": "MF_003", "tier": "Manufacturer", "day": 100,
    "predicted_prob": 0.81, "threshold": 0.6,
    "top_edges": [{"src_name": "CS_001", "dst_name": "MF_003", "dst_node_id": 2, "importance": 0.123,
                   "edge_features": {"dependency_weight": 0.7, "lead_time_norm": 0.1, "is_single_source": 0,
                                     "transport_mode": "sea"}}],
    "top_features": [{"name": "inventory_days", "value": -1.5, "contribution": 0.4}],
    "upstream_chain": [],
    "news": [{"news_id": 1, "day": 98, "headline": "Workers at CS_001 in India walk out; production halted", "body": "x"}],
}


def _memo(**kw):
    m = {"summary": "MF_003 has a risk score of 81.", "causes": [{"facility": "CS_001", "evidence": ["S1"], "reason": "It supplies 70%."}],
         "actions": [{"action": "Call CS_001.", "evidence": ["N1"]}]}
    m.update(kw)
    return m


def test_checker_accepts_supported_and_rejects_unsupported():
    lines = evidence_lines(PACK)
    assert check(_memo(), PACK, lines) == []
    assert check(template_memo(PACK, lines), PACK, lines) == []
    kinds = lambda m: {v.split(":")[0] for v in check(m, PACK, lines)}
    assert kinds(_memo(summary="RM_009 failed.")) == {"facility"}
    assert kinds(_memo(summary="Risk is 93%.")) == {"number"}
    assert kinds(_memo(actions=[{"action": "Act.", "evidence": ["S9"]}])) == {"citation"}
    assert kinds(_memo(causes=[{"facility": "CS_001", "evidence": ["F1"], "reason": "x"}])) == {"cause"}
    assert kinds(None) == {"format"}


def test_evidence_text_has_no_ground_truth_fields():
    text = " ".join(t for _, t, _ in evidence_lines(PACK))
    for word in ("event_id", "is_true_event", "phase", "sentiment", "y_onset"):
        assert word not in text


def test_linking_masking_and_rules():
    t = "Workers at CS_001 in India walk out; production halted"
    assert link(t, {"CS_001": 7}) == 7 and link("nothing here", {"CS_001": 7}) == -1
    assert "CS_001" not in mask(t, ["India"]) and "India" not in mask(t, ["India"])
    assert rule_classify(t) == {"event_type": "labor_strike", "phase": "onset"}


def test_news_features_are_causal_and_follow_supply_direction():
    ei = np.array([[0, 1], [1, 2]])  # 0 supplies 1 supplies 2
    f, names = news_features(np.array([0]), np.array([10]), np.array(["onset"]), 30, 3, ei)
    col = lambda n: f[:, :, names.index(n)]
    assert f[:10].sum() == 0
    assert col("text_onset_own_7d")[10:17, 0].all() and col("text_onset_own_7d")[17, 0] == 0
    assert col("text_onset_sup1_7d")[10, 1] == 1 and col("text_onset_sup2_7d")[10, 2] == 1
    assert col("text_onset_sup1_7d")[10, 0] == 0


def test_checker_reads_facility_codes_inside_free_text():
    lines = evidence_lines(PACK)
    ok = {"facility": "CS_001 (Component Supplier)", "evidence": ["S1"], "reason": "x"}
    assert check(_memo(causes=[ok]), PACK, lines) == []
    bad = {"facility": "RM_999", "evidence": ["S1"], "reason": "x"}
    assert {"cause", "facility"} == {v.split(":")[0] for v in check(_memo(causes=[bad]), PACK, lines)}


def test_cached_only_mode_never_calls_the_model(tmp_path, monkeypatch):
    import pytest

    import graphsense.llm as llm

    def post(path, body=None, timeout=0):
        assert path == "/api/tags", "model was called"
        return {"models": [{"name": "m", "digest": "d"}]}

    monkeypatch.setattr(llm, "_post", post)
    with pytest.raises(llm.CacheMiss):
        llm.LocalLLM("m", cache_dir=tmp_path, cached_only=True).json("s", "u", {})

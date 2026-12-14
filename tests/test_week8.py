"""Week 8: the demo is one offline file, and its embedded data cannot break out of the script tag."""

import json
import re

import pytest

from graphsense.demo import interval_chart
from graphsense.utils import get_project_root

PAGE = get_project_root() / "results" / "demo.html"


def test_interval_chart_escapes_and_lists_every_row():
    out = interval_chart([("a<b", .1, .0, .2), ("c", -.1, -.2, .0)], "x")
    assert "a&lt;b" in out and "a<b" not in out and out.count("<circle") == 2


def test_demo_is_self_contained():
    if not PAGE.exists():
        pytest.skip("run python -m graphsense.demo first")
    s = PAGE.read_text()
    assert not re.search(r"(?:src|href)=[\"']?(?:https?:)?//", s) and "fetch(" not in s
    body = s.split("const DATA=", 1)[1]
    data, _ = json.JSONDecoder().raw_decode(body)
    assert len(data) >= 20 and all(d["lines"] and "truth" in d for d in data)

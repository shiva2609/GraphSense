"""Minimal client for a local Ollama server, with an on-disk response cache.

Only localhost is contacted. Responses are cached by (model digest, prompt, schema,
options), so a re-run reproduces the stored results without calling the model.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from graphsense.utils import get_project_root

URL = "http://localhost:11434"


class LLMError(RuntimeError):
    pass


class CacheMiss(LLMError):
    """Raised in cached-only mode when a prompt has no stored response."""


def _post(path: str, body: Optional[Dict[str, Any]] = None, timeout: int = 300) -> Dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except (urllib.error.URLError, TimeoutError) as e:
        raise LLMError(f"Ollama call failed ({e}). Is `ollama serve` running?") from e


class LocalLLM:
    """Deterministic (temperature 0, fixed seed) JSON generation from one local model."""

    def __init__(self, model: str = "qwen2.5:3b", cache_dir: Optional[Path] = None, num_predict: int = 500,
                 cached_only: bool = False) -> None:
        self.model, self.cached_only = model, cached_only
        self.options = {"temperature": 0, "seed": 42, "num_predict": num_predict, "num_ctx": 8192}
        self.cache = (cache_dir or get_project_root() / "results" / "llm_cache") / model.replace(":", "_")
        self.cache.mkdir(parents=True, exist_ok=True)
        tags = {m["name"]: m["digest"] for m in _post("/api/tags")["models"]}
        if model not in tags:
            raise LLMError(f"Model '{model}' is not installed. Available: {sorted(tags)}")
        self.digest = tags[model]

    def json(self, system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Return {"data": parsed JSON or None, "raw": str, "seconds": float}."""
        body = {"model": self.model, "stream": False, "options": self.options, "format": schema,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        key = hashlib.sha256(json.dumps([self.digest, body], sort_keys=True).encode()).hexdigest()[:24]
        f = self.cache / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        if self.cached_only:
            raise CacheMiss(key)
        t0 = time.time()
        raw = _post("/api/chat", body)["message"]["content"]
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = None
        rec = {"data": data, "raw": raw, "seconds": round(time.time() - t0, 3)}
        f.write_text(json.dumps(rec))
        return rec

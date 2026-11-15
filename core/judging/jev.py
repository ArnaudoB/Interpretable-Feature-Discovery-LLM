"""Thin client for TypeSafe's Jev ("System One") typed-question endpoint, with the repo cache.

``POST https://api.typesafe.ai/v1/systemone`` (docs.typesafe.ai/api, read 2026-11-11):

* request: ``{"model", "state", "questions": {name: question}}`` with a Bearer key;
* a ``score`` question is ``{"type": "score", "instructions": ..., "criteria": [level_0, ...]}``
  (2-10 ordered levels; the level number is the array index);
* response: ``{"model", "answers": {name: {"type", "score", "legend", "probabilities",
  "confidence"}}, "usage": {"input_tokens", "output_tokens"}}``; ``score`` is
  sum(level x P(level)); only input tokens are billed;
* 429 (rate limit) and 529 (overloaded) are retried with exponential backoff; 400/401/413/422
  are not;
* no batch endpoint, no sampling parameters.

Every call is cached in the repo format (:mod:`core.judging.cache`): ``text`` holds the
``answers`` JSON and ``usage`` the token counts, so a scoring run replays offline exactly like
the OpenAI cells. The spec's ``model`` must be a pinned version (e.g. ``jev-1.13.0``): a
response served by any other version raises and is not cached.

The text being scored goes only in ``state``; questions are built from feature definitions
alone (a scored text can then never rewrite a question).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import os
import time
from dataclasses import dataclass, field

from core.judging import cache
from core.judging.cache import request_hash

log = logging.getLogger(__name__)

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_ENDPOINT = "typesafe:/v1/systemone"
RETRY_STATUS = {429, 500, 502, 503, 504, 529}


@dataclass(frozen=True)
class JevSpec:
    custom_id: str
    model: str
    state: str
    questions: dict
    cache_version: str = "v1"
    endpoint: str = JEV_ENDPOINT
    meta: dict = field(default_factory=dict, compare=False)

    def canonical(self) -> dict:
        return {"endpoint": self.endpoint, "model": self.model, "state": self.state,
                "questions": self.questions, "cache_version": self.cache_version}

    def cache_key(self) -> str:
        return request_hash(self.canonical())

    def body(self) -> dict:
        return {"model": self.model, "state": self.state, "questions": self.questions}


class JevError(RuntimeError):
    def __init__(self, status: int | None, detail: str):
        super().__init__(f"jev {status}: {detail[:300]}")
        self.status = status


class JevClient:
    """HTTP client; ``transport`` lets tests substitute an ``httpx.MockTransport``."""

    def __init__(self, api_key: str | None = None, *, url: str = JEV_URL, timeout: float = 120.0,
                 transport=None):
        import httpx
        key = api_key or os.environ.get("TYPESAFE_API_KEY")
        if not key:
            raise SystemExit("TYPESAFE_API_KEY is not set (add it to .env at the repository root)")
        self.url = url
        self._http = httpx.Client(timeout=timeout, transport=transport,
                                  headers={"Authorization": f"Bearer {key}",
                                           "Content-Type": "application/json"})

    def post(self, body: dict) -> dict:
        import httpx
        try:
            r = self._http.post(self.url, json=body)
        except httpx.TransportError as exc:          # timeouts, connection resets
            raise JevError(None, f"transport: {exc}") from exc
        if r.status_code != 200:
            raise JevError(r.status_code, r.text)
        return r.json()


def _record(spec: JevSpec, resp: dict | None, error: str | None = None) -> dict:
    return {"request_hash": spec.cache_key(), "custom_id": spec.custom_id, "model": spec.model,
            "endpoint": spec.endpoint,
            "text": json.dumps(resp["answers"], ensure_ascii=False) if resp else "",
            "usage": (resp or {}).get("usage") or {}, "source": "realtime", "batch_id": None,
            "served_model": (resp or {}).get("model"), "error": error}


def call(client: JevClient, spec: JevSpec, *, tries: int = 8, base: float = 2.0) -> dict:
    """One call with backoff on 429/529/5xx/transport errors; returns a cache record."""
    for attempt in range(tries):
        try:
            resp = client.post(spec.body())
            break
        except JevError as exc:
            if attempt < tries - 1 and (exc.status is None or exc.status in RETRY_STATUS):
                time.sleep(base * (2 ** attempt))
                continue
            raise
    if resp.get("model") != spec.model:
        raise JevError(200, f"served model {resp.get('model')!r} != pinned {spec.model!r}")
    missing = set(spec.questions) - set(resp.get("answers") or {})
    if missing:
        raise JevError(200, f"answers missing for {sorted(missing)[:5]}")
    return _record(spec, resp)


def run_concurrent(client: JevClient, specs, cache_dir, *, max_workers: int = 8,
                   progress_every: int = 200, log_fn=print) -> tuple[int, list]:
    """Call every uncached spec in a thread pool; cache successes; return (n_called, errors)."""
    todo = [s for s in specs if cache.get(cache_dir, s.cache_key()) is None]
    todo = list({s.cache_key(): s for s in todo}.values())
    errors, done = [], 0

    def work(s):
        rec = call(client, s)
        cache.put(cache_dir, s.cache_key(), rec)
        return rec

    with cf.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = {ex.submit(work, s): s for s in todo}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception as exc:  # noqa: BLE001  (reported, left uncached, retried on re-run)
                errors.append((futs[f].custom_id, str(exc)[:300]))
            done += 1
            if done % progress_every == 0 or done == len(todo):
                log_fn(f"[jev] {done}/{len(todo)} called, {len(errors)} errors")
    return len(todo), errors


def expected_score(probabilities: dict) -> float:
    """sum(level x P(level)) / sum(P) over the string-keyed level probabilities."""
    tot = sum(float(p) for p in probabilities.values())
    return sum(int(k) * float(p) for k, p in probabilities.items()) / tot


def parse_scores(text: str, names, n_levels: int) -> dict:
    """``{name: {"score", "expected", "probs": [p_0..p_{n-1}], "confidence"}}``; raises on a
    missing answer, a non-score answer, or probabilities that do not cover the levels."""
    ans = json.loads(text)
    out = {}
    for n in names:
        a = ans[n]
        if a.get("type") != "score":
            raise ValueError(f"{n}: answer type {a.get('type')!r}")
        probs = a["probabilities"]
        if set(probs) != {str(i) for i in range(n_levels)}:
            raise ValueError(f"{n}: levels {sorted(probs)}")
        p = [float(probs[str(i)]) for i in range(n_levels)]
        out[n] = {"score": float(a["score"]), "expected": expected_score(probs), "probs": p,
                  "confidence": a.get("confidence")}
    return out

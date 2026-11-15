"""Token ledger and spending cap shared by the HypotheSAEs and LLooM adapters.

Neither library logs token usage, so the adapters route every API response through
:meth:`UsageLog.record`. Costs are reported on two bases:

``real``
    What OpenAI bills: list prices (checked 2026-11-09), Batch API at half price, cached
    input at the cached rate. This is the basis the spending cap is enforced on.
``paper``
    The Batch-API-equivalent basis of Table 1: ``core.judging.pricing`` prices
    (the rates used for the costs reported in the paper) times ``BATCH_DISCOUNT``, whatever
    transport was actually used. Comparable to the paper.

Pure Python on purpose: the LLooM environment imports it too (numpy 2.0, no pandas pin).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

#: USD per 1M tokens: (input, cached input, output). List prices, OpenAI pricing page,
#: checked 2026-11-09. The embedding endpoint has no output tokens.
LIST_PRICES = {
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "text-embedding-3-large": (0.13, 0.13, 0.0),
}
#: Table 1 basis (``core.judging.pricing.DEFAULT_PRICES``), copied so the LLooM env needs no
#: repo import; the H/L scripts assert these equal ``core.judging.pricing.price_for``.
PAPER_PRICES = {
    "gpt-5.4-mini": (0.25, 2.00),
    "gpt-5.4": (2.50, 10.00),
    "text-embedding-3-large": (0.13, 0.0),
}
BATCH_DISCOUNT = 0.5


def _family(model: str, table: dict) -> str:
    cands = sorted((k for k in table if model.startswith(k)), key=len, reverse=True)
    if not cands:
        raise KeyError(f"no price for model {model!r}")
    return cands[0]


def real_usd(model, input_tokens, output_tokens, cached_tokens=0, batch=False) -> float:
    pin, pcache, pout = LIST_PRICES[_family(model, LIST_PRICES)]
    fresh = max(0, input_tokens - cached_tokens)
    usd = (fresh * pin + cached_tokens * pcache + output_tokens * pout) / 1e6
    return usd * (BATCH_DISCOUNT if batch else 1.0)


def paper_usd(model, input_tokens, output_tokens) -> float:
    pin, pout = PAPER_PRICES[_family(model, PAPER_PRICES)]
    return (input_tokens * pin + output_tokens * pout) / 1e6 * BATCH_DISCOUNT


class BudgetExceeded(RuntimeError):
    """Raised BEFORE a call once a step's real spend reached its cap."""


class UsageLog:
    """Thread-safe append-only usage ledger for one step, with a real-USD cap.

    Each record: step, model, transport (sync|batch), input/cached/output/reasoning
    tokens, and both USD bases. Written as JSON lines to ``path`` as it goes, so a crash
    loses nothing; :meth:`summary` aggregates.
    """

    def __init__(self, path, step: str, cap_usd: float | None = None, estimate_usd=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.step, self.cap, self.estimate = step, cap_usd, estimate_usd
        self._lock = threading.Lock()
        self.records: list[dict] = []
        self.blocked = 0
        if self.path.exists():      # resume: earlier records of this step count toward the cap
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("step") == step:
                        self.records.append(r)

    @property
    def spent(self) -> float:
        return sum(r["usd_real"] for r in self.records)

    def check(self) -> None:
        if self.cap is not None and self.spent >= self.cap:
            with self._lock:
                self.blocked += 1
            raise BudgetExceeded(f"[{self.step}] real spend ${self.spent:.2f} reached cap "
                                 f"${self.cap:.2f}; call blocked")

    def record(self, model: str, input_tokens: int, output_tokens: int, *, cached_tokens=0,
               reasoning_tokens=0, transport="sync", n_requests=1, meta=None) -> dict:
        r = {"step": self.step, "t": time.time(), "model": model, "transport": transport,
             "n": n_requests, "input_tokens": int(input_tokens or 0),
             "cached_tokens": int(cached_tokens or 0), "output_tokens": int(output_tokens or 0),
             "reasoning_tokens": int(reasoning_tokens or 0)}
        r["usd_real"] = real_usd(model, r["input_tokens"], r["output_tokens"],
                                 r["cached_tokens"], batch=(transport == "batch"))
        r["usd_paper"] = paper_usd(model, r["input_tokens"], r["output_tokens"])
        if meta:
            r["meta"] = meta
        with self._lock:
            self.records.append(r)
            with self.path.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
        return r

    def record_openai_usage(self, model: str, usage, transport="sync", meta=None) -> dict:
        """Record a Responses-API or chat-completions ``usage`` object/dict."""
        def g(o, k, default=0):
            if o is None:
                return default
            return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)
        inp = g(usage, "input_tokens", None)
        if inp is None:                                    # chat-completions naming
            inp = g(usage, "prompt_tokens")
            out = g(usage, "completion_tokens")
            det_in, det_out = g(usage, "prompt_tokens_details", None), \
                g(usage, "completion_tokens_details", None)
        else:
            out = g(usage, "output_tokens")
            det_in, det_out = g(usage, "input_tokens_details", None), \
                g(usage, "output_tokens_details", None)
        return self.record(model, inp, out, cached_tokens=g(det_in, "cached_tokens") or 0,
                           reasoning_tokens=g(det_out, "reasoning_tokens") or 0,
                           transport=transport, meta=meta)

    def summary(self) -> dict:
        by = {}
        for r in self.records:
            k = (r["model"], r["transport"])
            a = by.setdefault(k, {"model": r["model"], "transport": r["transport"], "requests": 0,
                                  "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
                                  "reasoning_tokens": 0, "usd_real": 0.0, "usd_paper": 0.0})
            a["requests"] += r.get("n", 1)
            for f in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens",
                      "usd_real", "usd_paper"):
                a[f] += r[f]
        rows = list(by.values())
        return {"step": self.step, "usd_real": sum(a["usd_real"] for a in rows),
                "usd_paper": sum(a["usd_paper"] for a in rows), "cap_usd": self.cap,
                "estimate_usd": self.estimate, "blocked_calls": self.blocked, "by_model": rows}


def with_net_retry(fn, *a, tries: int = 120, wait_s: float = 60.0, **kw):
    """Call ``fn`` retrying transient network/API failures (DNS outage, 5xx, 429) for up to
    ``tries * wait_s`` seconds. Used around Batch submit/poll/download only: those calls are
    idempotent (a resubmission can only happen if the create call itself never returned)."""
    import time
    import openai
    transient = (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError,
                 openai.InternalServerError)
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except transient as e:
            if i == tries - 1:
                raise
            print(f"[net-retry] {type(e).__name__}; retry {i + 1}/{tries} in {wait_s:.0f}s",
                  flush=True)
            time.sleep(wait_s)

"""Cost bases for Experiment 4: the OpenAI models of :mod:`core.baselines.ledger`, Jev and Claude.

The OpenAI prices are those of ``core.baselines.ledger`` and ``core.judging.pricing``, shared
with the other experiments; Jev and Claude are priced here. TypeSafe bills input tokens only, $42 per billion
(docs.typesafe.ai/models, read 2026-11-11), with no batch tier, so its list and paper bases
coincide.
"""
from __future__ import annotations

from core.judging import pricing
from core.judging.stages import record_usd

#: USD per 1M tokens (input, output) for Jev versions.
JEV_PRICES = {"jev-1.13.0": (0.042, 0.0), "jev-1.14.0": (0.042, 0.0)}

#: Anthropic first-party list prices, USD per 1M tokens: ((input, output) for prompts of at most
#: 100K tokens, (input, output) above), from Anthropic's published model pricing, read
#: 2026-11-11. The Message Batches API halves every token price.
CLAUDE_PRICES = {"claude-haiku-5-5": ((0.10, 0.50), (0.50, 2.50))}
CLAUDE_LONG_PROMPT = 100_000
CLAUDE_BATCH_DISCOUNT = 0.5


def is_jev(model: str) -> bool:
    return str(model).startswith("jev-")


def jev_usd(model: str, input_tokens: float) -> float:
    return JEV_PRICES[model][0] * float(input_tokens) / 1e6


def is_claude(model: str) -> bool:
    return str(model).startswith("claude-")


def claude_usd(model: str, input_tokens: float, output_tokens: float, batch: bool = False) -> float:
    short, long_ = CLAUDE_PRICES[model]
    pin, pout = short if input_tokens <= CLAUDE_LONG_PROMPT else long_
    usd = (float(input_tokens) * pin + float(output_tokens) * pout) / 1e6
    return usd * (CLAUDE_BATCH_DISCOUNT if batch else 1.0)


def record_usd_ext(rec: dict) -> tuple[float, float]:
    """(real, paper) USD of one cache record, Jev and Claude included (for both, paper = real)."""
    if is_claude(rec.get("model", "")):
        u = rec.get("usage") or {}
        usd = claude_usd(rec["model"], u.get("input_tokens", 0) or 0, u.get("output_tokens", 0) or 0,
                         batch=bool(rec.get("batch_id")))
        return usd, usd
    if is_jev(rec.get("model", "")):
        usd = jev_usd(rec["model"], (rec.get("usage") or {}).get("input_tokens", 0) or 0)
        return usd, usd
    return record_usd(rec)


def estimate_usd_ext(model_counts: dict, in_tok: float, out_tok: float, batch: bool = True) -> float:
    """``core.judging.pricing.estimate_usd`` with the Jev prices passed as overrides (Jev has
    no batch tier, so its share is never discounted)."""
    jev = {m: n for m, n in model_counts.items() if is_jev(m)}
    rest = {m: n for m, n in model_counts.items() if not is_jev(m)}
    return (pricing.estimate_usd(jev, in_tok, out_tok, overrides=JEV_PRICES, batch=False)
            + pricing.estimate_usd(rest, in_tok, out_tok, batch=batch))

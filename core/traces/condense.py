"""Deterministic condensation of agent execution traces into judge-sized text.

A trace is a list of :class:`Message` (speaker, text). Condensation never merges, reorders
or deduplicates messages -- repeated steps and restarts must stay visible -- it only:

1. strips noise from every raw line (:func:`strip_noise`): ANSI escape codes, a leading
   timestamp, and a caller-supplied logger-prefix pattern;
2. truncates any single message longer than ``max_chars`` to its first ``head`` and last
   ``tail`` characters around an explicit ``[... N characters omitted ...]`` marker
   (:func:`truncate_block`);
3. renders the messages as ``[speaker]: text`` blocks (:func:`render`);
4. if the rendering still exceeds ``cap`` tokens, keeps the first and last ``keep * cap``
   tokens around an explicit ``[... N tokens omitted ...]`` marker (:func:`cap_tokens`).

The tokenizer is injected (``encode``/``decode`` callables), so this module needs no
tokenizer package; :func:`tiktoken_codec` builds one from ``tiktoken`` when it is installed.
Every step reports whether it fired, for the per-framework condensation statistics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TIMESTAMP_RE = re.compile(
    r"^\s*\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?\s*(?:-\s*)?")


@dataclass(frozen=True)
class Message:
    speaker: str
    text: str


def strip_noise(line: str, prefix_re: re.Pattern | None = None) -> str:
    """Remove ANSI codes, one leading timestamp and (optionally) a logger prefix."""
    line = ANSI_RE.sub("", line)
    line = TIMESTAMP_RE.sub("", line, count=1)
    if prefix_re is not None:
        line = prefix_re.sub("", line, count=1)
    return line


def truncate_block(text: str, max_chars: int = 2000, head: int = 1200, tail: int = 400) -> tuple[str, bool]:
    """``(text, fired)``: head + marker + tail when ``len(text) > max_chars``."""
    if len(text) <= max_chars:
        return text, False
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}", True


def render(messages: Iterable[Message]) -> str:
    """One ``[speaker]: text`` block per message, blank line between blocks."""
    return "\n\n".join(f"[{m.speaker}]: {m.text}" for m in messages)


def cap_tokens(text: str, encode: Callable[[str], list], decode: Callable[[list], str],
               cap: int = 12000, keep: float = 0.45) -> tuple[str, bool, int]:
    """``(text, fired, n_tokens_before)``: first and last ``keep*cap`` tokens past the cap."""
    toks = encode(text)
    n = len(toks)
    if n <= cap:
        return text, False, n
    k = int(keep * cap)
    return (f"{decode(toks[:k])}\n[... {n - 2 * k} tokens omitted ...]\n{decode(toks[-k:])}",
            True, n)


def condense(messages: list[Message], *, encode, decode, max_chars: int = 2000, head: int = 1200,
             tail: int = 400, cap: int = 12000, keep: float = 0.45) -> tuple[str, dict]:
    """Steps 2-4 on already noise-stripped messages; returns ``(text, stats)``."""
    out, n_trunc = [], 0
    for m in messages:
        t, fired = truncate_block(m.text.strip("\n"), max_chars, head, tail)
        n_trunc += fired
        out.append(Message(m.speaker, t))
    text = render(out)
    text, capped, n_pre = cap_tokens(text, encode, decode, cap, keep)
    return text, {"n_messages": len(messages), "n_truncated_blocks": n_trunc,
                  "hit_truncate": n_trunc > 0, "tokens_precap": n_pre, "hit_cap": capped,
                  "tokens_final": len(encode(text)) if capped else n_pre}


def tiktoken_codec(name: str = "o200k_base"):
    """``(encode, decode)`` from tiktoken; raises ImportError if it is not installed."""
    import tiktoken
    enc = tiktoken.get_encoding(name)
    return (lambda s: enc.encode(s, disallowed_special=())), enc.decode

"""Tolerant criterion-name matching for pointwise panels scored on baseline-generated criteria.

The pointwise scorers (CMV ``07_score_pointwise``, Exp 1 ``07d``) align a returned panel to the
criteria by EXACT name. Our own criteria have short names; HypotheSAEs hypotheses are long
sentences, and gpt-5.4-mini echoes some of them back slightly altered:

* a hypothesis that literally contains ``\\"`` (an escape left in by the interpreter's output)
  comes back with plain quotes -- so it never matches, on every panel;
* a name without final punctuation comes back with a trailing ``:`` or ``.``;
* a name whose definition is the same sentence comes back as ``"<name>: <name>"``.

``canonicalize`` rewrites the ``name`` fields of a response to the canonical names when they
match after this normalization, and leaves every other name (and every score) untouched, so the
shipped parser/validator then applies unchanged. Nothing else is fuzzy-matched.
"""
from __future__ import annotations

import json


def norm(s: str) -> str:
    s = s.replace('\\"', '"').replace("“", '"').replace("”", '"').strip()
    return s.rstrip(":.;, ").strip()


def _lookup(g: str, table: dict[str, str]) -> str | None:
    n = norm(g)
    if n in table:
        return table[n]
    # "<name>: <name or definition>" -> try every ": " split, left part first
    i = g.find(": ")
    while i != -1:
        left = norm(g[:i])
        if left in table:
            return table[left]
        i = g.find(": ", i + 1)
    return None


def canonicalize(text: str, names: list[str]) -> tuple[str, int]:
    """(text with name fields mapped to canonical names, number of names rewritten).

    Returns the input unchanged if it is not a parseable ``{"criteria": [...]}`` panel.
    """
    t = text.strip()
    if t.startswith("```"):
        t = t[t.find("{"):t.rfind("}") + 1]
    try:
        obj = json.loads(t)
        items = obj.get("criteria")
    except (json.JSONDecodeError, AttributeError):
        return text, 0
    if not isinstance(items, list):
        return text, 0
    exact = set(names)
    table = {norm(n): n for n in names}
    fixed = 0
    for it in items:
        if not (isinstance(it, dict) and isinstance(it.get("name"), str)):
            continue
        g = it["name"].strip()
        if g in exact:
            continue
        c = _lookup(g, table)
        if c is not None:
            it["name"] = c
            fixed += 1
    return (json.dumps(obj, ensure_ascii=False) if fixed else text), fixed

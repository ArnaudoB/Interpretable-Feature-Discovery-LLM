"""LLooM on CMV: concept generation on exactly the documents our discovery saw. API stage.

Runs in LLooM's own environment (``environment/lloom-requirements.txt``); every LLM call is
cached in raw/lloom/llm_cache.jsonl, so a re-run with the same library version replays it. The
session pickle the library writes (raw/lloom/cmv_session.pkl) holds the API key: keep it local.

    python scripts/25_lloom_generate.py --smoke     # API, tiny: 6 documents, n_synth=1, no selection
    python scripts/25_lloom_generate.py             # API: the primary run

Input: the 300 training exchanges of the discovery cell (raw/cells/feature_discovery_root,
150 pairs), each as the ``[OP VIEW] ... [CHALLENGE] ...`` block the judge saw (Prompt 12;
``core.cmv.items.format_item_text``). No label is shown to LLooM.
Seed (same framing as our judge prompt): see SEED below.
Generation: ``gen(seed=SEED, params=<auto-suggested>, n_synth=2)`` on the documented
``debug=True`` path (the only one that runs Review), then ``select_auto(max_concepts=29)``
(K = |D| = 29); if LLooM yields <= 29 concepts all are kept. OP-side concepts (describing only
the OP's post, which cancel within a matched pair) are then dropped by the rule in
``op_side()``; every decision is listed in the output.

Writes results/lloom/concepts.json and raw/lloom/ (session pickle, usage ledger).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT.parents[1]
sys.path.insert(0, str(ROOT))
from core.baselines import lloom_adapter as LA  # noqa: E402
from core.baselines.ledger import UsageLog  # noqa: E402

DOCS = EXPERIMENT / "raw/cells/feature_discovery_root/results/graph/essays.parquet"
RAW = EXPERIMENT / "raw" / "lloom"
OUT = EXPERIMENT / "results" / "lloom"
SEED = ("qualities of the challenger's reply that bear on whether the original poster's view "
        "gets changed (not the topic)")
K = 29
RANDOM_SEED = 0
EST = 3.0                          # USD estimate
SMOKE_CAP = 1.0

_OP = re.compile(r"\b(OP|OP's|original poster|original post|poster's (?:view|post|claim)|"
                 r"\[OP VIEW\])\b", re.I)
_REPLY = re.compile(r"\b(challenger|challenge|reply|replies|response|responds|commenter|"
                    r"counter-?argument|rebuttal|\[CHALLENGE\])\b", re.I)


def op_side(name: str, prompt: str) -> bool:
    """OP-side = refers to the OP / the post and never to the reply / the challenger."""
    t = f"{name} {prompt}"
    return bool(_OP.search(t)) and not _REPLY.search(t)


def load_key() -> str:
    from core.openai_client import load_env
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (nor in .env); this stage needs the API.")
    return os.environ["OPENAI_API_KEY"]


async def run(smoke: bool) -> int:
    key = load_key()
    docs = pd.read_parquet(DOCS)[["item_id", "text"]]
    assert len(docs) == 300 and docs.item_id.is_unique
    if smoke:
        docs = docs.sample(6, random_state=0)
    step = "gen_smoke" if smoke else "gen"
    log = UsageLog(RAW / "usage.jsonl", step, cap_usd=SMOKE_CAP if smoke else 1.5 * EST,
                   estimate_usd=None if smoke else EST)
    LA.non_interactive()
    LA.use_cache(RAW / "llm_cache.jsonl")
    if not smoke:
        LA.use_batch(RAW / "batch", key)
    sess = LA.make_session(docs, "text", "item_id", key, log, RANDOM_SEED)
    params = sess.auto_suggest_parameters()
    gen_error, n_synth_done = None, 1 if smoke else 2
    try:
        await sess.gen(seed=SEED, params=params, n_synth=1 if smoke else 2, debug=True)
    except Exception as e:  # noqa: BLE001
        # A later synthesis round can crash inside the library (UMAP cannot embed fewer
        # points than its spectral init needs when an earlier round yields very few
        # concepts). gen() clears self.concepts at the start of each round, so fall back to
        # the last completed round, recorded in concept_history.
        gen_error = f"{type(e).__name__}: {e}"[:600]
        done = sorted(k for k, v in sess.concept_history.items() if v)
        if not done:
            raise
        sess.concepts = sess.concept_history[done[-1]]
        n_synth_done = done[-1] + 1
        print(f"gen failed in a later round ({gen_error}); using round {n_synth_done}", flush=True)
    if log.blocked:
        raise SystemExit(f"aborted: {log.blocked} calls blocked by the cap, "
                         f"{LA.STATE['failures']} failed calls; spent ${log.spent:.2f}")
    concepts = list(sess.concepts.values())
    sel = None
    if not smoke:
        if len(concepts) <= K:
            for c in concepts:
                c.active = True
            sel = {"n_generated": len(concepts), "max_concepts": K, "n_selected": len(concepts),
                   "random_fallback_fired": False, "note": "<= K concepts: all kept, no select_auto"}
        else:
            sel = await LA.run_select_auto(sess, K)
    rows = []
    for c in sess.concepts.values():
        side = op_side(c.name, c.prompt)
        rows.append({"id": c.id, "name": c.name, "inclusion_prompt": c.prompt,
                     "example_ids": list(c.example_ids), "selected": bool(c.active),
                     "op_side": side, "kept": bool(c.active) and not side})
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        sess.save(str(RAW), "cmv_session_smoke" if smoke else "cmv_session")
    except Exception as e:      # noqa: BLE001  (pickling widgets etc. must not lose the run)
        print(f"session pickle failed: {e}")
    out = {"provenance": LA.provenance(), "seed_term": SEED, "random_seed": RANDOM_SEED,
           "params": params, "gen_error": gen_error, "n_synth_completed": n_synth_done,
           "llm_failures": LA.STATE["failures"], "cache_hits": LA.STATE["cache_hits"],
           "n_batches": len(LA.STATE["batch_ids"]), "n_synth": 1 if smoke else 2, "documents": {
               "source": str(DOCS.relative_to(EXPERIMENT)), "n": len(docs),
               "format": "[OP VIEW] title/body [CHALLENGE] reply (Prompt 12 block)"},
           "selection": sel, "op_side_rule": op_side.__doc__,
           "n_kept": sum(r["kept"] for r in rows), "concepts": rows,
           "retries": LA.STATE["retries"], "failures": LA.STATE["failures"],
           "cost": log.summary()}
    path = (RAW / "concepts_smoke.json") if smoke else (OUT / "concepts.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({"n_concepts": len(rows), "n_kept": out["n_kept"], "selection": sel,
                      "cost": log.summary()}, indent=1, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    return asyncio.run(run(ap.parse_args().smoke))


if __name__ == "__main__":
    raise SystemExit(main())

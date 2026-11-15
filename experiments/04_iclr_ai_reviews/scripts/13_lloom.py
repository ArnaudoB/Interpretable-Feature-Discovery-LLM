"""Step 13: LLooM baseline on exactly the documents our discovery saw (API).

    python scripts/13_lloom.py --smoke     # API, tiny: 6 documents, n_synth=1, no selection
    python scripts/13_lloom.py             # API: the run behind L

Runs in LLooM's own environment (``text_lloom==0.8.2.1``, which pins ``openai<2`` and
``numba<0.61``, so numpy<2.1); see ``core/baselines/lloom_adapter.py``.

Input: the 300 discovery reviews (150 training papers x 2), as the normalized text the judge saw.
No label is shown to LLooM. Seed term: SEED below. Generation:
``gen(seed=SEED, params=<auto-suggested>, n_synth=2)`` on the ``debug=True`` path, then
``select_auto(max_concepts=|D|)``; if LLooM yields <= |D| concepts all are kept (CMV rule).
Features: name = concept name, definition = its inclusion prompt (CMV L+PW); scored by Jev in
step 10 (L+J). L-native is not run.

It reads paths directly instead of importing ``_config`` (LLooM's environment is not the
repository's). The full-run estimate comes from the smoke (pipeline.yaml
``lloom.gen_est_usd``); the run is capped at 1.5 x it. Every LLM response is appended to
``raw/lloom/llm_cache.jsonl`` and read back for an identical request; the clustering step
requests ``text-embedding-3-large`` vectors. The key is ``OPENAI_API_KEY`` (environment, or
``.env`` at the repository root).

Writes results/lloom/{concepts.json, usage_summary.json}, results/features/L.json and
raw/lloom/{llm_cache.jsonl, usage.jsonl} (the Batch files under raw/lloom/batch/ are not part
of the outputs).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT.parents[1]
sys.path.insert(0, str(ROOT))
from core.baselines import lloom_adapter as LA  # noqa: E402
from core.baselines.ledger import UsageLog  # noqa: E402

RAW = EXPERIMENT / "raw" / "lloom"
OUT = EXPERIMENT / "results" / "lloom"
FEATURES = EXPERIMENT / "results" / "features"
SEED = "how the review is written and how it evaluates the paper (not the paper's topic)"
RANDOM_SEED = 0
SMOKE_CAP = 1.0


def load_key() -> str:
    """``OPENAI_API_KEY`` from the environment, or from ``.env`` at the repository root."""
    if not os.environ.get("OPENAI_API_KEY"):
        from core.openai_client import load_env

        load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (nor in .env at the repository root)")
    return os.environ["OPENAI_API_KEY"]


async def run(smoke: bool) -> int:
    key = load_key()
    K = int(json.loads((FEATURES / "D.json").read_text())["n_features"])
    est = (yaml.safe_load((EXPERIMENT / "pipeline.yaml").read_text()).get("lloom") or {}).get("gen_est_usd")
    if not smoke and est is None:
        raise SystemExit("no estimate: run --smoke, then set lloom.gen_est_usd in pipeline.yaml")
    items = pd.read_parquet(EXPERIMENT / "results/splits/discovery_items.parquet")
    R = pd.read_parquet(EXPERIMENT / "results/items/reviews.parquet").set_index("item_id")
    docs = pd.DataFrame({"item_id": items.item_id, "text": R.loc[items.item_id, "text"].to_numpy()})
    assert len(docs) == 300 and docs.item_id.is_unique
    if smoke:
        docs = docs.sample(6, random_state=0)
    log = UsageLog(RAW / "usage.jsonl", "L_gen_smoke" if smoke else "L_gen",
                   cap_usd=SMOKE_CAP if smoke else 1.5 * float(est), estimate_usd=None if smoke else est)
    LA.non_interactive()
    LA.use_cache(RAW / "llm_cache.jsonl")
    if not smoke:
        LA.use_batch(RAW / "batch", key)
    sess = LA.make_session(docs, "text", "item_id", key, log, RANDOM_SEED)
    params = sess.auto_suggest_parameters()
    gen_error, n_synth_done = None, 1 if smoke else 2
    try:
        await sess.gen(seed=SEED, params=params, n_synth=1 if smoke else 2, debug=True)
    except Exception as e:  # noqa: BLE001  (CMV: fall back to the last completed round)
        gen_error = f"{type(e).__name__}: {e}"[:600]
        done = sorted(k for k, v in sess.concept_history.items() if v)
        if not done:
            raise
        sess.concepts = sess.concept_history[done[-1]]
        n_synth_done = done[-1] + 1
    if log.blocked:
        raise SystemExit(f"aborted: {log.blocked} calls blocked by the cap; spent ${log.spent:.2f}")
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
    rows = [{"id": c.id, "name": c.name, "inclusion_prompt": c.prompt, "example_ids": list(c.example_ids),
             "selected": bool(c.active)} for c in sess.concepts.values()]
    RAW.mkdir(parents=True, exist_ok=True)
    out = {"provenance": LA.provenance(), "seed_term": SEED, "random_seed": RANDOM_SEED, "params": params,
           "gen_error": gen_error, "n_synth_completed": n_synth_done, "selection": sel,
           "n_kept": sum(r["selected"] for r in rows), "concepts": rows,
           "retries": LA.STATE["retries"], "failures": LA.STATE["failures"], "cost": log.summary()}
    path = (RAW / "concepts_smoke.json") if smoke else (OUT / "concepts.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str))
    if not smoke:
        kept = [r for r in rows if r["selected"]]
        seen, names = {}, []
        for r in kept:
            seen[r["name"]] = seen.get(r["name"], 0) + 1
            names.append(r["name"] if seen[r["name"]] == 1 else f"{r['name']} ({seen[r['name']]})")
        FEATURES.mkdir(parents=True, exist_ok=True)
        (FEATURES / "L.json").write_text(json.dumps({
            "n_features": len(kept), "source": "LLooM concepts; name = concept name, definition = inclusion prompt",
            "criteria": [{"name": n, "definition": r["inclusion_prompt"]} for n, r in zip(names, kept)]}, indent=2))
        s = log.summary()
        (OUT / "usage_summary.json").write_text(json.dumps({"usd_real": s.get("usd_real", 0.0),
                                                            "usd_paper": s.get("usd_paper", 0.0)}, indent=2))
    print(json.dumps({"n_concepts": len(rows), "n_kept": out["n_kept"], "selection": sel,
                      "cost": log.summary()}, indent=1, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    return asyncio.run(run(ap.parse_args().smoke))


if __name__ == "__main__":
    raise SystemExit(main())

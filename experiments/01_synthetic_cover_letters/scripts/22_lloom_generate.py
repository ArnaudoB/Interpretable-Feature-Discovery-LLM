"""LLooM on the letters: concept generation, and LLooM's own (L-native) scoring. API stage.

Runs in LLooM's own environment (``environment/lloom-requirements.txt``); every LLM call is
cached in raw/lloom/llm_cache.jsonl, so a re-run with the same library version replays it.

    python scripts/22_lloom_generate.py gen   --run primary [--smoke]
    python scripts/22_lloom_generate.py score --run primary [--smoke]     # L-native (primary only)
    python scripts/22_lloom_generate.py gen   --run noseed | seed1 | seed2  # sensitivity runs

Runs:
  primary  seed term SEED, random seed 0
  noseed   no seed term, random seed 0            (does the framing matter?)
  seed1/2  seed term SEED, random seeds 1 and 2   (generation variance)
Generation: ``gen(seed=..., params=<auto-suggested>, n_synth=1)`` on the documented
``debug=True`` path, then ``select_auto(max_concepts=21)`` (K = Ours); if LLooM yields <= 21
concepts all are kept.
L-native: LLooM ``score(df=letters, batch_size=5, get_highlights=True)`` -> 5-level scores
(A..E -> 1, .75, .5, .25, 0); ``score`` reloads the session that ``gen`` pickles. The
sensitivity runs are scored by 23_lloom_scorecard.py with the 07d 0-10 scorer instead.
Our judge also saw the full job posting; LLooM gets only the seed term.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT))
from core.baselines import lloom_adapter as LA  # noqa: E402
from core.baselines.ledger import UsageLog  # noqa: E402

RAW = EXP / "raw" / "lloom"
OUT = EXP / "results" / "lloom"
SEED = ("qualifications and qualities that make the cover letter a stronger application for the "
        "advertised software-engineering security role")
RUNS = {"primary": (SEED, 0), "noseed": (None, 0), "seed1": (SEED, 1), "seed2": (SEED, 2)}
K = 21
EST = {"gen": 1.5, "score": 3.0}     # USD estimates per run
SMOKE_CAP = 1.0


def load_key() -> str:
    from core.openai_client import load_env
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (nor in .env); this stage needs the API.")
    return os.environ["OPENAI_API_KEY"]


def docs() -> pd.DataFrame:
    L = pd.read_parquet(EXP / "results" / "letters.parquet")[["letter_id", "text"]]
    assert len(L) == 200 and L.letter_id.is_unique
    return L


def _tag(run, smoke):
    return f"{run}_smoke" if smoke else run


async def gen(run: str, smoke: bool) -> int:
    key = load_key()
    seed_term, rseed = RUNS[run]
    d = docs()
    if smoke:
        d = d.sample(6, random_state=0)
    log = UsageLog(RAW / "usage.jsonl", f"gen_{_tag(run, smoke)}",
                   cap_usd=SMOKE_CAP if smoke else 1.5 * EST["gen"],
                   estimate_usd=None if smoke else EST["gen"])
    LA.non_interactive()
    LA.use_cache(RAW / "llm_cache.jsonl")
    if not smoke:
        LA.use_batch(RAW / "batch", key)
    sess = LA.make_session(d, "text", "letter_id", key, log, rseed)
    params = sess.auto_suggest_parameters()
    gen_error, n_synth_done = None, 1
    try:
        await sess.gen(seed=seed_term, params=params, n_synth=1, debug=True)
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
        raise SystemExit(f"aborted: {log.blocked} blocked, {LA.STATE['failures']} failed; "
                         f"spent ${log.spent:.2f}")
    concepts = list(sess.concepts.values())
    if smoke:
        sel = None
    elif len(concepts) <= K:
        for c in concepts:
            c.active = True
        sel = {"n_generated": len(concepts), "max_concepts": K, "n_selected": len(concepts),
               "random_fallback_fired": False, "note": "<= K concepts: all kept, no select_auto"}
    else:
        sel = await LA.run_select_auto(sess, K)
    rows = [{"id": c.id, "name": c.name, "inclusion_prompt": c.prompt,
             "example_ids": list(c.example_ids), "selected": bool(c.active)}
            for c in sess.concepts.values()]
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        sess.save(str(RAW), f"exp1_session_{_tag(run, smoke)}")
    except Exception as e:      # noqa: BLE001
        print(f"session pickle failed: {e}")
    out = {"provenance": LA.provenance(), "run": run, "seed_term": seed_term,
           "random_seed": rseed, "params": params, "gen_error": gen_error, "n_synth_completed": n_synth_done,
           "llm_failures": LA.STATE["failures"], "cache_hits": LA.STATE["cache_hits"],
           "n_batches": len(LA.STATE["batch_ids"]), "n_synth": 1,
           "documents": {"source": "results/letters.parquet", "n": len(d)},
           "selection": sel, "n_selected": sum(r["selected"] for r in rows), "concepts": rows,
           "retries": LA.STATE["retries"], "failures": LA.STATE["failures"],
           "cost": log.summary()}
    path = RAW / f"concepts_{_tag(run, smoke)}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    if run == "primary" and not smoke:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "concepts.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({"n_concepts": len(rows), "selection": sel, "cost": log.summary()},
                     indent=1, default=str))
    return 0


async def score(run: str, smoke: bool) -> int:
    import pickle
    key = load_key()
    log = UsageLog(RAW / "usage.jsonl", f"score_{_tag(run, smoke)}",
                   cap_usd=SMOKE_CAP if smoke else 1.5 * EST["score"],
                   estimate_usd=None if smoke else EST["score"])
    LA.non_interactive()
    LA.use_cache(RAW / "llm_cache.jsonl")
    if not smoke:
        LA.use_batch(RAW / "batch", key)
    seed_term, rseed = RUNS[run]
    d = docs()
    fresh = LA.make_session(d, "text", "letter_id", key, log, rseed)
    with open(RAW / f"exp1_session_{_tag(run, smoke)}.pkl", "rb") as fh:
        sess = pickle.load(fh)
    for attr in ("distill_model", "cluster_model", "synth_model", "score_model"):
        setattr(sess, attr, getattr(fresh, attr))
    if smoke:
        for c in sess.concepts.values():
            c.active = True
        d = d.sample(10, random_state=0)
    score_df = await sess.score(df=d, batch_size=5, get_highlights=True, debug=True)
    if log.blocked:
        raise SystemExit(f"aborted: {log.blocked} blocked, {LA.STATE['failures']} failed")
    score_df.to_parquet(RAW / f"lnative_scores_{_tag(run, smoke)}.parquet")
    n_na = int(score_df["score"].isna().sum())
    print(json.dumps({"rows": len(score_df), "nan": n_na, "cost": log.summary()}, indent=1,
                     default=str))
    (RAW / f"lnative_cost_{_tag(run, smoke)}.json").write_text(
        json.dumps({"cost": log.summary(), "rows": len(score_df), "retries": LA.STATE["retries"]},
                   indent=2, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gen", "score"])
    ap.add_argument("--run", choices=list(RUNS), default="primary")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.what == "score" and a.run != "primary":
        raise SystemExit("L-native scoring is defined for the primary run only")
    return asyncio.run((gen if a.what == "gen" else score)(a.run, a.smoke))


if __name__ == "__main__":
    raise SystemExit(main())

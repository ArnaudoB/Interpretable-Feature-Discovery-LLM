"""Step 10: score every feature set with Jev (TypeSafe ``jev-1.13.0``), the same scorer for all arms.

    python scripts/10_score_jev.py questions --set D          # offline: render the questions
    python scripts/10_score_jev.py smoke --yes --set D        # 1% of the reviews (>= 10), realtime
    python scripts/10_score_jev.py estimate --set all         # offline: cost from the smokes
    python scripts/10_score_jev.py run --yes --set D          # every review, chunked, spend-guarded
    python scripts/10_score_jev.py audit --set D | retry --yes --set D
    python scripts/10_score_jev.py collect --set all          # offline: cache -> score tables

Feature sets: D (``results/features/D.json``, step 08), P (``P.json``, step 09), H (``H.json``,
step 12), L (``L.json``, step 13). Dr+J needs no call: it is D+J's columns for Dr. Each set is
scored into its own cell (``jev_<set>``); the three additional versions' reviews are scored by
step 14b.

* One typed ``score`` question per feature, built from ``prompts/jev_score_template.md``: the
  feature's name and definition fill one template (instructions + 5 described levels: absent,
  slight, moderate, strong, pervasive), identical for every set. Question keys are ``f000``...
* The ``state`` is the normalized review text (step 03), and nothing else: review text never
  enters a question (prompt-injection hygiene).
* One request per (review, feature set), all of a set's questions in it (state tokens are paid
  once per request).
* The feature score is Jev's expected level, sum(level x P(level)) in [0, 4]; the full
  distribution is stored. ``collect`` checks that Jev's ``score`` equals the expectation from
  its probabilities.
* Jev has no batch endpoint: ``run`` calls realtime in chunks of ``CHUNK`` and stops when spend
  exceeds 1.5 x the pro-rata estimate.

Writes results/scores/{jev_<set>.parquet, jev_<set>_dist.parquet, jev_<set>_report.json} (and,
from the API stages, jev_estimate.json, jev_<set>_smoke.json, jev_<set>_run_ledger.json).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import _config as C
import _judge as J
from core.judging import cache
from core.judging import jev as JV
from core.reviews.costs import jev_usd

SETS = ("D", "P", "H", "L")
CHUNK = 500


def features(name: str) -> list[dict]:
    return C.read_json(C.FEATURES / f"{name}.json")["criteria"]


def questions(feats: list[dict]) -> dict:
    t = C.load_prompts("jev_score_template")
    pre = "question"
    out = {}
    for i, f in enumerate(feats):
        name, definition = f["name"].strip(), f["definition"].strip()
        out[f"f{i:03d}"] = {
            "type": "score",
            "instructions": C.fill(t[f"{pre}.instructions"], NAME=name, DEFINITION=definition),
            "criteria": [lv.replace("[[NAME]]", name.lower()) for lv in t[f"{pre}.levels"]]}
    return out


def cell_name(fset: str) -> str:
    return f"jev_{fset}"


def build_specs(fset: str):
    model = C.pipeline()["jev"]["model"]
    qs = questions(features(fset))
    R = pd.read_parquet(C.ITEMS / "reviews.parquet")
    return [JV.JevSpec(custom_id=f"jev:{fset}:{r.item_id}", model=model,
                       state=r.text, questions=qs, meta={"item_id": r.item_id})
            for r in R.sort_values("item_id").itertuples()]


def smoke_specs(specs):
    return J.smoke_sample(specs, frac=0.01, min_n=10, seed=0)


def parse_fn(n_q: int, n_levels: int):
    names = [f"f{i:03d}" for i in range(n_q)]
    return lambda text: JV.parse_scores(text, names, n_levels)


def client():
    C.load_keys()
    return JV.JevClient()


def run_guarded(specs, fset: str, est_per_spec: float | None) -> None:
    cache_dir = C.cell_cache(cell_name(fset))
    cl = client()
    workers = int(C.pipeline()["jev"]["workers"])
    ratio = float(C.pipeline()["budget"]["max_overspend_ratio"])
    ledger = []
    for i in range(0, len(specs), CHUNK):
        chunk = specs[i:i + CHUNK]
        t0 = time.time()
        n, errors = JV.run_concurrent(cl, chunk, cache_dir, max_workers=workers)
        recs = [r for r in (cache.get(cache_dir, s.cache_key()) for s in specs[: i + CHUNK]) if r]
        real, _ = J.spend(recs)
        est = (est_per_spec or 0.0) * len(recs)
        ledger.append({"chunk": i // CHUNK, "called": n, "errors": len(errors), "answered": len(recs),
                       "usd_real": real, "usd_estimate_prorata": est, "seconds": time.time() - t0})
        print(f"[run] chunk {i // CHUNK}: {n} called ({len(errors)} errors) in {time.time() - t0:.0f}s; "
              f"${real:.3f} vs ${est:.3f} pro rata", flush=True)
        C.write_json(C.SCORES / f"jev_{fset}_run_ledger.json", ledger)
        if est and real > ratio * est:
            print(f"[run] STOP: spend exceeds {ratio:g} x the estimate")
            return


def collect(specs, fset: str, allow_missing: bool) -> None:
    cache_dir = C.cell_cache(cell_name(fset))
    feats = features(fset)
    n_lv = int(C.pipeline()["jev"]["levels"])
    parse = parse_fn(len(feats), n_lv)
    recs = J.S.replay(specs, cache_dir, parse=parse, versions=J.RETRY_VERSIONS,
                      allow_missing=allow_missing, label=f"jev {fset}")
    names = [f["name"] for f in feats]
    wide, long, max_dev, served = [], [], 0.0, set()
    for s in specs:
        r = recs.get(s.custom_id)
        if r is None:
            continue
        served.add(r.get("served_model"))
        sc = parse(r["text"])
        row = {"item_id": s.meta["item_id"]}
        for k, (q, v) in enumerate(sc.items()):
            row[names[k]] = v["expected"]
            max_dev = max(max_dev, abs(v["expected"] - v["score"]))
            long.append({"item_id": s.meta["item_id"], "feature": names[k], "score": v["score"],
                         "expected": v["expected"], "confidence": v["confidence"],
                         **{f"p{j}": p for j, p in enumerate(v["probs"])}})
        wide.append(row)
    tag = fset
    C.SCORES.mkdir(parents=True, exist_ok=True)
    W = pd.DataFrame(wide)
    W.to_parquet(C.SCORES / f"jev_{tag}.parquet", index=False)
    pd.DataFrame(long).to_parquet(C.SCORES / f"jev_{tag}_dist.parquet", index=False)
    tokens = sum((r.get("usage") or {}).get("input_tokens", 0) for r in recs.values())
    rep = {"set": fset, "n_features": len(feats), "n_specs": len(specs),
           "n_scored": len(W), "n_missing": len(specs) - len(W), "served_models": sorted(map(str, served)),
           "max_abs_score_minus_expectation": max_dev, "input_tokens": tokens,
           "usd": jev_usd(C.pipeline()["jev"]["model"], tokens),
           "score_sd_median": float(W.drop(columns="item_id").std().median()) if len(W) else None,
           "n_constant_features": int((W.drop(columns="item_id").std() < 1e-6).sum()) if len(W) else None}
    C.write_json(C.SCORES / f"jev_{tag}_report.json", rep)
    print(f"[collect] {rep}")


def estimate(sets) -> dict:
    out = {}
    R = pd.read_parquet(C.ITEMS / "reviews.parquet")
    for fset in sets:
        if not (C.FEATURES / f"{fset}.json").exists():
            continue
        specs = build_specs(fset)
        sm = smoke_specs(specs)
        recs = J.S.replay(sm, C.cell_cache(cell_name(fset)), allow_missing=True, label=f"smoke {fset}")
        if not recs:
            continue
        tok = np.array([r["usage"]["input_tokens"] for r in recs.values()], float)
        chars = np.array([len(s.state) for s in sm if s.custom_id in recs], float)
        a, b = np.polyfit(chars, tok, 1) if len(set(chars)) > 1 else (0.0, tok.mean())
        total = float(sum(a * len(t) + b for t in R.text))
        out[fset] = {"n_requests": len(specs), "smoke_n": len(recs), "tokens_fixed": float(b),
                     "tokens_per_char": float(a), "input_tokens": total,
                     "usd": jev_usd(C.pipeline()["jev"]["model"], total),
                     "usd_per_request": jev_usd(C.pipeline()["jev"]["model"], total) / len(specs)}
        print(f"[estimate] {fset}: {len(specs)} requests, {total / 1e6:.1f}M input tokens -> ${out[fset]['usd']:.2f}")
    C.write_json(C.SCORES / "jev_estimate.json", out)
    return out


def main() -> int:
    ap = J.add_stage_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]),
                          stages=("questions", "smoke", "estimate", "run", "audit", "retry", "collect"))
    ap.add_argument("--set", default="D", choices=SETS + ("all",))
    a = ap.parse_args()
    J.guard(a.stage, a.yes)
    C.SCORES.mkdir(parents=True, exist_ok=True)
    sets = [s for s in SETS if (C.FEATURES / f"{s}.json").exists()] if a.set == "all" else [a.set]
    if a.stage == "estimate":
        estimate(sets)
        return 0
    for fset in sets:
        specs = build_specs(fset)
        cache_dir = C.cell_cache(cell_name(fset))
        n_q = len(specs[0].questions)
        if a.stage == "questions":
            print(json.dumps(dict(list(specs[0].questions.items())[:2]), indent=1))
            print(f"[questions] {fset}: {n_q} questions per request, {len(specs)} requests")
        elif a.stage == "smoke":
            sm = smoke_specs(specs)
            n, errors = JV.run_concurrent(client(), sm, cache_dir, max_workers=4)
            recs = J.S.replay(sm, cache_dir, allow_missing=True, label=f"smoke {fset}")
            parse = parse_fn(n_q, int(C.pipeline()["jev"]["levels"]))
            ok = sum(J.S.usable(r, parse) for r in recs.values())
            C.write_json(C.SCORES / f"jev_{fset}_smoke.json", {
                "n": len(sm), "called": n, "errors": errors, "usable": ok,
                "served_models": sorted({str(r.get("served_model")) for r in recs.values()}),
                "mean_input_tokens": float(np.mean([r["usage"]["input_tokens"] for r in recs.values()]))})
            print(f"[smoke] {fset}: {ok}/{len(sm)} usable, {len(errors)} errors")
        elif a.stage == "run":
            est = C.read_json(C.SCORES / "jev_estimate.json").get(fset, {})
            J.budget_check(est.get("usd", 0.0), f"Jev {fset}")
            run_guarded(specs, fset, est.get("usd_per_request"))
        elif a.stage == "audit":
            rep = J.S.audit(specs, cache_dir, parse=parse_fn(n_q, int(C.pipeline()["jev"]["levels"])),
                            versions=J.RETRY_VERSIONS)
            C.write_json(C.SCORES / f"jev_{fset}_audit.json", rep)
            print(f"[audit] {fset}: {({k: len(v) for k, v in rep.items()})}")
        elif a.stage == "retry":
            parse = parse_fn(n_q, int(C.pipeline()["jev"]["levels"]))
            rep = J.S.audit(specs, cache_dir, parse=parse, versions=J.RETRY_VERSIONS)
            bad = [s for s in specs if s.custom_id not in set(rep["ok"])]
            todo = [s for s in J.S.retry_specs(bad, "r1") if cache.get(cache_dir, s.cache_key()) is None]
            print(f"[retry] {fset}: {len(todo)} at r1")
            JV.run_concurrent(client(), todo, cache_dir, max_workers=4)
        elif a.stage == "collect":
            collect(specs, fset, a.allow_missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

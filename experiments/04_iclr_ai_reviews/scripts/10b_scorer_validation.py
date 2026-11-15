"""Step 10b: does Jev agree with a GPT pointwise scorer as well as that scorer agrees with itself?

    python scripts/10b_scorer_validation.py subset                 # offline: the 150 reviews
    python scripts/10b_scorer_validation.py smoke --yes            # 10 GPT pointwise calls (run A)
    python scripts/10b_scorer_validation.py estimate               # offline
    python scripts/10b_scorer_validation.py run --yes              # GPT runs A and B (Batch)
    python scripts/10b_scorer_validation.py audit | retry --yes    # skipped criteria (CMV trap)
    python scripts/10b_scorer_validation.py report                 # offline: agreement table

* **Subset.** 75 training papers (seed ``validation.seed``), both reviews: 150 reviews, half AI.
* **Reference.** D scored by the Experiment 2 pointwise scorer adapted to reviews
  (``prompts/score_pointwise.md``, gpt-5.4-mini, no reasoning, integers 0-10), twice: run A in
  D's order, run B with the criteria order reshuffled (seed 7), as CMV's second run.
* **Per feature:** Spearman of the Jev expected score (step 10) with the GPT two-run mean
  (agreement), and GPT run A vs B (test-retest, the ceiling).
* **Summary:** median agreement, relative to the median GPT test-retest. Features with agreement
  below 0.5 are flagged (they stay in the analysis). **A median agreement below 0.5 is a stop
  condition before the prediction steps** (exit code 2).

Writes results/validation/{subset.parquet, gpt_scores_{A,B}.parquet, agreement.csv, summary.json}.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _config as C
import _judge as J
from core.baselines.ledger import paper_usd, real_usd
from core.judging import stages as S
from core.judging.requests import build_scoring_spec

SCHEMA = {"name": "review_criteria_pointwise", "schema": {
    "type": "object", "additionalProperties": False, "required": ["criteria"],
    "properties": {"criteria": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["name", "evidence", "score"],
        "properties": {"name": {"type": "string"}, "evidence": {"type": "string"},
                       "score": {"type": "integer"}}}}}}}


def subset() -> pd.DataFrame:
    v = C.cfg()["validation"]
    sp = pd.read_parquet(C.SPLITS / "splits.parquet")
    tr = sorted(sp[sp.split == "train"].paper_id)
    rng = np.random.default_rng(int(v["seed"]))
    pick = set(np.array(tr)[rng.choice(len(tr), int(v["n_papers"]), replace=False)])
    R = pd.read_parquet(C.ITEMS / "reviews.parquet")
    return R[R.paper_id.isin(pick)][["item_id", "paper_id", "label", "year"]].sort_values("item_id")


def criteria(run: str) -> list[dict]:
    feats = C.read_json(C.FEATURES / "D.json")["criteria"]
    if run == "B":
        order = np.random.default_rng(int(C.cfg()["validation"]["seed"])).permutation(len(feats))
        feats = [feats[i] for i in order]
    return feats


def build_specs(run: str):
    p = C.pipeline()["pointwise"]
    pr = C.load_prompts("score_pointwise")
    feats = criteria(run)
    listing = "\n".join(f"{i + 1}. {f['name']}: {f['definition']}" for i, f in enumerate(feats))
    system = C.fill(pr["pointwise.system"], CRITERIA=listing)
    R = pd.read_parquet(C.ITEMS / "reviews.parquet").set_index("item_id")
    ids = pd.read_parquet(C.VALID / "subset.parquet").item_id
    return [build_scoring_spec(f"pw:{run}:{i}", p["model"], system,
                               C.fill(pr["pointwise.user"], REVIEW=R.loc[i, "text"]), SCHEMA,
                               int(p["max_out"]), reasoning_effort=p["effort"], meta={"item_id": i})
            for i in ids], [f["name"] for f in feats]


def parse_fn(names):
    def parse(text):
        items = json.loads(text)["criteria"]
        got = {str(it.get("name", "")).strip(): it.get("score") for it in items}
        out = {n: got[n] for n in names if isinstance(got.get(n), int)}
        if len(out) < len(names) and len(items) == len(names):        # CMV positional fallback
            out = {n: it.get("score") for n, it in zip(names, items) if isinstance(it.get("score"), int)}
        if len(out) != len(names):
            raise ValueError(f"{len(names) - len(out)} criteria skipped")
        return {n: int(max(0, min(10, v))) for n, v in out.items()}
    return parse


def cell(run):
    return f"pw_valid_{run}"


def main() -> int:
    ap = J.add_stage_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]),
                          stages=("subset", "smoke", "estimate", "run", "audit", "retry", "report"))
    a = ap.parse_args()
    J.guard(a.stage, a.yes)
    if a.stage in ("smoke", "run", "retry"):
        C.load_keys()
    C.VALID.mkdir(parents=True, exist_ok=True)
    if a.stage == "subset":
        sb = subset()
        sb.to_parquet(C.VALID / "subset.parquet", index=False)
        print(f"[subset] {len(sb)} reviews, {sb.label.sum()} AI, {sb.paper_id.nunique()} papers")
        return 0
    if a.stage in ("smoke", "estimate"):
        specs, names = build_specs("A")
        sm = J.smoke_sample(specs, n=10, seed=0)
        if a.stage == "smoke":
            S.smoke(sm, C.cell_cache(cell("A")), workers=5)
        recs = S.replay(sm, C.cell_cache(cell("A")), allow_missing=True, label="pw smoke")
        ins = np.mean([r["usage"]["input_tokens"] for r in recs.values()])
        outs = np.mean([r["usage"]["output_tokens"] for r in recs.values()])
        parse = parse_fn(names)
        n_ok = sum(S.usable(r, parse) for r in recs.values())
        m = C.pipeline()["pointwise"]["model"]
        n = 2 * len(specs)
        est = {"requests": n, "smoke_usable": n_ok, "smoke_n": len(recs), "mean_input": float(ins),
               "mean_output": float(outs), "usd_real_batch": real_usd(m, ins * n, outs * n, batch=True),
               "usd_paper": paper_usd(m, ins * n, outs * n)}
        est["usd_real_per_request"] = est["usd_real_batch"] / n
        C.write_json(C.VALID / "estimate.json", est)
        print(f"[estimate] {est}")
        return 0
    if a.stage == "run":
        est = C.read_json(C.VALID / "estimate.json")
        J.budget_check(est["usd_real_batch"], "10b GPT pointwise")
        for run in ("A", "B"):
            specs, _ = build_specs(run)
            S.run_chunked(specs, C.cell_cache(cell(run)), C.cell(cell(run)) / "batch" / "run",
                          chunk_size=500, est_real_per_spec=est["usd_real_per_request"],
                          max_ratio=float(C.pipeline()["budget"]["max_overspend_ratio"]),
                          ledger_path=C.VALID / f"run_ledger_{run}.json")
        return 0
    if a.stage in ("audit", "retry"):
        for run in ("A", "B"):
            specs, names = build_specs(run)
            if a.stage == "audit":
                rep = S.audit(specs, C.cell_cache(cell(run)), parse=parse_fn(names), versions=J.RETRY_VERSIONS)
                print(f"[audit] run {run}: {({k: len(v) for k, v in rep.items()})}")
            else:
                J.retry_stage(specs, C.cell_cache(cell(run)), parse_fn(names), workers=5)
        return 0

    # report
    D = [f["name"] for f in C.read_json(C.FEATURES / "D.json")["criteria"]]
    G = {}
    for run in ("A", "B"):
        specs, names = build_specs(run)
        recs = S.replay(specs, C.cell_cache(cell(run)), parse=parse_fn(names), versions=J.RETRY_VERSIONS,
                        allow_missing=a.allow_missing, label=f"pw {run}")
        G[run] = pd.DataFrame([{"item_id": s.meta["item_id"], **parse_fn(names)(recs[s.custom_id]["text"])}
                               for s in specs if s.custom_id in recs]).set_index("item_id")[D]
        G[run].to_parquet(C.VALID / f"gpt_scores_{run}.parquet")
    ids = G["A"].index.intersection(G["B"].index)
    jA = pd.read_parquet(C.SCORES / "jev_D.parquet").set_index("item_id").loc[ids, D]
    gm = (G["A"].loc[ids] + G["B"].loc[ids]) / 2

    def rho(x, y):
        return float(spearmanr(x, y).statistic) if x.std() > 0 and y.std() > 0 else float("nan")

    rows = [{"feature": f, "agreement_jev_vs_gpt_mean": rho(jA[f], gm[f]),
             "gpt_test_retest": rho(G["A"].loc[ids, f], G["B"].loc[ids, f])} for f in D]
    T = pd.DataFrame(rows)
    T["flag_below_0_5"] = T.agreement_jev_vs_gpt_mean < float(C.cfg()["validation"]["flag_below"])
    T.to_csv(C.VALID / "agreement.csv", index=False)
    med = float(T.agreement_jev_vs_gpt_mean.median())
    ceil = float(T.gpt_test_retest.median())
    summ = {"n_reviews": int(len(ids)), "n_features": len(D), "median_agreement": med,
            "median_gpt_test_retest": ceil, "agreement_over_ceiling": med / ceil if ceil else None,
            "flagged": T[T.flag_below_0_5].feature.tolist(),
            "stop": med < float(C.cfg()["validation"]["min_median_agreement"])}
    C.write_json(C.VALID / "summary.json", summ)
    print(json.dumps(summ, indent=1))
    if summ["stop"]:
        print("[10b] STOP: median Jev-GPT agreement below 0.5")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

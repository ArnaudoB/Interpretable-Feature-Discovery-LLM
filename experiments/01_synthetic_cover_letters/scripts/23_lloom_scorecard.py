"""LLooM on the letters: L + LLM scoring, and the Table 1 metrics of every LLooM arm.

    python scripts/23_lloom_scorecard.py llm --run primary|noseed|seed1|seed2   # API (Batch), 1 rep
                                                                     # each; replays from cache_llm
    python scripts/23_lloom_scorecard.py card                                   # free

L + LLM scoring: the selected concepts of a run scored 0-10 by 07d's machinery and prompt
(gpt-5.4-mini, reasoning "none", 1 rep, Batch); name = concept name, definition = inclusion
prompt. L-native: LLooM's own 5-level scores (primary run only, from 22_lloom_generate.py score).
Metrics exactly as step 20 (same check: Ours and Direct LLM must reproduce tab_results.csv); feature
text for semantic matching = "name. inclusion prompt" (the "name. definition" form of Ours).
Sensitivity: no-seed run next to the primary; range over the primary and seeds 1, 2 of Tracked,
Sem.R., Attrib. (all scored with L + LLM scoring).
Writes results/lloom/{scorecard.json, table1_rows.tex} (tab:main, tab:rr-baselines-synth).
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

import _baselines as B
from core.baselines.ledger import UsageLog
from core.metrics import METRIC_KEYS

D = B.LL_RAW
RUNS = ("primary", "noseed", "seed1", "seed2")


def concepts(run):
    c = json.loads((D / f"concepts_{run}.json").read_text())
    sel = [x for x in c["concepts"] if x["selected"]]
    seen, out = {}, []
    for x in sel:
        n = x["name"]
        seen[n] = seen.get(n, 0) + 1
        out.append({"name": n if seen[n] == 1 else f"{n} ({seen[n]})",
                    "definition": x["inclusion_prompt"], "raw_name": n})
    return out, c


def cmd_llm(run) -> int:
    crit, _ = concepts(run)
    F, recs, info = B.llm_score([{k: c[k] for k in ("name", "definition")} for c in crit],
                                f"lloom_{run}", D / "cache_llm", batch_dir=D / f"batch_llm_{run}")
    F.to_parquet(D / f"scores_llm_{run}.parquet")
    B.write_json(D / f"llm_usage_{run}.json", {"usage": B.usage_of(recs), **info})
    print(run, info, B.usage_of(recs))
    return 0


def _usage(steps):
    rs = [json.loads(l) for l in (D / "usage.jsonl").read_text().splitlines() if l.strip()]
    rs = [r for r in rs if r["step"] in steps]
    return {"usd_real": sum(r["usd_real"] for r in rs), "usd_paper": sum(r["usd_paper"] for r in rs)}


def fmt_row(label, cost, sc):
    pct = lambda v: f"{100 * v:.1f}\\%"  # noqa: E731
    return (f" & {label} & {cost:.2f} & {int(sc['K'])} & {pct(sc['SF'])} & {sc['SM']:.3f} & "
            f"{pct(sc['SR'])} & {pct(sc['AF'])} & {sc['LK']:.3f} \\\\")


def cmd_card() -> int:
    dials, G, ak = B.truth()
    gate = B.reproduce_table1(dials, G)
    if not all(v["pass"] for v in gate.values()):
        B.write_json(B.LL_OUT / "scorecard.json", {"gate": gate, "status": "check failed"})
        raise SystemExit("consistency check failed: Table 1 not reproduced; no LLooM row reported")
    log = UsageLog(D / "usage.jsonl", "name_embeddings", cap_usd=0.5)
    out, rows = {"gate": gate, "arms": {}}, []
    arms = []
    nat = D / "lnative_scores_primary.parquet"
    if nat.exists():
        s = pd.read_parquet(nat)
        F = s.pivot_table(index="doc_id", columns="concept_name", values="score", aggfunc="mean")
        F.index = F.index.astype(str)
        arms.append(("L-native", "primary", F, int((s["rationale"] == "").sum())))
    for run in RUNS:
        p = D / f"scores_llm_{run}.parquet"
        if p.exists():
            arms.append(("L + LLM scoring", run, pd.read_parquet(p), None))
    for label, run, F, unparsed in arms:
        crit, meta = concepts(run)
        by_name = {c["name"]: c for c in crit} | {c["raw_name"]: c for c in crit}
        ctext = {col: f"{by_name[col]['raw_name']}. {by_name[col]['definition']}" for col in F.columns
                 if col in by_name}
        B.embed_missing(list(ctext.values()), log)
        sc = B.card(F, ctext, dials, G)
        gen = _usage([f"gen_{run}"])
        score = (_usage(["score_primary"]) if label == "L-native"
                 else json.loads((D / f"llm_usage_{run}.json").read_text())["usage"])
        cost = {k: gen[k] + score[k] for k in ("usd_real", "usd_paper")}
        key = f"{label} [{run}]"
        out["arms"][key] = {"metrics": {k: float(sc[k]) for k in ("K",) + METRIC_KEYS},
                            "tracked": sc["tracked"], "cost": cost, "seed_term": meta["seed_term"],
                            "random_seed": meta["random_seed"], "n_generated": len(meta["concepts"]),
                            "selection": meta.get("selection"), "unparsed_native_rows": unparsed,
                            "template_diagnostic": B.template_diagnostic(F, G, ak)}
        if run == "primary":
            rows.append(fmt_row(label, cost["usd_paper"], sc))
        print(f"{key:<28} K={int(sc['K'])} Tracked {sc['SF']:.3f} Stat.R. {sc['SM']:.3f} "
              f"Sem.R. {sc['SR']:.3f} Attrib. {sc['AF']:.3f} LK {sc['LK']:.3f} "
              f"${cost['usd_paper']:.2f}")
    seeds = [out["arms"][f"L + LLM scoring [{r}]"]["metrics"] for r in ("primary", "seed1", "seed2")
             if f"L + LLM scoring [{r}]" in out["arms"]]
    if seeds:
        out["seed_range"] = {k: [min(m[k] for m in seeds), max(m[k] for m in seeds)]
                                for k in ("SF", "SR", "AF")}
    out["name_embedding_cost"] = log.summary()
    out["notes"] = ["Our judge saw the full job posting; LLooM saw only the seed term.",
                    "The sensitivity runs are scored with L + LLM scoring."]
    B.write_json(B.LL_OUT / "scorecard.json", out)
    (B.LL_OUT / "table1_rows.tex").write_text(
        "% LLooM rows for tab:main, under \"Other\" (generated by 23_lloom_scorecard.py)\n"
        + "\n".join(rows) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["llm", "card"])
    ap.add_argument("--run", choices=RUNS, default="primary")
    a = ap.parse_args()
    return cmd_llm(a.run) if a.what == "llm" else cmd_card()


if __name__ == "__main__":
    raise SystemExit(main())

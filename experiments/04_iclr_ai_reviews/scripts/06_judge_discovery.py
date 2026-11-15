"""Step 06: outcome-blind pairwise discovery judging (gpt-5.4-mini, no reasoning, Batch API).

    python scripts/06_judge_discovery.py smoke --yes      # 1% of the comparisons (60), realtime
    python scripts/06_judge_discovery.py estimate         # offline: cost from the smoke
    python scripts/06_judge_discovery.py run --yes        # the batch, chunked, spend-guarded
    python scripts/06_judge_discovery.py audit            # empty / unparseable records
    python scripts/06_judge_discovery.py retry --yes      # re-ask those (cache keys r1, then r2)
    python scripts/06_judge_discovery.py collect          # offline: cache -> phrases & design files

One request per edge of the 40-regular discovery graph (step 05): the shown-first review in
slot A, the other in B, ``prompts/discovery.md`` (``judge.*``) with its strict JSON schema. The
judge never sees the label, never sees two reviews of the same paper together, and is never
told the reviews' provenance. ``winner`` (the review that shows more of the dimension) is
stored as ``winner_slot``; the fitted score of a criterion is higher for reviews showing more
of it (CMV convention).

Writes results/discovery/{smoke_report.json, smoke_examples.md, estimate.json, run_ledger.json,
audit.json, phrases.parquet, comparative_judgments.parquet, pairs.npy, pair_order.json,
essay_index.json, collect_report.json}.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

import _config as C
import _judge as J
from core.baselines.ledger import paper_usd, real_usd
from core.canonical import normalize_quality
from core.judging import stages as S
from core.judging.requests import build_scoring_spec

CELL = "discovery"
RETRY_VERSIONS = ("v1", "r1", "r2")


def parse(text: str) -> dict:
    d = json.loads(text)
    if not isinstance(d.get("differences"), list):
        raise ValueError("no differences list")
    for x in d["differences"]:
        if x.get("winner") not in ("A", "B") or not str(x.get("dimension", "")).strip():
            raise ValueError("bad difference")
    return d


def build_specs():
    j = C.pipeline()["discovery"]
    pr = C.load_prompts("discovery")
    R = pd.read_parquet(C.ITEMS / "reviews.parquet").set_index("item_id")
    pairs = pd.read_parquet(C.SPLITS / "pairs.parquet")
    text = R["text"].to_dict()
    specs = []
    for r in pairs.itertuples():
        first = r.shown_first
        other = r.item_b_id if first == r.item_a_id else r.item_a_id
        user = C.fill(pr["judge.user"], REVIEW_A=text[first], REVIEW_B=text[other])
        specs.append(build_scoring_spec(
            custom_id=f"cmp:{int(r.pair_index):06d}", model=j["model"], system=pr["judge.system"],
            user=user, json_schema=pr["judge.schema"], max_output_tokens=int(j["max_out"]),
            reasoning_effort=j["effort"],
            meta={"pair_index": int(r.pair_index), "shown_first": first, "other": other}))
    return specs


def smoke_specs(specs):
    j = C.pipeline()["discovery"]
    return J.smoke_sample(specs, frac=float(j["smoke_frac"]), seed=int(j["smoke_seed"]))


def estimate(specs) -> dict:
    j = C.pipeline()["discovery"]
    sm = smoke_specs(specs)
    recs = S.replay(sm, C.cell_cache(CELL), allow_missing=True, label="smoke")
    if not recs:
        raise SystemExit("no smoke records: run `smoke --yes` first")
    ins = np.array([recs[s.custom_id]["usage"]["input_tokens"] for s in sm if s.custom_id in recs], float)
    outs = np.array([recs[s.custom_id]["usage"]["output_tokens"] for s in sm if s.custom_id in recs], float)
    # input scales with the two reviews' lengths: calibrate chars -> tokens on the smoke
    chars = np.array([len(s.system) + len(s.user) for s in sm if s.custom_id in recs], float)
    tpc = float(ins.sum() / chars.sum())
    in_tok = tpc * float(sum(len(s.system) + len(s.user) for s in specs))
    out_tok = float(outs.mean()) * len(specs)
    model = j["model"]
    est = {"model": model, "requests": len(specs), "smoke_n": int(len(ins)),
           "smoke_mean_input": float(ins.mean()), "smoke_mean_output": float(outs.mean()),
           "smoke_p95_output": float(np.percentile(outs, 95)), "tokens_per_char": tpc,
           "input_tokens": in_tok, "output_tokens": out_tok,
           "usd_real_batch": real_usd(model, in_tok, out_tok, batch=True),
           "usd_paper": paper_usd(model, in_tok, out_tok),
           "usd_real_per_request": real_usd(model, in_tok, out_tok, batch=True) / len(specs),
           "smoke_usd_real": J.spend(recs.values())[0],
           # one-off calls of steps 07 and 09, upper bounds (CMV taxonomy: 22k in / 49k out at gpt-5.4 high)
           "taxonomy_usd_real_upper": 4 * real_usd(C.pipeline()["taxonomy"]["model"], 60_000, 60_000),
           "prior_usd_real_upper": 5 * real_usd(C.pipeline()["prior"]["model"], 500, 8_000)}
    est["phase_D_usd_real"] = (est["usd_real_batch"] + est["taxonomy_usd_real_upper"]
                               + est["prior_usd_real_upper"] + est["smoke_usd_real"])
    C.write_json(C.DISC / "estimate.json", est)
    print(f"[estimate] {len(specs)} comparisons: {in_tok / 1e6:.1f}M in + {out_tok / 1e6:.2f}M out "
          f"-> ${est['usd_real_batch']:.2f} list (Batch) | ${est['usd_paper']:.2f} paper; taxonomy "
          f"<= ${est['taxonomy_usd_real_upper']:.2f}, prior <= ${est['prior_usd_real_upper']:.2f}; "
          f"discovery steps total <= ${est['phase_D_usd_real']:.2f}")
    return est


def smoke_report(specs, recs) -> dict:
    rows = []
    for s in specs:
        r = recs.get(s.custom_id)
        ok, nd = False, 0
        if r is not None:
            try:
                nd = len(parse(r["text"])["differences"])
                ok = True
            except Exception:  # noqa: BLE001
                pass
        u = (r or {}).get("usage") or {}
        rows.append({"custom_id": s.custom_id, "parsed": ok, "n_dims": nd,
                     "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                     "hit_cap": (u.get("output_tokens") or 0) >= s.max_output_tokens - 5})
    df = pd.DataFrame(rows)
    lines = ["# Discovery smoke: first examples\n"]
    for s in specs[:3]:
        r = recs.get(s.custom_id)
        lines += [f"## {s.custom_id} (A={s.meta['shown_first']}, B={s.meta['other']})\n", "```json",
                  json.dumps(json.loads(r["text"]), indent=1, ensure_ascii=False) if r else "(missing)", "```\n"]
    (C.DISC / "smoke_examples.md").write_text("\n".join(lines))
    return {"n": int(len(df)), "parse_rate": float(df.parsed.mean()), "mean_dims": float(df.n_dims.mean()),
            "n_hit_output_cap": int(df.hit_cap.sum()), "rows": rows}


def assemble(specs, recs) -> dict:
    items = pd.read_parquet(C.SPLITS / "discovery_items.parquet")
    eidx = {iid: i for i, iid in enumerate(sorted(items.item_id))}
    phr, jud, order, prs = [], [], [], []
    n_bad = 0
    for s in specs:
        r = recs.get(s.custom_id)
        if r is None:
            continue
        try:
            d = parse(r["text"])
        except Exception:  # noqa: BLE001
            n_bad += 1
            continue
        pid = str(s.meta["pair_index"])
        order.append(pid)
        prs.append((eidx[s.meta["shown_first"]], eidx[s.meta["other"]]))
        jud.append({"pair_id": pid, "shown_first": s.meta["shown_first"], "other": s.meta["other"],
                    "n_dims": len(d["differences"]), "differences": json.dumps(d["differences"], ensure_ascii=False),
                    "source": r.get("source")})
        for x in d["differences"]:
            phr.append({"pair_id": pid, "phrase": x["dimension"], "description": x["description"],
                        "phrase_norm": normalize_quality(x["dimension"]), "winner_slot": x["winner"],
                        "evidence": x["evidence"]})
    C.DISC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(phr).to_parquet(C.DISC / "phrases.parquet", index=False)
    pd.DataFrame(jud).to_parquet(C.DISC / "comparative_judgments.parquet", index=False)
    np.save(C.DISC / "pairs.npy", np.asarray(prs, dtype=np.int64).reshape(-1, 2))
    (C.DISC / "pair_order.json").write_text(json.dumps(order))
    (C.DISC / "essay_index.json").write_text(json.dumps(eidx))
    real, paper = J.spend(recs.values())
    rep = {"n_specs": len(specs), "n_parsed": len(order), "n_unparseable": n_bad,
           "n_missing": len(specs) - len(recs), "n_phrases": len(phr),
           "n_unique_phrase_norm": int(pd.DataFrame(phr)["phrase_norm"].nunique()) if phr else 0,
           "mean_dims": len(phr) / max(1, len(order)), "usd_real": real, "usd_paper": paper,
           "sources": pd.Series([r.get("source") for r in recs.values()]).value_counts().to_dict()}
    C.write_json(C.DISC / "collect_report.json", rep)
    print(f"[collect] {rep}")
    return rep


def main() -> int:
    ap = J.add_stage_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]),
                          stages=("smoke", "estimate", "run", "audit", "retry", "collect"))
    a = ap.parse_args()
    J.guard(a.stage, a.yes)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.stage in ("smoke", "run", "retry"):
        C.load_keys()
    C.DISC.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    cache_dir = C.cell_cache(CELL)
    if a.stage == "smoke":
        sm = smoke_specs(specs)
        print(f"[smoke] {len(sm)} comparisons, realtime, 8 in parallel", flush=True)
        recs = {s.custom_id: r for s, r in zip(sm, S.smoke(sm, cache_dir, workers=8)) if r is not None}
        rep = smoke_report(sm, recs)
        C.write_json(C.DISC / "smoke_report.json", rep)
        print(f"[smoke] parse rate {rep['parse_rate']:.2f}, mean dims {rep['mean_dims']:.1f}, "
              f"{rep['n_hit_output_cap']} at the output cap")
        estimate(specs)
    elif a.stage == "estimate":
        estimate(specs)
    elif a.stage == "run":
        est = C.read_json(C.DISC / "estimate.json")
        J.budget_check(est["usd_real_batch"], "discovery batch")
        S.run_chunked(specs, cache_dir, C.cell(CELL) / "batch" / "run",
                      chunk_size=int(C.pipeline()["discovery"]["chunk_size"]),
                      est_real_per_spec=est["usd_real_per_request"],
                      max_ratio=float(C.pipeline()["budget"]["max_overspend_ratio"]),
                      ledger_path=C.DISC / "run_ledger.json")
    elif a.stage == "audit":
        rep = S.audit(specs, cache_dir, parse=parse, versions=RETRY_VERSIONS)
        C.write_json(C.DISC / "audit.json", rep)
        print(f"[audit] {({k: len(v) for k, v in rep.items()})}")
    elif a.stage == "retry":
        from core.judging.batch import run_concurrent
        rep = S.audit(specs, cache_dir, parse=parse, versions=RETRY_VERSIONS)
        bad = [s for s in specs if s.custom_id not in set(rep["ok"])]
        for v in RETRY_VERSIONS[1:]:
            todo = [s for s in S.retry_specs(bad, v) if S.cache.get(cache_dir, s.cache_key()) is None]
            if bad and todo:
                print(f"[retry] {len(todo)} specs at cache_version={v}")
                run_concurrent(S.client(), todo, cache_dir, max_workers=8)
                break
        else:
            print("[retry] nothing to retry (or retries exhausted)")
    elif a.stage == "collect":
        recs = S.replay(specs, cache_dir, parse=parse, versions=RETRY_VERSIONS,
                        allow_missing=a.allow_missing, label="discovery")
        assemble(specs, recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

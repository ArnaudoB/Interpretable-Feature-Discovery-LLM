"""Step 3: pairwise discovery judging (gpt-5.4-mini, no reasoning, Batch API).

    python scripts/03_judge_discovery.py collect              # offline: cache -> phrases
    python scripts/03_judge_discovery.py smoke --yes          # 1% of the comparisons, realtime
    python scripts/03_judge_discovery.py estimate             # offline: cost of the full run
    python scripts/03_judge_discovery.py run --yes            # the batch, chunked, spend-guarded
    python scripts/03_judge_discovery.py audit                # offline: empty/unparseable records
    python scripts/03_judge_discovery.py retry --yes          # re-ask those, realtime

One request per edge of the step-02 graph: the shown-first trace in slot A, the other in B,
with the judge prompt of ``prompts/discovery.md`` (``judge.system``, ``judge.user``) and its
strict JSON schema (``judge.schema``). The judge states what went wrong in each execution, then
lists the dimensions along which the two executions differ in these reasons, each with its
evidence, a name, a one-sentence description and the execution that ``falls_short`` (in which
this reason for failure is more present). ``falls_short`` plays the role of the winner of a
comparison and is stored as ``winner_slot``.

``collect`` rebuilds every request, reads its response from ``raw/cache/`` (content-addressed:
the key is the SHA-256 of the full request) and writes the cited dimensions. A record that is
empty or does not parse was re-asked by ``retry`` under a new cache key (``cache_version`` r1,
then r2), and the first usable version is taken.

Paid stages: ``smoke`` answers a seeded 1% of the comparisons realtime (reused by the batch) and
``estimate`` prices the full run from them; ``run`` submits the uncached requests to the Batch
API in chunks of ``judge.chunk_size`` and stops when realized spend exceeds
``judge.max_overspend_ratio`` times the pro-rata estimate (``core.judging.stages``). Costs are
reported at list prices and on the paper's basis (``core.judging.pricing`` rates, Batch API).

Step 05 runs the same stages on the 54 annotated traces (``05_annotated_run.py judge ...``).

Writes results/discovery/{phrases.parquet, comparative_judgments.parquet, pairs.npy,
pair_order.json, essay_index.json, collect_report.json}, and for the paid stages
{smoke_report.json, smoke_examples.md, estimate.json, run_ledger.json, audit.json}.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

import _mast_paths as P
import _mast as MS
from core.baselines.ledger import paper_usd, real_usd
from core.canonical import normalize_quality
from core.judging import stages as S
from core.judging.requests import build_scoring_spec
from core.traces.condense import tiktoken_codec

RETRY_VERSIONS = ("v1", "r1", "r2")


def parse(text: str) -> dict:
    d = json.loads(text)
    if not isinstance(d.get("differences"), list):
        raise ValueError("no differences list")
    for x in d["differences"]:
        if x.get("falls_short") not in ("A", "B") or not str(x.get("dimension", "")).strip():
            raise ValueError("bad difference")
    return d


def build_specs(run: P.RunDirs, cfg: dict):
    """One request spec per comparison of ``run``'s graph, in graph order."""
    j = cfg["judge"]
    pr = MS.load_prompts()
    items = pd.read_parquet(run.items / "items.parquet").set_index("item_id")
    pairs = pd.read_parquet(run.graph / "pairs.parquet")
    pairs = pairs.iloc[: len(items) * int(cfg["graph"]["degree"]) // 2]
    text = items["text"].to_dict()
    specs = []
    for r in pairs.itertuples():
        first = r.shown_first
        other = r.item_b_id if first == r.item_a_id else r.item_a_id
        user = pr["judge.user"].replace("[[TRACE_A]]", text[first]).replace("[[TRACE_B]]",
                                                                            text[other])
        specs.append(build_scoring_spec(
            custom_id=f"cmp:{int(r.pair_index):06d}", model=j["comparative_model"],
            system=pr["judge.system"], user=user, json_schema=pr["judge.schema"],
            max_output_tokens=int(j["max_out_comparative"]), reasoning_effort=j["judge_effort"],
            meta={"pair_index": int(r.pair_index), "shown_first": first, "other": other,
                  "edge_type": r.edge_type}))
    return specs, pairs


def smoke_sample(specs, cfg):
    n = len(specs)
    k = max(1, int(round(float(cfg["judge"]["smoke_frac"]) * n)))
    rng = np.random.default_rng(int(cfg["judge"]["smoke_seed"]))
    return [specs[i] for i in sorted(rng.choice(n, size=k, replace=False))]


def _prompt_tokens(cfg) -> int:
    enc, _ = tiktoken_codec(cfg["items"]["tokenizer"])
    pr = MS.load_prompts()
    u = pr["judge.user"].replace("[[TRACE_A]]", "").replace("[[TRACE_B]]", "")
    return len(enc(pr["judge.system"])) + len(enc(u)) + len(enc(json.dumps(pr["judge.schema"])))


def estimate(run: P.RunDirs, cfg) -> dict:
    """Cost of the full run from exact input sizes and the smoke outputs."""
    items = pd.read_parquet(run.items / "items.parquet").set_index("item_id")
    tok = items["tokens_item"].to_dict()
    specs, pairs = build_specs(run, cfg)
    smoke_specs = smoke_sample(specs, cfg)
    recs = S.replay(smoke_specs, P.CACHE, allow_missing=True, label="smoke")
    if not recs:
        raise SystemExit("no smoke records: run `smoke --yes` first")
    got = [s for s in smoke_specs if s.custom_id in recs]
    ins = np.array([recs[s.custom_id]["usage"]["input_tokens"] for s in got])
    outs = np.array([recs[s.custom_id]["usage"]["output_tokens"] for s in got])
    base = _prompt_tokens(cfg)
    pred = np.array([base + tok[s.meta["shown_first"]] + tok[s.meta["other"]] for s in got])
    calib = float(ins.sum() / pred.sum())  # API overhead vs our count
    model = cfg["judge"]["comparative_model"]
    in_tok = calib * float((base + pairs.item_a_id.map(tok) + pairs.item_b_id.map(tok)).sum())
    out_tok = float(outs.mean()) * len(pairs)
    out = {"model": model, "smoke_n": int(len(ins)), "smoke_mean_input": float(ins.mean()),
           "smoke_mean_output": float(outs.mean()),
           "smoke_p95_output": float(np.percentile(outs, 95)), "input_calibration": calib,
           "requests": int(len(pairs)), "input_tokens": in_tok, "output_tokens": out_tok,
           "usd_real_batch": real_usd(model, in_tok, out_tok, batch=True),
           "usd_paper": paper_usd(model, in_tok, out_tok),
           "usd_real_per_request": real_usd(model, in_tok, out_tok, batch=True) / len(pairs),
           "smoke_usd_real": sum(S.record_usd(r)[0] for r in recs.values())}
    run.discovery.mkdir(parents=True, exist_ok=True)
    (run.discovery / "estimate.json").write_text(json.dumps(out, indent=2))
    print(f"[estimate] smoke n={out['smoke_n']}: mean in {out['smoke_mean_input']:.0f}, mean out "
          f"{out['smoke_mean_output']:.0f} tokens; input calibration x{calib:.3f}\n"
          f"  {out['requests']} requests, {in_tok / 1e6:.1f}M in + {out_tok / 1e6:.2f}M out -> "
          f"${out['usd_real_batch']:.2f} list (Batch) | ${out['usd_paper']:.2f} paper basis")
    return out


def smoke_report(run: P.RunDirs, specs, recs) -> dict:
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
        rows.append({"custom_id": s.custom_id, "edge_type": s.meta["edge_type"], "parsed": ok,
                     "n_dims": nd, "input_tokens": u.get("input_tokens"),
                     "output_tokens": u.get("output_tokens"),
                     "hit_cap": (u.get("output_tokens") or 0) >= s.max_output_tokens - 5})
    df = pd.DataFrame(rows)
    rep = {"n": int(len(df)), "parse_rate": float(df.parsed.mean()),
           "mean_dims": float(df.n_dims.mean()), "n_hit_output_cap": int(df.hit_cap.sum()),
           "by_edge_type": df.groupby("edge_type")[["n_dims", "input_tokens", "output_tokens"]]
           .mean().round(1).to_dict(orient="index"),
           "rows": rows}
    lines = ["# Smoke responses (first 3 of the sample)\n"]
    for s in specs[:3]:
        r = recs.get(s.custom_id)
        lines += [f"## {s.custom_id} ({s.meta['edge_type']}: A={s.meta['shown_first']}, "
                  f"B={s.meta['other']})\n", "```json", json.dumps(json.loads(r["text"]), indent=1)
                  if r else "(missing)", "```\n"]
    (run.discovery / "smoke_examples.md").write_text("\n".join(lines))
    return rep


def assemble(run: P.RunDirs, specs, recs) -> dict:
    """The cited dimensions (one row per difference) and the per-comparison judgments."""
    items = pd.read_parquet(run.items / "items.parquet")
    eidx = {iid: i for i, iid in enumerate(sorted(items["item_id"]))}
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
                    "edge_type": s.meta["edge_type"], "n_dims": len(d["differences"]),
                    "what_went_wrong": json.dumps(d.get("what_went_wrong", {}), ensure_ascii=False),
                    "differences": json.dumps(d["differences"], ensure_ascii=False),
                    "source": r.get("source")})
        for x in d["differences"]:
            phr.append({"pair_id": pid, "phrase": x["dimension"], "description": x["description"],
                        "phrase_norm": normalize_quality(x["dimension"]),
                        "winner_slot": x["falls_short"], "evidence": x["evidence"]})
    out = run.discovery
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(phr).to_parquet(out / "phrases.parquet", index=False)
    pd.DataFrame(jud).to_parquet(out / "comparative_judgments.parquet", index=False)
    np.save(out / "pairs.npy", np.asarray(prs, dtype=np.int64).reshape(-1, 2))
    (out / "pair_order.json").write_text(json.dumps(order))
    (out / "essay_index.json").write_text(json.dumps(eidx))
    real = paper = 0.0
    seen = set()
    for rec in recs.values():
        if rec["request_hash"] not in seen:
            seen.add(rec["request_hash"])
            a, b = S.record_usd(rec)
            real, paper = real + a, paper + b
    rep = {"n_specs": len(specs), "n_parsed": len(order), "n_unparseable": n_bad,
           "n_missing": len(specs) - len(recs), "n_phrases": len(phr),
           "n_unique_phrase_norm": int(pd.DataFrame(phr)["phrase_norm"].nunique()) if phr else 0,
           "mean_dims": len(phr) / max(1, len(order)), "usd_real": real, "usd_paper": paper,
           "sources": pd.Series([r.get("source") for r in recs.values()]).value_counts().to_dict()}
    (out / "collect_report.json").write_text(json.dumps(rep, indent=2))
    print(f"[collect] {rep}")
    return rep


def main(argv=None, run: P.RunDirs = P.ALL) -> int:
    ap = S.add_stage_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]),
                          stages=("smoke", "estimate", "run", "audit", "retry", "collect"))
    a = ap.parse_args(argv)
    S.guard(a.stage, a.yes)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = P.cfg()
    run.discovery.mkdir(parents=True, exist_ok=True)
    specs, _ = build_specs(run, cfg)

    if a.stage == "smoke":
        sample = smoke_sample(specs, cfg)
        print(f"[smoke] {len(sample)} comparisons (1%), realtime, 8 in parallel", flush=True)
        recs = {s.custom_id: r for s, r in zip(sample, S.smoke(sample, P.CACHE, workers=8))
                if r is not None}
        rep = smoke_report(run, sample, recs)
        (run.discovery / "smoke_report.json").write_text(json.dumps(rep, indent=2))
        print(f"[smoke] parse rate {rep['parse_rate']:.2f}, mean dims {rep['mean_dims']:.1f}, "
              f"{rep['n_hit_output_cap']} at the output cap; by edge type {rep['by_edge_type']}")
        estimate(run, cfg)
    elif a.stage == "estimate":
        estimate(run, cfg)
    elif a.stage == "run":
        est = json.loads((run.discovery / "estimate.json").read_text())
        S.run_chunked(specs, P.CACHE, run.batch, chunk_size=int(cfg["judge"]["chunk_size"]),
                      est_real_per_spec=est["usd_real_per_request"],
                      max_ratio=float(cfg["judge"]["max_overspend_ratio"]),
                      ledger_path=run.discovery / "run_ledger.json")
    elif a.stage == "audit":
        rep = S.audit(specs, P.CACHE, parse=parse, versions=RETRY_VERSIONS)
        (run.discovery / "audit.json").write_text(json.dumps(rep, indent=2))
        print(f"[audit] {({k: len(v) for k, v in rep.items()})}")
    elif a.stage == "retry":
        from core.judging.batch import run_concurrent
        rep = S.audit(specs, P.CACHE, parse=parse, versions=RETRY_VERSIONS)
        bad = [s for s in specs if s.custom_id not in set(rep["ok"])]
        for v in RETRY_VERSIONS[1:]:  # each version is tried once per spec
            todo = [s for s in S.retry_specs(bad, v)
                    if S.cache.get(P.CACHE, s.cache_key()) is None]
            if bad and todo:
                print(f"[retry] {len(todo)} specs at cache_version={v}")
                run_concurrent(S.client(), todo, P.CACHE, max_workers=8)
                break
        else:
            print("[retry] nothing to retry (or retries exhausted)")
    elif a.stage == "collect":
        recs = S.replay(specs, P.CACHE, parse=parse, versions=RETRY_VERSIONS,
                        allow_missing=a.allow_missing, label=f"{run.name}")
        assemble(run, specs, recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

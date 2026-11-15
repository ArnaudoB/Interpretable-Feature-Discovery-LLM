"""Step 02b: three more versions of the AI review, from other (generator, prompt) pairs.

    python scripts/02b_generate_styles.py smoke --yes            # every version, 15 training papers, realtime
    python scripts/02b_generate_styles.py estimate               # offline: Batch cost from the smokes
    python scripts/02b_generate_styles.py run --yes [--cond C]   # every retained paper, Batch, spend-guarded
    python scripts/02b_generate_styles.py audit                  # offline: unusable records
    python scripts/02b_generate_styles.py retry --yes            # regenerate those once (cache key r1)
    python scripts/02b_generate_styles.py collect                # offline: cache -> <cond>_reviews.parquet

**Versions** (``pipeline.yaml`` ``generation_styles``):

| Version | Generator | Prompt |
|---|---|---|
| ``gpt_g1`` | gpt-5.4-mini, no reasoning | ``prompts/generate_review.md`` (step 02's reviews) |
| ``gpt_voice`` | gpt-5.4-mini, no reasoning | ``prompts/generate_review_voice.md`` |
| ``haiku_g1`` | ``claude-haiku-5-5``, thinking disabled | ``prompts/generate_review.md`` |
| ``haiku_voice`` | ``claude-haiku-5-5``, thinking disabled | ``prompts/generate_review_voice.md`` |

Every version sends the same per-paper prompt fill (step 02's ``messages``), JSON schema, length
target, main-text PDF and 8,000-token output cap. The voice prompt asks for
``prompt_words / length_factor[year]`` words: the factor is the generator's median words/target
on a 15-paper smoke, per version and year (``pipeline.yaml``). The original-prompt versions use
step 02's targets unchanged. Claude Haiku 5.5 receives the PDFs through the Anthropic Files API.

**Smoke papers.** 5 training papers per year (seed 11), so the held-out set is never read.

**Offline replay.** As in step 02, the cache keys hash the PDF's content key, never the file
or an upload id: ``audit`` and ``collect`` need no PDF and no API key.
"""
from __future__ import annotations

import argparse
import importlib.util
import json

import numpy as np
import pandas as pd

import _config as C
import _judge as J
from core.judging import anthropic_pdf as AP
from core.judging import pdf_requests as PR
from core.judging import stages as S
from core.reviews.normalize import body_word_count, render
from core.reviews.pdf import sha256_bytes

OUT = C.STYLES
FILE_IDS = C.RAW / "anthropic_files" / "file_ids.json"     # shared by both Haiku versions
ANTHROPIC_MAX_PDF_BYTES = 23_000_000      # 32 MB request limit after base64 (4/3) and the prompt


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, C.EXPERIMENT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _load("gen02", "02_generate_ai_reviews.py")


def gs() -> dict:
    return C.pipeline()["generation_styles"]


def conditions() -> dict:
    return gs()["conditions"]


def smoke_papers() -> pd.DataFrame:
    st = gs()["smoke"]
    P = G.papers()
    sp = pd.read_parquet(C.SPLITS / "splits.parquet").set_index("paper_id")
    retained = set(pd.read_parquet(C.ITEMS / "reviews.parquet").paper_id)
    P = P[P.paper_id.isin(retained)]
    P = P[sp.loc[P.paper_id, "split"].to_numpy() == st["split"]]
    rng = np.random.default_rng(int(st["seed"]))
    pick = []
    for y in sorted(P.year.unique()):
        pick += list(rng.choice(sorted(P[P.year == y].paper_id), int(st["per_year"]), replace=False))
    return P[P.paper_id.isin(pick)].sort_values(["year", "paper_id"]).reset_index(drop=True)


def specs_for(cond: str, P: pd.DataFrame) -> list:
    c = conditions()[cond]
    pr = C.load_prompts(c["prompt"])
    mo = int(gs()["max_out"])
    out = []
    lf = c.get("length_factor") or {}
    for p in P.itertuples():
        if lf:     # length recalibration (voice conditions): ask for prompt_words / factor
            p = p._replace(prompt_words=int(round(p.prompt_words / float(lf.get(int(p.year), 1.0)))))
        system, user = G.messages(p, pr)
        meta = {"paper_id": p.paper_id, "year": int(p.year), "target_words": int(p.target_words),
                "prompt_words": int(p.prompt_words), "pages": int(p.pages_kept), "path": p.main_text_path,
                "cut_sha256": p.cut_sha256, "condition": cond}
        common = dict(custom_id=f"gen-{cond}-{p.paper_id}", model=c["model"], system=system, user=user,
                      pdf_key=p.pdf_key, max_output_tokens=mo, json_schema=G.schema(int(p.year)), meta=meta)
        if c["provider"] == "openai":
            out.append(PR.PdfRequestSpec(**common, reasoning_effort=c.get("effort"), filename=f"{p.paper_id}.pdf"))
        elif c["provider"] == "anthropic":
            out.append(AP.AnthropicPdfSpec(**common, thinking=c.get("thinking"),
                                           pdf_path=str(C.OPENREVIEW / p.main_text_path)))
        else:
            raise ValueError(c["provider"])
    return out


def check_pdfs(specs) -> None:
    for s in specs:
        b = (C.OPENREVIEW / s.meta["path"]).read_bytes()
        if sha256_bytes(b) != s.meta["cut_sha256"]:
            raise SystemExit(f"{s.meta['paper_id']}: main-text PDF changed on disk (sha mismatch)")
        if isinstance(s, AP.AnthropicPdfSpec) and not s.file_id and len(b) > ANTHROPIC_MAX_PDF_BYTES:
            raise SystemExit(f"{s.meta['paper_id']}: {len(b) / 1e6:.1f} MB exceeds the Anthropic request limit")


# --------------------------------------------------------------------------- #
# smoke
# --------------------------------------------------------------------------- #
def cmd_smoke(yes: bool) -> int:
    if not yes:
        raise SystemExit("smoke is paid: pass --yes")
    C.load_keys()
    P = smoke_papers()
    J.budget_check(0.5, "generation-style smokes")
    summary = {}
    for cond, c in conditions().items():
        specs = specs_for(cond, P)
        check_pdfs(specs)
        cdir = C.cell_cache(c["cell"])
        if c["provider"] == "openai":
            S.smoke(G.upload(specs), cdir, S.client(), workers=4)
        else:
            n, err = AP.run_realtime(AP.make_client(), specs, cdir, max_workers=4)
            print(f"[smoke] {cond}: {n} called, {len(err)} errors")
        recs = S.replay(specs, cdir, allow_missing=True, label=f"smoke {cond}")
        rep = G.report(specs, recs, cond)
        served = sorted({str(r.get("served_model") or r.get("model")) for r in recs.values()})
        real, _ = J.spend(recs.values())
        summary[cond] = {"n": rep["n"], "n_ok": rep["n_ok"], "served_models": served, "usd_real": real,
                         "length_ratio_median": rep["length_ratio_median"],
                         "mean_input_tokens": rep["mean_input_tokens"], "mean_output_tokens": rep["mean_output_tokens"]}
        print(f"[smoke] {cond}: {rep['n_ok']}/{rep['n']} usable, served {served}, ${real:.3f}, "
              f"length/target median {rep['length_ratio_median']}")
    OUT.mkdir(parents=True, exist_ok=True)
    C.write_json(OUT / "smoke_summary.json", summary)
    return 0


# --------------------------------------------------------------------------- #
# full run: estimate, run, audit, retry, collect
# --------------------------------------------------------------------------- #
def all_papers() -> pd.DataFrame:
    """Every retained paper (both splits): the step 03 items."""
    retained = set(pd.read_parquet(C.ITEMS / "reviews.parquet").paper_id)
    P = G.papers()
    return P[P.paper_id.isin(retained)].reset_index(drop=True)


def estimate(cond: str) -> dict:
    """Batch cost of the whole condition from its smoke records (list prices, Batch halves)."""
    c = conditions()[cond]
    sm = specs_for(cond, smoke_papers())
    recs = S.replay(sm, C.cell_cache(c["cell"]), allow_missing=True, label="")
    real, _ = J.spend(recs.values())
    per_sync = real / max(1, len(recs))
    n = len(all_papers())
    return {"condition": cond, "n_papers": n, "smoke_n": len(recs), "usd_per_review_sync": per_sync,
            "usd_per_review_batch": per_sync * 0.5, "usd_batch": per_sync * 0.5 * n}


def anthropic_upload(specs) -> list:
    files = {s.pdf_key: str(C.OPENREVIEW / s.meta["path"]) for s in specs}
    ids = AP.upload_pdfs(AP.make_client(), files, FILE_IDS, workers=8)
    return AP.with_file_ids(specs, ids)


def run_anthropic(cond: str, specs, est_per: float) -> None:
    c = conditions()[cond]
    cdir = C.cell_cache(c["cell"])
    bdir = C.cell(c["cell"]) / "batch" / "run"
    bdir.mkdir(parents=True, exist_ok=True)
    ratio = float(C.pipeline()["budget"]["max_overspend_ratio"])
    cl = AP.make_client()
    chunk = int(gs()["chunk_size"])
    ledger = []
    for i in range(0, 10_000):
        meta_p = bdir / f"chunk{i:02d}.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta.get("collected"):
                continue
        else:
            todo = [s for s in specs if S.cache.get(cdir, s.cache_key()) is None]
            if not todo:
                print(f"[run {cond}] every spec is cached", flush=True)
                break
            part = todo[:chunk]
            bid = AP.batch_submit(cl, part)
            meta = {"batch_id": bid, "custom_ids": [s.custom_id for s in part]}
            meta_p.write_text(json.dumps(meta))
            print(f"[run {cond}] chunk {i:02d}: submitted {len(part)} as {bid}", flush=True)
        part = [s for s in specs if s.custom_id in set(meta["custom_ids"])]
        counts = AP.batch_collect(cl, meta["batch_id"], part, cdir, poll_s=60, log=lambda m: None)
        meta["collected"], meta["counts"] = True, counts
        meta_p.write_text(json.dumps(meta))
        recs = [r for r in (S.cache.get(cdir, s.cache_key()) for s in specs) if r]
        real, _ = J.spend(recs)
        est = est_per * len(recs)
        ledger.append({"chunk": i, "counts": counts, "answered": len(recs), "usd_real": real, "usd_estimate_prorata": est})
        C.write_json(OUT / f"run_ledger_{cond}.json", ledger)
        print(f"[run {cond}] chunk {i:02d}: {counts}; {len(recs)} answered, ${real:.2f} vs ${est:.2f} pro rata", flush=True)
        if est and real > ratio * est:
            print(f"[run {cond}] STOP: spend exceeds {ratio:g} x the estimate", flush=True)
            return
        if not counts.get("succeeded"):
            print(f"[run {cond}] STOP: a chunk returned no success: {counts}", flush=True)
            return


def cmd_run(yes: bool, only: list | None) -> int:
    if not yes:
        raise SystemExit("run is paid: pass --yes")
    C.load_keys()
    P = all_papers()
    conds = only or list(conditions())
    ests = {c: estimate(c) for c in conds}
    J.budget_check(sum(e["usd_batch"] for e in ests.values()), "generation-style batches")
    C.write_json(OUT / "run_estimate.json", ests)
    for cond in conds:
        c = conditions()[cond]
        specs = specs_for(cond, P)
        if c["provider"] == "anthropic":
            specs = anthropic_upload(specs)
        check_pdfs(specs)
        print(f"[run {cond}] {len(specs)} papers; estimate ${ests[cond]['usd_batch']:.2f} (Batch)", flush=True)
        if c["provider"] == "openai":
            S.run_chunked(G.upload(specs), C.cell_cache(c["cell"]), C.cell(c["cell"]) / "batch" / "run",
                          chunk_size=int(gs()["chunk_size"]), est_real_per_spec=ests[cond]["usd_per_review_batch"],
                          max_ratio=float(C.pipeline()["budget"]["max_overspend_ratio"]))
        else:
            run_anthropic(cond, specs, ests[cond]["usd_per_review_batch"])
    return 0


def _parse_ok(spec):
    return lambda t: G.parse(t, spec.meta["year"])


def cmd_audit(only: list | None) -> dict:
    P = all_papers()
    out = {}
    for cond in only or list(conditions()):
        c = conditions()[cond]
        cdir = C.cell_cache(c["cell"])
        bad = []
        for s in specs_for(cond, P):
            if usable_record(s, cdir)[0] is None:
                bad.append(s.custom_id)
        out[cond] = {"n": len(P), "n_bad": len(bad), "bad": bad}
        print(f"[audit] {cond}: {len(P) - len(bad)}/{len(P)} usable; {len(bad)} to retry", flush=True)
    C.write_json(OUT / "audit.json", out)
    return out


def cmd_retry(yes: bool, only: list | None) -> int:
    """Regenerate each unusable review once, realtime, under cache version r1 (rule of step 02)."""
    if not yes:
        raise SystemExit("retry is paid: pass --yes")
    C.load_keys()
    P = all_papers()
    aud = cmd_audit(only)
    for cond in only or list(conditions()):
        c = conditions()[cond]
        bad = set(aud[cond]["bad"])
        if not bad:
            continue
        specs = S.retry_specs([s for s in specs_for(cond, P) if s.custom_id in bad], "r1")
        cdir = C.cell_cache(c["cell"])
        if c["provider"] == "openai":
            S.smoke(G.upload(specs), cdir, S.client(), workers=4)
        else:
            n, err = AP.run_realtime(AP.make_client(), anthropic_upload(specs), cdir, max_workers=4)
            print(f"[retry {cond}] {n} called, {len(err)} errors", flush=True)
    cmd_audit(only)
    return 0


def usable_record(s, cdir):
    for v in J.RETRY_VERSIONS:
        r = S.cache.get(cdir, (s if v == "v1" else S.retry_specs([s], v)[0]).cache_key())
        if r is not None and G.usable(r, s):
            return r, v != "v1"
    return None, False


def cmd_collect(only: list | None) -> int:
    P = all_papers()
    for cond in only or list(conditions()):
        c = conditions()[cond]
        cdir = C.cell_cache(c["cell"])
        rows, failed = [], []
        for s in specs_for(cond, P):
            rec, retried = usable_record(s, cdir)
            if rec is None:
                failed.append(s.meta["paper_id"])
                continue
            d = G.parse(rec["text"], s.meta["year"])
            order = C.form_fields(s.meta["year"])["text"]
            rows.append({"paper_id": s.meta["paper_id"], "year": s.meta["year"], "condition": cond,
                         "fields": json.dumps({f: d[f] for f in order}, ensure_ascii=False),
                         "text": render(d, order), "words": body_word_count(d, order),
                         "rating": float(d["rating"]), "confidence": float(d["confidence"]),
                         "target_words": s.meta["target_words"], "prompt_words": s.meta["prompt_words"],
                         "served_model": rec.get("served_model") or rec.get("model"),
                         "input_tokens": rec["usage"].get("input_tokens"),
                         "output_tokens": rec["usage"].get("output_tokens"),
                         "source": rec.get("source"), "retried": retried})
        df = pd.DataFrame(rows)
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT / f"{cond}_reviews.parquet", index=False)
        real, paper = J.spend(J.iter_cache(cdir))
        C.write_json(OUT / f"{cond}_collect_report.json", {
            "n_ok": len(df), "n_failed": len(failed), "failed": failed, "n_retried_ok": int(df.retried.sum()) if len(df) else 0,
            "served_models": sorted(df.served_model.unique().tolist()) if len(df) else [],
            "usd_real": real, "usd_paper": paper})
        print(f"[collect] {cond}: {len(df)} reviews, {len(failed)} failed, ${real:.2f} list", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("smoke", "estimate", "run", "audit", "retry", "collect"))
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--cond", action="append", default=None, help="restrict to these versions")
    a = ap.parse_args()
    if a.stage == "smoke":
        return cmd_smoke(a.yes)
    if a.stage == "estimate":
        print(json.dumps({c: estimate(c) for c in (a.cond or conditions())}, indent=1))
        return 0
    if a.stage == "run":
        return cmd_run(a.yes, a.cond)
    if a.stage == "audit":
        cmd_audit(a.cond)
        return 0
    if a.stage == "retry":
        return cmd_retry(a.yes, a.cond)
    return cmd_collect(a.cond)


if __name__ == "__main__":
    raise SystemExit(main())

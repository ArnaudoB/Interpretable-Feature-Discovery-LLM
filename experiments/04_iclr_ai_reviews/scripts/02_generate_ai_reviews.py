"""Step 02: one AI review per paper (gpt-5.4-mini, no reasoning, PDF input, Batch API).

    python scripts/02_generate_ai_reviews.py prompt           # offline: render one prompt per year
    python scripts/02_generate_ai_reviews.py smoke --yes      # 15 papers, realtime (uploads them)
    python scripts/02_generate_ai_reviews.py probe --yes      # 2-request batch: Batch takes file inputs
    python scripts/02_generate_ai_reviews.py estimate         # offline: full cost from the smoke
    python scripts/02_generate_ai_reviews.py run --yes        # upload the rest; chunked, spend-guarded
    python scripts/02_generate_ai_reviews.py audit            # refusals / truncations / invalid JSON
    python scripts/02_generate_ai_reviews.py retry --yes      # regenerate those once (cache key r1)
    python scripts/02_generate_ai_reviews.py collect          # offline: cache -> results/generation/ai_reviews.parquet

The prompt is ``prompts/generate_review.md`` filled per paper (see that file). The main-text PDF
goes in natively (``core.judging.pdf_requests.PdfRequestSpec``: Files API id, cache key on the
PDF's content). The output is strict JSON: one string per text field of the year's form, then
``rating`` and ``confidence`` as integer enums on the year's scale.

A record fails when it is empty (a refusal comes back as empty text), its JSON does not parse
or lacks a field, a text field is empty, or it hit the output cap. Failures are regenerated once;
a paper still failing is dropped and counted.

**Offline replay.** The cache key hashes the PDF's content key (``pdf_key`` in
``results/items/papers.parquet``), never the file or its upload id, so ``collect`` rebuilds
every request from the shipped tables and prompts and reads the responses from
``raw/cells/generation/cache`` with no PDF on disk and no API key. The API stages need the
main-text PDFs of step 01 (``raw/openreview/main_text/``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

import _config as C
import _judge as J
from core.baselines.ledger import paper_usd, real_usd
from core.judging import pdf_requests as PR
from core.judging import stages as S
from core.reviews.normalize import word_count

CELL = "generation"


# --------------------------------------------------------------------------- #
# Prompt and schema
# --------------------------------------------------------------------------- #
def scale(year: int, field: str) -> tuple[list[int], str]:
    """(allowed integers, the options as shown to the model) for a rating/confidence field."""
    form = C.invitations()[year]["review_form"][field]
    opts = form.get("value-radio") or form.get("value-dropdown")
    if field == "experience_assessment":        # 2020: ordinal stand-in for confidence
        vals = [len(opts) - i for i in range(len(opts))]
        lines = [f"{v}: {o}" for v, o in zip(vals, opts)]
    else:
        vals = [int(str(o).split(":")[0]) for o in opts]
        lines = [str(o) for o in opts]
    return sorted(vals), "\n".join(lines)


def schema(year: int) -> dict:
    ff = C.form_fields(year)
    rv, _ = scale(year, ff["rating"])
    cv, _ = scale(year, ff["confidence"])
    props = {f: {"type": "string"} for f in ff["text"]}
    props["rating"] = {"type": "integer", "enum": rv}
    props["confidence"] = {"type": "integer", "enum": cv}
    return {"name": f"iclr{year}_review",
            "schema": {"type": "object", "properties": props, "required": list(props),
                       "additionalProperties": False}}


def deadline_text(year: int) -> str:
    d = dt.date.fromisoformat(C.cfg()["data"]["submission_deadline"][year])
    return f"{d:%B} {d.day}, {d.year}"


def messages(p, pr: dict) -> tuple[str, str]:
    y = int(p.year)
    ff = C.form_fields(y)
    desc = pr[f"fields.{y}"]
    if list(desc) != ff["text"]:
        raise ValueError(f"{y}: prompt fields {list(desc)} != form text fields {ff['text']}")
    fields = "\n".join(f'- "{f}": {desc[f]}' for f in ff["text"])
    _, rscale = scale(y, ff["rating"])
    _, cscale = scale(y, ff["confidence"])
    system = C.fill(pr["generate.system"], YEAR=y, MONTH=p.review_month,
                    MONTH_YEAR=int(p.review_month_year), DEADLINE=deadline_text(y),
                    GUIDELINES=pr[f"guidelines.{y}"].strip(), FIELDS=fields, N=int(p.prompt_words),
                    RATING_SCALE=rscale, CONFIDENCE_SCALE=cscale)
    return system, pr["generate.user"]


def papers() -> pd.DataFrame:
    return pd.read_parquet(C.ITEMS / "papers.parquet").sort_values(["year", "paper_id"]).reset_index(drop=True)


def build_specs(P: pd.DataFrame | None = None) -> list:
    g = C.pipeline()["generation"]
    pr = C.load_prompts("generate_review")
    P = papers() if P is None else P
    specs = []
    for p in P.itertuples():
        system, user = messages(p, pr)
        specs.append(PR.PdfRequestSpec(
            custom_id=f"gen:{p.paper_id}", model=g["model"], system=system, user=user,
            pdf_key=p.pdf_key, max_output_tokens=int(g["max_out"]), json_schema=schema(int(p.year)),
            reasoning_effort=g["effort"], filename=f"{p.paper_id}.pdf",
            meta={"paper_id": p.paper_id, "year": int(p.year), "target_words": int(p.target_words),
                  "prompt_words": int(p.prompt_words),
                  "pages": int(p.pages_kept), "path": p.main_text_path}))
    return specs


def parse(text: str, year: int | None = None) -> dict:
    d = json.loads(text)
    years = [year] if year else C.years()
    for y in years:
        ff = C.form_fields(y)
        if set(d) == set(ff["text"]) | {"rating", "confidence"}:
            if any(not str(d[f]).strip() for f in ff["text"]):
                raise ValueError("empty text field")
            if not isinstance(d["rating"], int) or not isinstance(d["confidence"], int):
                raise ValueError("non-integer rating/confidence")
            return d
    raise ValueError(f"fields {sorted(d)} match no year's form")


def usable(rec, spec) -> bool:
    if not S.usable(rec, lambda t: parse(t, spec.meta["year"])):
        return False
    return (rec.get("usage") or {}).get("output_tokens", 0) < spec.max_output_tokens - 5


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def upload(specs) -> list:
    files = {s.pdf_key: C.OPENREVIEW / s.meta["path"] for s in specs}
    id_map = PR.upload_pdfs(S.client(), files, C.cell(CELL) / "file_ids.json")
    return PR.with_file_ids(specs, id_map)


def report(specs, recs, label: str) -> dict:
    rows = []
    for s in specs:
        r = recs.get(s.custom_id)
        u = (r or {}).get("usage") or {}
        row = {"paper_id": s.meta["paper_id"], "year": s.meta["year"], "pages": s.meta["pages"],
               "target_words": s.meta["target_words"], "input_tokens": u.get("input_tokens"),
               "output_tokens": u.get("output_tokens"), "ok": bool(r) and usable(r, s)}
        if row["ok"]:
            d = parse(r["text"], s.meta["year"])
            ff = C.form_fields(s.meta["year"])
            row["words"] = sum(word_count(str(d[f])) for f in ff["text"])
            row["ratio"] = row["words"] / s.meta["target_words"]
            row["rating"], row["confidence"] = d["rating"], d["confidence"]
        rows.append(row)
    df = pd.DataFrame(rows)
    ok = df[df.ok]
    rep = {"label": label, "n": int(len(df)), "n_ok": int(df.ok.sum()),
           "length_ratio_median": float(ok.ratio.median()) if len(ok) else None,
           "length_ratio_within_15pct": float(((ok.ratio - 1).abs() <= 0.15).mean()) if len(ok) else None,
           "mean_input_tokens": float(df.input_tokens.mean()),
           "mean_input_tokens_per_page": float((df.input_tokens / df.pages).mean()),
           "mean_output_tokens": float(df.output_tokens.mean()),
           "max_output_tokens": float(df.output_tokens.max()), "rows": rows}
    return rep


def write_examples(specs, recs, path, k=3) -> None:
    lines = ["# Generation smoke: first examples\n"]
    for s in specs[:k]:
        r = recs.get(s.custom_id)
        lines += [f"## {s.meta['paper_id']} ({s.meta['year']}, target {s.meta['target_words']} words)\n",
                  "```json", json.dumps(json.loads(r["text"]), indent=1, ensure_ascii=False) if r else "(missing)",
                  "```\n"]
    path.write_text("\n".join(lines))


def smoke_specs(specs):
    g = C.pipeline()["generation"]
    return J.smoke_sample(specs, n=int(g["smoke_n"]), seed=int(g["smoke_seed"]))


def probe_specs(specs):
    smoke_ids = {s.custom_id for s in smoke_specs(specs)}
    rest = [s for s in specs if s.custom_id not in smoke_ids]
    return J.smoke_sample(rest, n=int(C.pipeline()["generation"]["probe_batch_n"]), seed=1)


def estimate(specs) -> dict:
    g = C.pipeline()["generation"]
    sm = smoke_specs(specs)
    recs = S.replay(sm, C.cell_cache(CELL), allow_missing=True, label="smoke")
    rep = report(sm, recs, "smoke")
    df = pd.DataFrame(rep["rows"]).dropna(subset=["input_tokens"])
    # input = fixed prompt part + per-page part, fitted on the smoke (least squares)
    A = np.c_[np.ones(len(df)), df.pages.to_numpy(float)]
    coef, *_ = np.linalg.lstsq(A, df.input_tokens.to_numpy(float), rcond=None)
    P = papers()
    in_tok = float(coef[0] * len(P) + coef[1] * P.pages_kept.sum())
    out_tok = float(df.output_tokens.mean() * len(P))
    model = g["model"]
    est = {"model": model, "n_papers": int(len(P)), "smoke_n": int(len(df)),
           "input_fixed_tokens": float(coef[0]), "input_tokens_per_page": float(coef[1]),
           "pages_total": int(P.pages_kept.sum()), "input_tokens": in_tok, "output_tokens": out_tok,
           "usd_real_batch": real_usd(model, in_tok, out_tok, batch=True),
           "usd_real_sync": real_usd(model, in_tok, out_tok, batch=False),
           "usd_paper": paper_usd(model, in_tok, out_tok),
           "usd_real_per_request": real_usd(model, in_tok, out_tok, batch=True) / len(P),
           "smoke_usd_real": J.spend(recs.values())[0],
           "smoke_parse_rate": rep["n_ok"] / max(1, rep["n"]),
           "smoke_length_ratio_median": rep["length_ratio_median"]}
    C.write_json(C.GEN / "estimate.json", est)
    print(f"[estimate] {len(P)} papers, {est['pages_total']} pages: {in_tok / 1e6:.1f}M in "
          f"({coef[0]:.0f} + {coef[1]:.0f}/page) + {out_tok / 1e6:.2f}M out -> "
          f"${est['usd_real_batch']:.2f} list (Batch) | ${est['usd_real_sync']:.2f} sync | "
          f"${est['usd_paper']:.2f} paper basis; smoke spent ${est['smoke_usd_real']:.2f}")
    return est


def collect(specs, allow_missing: bool) -> None:
    cache_dir = C.cell_cache(CELL)
    rows, failed = [], []
    for s in specs:
        rec = None
        for v in J.RETRY_VERSIONS:
            r = S.cache.get(cache_dir, (s if v == "v1" else S.retry_specs([s], v)[0]).cache_key())
            if r is not None and usable(r, s):
                rec = r
                break
        if rec is None:
            r1 = S.cache.get(cache_dir, s.cache_key())
            failed.append({"paper_id": s.meta["paper_id"], "year": s.meta["year"],
                           "reason": ("missing" if r1 is None else "error" if r1.get("error") else
                                      "empty_or_refusal" if not (r1.get("text") or "").strip() else
                                      "truncated" if (r1.get("usage") or {}).get("output_tokens", 0)
                                      >= s.max_output_tokens - 5 else "invalid_json")})
            continue
        d = parse(rec["text"], s.meta["year"])
        ff = C.form_fields(s.meta["year"])
        rows.append({"paper_id": s.meta["paper_id"], "year": s.meta["year"],
                     "fields": json.dumps({f: d[f] for f in ff["text"]}, ensure_ascii=False),
                     "rating": float(d["rating"]), "confidence": float(d["confidence"]),
                     "target_words": s.meta["target_words"],
                     "input_tokens": rec["usage"].get("input_tokens"),
                     "output_tokens": rec["usage"].get("output_tokens"),
                     "source": rec.get("source"), "retried": rec["request_hash"] != s.cache_key()})
    if failed and not allow_missing:
        missing = [f for f in failed if f["reason"] == "missing"]
        if missing:
            raise SystemExit(f"{len(missing)} papers have no record; run/retry first or --allow-missing")
    df = pd.DataFrame(rows)
    C.GEN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.GEN / "ai_reviews.parquet", index=False)
    real, paper = J.spend(J.iter_cache(cache_dir))
    rep = {"n_specs": len(specs), "n_ok": len(df), "n_failed": len(failed),
           "failed_by_reason": pd.Series([f["reason"] for f in failed]).value_counts().to_dict(),
           "n_retried_ok": int(df.retried.sum()) if len(df) else 0, "failed": failed,
           "usd_real": real, "usd_paper": paper}
    C.write_json(C.GEN / "collect_report.json", rep)
    print(f"[collect] {len(df)} AI reviews; {len(failed)} failed {rep['failed_by_reason']}; "
          f"${real:.2f} list / ${paper:.2f} paper")


def main() -> int:
    ap = J.add_stage_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]),
                          stages=("prompt", "smoke", "probe", "estimate", "run", "audit", "retry",
                                  "collect"))
    a = ap.parse_args()
    if a.stage == "probe" and not a.yes:
        raise SystemExit("`probe` issues paid API calls -- pass --yes to confirm.")
    J.guard(a.stage, a.yes)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.stage in ("smoke", "probe", "run", "retry"):
        C.load_keys()
    C.GEN.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    cache_dir = C.cell_cache(CELL)
    g = C.pipeline()["generation"]

    if a.stage == "prompt":
        P = papers()
        pr = C.load_prompts("generate_review")
        lines = [f"# Generation prompt, rendered (prompts/generate_review.md, sha256 "
                 f"{C.prompt_sha256('generate_review')[:12]})\n"]
        for y in C.years():
            p = next(P[P.year == y].itertuples())
            system, user = messages(p, pr)
            lines += [f"## ICLR {y} (paper {p.paper_id}, target {p.target_words} words, "
                      f"{p.pages_kept} pages attached)\n", "### system\n", "```text", system, "```\n",
                      "### user (after the PDF)\n", "```text", user, "```\n", "### JSON schema\n",
                      "```json", json.dumps(schema(y), indent=1), "```\n"]
        (C.GEN / "prompt_preview.md").write_text("\n".join(lines))
        print(f"[prompt] wrote {C.GEN / 'prompt_preview.md'}")
        return 0
    if a.stage == "smoke":
        sm = upload(smoke_specs(specs))
        print(f"[smoke] {len(sm)} papers, realtime, 5 in parallel", flush=True)
        recs = {s.custom_id: r for s, r in zip(sm, S.smoke(sm, cache_dir, workers=5)) if r is not None}
        rep = report(sm, recs, "smoke")
        C.write_json(C.GEN / "smoke_report.json", rep)
        write_examples(sm, recs, C.GEN / "smoke_examples.md")
        print(f"[smoke] {rep['n_ok']}/{rep['n']} usable; length ratio median "
              f"{rep['length_ratio_median']}, within 15%: {rep['length_ratio_within_15pct']}; "
              f"mean in {rep['mean_input_tokens']:.0f} ({rep['mean_input_tokens_per_page']:.0f}/page), "
              f"out {rep['mean_output_tokens']:.0f}")
        estimate(specs)
        return 0
    if a.stage == "probe":
        from core.judging.batch import collect_into_cache, poll_until_done, submit_batches, build_jsonl_chunked
        pb = upload(probe_specs(specs))
        bdir = C.cell(CELL) / "batch" / "probe"
        cl = S.client()
        meta = submit_batches(cl, build_jsonl_chunked(pb, bdir), pb[0].endpoint, bdir / "meta.json")
        for bid in meta["batch_ids"]:
            b = poll_until_done(cl, bid, interval_s=60)
            summ = collect_into_cache(cl, b, {s.custom_id: s for s in pb}, cache_dir, bdir)
            print(f"[probe] batch {bid}: {summ}")
        recs = S.replay(pb, cache_dir, allow_missing=True, label="probe")
        print(f"[probe] usable: {sum(usable(recs[s.custom_id], s) for s in pb if s.custom_id in recs)}/{len(pb)}")
        return 0
    if a.stage == "estimate":
        estimate(specs)
        return 0
    if a.stage == "run":
        est = C.read_json(C.GEN / "estimate.json")
        J.budget_check(est["usd_real_batch"], "generation batch")
        specs = upload(specs)
        S.run_chunked(specs, cache_dir, C.cell(CELL) / "batch" / "run",
                      chunk_size=int(g["chunk_size"]), est_real_per_spec=est["usd_real_per_request"],
                      max_ratio=float(C.pipeline()["budget"]["max_overspend_ratio"]),
                      ledger_path=C.GEN / "run_ledger.json")
    elif a.stage == "audit":
        by = {s.custom_id: s for s in specs}
        rep = S.audit(specs, cache_dir, versions=J.RETRY_VERSIONS)
        trunc = [c for c in rep["ok"] if not usable(S.first_good(by[c], cache_dir, J.RETRY_VERSIONS), by[c])]
        bad = {k: v for k, v in rep.items() if k != "ok"}
        bad["truncated_or_invalid"] = trunc + [c for c in rep["unparseable"]]
        C.write_json(C.GEN / "audit.json", {k: v for k, v in bad.items()})
        print(f"[audit] ok {len(rep['ok']) - len(trunc)}; " + ", ".join(f"{k} {len(v)}" for k, v in bad.items()))
    elif a.stage == "retry":
        _retry(upload(specs), cache_dir)
    elif a.stage == "collect":
        collect(specs, a.allow_missing)
    return 0


def _retry(specs, cache_dir) -> None:
    """Regenerate, once (cache key r1), every paper whose v1 record is not usable."""
    from core.judging.batch import run_concurrent
    bad = [s for s in specs if not usable(S.cache.get(cache_dir, s.cache_key()), s)]
    todo = [s for s in S.retry_specs(bad, "r1") if S.cache.get(cache_dir, s.cache_key()) is None]
    if not todo:
        print("[retry] nothing to retry (or the one regeneration is used up)")
        return
    print(f"[retry] regenerating {len(todo)} papers at cache_version=r1")
    run_concurrent(S.client(), todo, cache_dir, max_workers=5)


if __name__ == "__main__":
    raise SystemExit(main())

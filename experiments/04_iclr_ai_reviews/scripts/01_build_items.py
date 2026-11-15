"""Step 01: items -- main-text PDFs, the review forms, one human review per paper, length targets.

    python scripts/01_build_items.py

* **Main text.** Each submitted PDF is cut at the page holding its references heading
  (``core.reviews.pdf.cut_main_text``; full PDF kept when no heading is found). A cut above
  ``data.max_pdf_mb`` has its images downsampled to 150 dpi JPEG (``reencode_images``) and is
  flagged; the request cache key then carries a ``:re150`` suffix.
* **Form fields** per year from the review invitation (``_config.form_fields``): free-text fields
  in form order, minus 2020's ``title`` (forced to "Official Blind Review #N"); rating and
  confidence roles from config.yaml (2020 has no confidence field: its
  ``experience_assessment`` is the analogue, scored 4 = most experienced ... 1 = least).
* **Human review.** One per paper, drawn with ``default_rng([seed, year, crc32(forum)])`` among
  its reviews of >= 100 words (sorted by id) that carry no post-discussion marker
  (``core.reviews.quality.post_discussion``: OpenReview keeps only a review's latest version, and
  text written after the author discussion would label a human review). A paper with no such review is
  excluded (``excluded``), counted. ``human_reviews.parquet`` holds the selected review of
  each paper; the data card counts every review.
* **Cuts are reused**: a main-text PDF whose bytes match the previous run's record is not
  rewritten (a re-run never touches files a running upload may be reading).
* **Length target.** Each paper's AI review targets a word count drawn (seeded per paper) from
  that year's pool: the word counts of every >= 100-word review of every eligible paper. A
  target, once drawn, is kept: when ``papers.parquet`` exists, its targets are reused (they
  are what the generator is asked for, and the generation cache keys depend on them).
  Years in ``data.length_recalibration`` (2022) draw the target from the pool of reviews
  without post-discussion markers and ask the generator for ``prompt_words`` =
  round(target / overshoot) words, ``overshoot`` being the generator's median words/target on
  that year's form; elsewhere ``prompt_words`` = ``target_words``.
* **Review month.** "You are reviewing in {month} {year}" uses the month of the median first
  review of the year's eligible papers.

Writes results/items/{papers.parquet, human_reviews.parquet, form_fields.json, length_pool.json,
data_card.json} and raw/openreview/main_text/<year>/<forum>.pdf. Needs step 00's downloads.
"""
from __future__ import annotations

import datetime as dt
import json
import zlib

import numpy as np
import pandas as pd

import _config as C
from core.reviews import openreview_fetch as OR
from core.reviews.normalize import body_word_count
from core.reviews.pdf import cut_main_text, reencode_images, sha256_bytes
from core.reviews.quality import post_discussion

RE_SUFFIX = ":re150"


def crc(s: str) -> int:
    return zlib.crc32(s.encode())


def leading_int(v) -> float:
    try:
        return float(str(v).split(":")[0].strip())
    except ValueError:
        return float("nan")


def confidence_value(year: int, field: str, v) -> float:
    """Numeric confidence; 2020's experience_assessment is ordinal over its option list."""
    if v is None:
        return float("nan")
    form = C.invitations()[year]["review_form"][field]
    opts = form.get("value-radio") or form.get("value-dropdown")
    if field == "experience_assessment":
        return float(len(opts) - opts.index(v)) if v in opts else float("nan")
    return leading_int(v)


def month_name(ms: float) -> tuple[str, int]:
    d = dt.datetime.fromtimestamp(ms / 1000, dt.UTC)
    return d.strftime("%B"), d.year


def main() -> int:
    d = C.cfg()["data"]
    seed = int(d["seed"])
    smp = pd.read_parquet(C.RES_OR / "sample.parquet")
    notes = {y: {s["id"]: s for s in json.loads((C.NOTES / f"{y}.json").read_text())}
             for y in C.years()}
    pop = pd.read_parquet(C.RES_OR / "population.parquet")
    ff = {y: C.form_fields(y) for y in C.years()}
    C.write_json(C.ITEMS / "form_fields.json", {str(y): v for y, v in ff.items()})

    # length pools and review months, over every eligible paper of the year
    pools, clean_pools, months = {}, {}, {}
    for y in C.years():
        el = set(pop[(pop.year == y) & pop.eligible].forum)
        revs = [r.get("content") or {} for f in el for r in OR.reviews_of(notes[y][f])]
        wc = [body_word_count(c, ff[y]["text"]) for c in revs]
        pd_flag = [post_discussion(" \n".join(str(c.get(k)) for k in ff[y]["text"] if c.get(k))) for c in revs]
        pools[y] = np.array(sorted(w for w in wc if w >= d["min_review_words"]))
        clean_pools[y] = np.array(sorted(w for w, f_ in zip(wc, pd_flag) if w >= d["min_review_words"] and not f_))
        firsts = pop[(pop.year == y) & pop.eligible].first_review_ms.dropna()
        months[y] = month_name(float(np.median(firsts)))
    C.write_json(C.ITEMS / "length_pool.json", {
        str(y): {"n": int(len(p)), "median": float(np.median(p)), "p10": float(np.percentile(p, 10)),
                 "p90": float(np.percentile(p, 90)), "n_clean": int(len(clean_pools[y])),
                 "median_clean": float(np.median(clean_pools[y])), "review_month": months[y][0],
                 "review_month_year": months[y][1]} for y, p in pools.items()})

    prev = {}
    if (C.ITEMS / "papers.parquet").exists():          # cut records of an earlier run (reuse)
        prev = pd.read_parquet(C.ITEMS / "papers.parquet").set_index("paper_id").to_dict(orient="index")
    papers, reviews = [], []
    for r in smp.sort_values(["year", "stratum", "rank"]).itertuples():
        y, f = int(r.year), r.forum
        sub = notes[y][f]
        out = C.MAIN_TEXT / str(y) / f"{f}.pdf"
        old = prev.get(f)
        if (old is not None and old["source_sha256"] == r.sha256 and out.exists()
                and sha256_bytes(out.read_bytes()) == old["cut_sha256"]):
            cut = {k: old[k] for k in ("pages_total", "references_page", "pages_kept", "cut_sha256", "pdf_key")}
            cut["fallback_full"] = bool(old["cut_fallback_full"])
            cut["references_page"] = None if pd.isna(cut["references_page"]) else int(cut["references_page"])
            re = {"reencoded": bool(old["reencoded"])}        # the cut on disk is reused, never rewritten
        else:
            cut = cut_main_text((C.OPENREVIEW / r.path).read_bytes(), out)
            re = {"reencoded": False}
            if out.stat().st_size > float(d["max_pdf_mb"]) * 1e6:
                re = reencode_images(out)
                cut["cut_sha256"] = re["cut_sha256"]
                cut["pdf_key"] += RE_SUFFIX
        # reviews of the paper
        revs = sorted(OR.reviews_of(sub), key=lambda x: x["id"])
        rows = []
        for rv in revs:
            c = rv.get("content") or {}
            wc = body_word_count(c, ff[y]["text"])
            pdisc = post_discussion(" \n".join(str(c.get(k)) for k in ff[y]["text"] if c.get(k)))
            rows.append({
                "review_id": rv["id"], "forum": f, "year": y,
                "signature": (rv.get("signatures") or [""])[0],   # anonymous id only
                "tcdate": rv.get("tcdate"), "word_count": wc,
                "eligible_100": wc >= d["min_review_words"], "post_discussion": pdisc,
                "fields": json.dumps({k: c.get(k) for k in ff[y]["text"]}, ensure_ascii=False),
                "enums": json.dumps({k: c.get(k) for k in ff[y]["enum"]}, ensure_ascii=False),
                "rating": leading_int(c.get(ff[y]["rating"])),
                "confidence": confidence_value(y, ff[y]["confidence"], c.get(ff[y]["confidence"]))})
        excl_pd = bool(d.get("exclude_post_discussion", True))
        elig = [x for x in rows if x["eligible_100"] and not (excl_pd and x["post_discussion"])]
        pick = elig[int(np.random.default_rng([seed, y, crc(f)]).integers(len(elig)))] if elig else None
        for x in rows:
            x["selected"] = pick is not None and x["review_id"] == pick["review_id"]
        reviews += rows
        recal = (d.get("length_recalibration") or {}).get(y)
        if recal:          # redrawn from the clean pool; the generator is asked for target / overshoot
            target = int(np.random.default_rng([seed, y, crc(f), 2]).choice(clean_pools[y]))
            prompt_words = int(round(target / float(recal["overshoot"])))
        else:              # frozen: what the generator was told (cache keys depend on it)
            target = (int(old["target_words"]) if old is not None and "target_words" in old
                      else int(np.random.default_rng([seed, y, crc(f), 1]).choice(pools[y])))
            prompt_words = target
        deadline = pd.Timestamp(d["submission_deadline"][y], tz="UTC")
        rev_t = pd.Timestamp(int(r.revision_ms), unit="ms", tz="UTC")
        papers.append({
            "paper_id": f, "year": y, "decision": r.stratum, "rank": int(r.rank),
            "revision_id": r.revision_id, "revision_ms": int(r.revision_ms),
            "first_review_ms": int(r.first_review_ms),
            "revision_after_deadline_days": (rev_t - deadline).total_seconds() / 86400,
            "n_pdf_revisions_after": int(r.n_pdf_revisions_after),
            "source_path": r.path, "source_sha256": r.sha256, "pages_total": cut["pages_total"],
            "references_page": cut["references_page"], "pages_kept": cut["pages_kept"],
            "cut_fallback_full": cut["fallback_full"], "reencoded": re["reencoded"],
            "main_text_path": str(out.relative_to(C.OPENREVIEW)), "main_text_bytes": out.stat().st_size,
            "cut_sha256": cut["cut_sha256"], "pdf_key": cut["pdf_key"],
            "human_review_id": pick["review_id"] if pick else None,
            "human_words": pick["word_count"] if pick else None,
            "excluded": None if pick else "no_review_without_post_discussion_markers",
            "n_reviews": len(rows), "target_words": target, "prompt_words": prompt_words,
            "review_month": months[y][0], "review_month_year": months[y][1],
            "deadline": d["submission_deadline"][y]})
    P = pd.DataFrame(papers)
    R = pd.DataFrame(reviews)
    C.ITEMS.mkdir(parents=True, exist_ok=True)
    P.to_parquet(C.ITEMS / "papers.parquet", index=False)
    R[R.selected].reset_index(drop=True).to_parquet(C.ITEMS / "human_reviews.parquet", index=False)

    card = {
        "n_papers": int(len(P)),
        "by_year_decision": P.groupby(["year", "decision"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "reviews_per_paper": float(P.n_reviews.mean()),
        "n_human_reviews": int(len(R)),
        "selected_human_words_median_by_year": P.groupby("year").human_words.median().to_dict(),
        "target_words_median_by_year": P.groupby("year").target_words.median().to_dict(),
        "prompt_words_median_by_year": P.groupby("year").prompt_words.median().to_dict(),
        "pages_kept_median": float(P.pages_kept.median()),
        "pages_total_median": float(P.pages_total.median()),
        "cut_fallback_full": int(P.cut_fallback_full.sum()),
        "reencoded": int(P.reencoded.sum()),
        "main_text_mb_max": float(P.main_text_bytes.max() / 1e6),
        "revision_after_deadline_gt_1day": int((P.revision_after_deadline_days > 1).sum()),
        "revision_before_deadline_minus_30days": int((P.revision_after_deadline_days < -30).sum()),
        "papers_revised_after_submission": int((P.n_pdf_revisions_after > 0).sum()),
        "review_month": {str(y): f"{m} {yy}" for y, (m, yy) in months.items()},
        "post_discussion_reviews_share": float(R.post_discussion.mean()),
        "papers_excluded_no_clean_review": int(P.excluded.notna().sum()),
        "papers_excluded_by_year": P[P.excluded.notna()].groupby("year").size().to_dict(),
        "form_text_fields": {str(y): v["text"] for y, v in ff.items()},
    }
    C.write_json(C.ITEMS / "data_card.json", card)
    print(json.dumps(card, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

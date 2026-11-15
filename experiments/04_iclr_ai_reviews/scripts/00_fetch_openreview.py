"""Step 00: OpenReview data for ICLR 2020-2022 (free; API v1, sequential with back-off; needs a login).

    python scripts/00_fetch_openreview.py discover   # invitations + review forms -> invitations.json
    python scripts/00_fetch_openreview.py metadata   # every submission with its reviews/decision
    python scripts/00_fetch_openreview.py sample     # eligibility, strata, seeded candidate order
    python scripts/00_fetch_openreview.py pdfs       # submitted PDFs, walking each stratum's order
    python scripts/00_fetch_openreview.py verify     # 10-paper check against the camera-ready

**Sampling** (config.yaml ``data``). A paper is eligible when its decision is accept, reject or
withdrawn (desk-rejected and undecided papers are excluded) and at least one of its official
reviews has >= 100 words over its text fields (``core.reviews.normalize.body_word_count``).
Each year's 500 papers are allocated to its strata in proportion to the eligible counts
(largest remainder). Within a stratum, papers are ordered by a seeded permutation
(``default_rng([seed, year, stratum index])`` over the ids sorted), and the first ones whose
submitted PDF is recovered are taken: a paper with no PDF revision before its first review, or
an unreadable PDF, is dropped, counted, and replaced by the next one in its stratum.

**Submitted PDF**: the latest PDF revision dated before the paper's first official review
(``core.reviews.openreview_fetch.pick_submitted_revision``), not the camera-ready.

**Login.** Every stage but ``sample`` reads an OpenReview login from ``OPENREVIEW_USERNAME`` and
``OPENREVIEW_PASSWORD`` (environment, or ``.env`` at the repository root).
``raw/openreview/MANIFEST.json`` holds the SHA-256 of every downloaded file, so a re-download can
be checked byte for byte; the downloads themselves are not shipped.

Writes raw/openreview/{notes/<year>.json, pdfs/<year>/<forum>__<rev>.pdf, pdf_log.jsonl,
MANIFEST.json} and results/openreview/{invitations.json, population.parquet, sample_plan.json,
candidates.parquet, sample.parquet, drops.json, verify_10.{json,md}}.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import _config as C
from core.reviews import openreview_fetch as OR
from core.reviews.normalize import body_word_count, clean_text
from core.reviews.pdf import page_texts, sha256_bytes

PDF_LOG = C.OPENREVIEW / "pdf_log.jsonl"


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def manifest_add(paths) -> None:
    man = C.read_json(C.MANIFEST) if C.MANIFEST.exists() else {}
    for p in paths:
        p = Path(p)
        man[str(p.relative_to(C.OPENREVIEW))] = {"sha256": sha256_bytes(p.read_bytes()),
                                                 "bytes": p.stat().st_size}
    C.write_json(C.MANIFEST, dict(sorted(man.items())))


# --------------------------------------------------------------------------- #
# discover / metadata
# --------------------------------------------------------------------------- #
def discover(cl) -> None:
    out = {}
    for y in C.years():
        inv = OR.discover_invitations(cl, y)
        out[str(y)] = inv
        print(f"[discover] {y}: {inv['invitations']}")
        print(f"           review form fields: {list(inv['review_form'])}")
    C.write_json(C.RES_OR / "invitations.json", out)
    print("[discover] wrote results/openreview/invitations.json (copy `invitations` into "
          "pipeline.yaml openreview.invitations)")


def metadata(cl) -> None:
    inv = {int(k): v for k, v in C.read_json(C.RES_OR / "invitations.json").items()}
    C.NOTES.mkdir(parents=True, exist_ok=True)
    for y in C.years():
        p = C.NOTES / f"{y}.json"
        if p.exists():
            print(f"[metadata] {y}: cached ({p.name})")
            continue
        subs = OR.fetch_submissions(cl, inv[y])
        p.write_text(json.dumps(subs, ensure_ascii=False))
        manifest_add([p])
        print(f"[metadata] {y}: {len(subs)} submissions -> {p}")


def load_notes(year: int) -> list[dict]:
    return json.loads((C.NOTES / f"{year}.json").read_text())


# --------------------------------------------------------------------------- #
# sample
# --------------------------------------------------------------------------- #
def population() -> pd.DataFrame:
    rows = []
    for y in C.years():
        ff = C.form_fields(y)
        for s in load_notes(y):
            revs = OR.reviews_of(s)
            wc = [body_word_count(r.get("content") or {}, ff["text"]) for r in revs]
            rows.append({"year": y, "forum": s["id"], "kind": s["kind"],
                         "decision": OR.decision_of(s), "n_reviews": len(revs),
                         "n_reviews_100w": int(sum(w >= C.cfg()["data"]["min_review_words"]
                                                   for w in wc)),
                         "first_review_ms": OR.first_review_ms(s)})
    df = pd.DataFrame(rows)
    df["eligible"] = df.decision.isin(C.cfg()["data"]["strata"]) & (df.n_reviews_100w > 0)
    return df


def allocate(counts: dict, total: int) -> dict:
    """Largest-remainder proportional allocation of ``total`` over ``counts``."""
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    base = {k: int(np.floor(v)) for k, v in raw.items()}
    left = total - sum(base.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - base[k]), k))[:left]:
        base[k] += 1
    return base


def sample() -> None:
    d = C.cfg()["data"]
    pop = population()
    pop.to_parquet(C.RES_OR / "population.parquet", index=False)
    plan, cands = {}, []
    for y in C.years():
        el = pop[(pop.year == y) & pop.eligible]
        counts = {s: int((el.decision == s).sum()) for s in d["strata"]}
        quota = allocate(counts, int(d["per_year"]))
        plan[str(y)] = {"population": int((pop.year == y).sum()),
                        "by_decision": pop[pop.year == y].decision.value_counts().to_dict(),
                        "eligible": counts, "quota": quota,
                        "excluded_no_100w_review": int(((pop.year == y)
                                                        & pop.decision.isin(d["strata"])
                                                        & ~pop.eligible).sum())}
        for si, s in enumerate(d["strata"]):
            ids = sorted(el[el.decision == s].forum)
            order = np.random.default_rng([int(d["seed"]), y, si]).permutation(len(ids))
            cands += [{"year": y, "stratum": s, "rank": r, "forum": ids[i]}
                      for r, i in enumerate(order)]
    C.write_json(C.RES_OR / "sample_plan.json", plan)
    pd.DataFrame(cands).to_parquet(C.RES_OR / "candidates.parquet", index=False)
    for y, p in plan.items():
        print(f"[sample] {y}: eligible {p['eligible']} -> quota {p['quota']} "
              f"(population {p['population']}, {p['excluded_no_100w_review']} without a >=100-word review)")


# --------------------------------------------------------------------------- #
# pdfs
# --------------------------------------------------------------------------- #
def read_log() -> dict:
    if not PDF_LOG.exists():
        return {}
    return {r["forum"]: r for r in (json.loads(x) for x in PDF_LOG.read_text().splitlines() if x.strip())}


def fetch_one(cl, year: int, forum: str, first_ms: int) -> dict:
    revs = OR.revisions_of(cl, forum)
    pick = OR.pick_submitted_revision(revs, first_ms)
    rec = {"forum": forum, "year": year, "first_review_ms": first_ms,
           "revisions": [{k: r[k] for k in ("id", "tcdate", "has_pdf")} for r in revs],
           "n_pdf_revisions": sum(r["has_pdf"] for r in revs)}
    if pick is None:
        return {**rec, "status": "no_pdf_revision_before_first_review"}
    rec.update(revision_id=pick["id"], revision_ms=pick["tcdate"],
               n_pdf_revisions_after=sum(r["has_pdf"] and r["tcdate"] > pick["tcdate"] for r in revs))
    try:
        b = OR.download_revision_pdf(cl, pick["id"])
    except Exception as exc:  # noqa: BLE001
        return {**rec, "status": "download_error", "error": str(exc)[:300]}
    if not b.startswith(b"%PDF"):
        return {**rec, "status": "not_a_pdf"}
    try:
        n_pages = len(page_texts(b, max_pages=None))
    except Exception as exc:  # noqa: BLE001
        return {**rec, "status": "unreadable_pdf", "error": str(exc)[:300]}
    p = C.PDFS / str(year) / f"{forum}__{pick['id']}.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)
    return {**rec, "status": "ok", "path": str(p.relative_to(C.OPENREVIEW)),
            "sha256": sha256_bytes(b), "bytes": len(b), "pages": n_pages}


def pdfs(cl) -> None:
    d = C.cfg()["data"]
    plan = C.read_json(C.RES_OR / "sample_plan.json")
    cands = pd.read_parquet(C.RES_OR / "candidates.parquet")
    pop = pd.read_parquet(C.RES_OR / "population.parquet").set_index("forum")
    log = read_log()
    chosen, new_files = [], []
    with PDF_LOG.open("a") as fh:
        for y in C.years():
            for s in d["strata"]:
                q = plan[str(y)]["quota"][s]
                got = 0
                for r in cands[(cands.year == y) & (cands.stratum == s)].sort_values("rank").itertuples():
                    if got >= q:
                        break
                    rec = log.get(r.forum)
                    if rec is None:
                        rec = fetch_one(cl, y, r.forum, int(pop.loc[r.forum, "first_review_ms"]))
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        log[r.forum] = rec
                        if rec["status"] == "ok":
                            new_files.append(C.OPENREVIEW / rec["path"])
                        if len(new_files) >= 25:
                            manifest_add(new_files)
                            new_files = []
                    if rec["status"] == "ok":
                        got += 1
                        chosen.append({"year": y, "stratum": s, "rank": int(r.rank), **{
                            k: rec[k] for k in ("forum", "revision_id", "revision_ms",
                                                "first_review_ms", "n_pdf_revisions",
                                                "n_pdf_revisions_after", "path", "sha256",
                                                "bytes", "pages")}})
                print(f"[pdfs] {y} {s}: {got}/{q}", flush=True)
                if got < q:
                    print(f"[pdfs] WARNING: stratum {y} {s} exhausted before its quota")
    if new_files:
        manifest_add(new_files)
    sample_df = pd.DataFrame(chosen)
    sample_df.to_parquet(C.RES_OR / "sample.parquet", index=False)
    tried = cands.merge(pd.DataFrame([{"forum": f, "status": r["status"]} for f, r in log.items()]),
                        on="forum")
    drops = tried[tried.status != "ok"].groupby(["year", "stratum", "status"]).size()
    C.write_json(C.RES_OR / "drops.json", {
        "n_sampled": int(len(sample_df)), "n_tried": int(len(tried)),
        "n_dropped": int((tried.status != "ok").sum()),
        "by_year_stratum_reason": {f"{a} {b} {c}": int(v) for (a, b, c), v in drops.items()}})
    print(f"[pdfs] sample: {len(sample_df)} papers; dropped {(tried.status != 'ok').sum()} "
          f"(see results/openreview/drops.json)")


# --------------------------------------------------------------------------- #
# verify
# --------------------------------------------------------------------------- #
def _norm_tokens(s: str) -> list[str]:
    s = re.sub(r"-\s*\n\s*", "", s)                 # de-hyphenate line breaks
    return re.findall(r"[a-z0-9]+", clean_text(s).lower())


def _coverage(needle: list[str], hay: list[str]) -> float:
    hs = set(hay)
    return sum(t in hs for t in needle) / max(1, len(needle))


def _contiguous(needle: list[str], hay: list[str], k: int = 8) -> bool:
    """Whether some run of ``k`` consecutive needle tokens appears in ``hay`` in order."""
    hj = " " + " ".join(hay) + " "
    return any(" " + " ".join(needle[i:i + k]) + " " in hj for i in range(0, max(1, len(needle) - k + 1)))


def _header(text: str) -> str:
    for line in text.splitlines():
        if re.search(r"(under review|published) as a conference paper", line, re.I):
            return line.strip()
    return ""


def verify(cl) -> None:
    smp = pd.read_parquet(C.RES_OR / "sample.parquet")
    rng = np.random.default_rng(int(C.cfg()["data"]["seed"]))
    revised = smp[smp.n_pdf_revisions_after > 0]
    unrevised = smp[smp.n_pdf_revisions_after == 0]
    pick = pd.concat([revised.iloc[sorted(rng.choice(len(revised), 7, replace=False))],
                      unrevised.iloc[sorted(rng.choice(len(unrevised), 3, replace=False))]])
    notes = {y: {s["id"]: s for s in load_notes(y)} for y in C.years()}
    rows = []
    C.VERIFY_PDFS.mkdir(parents=True, exist_ok=True)
    for r in pick.itertuples():
        sub = notes[r.year][r.forum]
        title, abstract = sub["content"].get("title", ""), sub["content"].get("abstract", "")
        sub_txt = "\n".join(page_texts(str(C.OPENREVIEW / r.path), max_pages=2))
        cur_p = C.VERIFY_PDFS / f"{r.forum}__current.pdf"
        if not cur_p.exists():
            try:
                cur_p.write_bytes(OR.download_current_pdf(cl, r.forum))
            except Exception as exc:  # noqa: BLE001
                print(f"[verify] {r.forum}: current PDF unavailable ({str(exc)[:100]})")
        cur_sha = sha256_bytes(cur_p.read_bytes()) if cur_p.exists() else None
        cur_txt = "\n".join(page_texts(str(cur_p), max_pages=1)) if cur_p.exists() else ""
        tt, at, ht = _norm_tokens(title), _norm_tokens(abstract)[:40], _norm_tokens(sub_txt)
        rows.append({
            "year": int(r.year), "forum": r.forum, "stratum": r.stratum,
            "revision_id": r.revision_id, "n_pdf_revisions_after": int(r.n_pdf_revisions_after),
            "title_token_coverage": round(_coverage(tt, ht), 3),
            "abstract_8gram_found": _contiguous(at, ht),
            "submitted_header": _header(sub_txt), "current_header": _header(cur_txt),
            "submitted_pages": int(r.pages),
            "current_pages": len(page_texts(str(cur_p))) if cur_p.exists() else None,
            "differs_from_current": (cur_sha is not None and cur_sha != r.sha256),
        })
    if any(cur_p.exists() for cur_p in C.VERIFY_PDFS.glob("*.pdf")):
        manifest_add(sorted(C.VERIFY_PDFS.glob("*.pdf")))
    df = pd.DataFrame(rows)
    ok = ((df.title_token_coverage >= 0.8) & df.abstract_8gram_found
          & (df.differs_from_current == (df.n_pdf_revisions_after > 0)))
    df["pass"] = ok
    C.write_json(C.RES_OR / "verify_10.json", {"n_pass": int(ok.sum()), "rows": rows})
    lines = ["# Submitted-PDF verification (10 papers)\n",
             "Seeded draw: 7 papers with a PDF revision after the chosen one, 3 without. A paper "
             "passes when >= 80% of its title tokens appear on the submitted PDF's first two "
             "pages, a run of 8 consecutive abstract tokens appears there, and the submitted PDF "
             "differs from the current one exactly when a later PDF revision exists.\n",
             df.drop(columns=["revision_id"]).to_markdown(index=False)]
    (C.RES_OR / "verify_10.md").write_text("\n".join(lines) + "\n")
    print(df[["year", "forum", "title_token_coverage", "abstract_8gram_found",
              "differs_from_current", "submitted_header", "current_header", "pass"]].to_string())
    print(f"[verify] {int(ok.sum())}/10 pass")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("discover", "metadata", "sample", "pdfs", "verify"))
    a = ap.parse_args()
    C.RES_OR.mkdir(parents=True, exist_ok=True)
    if a.stage == "sample":
        sample()
        return 0
    C.load_keys()
    cl = OR.make_client()
    {"discover": discover, "metadata": metadata, "pdfs": pdfs, "verify": verify}[a.stage](cl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

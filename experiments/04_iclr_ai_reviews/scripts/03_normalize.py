"""Step 03: identical normalization for both sides -> the review items.

    python scripts/03_normalize.py

Every review, human or AI, goes through ``core.reviews.normalize.render`` with its year's text
fields in form order. Rating and confidence never enter the text; they are columns. A paper
whose AI review failed generation (after the one retry), or that has no human review free of
post-discussion text (step 01), is dropped with both its reviews, so every retained paper
contributes exactly one matched pair.

Item ids are opaque (``rv0000``...), ordered by sha256(``"<seed>:<paper_id>:<label>"``), so no
id carries the label.

Writes results/items/{reviews.parquet, normalize_report.json}; the report includes a format
audit (markdown leftovers and layout statistics by label).
"""
from __future__ import annotations

import hashlib
import json
import re

import pandas as pd

import _config as C
from core.reviews.normalize import body_word_count, clean_text, markdown_leftovers, render


def layout_stats(text: str) -> dict:
    lines = [x for x in text.split("\n") if x.strip()]
    words = max(1, len(text.split()))
    return {"bullet_lines_per_100w": 100 * sum(x.startswith("- ") for x in lines) / words,
            "numbered_lines_per_100w": 100 * sum(bool(re.match(r"\(?\d{1,3}[.)]\s", x)) for x in lines) / words,
            "lines_per_100w": 100 * len(lines) / words,
            "paragraph_breaks_per_100w": 100 * text.count("\n\n") / words,
            "latex_dollars_per_100w": 100 * text.count("$") / words,
            "has_bullets": any(x.startswith("- ") for x in lines)}


def main() -> int:
    seed = int(C.cfg()["data"]["seed"])
    P = pd.read_parquet(C.ITEMS / "papers.parquet").set_index("paper_id")
    H = pd.read_parquet(C.ITEMS / "human_reviews.parquet")
    H = H[H.selected].set_index("forum")
    A = pd.read_parquet(C.GEN / "ai_reviews.parquet").set_index("paper_id")
    keep = [p for p in P.index if p in A.index and p in H.index]
    dropped = sorted(set(P.index) - set(A.index))                      # AI review failed
    dropped_no_human = sorted(set(P.index) - set(H.index))             # no clean human review
    rows = []
    for pid in keep:
        y = int(P.loc[pid, "year"])
        order = C.form_fields(y)["text"]
        for label, fields, rating, conf, src_id in (
                (0, json.loads(H.loc[pid, "fields"]), H.loc[pid, "rating"], H.loc[pid, "confidence"],
                 H.loc[pid, "review_id"]),
                (1, json.loads(A.loc[pid, "fields"]), A.loc[pid, "rating"], A.loc[pid, "confidence"],
                 f"gen:{pid}")):
            n_id = sum(clean_text(fields.get(f), return_markers=True)[1] for f in order)
            text = render(fields, order)
            rows.append({"paper_id": pid, "year": y, "decision": P.loc[pid, "decision"],
                         "label": label, "source_id": src_id, "text": text,
                         "words": body_word_count(fields, order), "rating": float(rating),
                         "confidence": float(conf), "identity_markers_removed": int(n_id),
                         **{f"fmt_{k}": v for k, v in markdown_leftovers(text).items()},
                         **layout_stats(text)})
    R = pd.DataFrame(rows)
    key = R.apply(lambda r: hashlib.sha256(f"{seed}:{r.paper_id}:{r.label}".encode()).hexdigest(), axis=1)
    R = R.assign(_k=key).sort_values("_k").reset_index(drop=True)
    R.insert(0, "item_id", [f"rv{i:04d}" for i in range(len(R))])
    R = R.drop(columns="_k").sort_values("item_id").reset_index(drop=True)
    R.to_parquet(C.ITEMS / "reviews.parquet", index=False)

    fmt_cols = [c for c in R.columns if c.startswith("fmt_")]
    lay_cols = ["bullet_lines_per_100w", "numbered_lines_per_100w", "lines_per_100w",
                "paragraph_breaks_per_100w", "latex_dollars_per_100w", "has_bullets"]
    audit = {"markdown_leftovers_total_by_label": R.groupby("label")[fmt_cols].sum().to_dict(orient="index"),
             "layout_mean_by_label": R.groupby("label")[lay_cols].mean().round(3).to_dict(orient="index"),
             "identity_markers_removed_by_label": R.groupby("label").identity_markers_removed.sum().to_dict()}
    rep = {"n_papers": len(keep), "n_reviews": int(len(R)), "dropped_no_ai_review": dropped,
           "dropped_no_clean_human_review": dropped_no_human,
           "format_audit": audit}
    C.write_json(C.ITEMS / "normalize_report.json", rep)

    print(f"[normalize] {len(keep)} papers, {len(R)} reviews; dropped {len(dropped)} without an AI review, "
          f"{len(dropped_no_human)} without a clean human review")
    print(json.dumps(audit, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

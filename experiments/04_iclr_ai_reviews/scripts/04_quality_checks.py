"""Step 04: quality checks on the AI reviews (offline).

    python scripts/04_quality_checks.py

* **Length.** KS test and median AI/human word ratio per year
  (``core.reviews.quality.length_comparison``). A median ratio outside
  ``quality.length_ratio_bounds`` is reported as a stop condition before discovery.
* **Anachronisms.** arXiv identifiers after the deadline month and years after the deadline
  year (``core.reviews.quality.anachronisms``), by label.
* **Failures.** From step 02's collect report.

Writes results/quality/quality_report.json.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

import _config as C
from core.reviews import quality as Q


def report() -> dict:
    q = C.cfg()["quality"]
    R = pd.read_parquet(C.ITEMS / "reviews.parquet")
    P = pd.read_parquet(C.ITEMS / "papers.parquet").set_index("paper_id")
    an = []
    for r in R.itertuples():
        a = Q.anachronisms(r.text, str(P.loc[r.paper_id, "deadline"]), int(r.year))
        an.append(
            {
                "label": r.label,
                "year": r.year,
                "any": a["any"],
                "late_arxiv": len(a["late_arxiv"]),
                "late_years": len(a["late_years"]),
            }
        )
    AN = pd.DataFrame(an)
    lengths = {
        str(y): Q.length_comparison(
            R[(R.year == y) & (R.label == 1)].words, R[(R.year == y) & (R.label == 0)].words
        )
        for y in C.years()
        if (R.year == y).any()
    }
    lo, hi = q["length_ratio_bounds"]
    stop = [y for y, v in lengths.items() if not lo <= v["median_ratio"] <= hi]
    gen = C.read_json(C.GEN / "collect_report.json")
    rep = {
        "anachronisms": {
            "rate_by_label": AN.groupby("label")["any"].mean().to_dict(),
            "rate_by_label_year": AN.groupby(["label", "year"])["any"].mean().unstack().to_dict(orient="index"),
            "late_arxiv_by_label": AN.groupby("label").late_arxiv.sum().to_dict(),
            "late_years_by_label": AN.groupby("label").late_years.sum().to_dict(),
        },
        "length": lengths,
        "length_stop": stop,
        "generation_failures": {
            "n_failed": gen["n_failed"],
            "by_reason": gen["failed_by_reason"],
            "n_retried_ok": gen["n_retried_ok"],
        },
    }
    C.QUALITY.mkdir(parents=True, exist_ok=True)
    C.write_json(C.QUALITY / "quality_report.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    if stop:
        print(f"[quality] STOP: median length ratio outside [{lo}, {hi}] for {stop}")
    return rep


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

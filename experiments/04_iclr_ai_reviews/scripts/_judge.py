"""Stage mechanics shared by this experiment's API steps (02, 02b, 06, 07, 09, 10, 10b, 11, 14b).

A thin layer over :mod:`core.judging.stages` (the generic smoke -> estimate -> chunked
spend-guarded batch -> audit -> retry -> replay flow), adding:

* :func:`smoke_sample`: a seeded sample of max(1%, ``min_n``) specs;
* :func:`spend` / :func:`cell_spend`: realized spend of cached records on both bases, Jev and
  Claude included (:func:`core.reviews.costs.record_usd_ext`);
* :func:`cost_parts`: the spend of the whole experiment by part (the training version and its
  analyses, the three additional versions, P), from the response caches, the HypotheSAEs and
  LLooM usage logs and ``raw/costs/other_calls.json``;
* :func:`budget_check`: the experiment-wide cap of pipeline.yaml ``budget.total_usd_cap``,
  checked before an API stage against everything already spent plus the stage's estimate;
* :func:`retry_stage`: one retry round per invocation under ``r1``, realtime.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import _config as C
from core.baselines.ledger import real_usd
from core.judging import cache
from core.judging import stages as S
from core.reviews.costs import jev_usd, record_usd_ext

PAID = S.PAID
RETRY_VERSIONS = ("v1", "r1")
add_stage_args = S.add_stage_args
guard = S.guard

#: Which part of the experiment each cell's calls belong to (zero-shot cells: by custom id).
PART_OF_CELL = {
    "generation": "main",
    "discovery": "main",
    "taxonomy": "main",
    "jev_D": "main",
    "jev_H": "main",
    "jev_L": "main",
    "pw_valid_A": "main",
    "pw_valid_B": "main",
    "generation_gpt_voice": "versions",
    "generation_haiku_g1": "versions",
    "generation_haiku_voice": "versions",
    "jev_styles": "versions",
    "prior": "P",
    "jev_P": "P",
}
PART_LABEL = {
    "main": "the experiment on the training version (generation, discovery, every feature set but P, validation, baselines)",
    "versions": "the three additional versions (generation, Jev scores, zero-shot, embeddings)",
    "P": "eliciting P and scoring it on every version",
}


def smoke_sample(specs, *, frac: float = 0.01, min_n: int = 10, seed: int = 0, n: int | None = None):
    k = n if n is not None else max(min_n, int(round(frac * len(specs))))
    k = min(k, len(specs))
    rng = np.random.default_rng(seed)
    return [specs[i] for i in sorted(rng.choice(len(specs), size=k, replace=False))]


def spend(records) -> tuple[float, float]:
    real = paper = 0.0
    seen = set()
    for r in records:
        h = r.get("request_hash")
        if h in seen:
            continue
        seen.add(h)
        a, b = record_usd_ext(r)
        real, paper = real + a, paper + b
    return real, paper


def iter_cache(cache_dir: Path):
    root = Path(cache_dir) / "responses"
    if not root.exists():
        return
    for p in sorted(root.glob("*/*.json")):
        try:
            yield json.loads(p.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue


def cell_spend(name: str) -> dict:
    recs = list(iter_cache(C.cell_cache(name)))
    real, paper = spend(recs)
    return {"cell": name, "records": len(recs), "usd_real": real, "usd_paper": paper}


def record_part(cell: str, rec: dict) -> str:
    """The part a cached call belongs to; zero-shot calls on a new version carry its name."""
    if cell in PART_OF_CELL:
        return PART_OF_CELL[cell]
    if cell.startswith("zeroshot"):
        parts = str(rec.get("custom_id", "")).split(":")
        return "versions" if len(parts) > 1 and parts[1] in C.VERSIONS[1:] else "main"
    raise KeyError(cell)


def other_calls_usd(row: dict) -> float:
    """List-price USD of one aggregated row of ``raw/costs/other_calls.json``."""
    m, i, o = row["model"], int(row["input_tokens"]), int(row["output_tokens"])
    if m.startswith("jev-"):
        return jev_usd(m, i)
    return real_usd(m, i, o, batch=row["source"] == "batch")


def cost_parts() -> dict:
    """Spend at list prices (Batch at half price) by part, with the per-source breakdown."""
    out: dict = defaultdict(lambda: {"usd_real": 0.0, "sources": defaultdict(float)})
    for name in C.pipeline()["cells"]:
        d = C.CELLS / C.pipeline()["cells"][name]
        if not d.exists():
            continue
        seen = set()
        for r in iter_cache(d / "cache"):
            if r.get("request_hash") in seen:
                continue
            seen.add(r.get("request_hash"))
            part = record_part(name, r)
            usd = record_usd_ext(r)[0]
            out[part]["usd_real"] += usd
            out[part]["sources"][f"cell {name}"] += usd
    for name, p in (("HypotheSAEs", C.HSAE_RAW / "usage.jsonl"), ("LLooM", C.LLOOM_RAW / "usage.jsonl")):
        if p.exists():
            usd = sum(float(json.loads(x)["usd_real"]) for x in p.read_text().splitlines() if x.strip())
            out["main"]["usd_real"] += usd
            out["main"]["sources"][name] += usd
    if C.OTHER_CALLS.exists():
        for row in C.read_json(C.OTHER_CALLS)["calls"]:
            usd = other_calls_usd(row)
            out[row["part"]]["usd_real"] += usd
            out[row["part"]]["sources"][row["what"]] += usd
    return {k: {"usd_real": v["usd_real"], "sources": dict(v["sources"])} for k, v in out.items()}


def total_spend() -> float:
    return sum(v["usd_real"] for v in cost_parts().values())


def budget_check(stage_estimate_real: float, label: str) -> None:
    cap = float(C.pipeline()["budget"]["total_usd_cap"])
    spent = total_spend()
    print(
        f"[budget] spent so far ${spent:.2f} (list); {label} estimate ${stage_estimate_real:.2f}; "
        f"cap ${cap:.0f}"
    )
    if spent + stage_estimate_real > cap:
        raise SystemExit(
            f"[budget] STOP: ${spent:.2f} + ${stage_estimate_real:.2f} exceeds the "
            f"${cap:.0f} cap (pipeline.yaml budget.total_usd_cap)"
        )


def retry_stage(specs, cache_dir, parse, *, workers: int = 8) -> dict:
    """Re-ask, once, every spec whose v1 record is missing/empty/unparseable (cache key r1)."""
    from core.judging.batch import run_concurrent

    rep = S.audit(specs, cache_dir, parse=parse, versions=RETRY_VERSIONS)
    bad = [s for s in specs if s.custom_id not in set(rep["ok"])]
    todo = [s for s in S.retry_specs(bad, "r1") if cache.get(cache_dir, s.cache_key()) is None]
    if not todo:
        print("[retry] nothing to retry (or the one retry is used up)")
        return {"retried": 0}
    print(f"[retry] {len(todo)} specs at cache_version=r1")
    _, errors = run_concurrent(S.client(), todo, cache_dir, max_workers=workers)
    return {"retried": len(todo), "errors": len(errors)}


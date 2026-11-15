"""Step 09: data-blind prior features P (gpt-5.4, effort high; CMV's open-count prior arm).

    python scripts/09_elicit_prior.py run --yes      # 10 realtime draws, cached
    python scripts/09_elicit_prior.py collect        # offline: draw 0 -> results/features/P.json

``prompts/prior.md``: the model sees no reviews, no statistics and no corpus description, only
the one-line setting and the ask for the dimensions that tell AI-written from human-written
reviews; the number of dimensions is left to it. ``prior.draws`` (10) independent calls are
made (``cache_version`` draw0..draw9); **draw 0 is P**, by position, and the other draws measure
the spread of the count (mean, SD, range) and the overlap of names with draw 0.

Writes results/features/{P.json, P_draws.json}.
"""

from __future__ import annotations

import argparse

import numpy as np

import _config as C
from core.judging import cache
from core.judging import stages as S
from core.judging.requests import build_scoring_spec

CELL = "prior"
MIN_SANE = 5  # CMV's floor: a shorter list means the model misread the task

SCHEMA = {
    "name": "prior_review_criteria",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["criteria"],
        "properties": {
            "criteria": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "definition"],
                    "properties": {"name": {"type": "string"}, "definition": {"type": "string"}},
                },
            }
        },
    },
}


def build_specs():
    p = C.pipeline()["prior"]
    pr = C.load_prompts("prior")
    return [
        build_scoring_spec(
            f"prior:draw{d}",
            p["model"],
            pr["prior.system"],
            pr["prior.user"],
            SCHEMA,
            int(p["max_out"]),
            reasoning_effort=p["effort"],
            cache_version=f"draw{d}",
        )
        for d in range(int(p["draws"]))
    ]


def parse(text: str) -> list[dict]:
    import json

    items = json.loads(text)["criteria"]
    out = [{"name": str(i["name"]).strip(), "definition": str(i["definition"]).strip()} for i in items]
    out = [o for o in out if o["name"] and o["definition"]]
    if len(out) < MIN_SANE:
        raise ValueError(f"only {len(out)} criteria parsed (floor {MIN_SANE})")
    return out


def main() -> int:
    ap = S.add_stage_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]), stages=("run", "collect"))
    a = ap.parse_args()
    S.guard(a.stage, a.yes)
    specs = build_specs()
    cache_dir = C.cell_cache(CELL)
    if a.stage == "run":
        C.load_keys()
        S.smoke(specs, cache_dir, workers=len(specs))
    # each draw is keyed by its own cache_version (draw0..), so read the cache directly
    # (``stages.replay`` would re-key every spec to "v1")
    recs = {s.custom_id: cache.get(cache_dir, s.cache_key()) for s in specs}
    bad = [c for c, r in recs.items() if not S.usable(r, parse)]
    if bad:
        raise SystemExit(f"no usable record for {bad}: run `run --yes`")
    draws = [parse(recs[s.custom_id]["text"]) for s in specs]
    counts = [len(d) for d in draws]
    C.write_json(
        C.FEATURES / "P.json",
        {"n_features": counts[0], "source": "data-blind prior, gpt-5.4, draw 0", "criteria": draws[0]},
    )
    names0 = {d["name"].lower() for d in draws[0]}
    summary = {
        "counts": counts,
        "mean": float(np.mean(counts)),
        "sd": float(np.std(counts, ddof=1)),
        "median": float(np.median(counts)),
        "min": min(counts),
        "max": max(counts),
        "shared_names_with_draw0": [len(names0 & {d["name"].lower() for d in dr}) for dr in draws],
        "usd_real": sum(S.record_usd(r)[0] for r in recs.values()),
        "output_tokens": [int((r.get("usage") or {}).get("output_tokens", 0)) for r in recs.values()],
    }
    C.write_json(C.FEATURES / "P_draws.json", {"summary": summary, "draws": draws})
    print(
        f"[prior] counts {counts}: mean {summary['mean']:.2f} +/- {summary['sd']:.2f} "
        f"(draw 0: {counts[0]}); ${summary['usd_real']:.3f}"
    )
    print(f"[prior] draw 0: {[d['name'] for d in draws[0]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Repair the baseline pointwise cells (pw_hsae[_rep], pw_lloom[_rep]): name matching + Batch retry.

Runs after steps 21 and 26 (``pw ... collect``):

    python scripts/27_baselines_pointwise_repair.py audit                # free: invalid panels
    python scripts/27_baselines_pointwise_repair.py retry [--tries 3]    # API (Batch): re-ask

Why: 07 aligns a panel to the criteria by exact name and fills a skipped criterion by its
``retry`` stage (re-issue the identical request, archive the invalid record under
``<cache>/incomplete/try<k>/``). Long HypotheSAEs hypotheses come back with altered names
(``core/baselines/names.py``), one of them on every panel, so the strict retry would re-ask all
2,299 requests and never converge. Here 07's own ``audit``/``assemble`` run with the response
names canonicalized first (only the match is relaxed: the scores, the prompt and the request
are 07's), and the retry goes through the Batch API instead of realtime (same request, half
price). Invalid records are archived exactly as 07 does. Writes each cell's results/ again and
``<cell>/results/repair_report.json``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import _baselines as B
import _config as C
import _judge as J
from core.baselines.names import canonicalize
from core.judging import cache

CELLS = {"pw_hsae": B.HS_RAW / "cells", "pw_hsae_rep": B.HS_RAW / "cells",
         "pw_lloom": B.LL_RAW / "cells", "pw_lloom_rep": B.LL_RAW / "cells"}


def load07():
    spec = importlib.util.spec_from_file_location("s07", Path(__file__).parent / "07_score_pointwise.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    strict_validate = m.validate

    def validate(rec, names, lo=0, hi=10):
        if rec and rec.get("text"):
            rec = dict(rec, text=canonicalize(rec["text"], names)[0])
        return strict_validate(rec, names, lo, hi)

    orig_prompt = C.prompt

    def prompt(name):
        P = orig_prompt(name)
        if name == "score_pointwise":
            strict_parse = P.parse_pointwise
            P.parse_pointwise = lambda text, names, *a, **k: strict_parse(
                canonicalize(text, list(names))[0], names, *a, **k)
        return P

    m.validate_tolerant, m.validate_strict = validate, strict_validate
    m.C.prompt = prompt                     # 07's assemble calls C.prompt("score_pointwise")
    return m


def cell_state(m, name):
    cfg, items, criteria = m.load(name, None)
    names = [c["name"] for c in criteria]
    specs = m.build_specs(cfg, items, criteria)
    return specs, names, C.cell_cache(name), C.cell(name)


def audit_both(m, specs, cache_dir, names):
    m.validate = m.validate_strict
    strict = m.audit(specs, cache_dir, names)
    m.validate = m.validate_tolerant
    tol = m.audit(specs, cache_dir, names)
    why = {}
    for _, w in tol.values():
        why[w] = why.get(w, 0) + 1
    return strict, tol, why


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["audit", "retry"])
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--cells", nargs="*", default=list(CELLS))
    a = ap.parse_args()
    B.register_pw({n: os.path.relpath(CELLS[n] / n, C.CELLS) for n in a.cells})
    m = load07()
    if a.what == "retry":
        B.load_key()
    for name in a.cells:
        specs, names, cache_dir, cdir = cell_state(m, name)
        strict, fails, why = audit_both(m, specs, cache_dir, names)
        n_req = len({s.cache_key() for s in specs})
        print(f"[{name}] {n_req} requests | invalid: strict {len(strict)}, tolerant {len(fails)} {why}")
        rep = {"requests": n_req, "invalid_strict": len(strict), "invalid_tolerant_before": len(fails),
               "why_before": why, "tries": []}
        if a.what == "retry":
            for k in range(1, a.tries + 1):
                if not fails:
                    break
                arch = cache_dir / "incomplete" / f"try{k}"
                bd = cdir / "batch" / f"retry{k}"
                if not (bd / "meta.json").exists():       # resumable: archive + submit once
                    arch.mkdir(parents=True, exist_ok=True)
                    for h in fails:
                        p = cache.cache_path(cache_dir, h)
                        if p.exists():
                            p.rename(arch / p.name)
                    J.submit([s for s, _ in fails.values()], cache_dir, bd)
                J.poll(specs, cache_dir, bd)
                _, fails, why = audit_both(m, specs, cache_dir, names)
                rep["tries"].append({"try": k, "still_invalid": len(fails), "why": why})
                print(f"[{name}] retry {k}: still invalid {len(fails)} {why}")
            recs = J.replay(specs, cache_dir, allow_missing=True, label=name)
            m.assemble(specs, recs, [{"name": n} for n in names], cdir / "results")
            rep["fit_report"] = json.loads((cdir / "results" / "fit_report.json").read_text())
            B.write_json(cdir / "results" / "repair_report.json", rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

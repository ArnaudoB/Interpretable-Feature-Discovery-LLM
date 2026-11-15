"""LLooM on CMV: L + PW, the kept LLooM concepts scored by our pointwise pipeline.

    python scripts/26_lloom_score.py cells                       # free: build pw_lloom, pw_lloom_rep
    python scripts/26_lloom_score.py pw submit|collect [--rep]   # API (Batch)

Cells cloned from pw_prior / pw_prior_rep (07_score_pointwise, gpt-5.4-mini, reasoning "none",
Batch); features.json: name = concept name, definition = its inclusion prompt. Two-run mean in
22_baselines_predict.py. LLooM's own scorer is not run on CMV.
"""
from __future__ import annotations

import argparse
import json

import _baselines as B


def criteria():
    c = json.loads((B.LL_OUT / "concepts.json").read_text())
    kept = [x for x in c["concepts"] if x["kept"]]
    names = B.unique_names([x["name"] for x in kept])
    return [{"name": n, "definition": x["inclusion_prompt"]} for n, x in zip(names, kept)]


def reg():
    r = B.make_pw_cells("pw_lloom", B.LL_RAW / "cells", criteria(),
                        "LLooM concepts (results/lloom/concepts.json, kept); name = concept name, "
                        "definition = its inclusion prompt")
    B.register_pw(r)
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cells", "pw"])
    ap.add_argument("stage", nargs="?", choices=["submit", "collect"])
    ap.add_argument("--rep", action="store_true")
    a = ap.parse_args()
    r = reg()
    if a.what == "cells":
        print(r, len(criteria()), "concepts")
        return 0
    B.load_key()
    name = "pw_lloom_rep" if a.rep else "pw_lloom"
    B.run_07(name, a.stage)
    print(json.dumps(B.pw_usage(name), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

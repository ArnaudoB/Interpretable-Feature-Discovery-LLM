"""HypotheSAEs on the letters: three per-letter scorings of the K interpreted hypotheses.

    python scripts/19_hypothesaes_score.py act        # free: SAE activations of the interpreted neurons
    python scripts/19_hypothesaes_score.py native     # API (Batch), ``hsae`` extra: binary annotation
    python scripts/19_hypothesaes_score.py llm        # API (Batch): 07d 0-10 scorer, 1 rep; replays
                                                      # from raw/hypothesaes/cache_llm when cached

H-native  the library's ``annotate_texts_with_concepts`` (its ``annotate`` prompt, texts
          truncated at 512 words, gpt-5.4-mini, reasoning "none"), run through the Batch API by
          record/replay (core.baselines.hsae.run_batched): same requests, library parsing.
H + LLM   07d_score_pointwise_canonical's specs and prompt (variant 0, seeded criterion order,
          gpt-5.4-mini, reasoning "none", 1 rep); name = hypothesis, definition = the same text.
H-act     the interpreted neurons' activations.
Writes raw/hypothesaes/scores_{act,native,llm}.parquet (letter x hypothesis).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import _baselines as B
from core.baselines.ledger import UsageLog

D = B.HS_RAW
EST = {"native": 2.1, "llm": 1.2}          # USD estimates, Batch


def hyps():
    h = json.loads((B.HS_OUT / "hypotheses.json").read_text())["hypotheses"]
    return h


def names(h):
    seen, out = {}, []
    for x in h:
        n = x["hypothesis"]
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return out


def cmd_act() -> int:
    h = hyps()
    Z = np.load(D / "activations_M32_K4_seed0.npy")
    L = B.letters()
    F = pd.DataFrame(Z[:, [x["neuron"] for x in h]], index=L.index, columns=names(h))
    F.to_parquet(D / "scores_act.parquet")
    print(F.shape)
    return 0


def cmd_native() -> int:
    from core.baselines import hsae as H
    import hypothesaes.annotate as AN
    B.load_key()
    H.require_key()
    H.set_cache_dir(D)
    log = UsageLog(D / "usage.jsonl", "native", cap_usd=1.5 * EST["native"],
                   estimate_usd=EST["native"])
    H.use_log(log)
    h = hyps()
    L = B.letters()
    texts, concepts = L.text.tolist(), [x["hypothesis"] for x in h]
    run = lambda: AN.annotate_texts_with_concepts(  # noqa: E731
        texts, concepts, model=H.ANNOTATOR, cache_name="exp1_native", max_words_per_example=512,
        reasoning_effort=H.ANNOTATOR_EFFORT, n_workers=24, show_progress=False)
    arr, stats = H.run_batched(run, D / "batch_native", log)
    F = pd.DataFrame({n: arr[c] for n, c in zip(names(h), concepts)}, index=L.index)
    F.to_parquet(D / "scores_native.parquet")
    B.write_json(D / "native_usage.json", {"usage": log.summary(), "replay": stats})
    print(F.mean().round(3).to_dict())
    return 0


def cmd_llm() -> int:
    h = hyps()
    crit = [{"name": n, "definition": x["hypothesis"]} for n, x in zip(names(h), h)]
    F, recs, info = B.llm_score(crit, "hsae", D / "cache_llm", batch_dir=D / "batch_llm")
    F.to_parquet(D / "scores_llm.parquet")
    B.write_json(D / "llm_usage.json", {"usage": B.usage_of(recs), **info})
    print(info, B.usage_of(recs))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["act", "native", "llm"])
    a = ap.parse_args()
    return {"act": cmd_act, "native": cmd_native, "llm": cmd_llm}[a.what]()


if __name__ == "__main__":
    raise SystemExit(main())

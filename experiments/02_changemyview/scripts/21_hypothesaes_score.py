"""HypotheSAEs on CMV: three scorings of the 29 hypotheses (the H feature set).

    python scripts/21_hypothesaes_score.py act                              # free: H-act
    python scripts/21_hypothesaes_score.py pw-cells                         # free: build pw_hsae, pw_hsae_rep
    python scripts/21_hypothesaes_score.py pw smoke|submit|collect [--rep]  # API (Batch): H + PW
    python scripts/21_hypothesaes_score.py native smoke|submit|collect      # API (Batch), ``hsae`` extra

H-native  HypotheSAEs' own validation step: binary annotation of all 2,400 exchanges x 29
          hypotheses with the library's ``annotate`` prompt (texts truncated at 512 words, as in
          interpretation), annotator gpt-5.4-mini, reasoning "none". Sent through the Batch API
          (core.baselines.hsae.batch_*: same prompt/model/params, library parser, library cache);
          the library's ``annotate_texts_with_concepts`` then reads the cache and annotates any
          leftover pair itself (synchronously).
H + PW    our pointwise pipeline (07_score_pointwise) on cells cloned from pw_prior/pw_prior_rep;
          features.json: name = hypothesis text, definition = the same sentence. Two-run mean.
H-act     the 29 selected neurons' SAE activations (reference only; not text-validated).
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd

import _baselines as B
from core.baselines.ledger import UsageLog

warnings.filterwarnings("ignore")
D = B.HS_RAW
NATIVE_CACHE = "cmv_native"
EST = {"native": 26.1, "pw": 14.3}      # USD estimates (Batch); pw per cell
SMOKE_CAP = 0.75


def hypotheses() -> list[dict]:
    return json.loads((B.HS_OUT / "hypotheses.json").read_text())["hypotheses"]


def cmd_act() -> int:
    sel = json.loads((D / "selection.json").read_text())
    Z = np.load(D / "activations_M64_K4_seed0.npy")
    ex = pd.read_parquet(D / "exchanges.parquet")
    cols = [s["neuron"] for s in sel["selected"]]
    F = pd.DataFrame(Z[:, cols], index=ex.index, columns=[f"n{c}" for c in cols])
    F.to_parquet(D / "scores_act.parquet")
    print(f"H-act: {F.shape}, share nonzero {float((F.to_numpy() > 0).mean()):.3f}")
    return 0


def _criteria():
    hy = hypotheses()
    names = B.unique_names([h["hypothesis"] for h in hy])
    return [{"name": n, "definition": h["hypothesis"]} for n, h in zip(names, hy)], \
        [n for n, h in zip(names, hy) if n != h["hypothesis"]]


def _reg():
    crit, renamed = _criteria()
    reg = B.make_pw_cells("pw_hsae", D / "cells", crit,
                          "HypotheSAEs hypotheses (results/hypothesaes/hypotheses.json); name = "
                          "hypothesis text, definition = the same sentence")
    B.register_pw(reg)
    return reg, renamed


def cmd_pw_cells() -> int:
    reg, renamed = _reg()
    print(f"cells {reg}; duplicate names suffixed: {renamed}")
    return 0


def cmd_pw(stage: str, rep: bool) -> int:
    reg, _ = _reg()
    B.load_key()
    name = "pw_hsae_rep" if rep else "pw_hsae"
    B.run_07(name, stage, n=23)
    print(json.dumps(B.pw_usage(name), indent=1))
    return 0


def _native_texts():
    mp, *_ = B.setup()
    ex = B.exchanges(mp)
    return ex


def cmd_native(stage: str) -> int:
    from core.baselines import hsae as H
    B.load_key()
    H.require_key()
    H.set_cache_dir(D)
    ex = _native_texts()
    if stage == "smoke":
        log = UsageLog(D / "usage.jsonl", "native_smoke", cap_usd=SMOKE_CAP)
        H.use_log(log)
        cands = [c for v in json.loads((D / "interpretations_smoke.json").read_text())
                 ["interpretations"].values() for c in v if c]
        texts = ex.text.sample(100, random_state=0).tolist()
        import hypothesaes.annotate as AN
        AN.annotate_texts_with_concepts(texts, cands, model=H.ANNOTATOR, cache_name=NATIVE_CACHE,
                                        max_words_per_example=512,
                                        reasoning_effort=H.ANNOTATOR_EFFORT, n_workers=24,
                                        show_progress=False)
        s = log.summary()
        n = max(1, s["by_model"][0]["requests"]) if s["by_model"] else 1
        per = {"in": s["by_model"][0]["input_tokens"] / n, "out": s["by_model"][0]["output_tokens"] / n,
               "usd_sync": s["usd_real"] / n}
        print(json.dumps({"smoke": s, "per_call": per}, indent=1))
        return 0
    hy = [h["hypothesis"] for h in hypotheses()]
    texts = ex.text.tolist()
    work = D / "batch_native"
    log = UsageLog(D / "usage.jsonl", "native", cap_usd=1.5 * EST["native"],
                   estimate_usd=EST["native"])
    H.use_log(log)
    client = H.LA.get_client()._inner
    if stage == "submit":
        if (work / "state.json").exists():
            raise SystemExit(f"{work}/state.json exists: already submitted; run `native collect`")
        todo = H.pending_annotations(texts, hy, NATIVE_CACHE)
        files = H.batch_prepare_annotations(todo, 512, work)
        print(f"H-native: {len(texts)} texts x {len(hy)} hypotheses; {len(todo)} pairs in "
              f"{len(files)} chunk files")
        state = H.batch_drive(client, work)
        print(json.dumps(state, indent=1))
        stage = "collect"
    # collect (also reached right after submit: batch_drive returns once every chunk completed)
    H.batch_drive(client, work)
    summ = H.batch_collect_annotations(client, work, NATIVE_CACHE, log)
    print(json.dumps(summ, indent=1))
    import hypothesaes.annotate as AN
    arr = AN.annotate_texts_with_concepts(texts, hy, model=H.ANNOTATOR, cache_name=NATIVE_CACHE,
                                          max_words_per_example=512,
                                          reasoning_effort=H.ANNOTATOR_EFFORT, n_workers=24,
                                          show_progress=False)
    names, _ = _criteria()
    F = pd.DataFrame({c["name"]: arr[h] for c, h in zip(names, hy)}, index=ex.index)
    F.to_parquet(D / "scores_native.parquet")
    B.write_json(D / "native_usage.json", {"collect": summ, "usage": log.summary()})
    print(f"H-native: {F.shape}, prevalence {F.mean().round(3).to_dict()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["act", "pw-cells", "pw", "native"])
    ap.add_argument("stage", nargs="?", choices=["smoke", "submit", "collect"])
    ap.add_argument("--rep", action="store_true")
    a = ap.parse_args()
    if a.what == "act":
        return cmd_act()
    if a.what == "pw-cells":
        return cmd_pw_cells()
    if a.what == "pw":
        return cmd_pw(a.stage, a.rep)
    return cmd_native(a.stage)


if __name__ == "__main__":
    raise SystemExit(main())

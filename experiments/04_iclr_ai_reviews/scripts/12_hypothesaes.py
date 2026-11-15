"""Step 12: HypotheSAEs baseline (``hypothesaes==2.0.1``, driven through ``core.baselines.hsae``).

    python scripts/12_hypothesaes.py train                  # free (CPU): SAE + LASSO selection + H-act
    python scripts/12_hypothesaes.py interpret [--smoke]    # API: gpt-5.4 (high), Batch
    python scripts/12_hypothesaes.py fidelity  [--smoke]    # API: gpt-5.4-mini, Batch
    python scripts/12_hypothesaes.py finalize               # offline: hypotheses.json + features/H.json

Configuration:
  Embeddings  text-embedding-3-large of the normalized reviews (step 11, ``raw/embed_cache``).
  SAE         vanilla Top-K on the 800 TRAINING reviews (400 papers x 2), 10% validation split
              from them, n_epochs=200, patience=5, seed 0. (M, K) = (64, 4) as CMV, or the
              smallest M in {128, 256} with M >= 2 |D| when |D| > 32.
  Selection   Z_delta = (Z_AI - Z_human) x sign over the 400 training pairs (the shared balanced
              signs of 05), y = 1[sign = +1]; select_neurons(method="lasso", classification=True,
              n_select=|D|); np.random seeded with 0.
  Interpret   sample_percentile_bins(high=(80,100), low=None), n_examples=20, n_candidates=3,
              max_words_per_example=512, TRAINING texts only, task-specific instructions TSI;
              interpreter gpt-5.4-2026-03-05, reasoning high.
  Fidelity    ScoringConfig(n_examples=100, max_words 512), training texts only; annotator
              gpt-5.4-mini-2026-03-17, no reasoning; best candidate by F1.
  Features    name = hypothesis text, definition = the same sentence (CMV H+PW); scored by Jev
              in step 10 (H+J). H-act (the selected neurons' activations) is a free arm.

Cost estimates for the API phases come from their smokes (pipeline.yaml ``hypothesaes``); each
phase is capped at 1.5 x its estimate (UsageLog). The API phases read ``OPENAI_API_KEY``
(environment, or ``.env`` at the repository root).

``train`` writes raw/hypothesaes/{reviews.parquet, sae/, activations_*.npy, selection.json};
``interpret`` and ``fidelity`` write raw/hypothesaes/{interpretations.json, fidelity.json,
usage.jsonl}; ``finalize`` reads those and writes results/hypothesaes/{hypotheses.json,
usage_summary.json} and results/features/H.json. Step 14's H-act arm reads the activations.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

import _config as C
from core.baselines.ledger import UsageLog

warnings.filterwarnings("ignore")
RAW = C.HSAE_RAW
OUT = C.HSAE
SEED = 0
K_TOPK = 4
TSI = ("All texts are peer reviews of machine-learning papers. Features should describe a "
       "specific, observable characteristic of the review. For example: \"the review lists the "
       "paper's weaknesses as numbered points\"; \"the review asks the authors a direct question "
       "about an experimental detail\".")
SMOKE_CAP = 0.75
#: The library behind the shipped SAE, selection and interpretations, as
#: ``core.baselines.hsae.provenance`` reports it in the pinned environment. ``finalize`` needs
#: no ``hsae`` extra; with it installed, it reports the installed library instead.
RUN_PROVENANCE = {
    "library": "hypothesaes", "version": "2.0.1",
    "source": "PyPI wheel hypothesaes==2.0.1 (upstream commit 706d897, v2.0.1)", "torch": "2.12.0+cpu",
    "interpreter": "gpt-5.4-2026-03-05", "interpreter_reasoning_effort": "high",
    "annotator": "gpt-5.4-mini-2026-03-17", "annotator_reasoning_effort": "none",
    "embedding_model": "text-embedding-3-large", "temperature": None,
}


def _hsae():
    """``core.baselines.hsae`` (the ``hsae`` extra: hypothesaes and torch); train/interpret/fidelity only."""
    from core.baselines import hsae

    return hsae


def provenance() -> dict:
    try:
        return _hsae().provenance()
    except ImportError:
        return dict(RUN_PROVENANCE)


def n_select() -> int:
    return int(C.read_json(C.FEATURES / "D.json")["n_features"])


def sae_m(k: int) -> int:
    return 64 if k <= 32 else (128 if k <= 64 else 256)


def reviews_and_pairs():
    R = pd.read_parquet(C.ITEMS / "reviews.parquet").set_index("item_id")
    mp = pd.read_parquet(C.SPLITS / "matched_pairs.parquet")
    R["train"] = R.paper_id.isin(set(mp[mp.train].paper_id))
    return R, mp


def cmd_train() -> int:
    H = _hsae()
    R, mp = reviews_and_pairs()
    E = np.load(C.BASELINES / "embeddings.npy")
    idx = pd.read_parquet(C.BASELINES / "embeddings_index.parquet").item_id
    assert list(idx) == list(R.index), "run 11_baselines.py embeddings first"
    RAW.mkdir(parents=True, exist_ok=True)
    R.drop(columns="text").to_parquet(RAW / "reviews.parquet")
    k = n_select()
    M = sae_m(k)
    tr = R.train.to_numpy()
    sae, info = H.train_sae(E[tr], M, K_TOPK, SEED, RAW / "sae")
    Z = H.activations(sae, E)
    np.save(RAW / f"activations_M{M}_K{K_TOPK}_seed{SEED}.npy", Z)
    Zf = pd.DataFrame(Z, index=R.index)
    trp = mp[mp.train].reset_index(drop=True)
    Xd = (Zf.loc[trp.ai_item].to_numpy() - Zf.loc[trp.human_item].to_numpy()) * trp.sign.to_numpy()[:, None]
    y = (trp.sign.to_numpy() == 1).astype(int)
    from hypothesaes.select_neurons import select_neurons
    np.random.seed(SEED)
    sel_idx, coef = select_neurons(Xd, y, n_select=k, method="lasso", classification=True)
    alive = int(((Z[tr] > 0).sum(0) > 0).sum())
    sel = {"sae": {**info, "M": M, "K": K_TOPK}, "alive_neurons_train": alive, "n_select": k,
           "selected": [{"neuron": int(i), "coef": float(c), "prevalence_all": float((Z[:, i] > 0).mean()),
                         "prevalence_train": float((Z[tr, i] > 0).mean())} for i, c in zip(sel_idx, coef)],
           "selection": {"method": "lasso", "classification": True, "np_random_seed": SEED,
                         "n_train_pairs": int(len(trp)), "design": "(Z_AI - Z_human) x sign"}}
    C.write_json(RAW / "selection.json", sel)
    print(f"SAE (M={M}, K={K_TOPK}) trained; {alive}/{M} alive on train; selected {len(sel_idx)}/{k}")
    return 0


def _load_for_interp():
    R, _ = reviews_and_pairs()
    sel = C.read_json(RAW / "selection.json")
    M = sel["sae"]["M"]
    Z = np.load(RAW / f"activations_M{M}_K{K_TOPK}_seed{SEED}.npy")
    texts = pd.read_parquet(C.ITEMS / "reviews.parquet").set_index("item_id").loc[R.index, "text"]
    tr = R.train.to_numpy()
    return sel, Z[tr], texts[tr].tolist()


def _setup_paid(step: str, smoke: bool) -> UsageLog:
    H = _hsae()
    C.load_keys()
    os.environ.setdefault("OPENAI_KEY_SAE", os.environ.get("OPENAI_API_KEY", ""))
    H.require_key()
    H.set_cache_dir(RAW)
    est = (C.pipeline().get("hypothesaes") or {}).get(f"{step}_est_usd")
    if not smoke and est is None:
        raise SystemExit(f"no estimate for {step}: run --smoke, then set hypothesaes.{step}_est_usd")
    log = UsageLog(RAW / "usage.jsonl", f"{step}_smoke" if smoke else step,
                   cap_usd=SMOKE_CAP if smoke else 1.5 * float(est), estimate_usd=None if smoke else est)
    H.use_log(log)
    return log


def _interpreter():
    from hypothesaes.interpret_neurons import NeuronInterpreter
    H = _hsae()
    return NeuronInterpreter(interpreter_model=H.INTERPRETER, annotator_model=H.ANNOTATOR,
                             n_workers_interpretation=8, n_workers_annotation=24, cache_name="iclr_primary")


def cmd_interpret(smoke: bool) -> int:
    from hypothesaes.interpret_neurons import InterpretConfig, LLMConfig, SamplingConfig, sample_percentile_bins
    H = _hsae()
    log = _setup_paid("interpret", smoke)
    sel, Ztr, texts = _load_for_interp()
    neurons = [s["neuron"] for s in sel["selected"]][: 1 if smoke else None]
    cfg = InterpretConfig(
        sampling=SamplingConfig(function=sample_percentile_bins, n_examples=20, random_seed=0,
                                max_words_per_example=512,
                                sampling_kwargs={"high_percentile": (80, 100), "low_percentile": None}),
        llm=LLMConfig(reasoning_effort=H.INTERPRETER_EFFORT), n_candidates=3, task_specific_instructions=TSI)
    run = lambda: _interpreter().interpret_neurons(texts, Ztr, neurons, config=cfg)  # noqa: E731
    interps = run() if smoke else H.run_batched(run, RAW / "batch_interpret", log)[0]
    C.write_json(RAW / ("interpretations_smoke.json" if smoke else "interpretations.json"), {
        "interpretations": {str(k): v for k, v in interps.items()},
        "config": {"sampling": "sample_percentile_bins", "high_percentile": [80, 100], "n_examples": 20,
                   "n_candidates": 3, "max_words_per_example": 512, "random_seed": 0,
                   "task_specific_instructions": TSI}, "usage": log.summary()})
    print(json.dumps(log.summary(), indent=1))
    return 0


def cmd_fidelity(smoke: bool) -> int:
    from hypothesaes.interpret_neurons import ScoringConfig
    H = _hsae()
    log = _setup_paid("fidelity", smoke)
    sel, Ztr, texts = _load_for_interp()
    src = RAW / ("interpretations_smoke.json" if smoke else "interpretations.json")
    interps = {int(k): v for k, v in C.read_json(src)["interpretations"].items()}
    scfg = ScoringConfig(n_examples=30 if smoke else 100, max_words_per_example=512)
    run = lambda: _interpreter().score_interpretations(  # noqa: E731
        texts, Ztr, interps, config=scfg, reasoning_effort=H.ANNOTATOR_EFFORT)
    scores = run() if smoke else H.run_batched(run, RAW / "batch_fidelity", log)[0]
    C.write_json(RAW / ("fidelity_smoke.json" if smoke else "fidelity.json"), {
        "scores": {str(n): v for n, v in scores.items()},
        "config": {"sampling": "sample_top_zero", "n_examples": scfg.n_examples, "max_words_per_example": 512},
        "usage": log.summary()})
    print(json.dumps(log.summary(), indent=1))
    return 0


def unique_names(names):
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return out


def cmd_finalize() -> int:
    sel = C.read_json(RAW / "selection.json")
    interps = C.read_json(RAW / "interpretations.json")
    fid = C.read_json(RAW / "fidelity.json")
    rows = []
    for s in sel["selected"]:
        n = str(s["neuron"])
        cands = [{"text": c, **(fid["scores"][n].get(c) or {})} if c else {"text": None, "f1": 0.0}
                 for c in interps["interpretations"][n]]
        best = max(cands, key=lambda c: c.get("f1", 0.0))
        rows.append({**s, "candidates": cands, "hypothesis": best["text"], "f1": best.get("f1")})
    usage = [json.loads(x) for x in (RAW / "usage.jsonl").read_text().splitlines() if x.strip()]
    real = sum(r["usd_real"] for r in usage)
    paper = sum(r["usd_paper"] for r in usage)
    C.write_json(OUT / "hypotheses.json", {"provenance": provenance(), "sae": sel["sae"],
                                           "selection": sel["selection"], "n_hypotheses": len(rows),
                                           "hypotheses": rows, "cost_usd_real": real, "cost_usd_paper": paper})
    C.write_json(OUT / "usage_summary.json", {"usd_real": real, "usd_paper": paper})
    hy = [r for r in rows if r["hypothesis"]]
    names = unique_names([r["hypothesis"] for r in hy])
    C.write_json(C.FEATURES / "H.json", {
        "n_features": len(hy), "source": "HypotheSAEs hypotheses; name = hypothesis, definition = the same sentence",
        "criteria": [{"name": nm, "definition": r["hypothesis"], "neuron": r["neuron"]} for nm, r in zip(names, hy)]})
    print(f"{len(hy)} hypotheses; mean best F1 {np.mean([r['f1'] or 0 for r in rows]):.3f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=["train", "interpret", "fidelity", "finalize"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"train": cmd_train, "finalize": cmd_finalize}[a.phase]() if a.phase in ("train", "finalize") \
        else (cmd_interpret if a.phase == "interpret" else cmd_fidelity)(a.smoke)


if __name__ == "__main__":
    raise SystemExit(main())

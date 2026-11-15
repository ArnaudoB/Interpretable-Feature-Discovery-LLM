"""HypotheSAEs on CMV: SAE, neuron selection, interpretation, fidelity. Needs the ``hsae`` extra.

    python scripts/20_hypothesaes_discover.py train                  # free: SAE + LASSO selection
    python scripts/20_hypothesaes_discover.py interpret [--smoke]    # API: gpt-5.4, 29 neurons x 3
    python scripts/20_hypothesaes_discover.py fidelity  [--smoke]    # API: gpt-5.4-mini annotations
    python scripts/20_hypothesaes_discover.py finalize               # free: results/hypothesaes/hypotheses.json

Inputs: raw/hypothesaes/embeddings.npy, the text-embedding-3-large vectors of the 2,400
challenger replies (the vectors of the Emb. arm; row order = raw/hypothesaes/exchanges.parquet).

Configuration:
  SAE       vanilla Top-K (M, K) = (64, 4) on the 800 TRAINING exchange embeddings, 10%
            validation split from them, n_epochs=200, patience=5, seed 0.
  Selection Z_delta = (Z_winner - Z_loser) * sign (the 09_paired_lr design, shared seed-42 signs)
            on the 400 training pairs; select_neurons(method="lasso", classification=True,
            n_select=29). np.random seeded (liblinear draws its seed from it).
  Interpret sample_percentile_bins(high=(80,100), low=None), n_examples=20, n_candidates=3,
            max_words_per_example=512, training texts only, task-specific instructions below;
            interpreter gpt-5.4-2026-03-05, reasoning "high", no temperature.
  Fidelity  library ScoringConfig (sample_top_zero, n_examples=100) with max_words 512, training
            texts only; annotator gpt-5.4-mini-2026-03-17, reasoning "none". Best candidate by F1.
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd

import _baselines as B
from core.baselines import hsae as H
from core.baselines.ledger import UsageLog

warnings.filterwarnings("ignore")
M, K, N_SELECT = 64, 4, 29
TSI = ("All texts are replies on the forum r/ChangeMyView, where a commenter argues against the "
       "original poster's stated view. Features should describe a specific, observable "
       "characteristic of the reply.")
EST = {"interpret": 6.6, "fidelity": 3.0}          # USD estimates, Batch rates
SMOKE_CAP = 0.75
D = B.HS_RAW


def _texts_train(ex):
    tr = ex[ex.train]
    return tr, tr.text.tolist()


def cmd_train() -> int:
    mp, train, groups, signs, y, cs = B.setup()
    ex = B.exchanges(mp)
    meta = pd.read_parquet(D / "exchanges.parquet")
    assert (meta.index == ex.index).all(), "row order of embeddings.npy differs from the exchanges"
    E = np.load(D / "embeddings.npy")
    sae, info = H.train_sae(E[ex.train.to_numpy()], M, K, B.SEED_SAE, D / "sae")
    Z = H.activations(sae, E)
    np.save(D / f"activations_M{M}_K{K}_seed{B.SEED_SAE}.npy", Z)
    Zf = pd.DataFrame(Z, index=ex.index)
    Xd = B.frame_design(mp, Zf, signs)
    from hypothesaes.select_neurons import select_neurons
    np.random.seed(B.SEED_SAE)
    idx, coef = select_neurons(Xd[train], y[train], n_select=N_SELECT, method="lasso",
                               classification=True)
    alive = int(((Z[ex.train.to_numpy()] > 0).sum(0) > 0).sum())
    sel = {"sae": info, "alive_neurons_train": alive, "n_select": N_SELECT,
           "selected": [{"neuron": int(i), "coef": float(c),
                         "prevalence_all": float((Z[:, i] > 0).mean()),
                         "prevalence_train": float((Z[ex.train.to_numpy(), i] > 0).mean())}
                        for i, c in zip(idx, coef)],
           "selection": {"method": "lasso", "classification": True, "np_random_seed": B.SEED_SAE,
                         "n_train_pairs": int(train.sum())}}
    B.write_json(D / "selection.json", sel)
    print(f"SAE trained ({info}); {alive}/{M} neurons alive on train; selected {len(idx)}")
    return 0


def _interpreter():
    from hypothesaes.interpret_neurons import NeuronInterpreter
    return NeuronInterpreter(interpreter_model=H.INTERPRETER, annotator_model=H.ANNOTATOR,
                             n_workers_interpretation=8, n_workers_annotation=24,
                             cache_name="cmv_primary")


def _setup_paid(step, smoke):
    B.load_key()
    H.require_key()
    H.set_cache_dir(D)
    name = f"{step}_smoke" if smoke else step
    log = UsageLog(D / "usage.jsonl", name, cap_usd=SMOKE_CAP if smoke else 1.5 * EST[step],
                   estimate_usd=None if smoke else EST[step])
    H.use_log(log)
    return log


def _load_for_interp():
    mp, *_ = B.setup()
    ex = B.exchanges(mp)
    sel = json.loads((D / "selection.json").read_text())
    Z = np.load(D / f"activations_M{M}_K{K}_seed{B.SEED_SAE}.npy")
    trmask = ex.train.to_numpy()
    return ex, sel, Z[trmask], ex[trmask].text.tolist()


def cmd_interpret(smoke: bool) -> int:
    from hypothesaes.interpret_neurons import (InterpretConfig, LLMConfig, SamplingConfig,
                                               sample_percentile_bins)
    log = _setup_paid("interpret", smoke)
    ex, sel, Ztr, texts = _load_for_interp()
    neurons = [s["neuron"] for s in sel["selected"]][: 1 if smoke else None]
    cfg = InterpretConfig(
        sampling=SamplingConfig(function=sample_percentile_bins, n_examples=20, random_seed=0,
                                max_words_per_example=512,
                                sampling_kwargs={"high_percentile": (80, 100),
                                                 "low_percentile": None}),
        llm=LLMConfig(reasoning_effort=H.INTERPRETER_EFFORT),
        n_candidates=3, task_specific_instructions=TSI)
    run = lambda: _interpreter().interpret_neurons(texts, Ztr, neurons, config=cfg)  # noqa: E731
    if smoke:
        interps = run()
    else:                       # Batch API: record -> submit -> wait -> replay (library logic)
        interps, stats = H.run_batched(run, D / "batch_interpret", log)
    out = D / ("interpretations_smoke.json" if smoke else "interpretations.json")
    B.write_json(out, {"interpretations": {str(k): v for k, v in interps.items()},
                       "config": {"sampling": "sample_percentile_bins", "high_percentile": [80, 100],
                                  "low_percentile": None, "n_examples": 20, "n_candidates": 3,
                                  "max_words_per_example": 512, "random_seed": 0,
                                  "task_specific_instructions": TSI},
                       "usage": log.summary()})
    print(json.dumps(log.summary(), indent=1))
    return 0


def cmd_fidelity(smoke: bool) -> int:
    from hypothesaes.interpret_neurons import ScoringConfig
    log = _setup_paid("fidelity", smoke)
    ex, sel, Ztr, texts = _load_for_interp()
    src = D / ("interpretations_smoke.json" if smoke else "interpretations.json")
    interps = {int(k): v for k, v in json.loads(src.read_text())["interpretations"].items()}
    scfg = ScoringConfig(n_examples=30 if smoke else 100, max_words_per_example=512)
    run = lambda: _interpreter().score_interpretations(  # noqa: E731
        texts, Ztr, interps, config=scfg, reasoning_effort=H.ANNOTATOR_EFFORT)
    if smoke:
        scores = run()
    else:                       # Batch API: record -> submit -> wait -> replay (library logic)
        scores, stats = H.run_batched(run, D / "batch_fidelity", log)
    out = D / ("fidelity_smoke.json" if smoke else "fidelity.json")
    B.write_json(out, {"scores": {str(n): v for n, v in scores.items()},
                       "config": {"sampling": "sample_top_zero", "n_examples": scfg.n_examples,
                                  "max_words_per_example": 512},
                       "usage": log.summary()})
    print(json.dumps(log.summary(), indent=1))
    return 0


def cmd_finalize() -> int:
    sel = json.loads((D / "selection.json").read_text())
    interps = json.loads((D / "interpretations.json").read_text())
    fid = json.loads((D / "fidelity.json").read_text())
    rows = []
    for s in sel["selected"]:
        n = str(s["neuron"])
        cands = [{"text": c, **(fid["scores"][n].get(c) or {})} if c else {"text": None, "f1": 0.0}
                 for c in interps["interpretations"][n]]
        best = max(cands, key=lambda c: c.get("f1", 0.0))
        rows.append({**s, "candidates": cands, "hypothesis": best["text"], "f1": best.get("f1")})
    usage = [json.loads(l) for l in (D / "usage.jsonl").read_text().splitlines() if l.strip()]
    spent = {k: sum(r["usd_real"] for r in usage if r["step"] == k) for k in EST}
    paper = {k: sum(r["usd_paper"] for r in usage if r["step"] == k) for k in EST}
    B.write_json(B.HS_OUT / "hypotheses.json", {
        "provenance": H.provenance(), "sae": sel["sae"], "selection": sel["selection"],
        "sae_checkpoint": sel["sae"]["checkpoint_dir"], "interpretation": interps["config"],
        "fidelity_scoring": fid["config"], "n_hypotheses": len(rows), "hypotheses": rows,
        "cost_usd_real": spent, "cost_usd_paper_basis": paper})
    print(f"{len(rows)} hypotheses; mean best F1 {np.mean([r['f1'] or 0 for r in rows]):.3f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["train", "interpret", "fidelity", "finalize"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase == "train":
        return cmd_train()
    if a.phase == "interpret":
        return cmd_interpret(a.smoke)
    if a.phase == "fidelity":
        return cmd_fidelity(a.smoke)
    return cmd_finalize()


if __name__ == "__main__":
    raise SystemExit(main())

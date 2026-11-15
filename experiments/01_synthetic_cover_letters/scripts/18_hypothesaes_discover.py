"""HypotheSAEs on the letters: SAE dictionary + LLM interpretation, no target-based selection.

Needs the ``hsae`` extra (hypothesaes, torch):

    python scripts/18_hypothesaes_discover.py embed                 # API, ~$0.01: 200 letters (+ chunks)
    python scripts/18_hypothesaes_discover.py train                 # free
    python scripts/18_hypothesaes_discover.py interpret [--smoke]   # API: gpt-5.4 high
    python scripts/18_hypothesaes_discover.py fidelity  [--smoke]   # API: gpt-5.4-mini
    python scripts/18_hypothesaes_discover.py finalize              # free

Experiment 1 has no scalar target (comparative judgments carry per-dimension winners only;
pairs.parquet band/score_gap are ground-truth-derived and are NOT used), so HypotheSAEs enters
as its discovery engine only: every neuron that fires on >= 10 letters is interpreted.

Configuration: text-embedding-3-large on the 200 letters (library
``get_openai_embeddings``); vanilla Top-K (M, K) = (32, 4), seed 0, 10% validation split,
n_epochs=200, patience=5; library default sampler (sample_top_zero, 10 top + 10 zero),
n_candidates=3, max_words_per_example=512 (letters are 263-306 words; the library's 256 would
cut their ends), interpreter gpt-5.4 (reasoning high), best candidate by F1 from
``score_interpretations`` (library ScoringConfig, 100 examples, max_words 512, gpt-5.4-mini).
"""
from __future__ import annotations

import argparse
import json
import re
import warnings

import numpy as np

import _baselines as B
from core.baselines import hsae as H
from core.baselines.ledger import UsageLog

warnings.filterwarnings("ignore")
M, K, SEED, MIN_FIRE = 32, 4, 0, 10
TSI = ("All texts are cover letters for the same software engineering role in security. "
       "Features should describe a specific, observable characteristic of the letter.")
EST = {"embed": 0.02, "interpret": 4.75, "fidelity": 2.35}  # USD estimates, Batch
SMOKE_CAP = 0.75
D = B.HS_RAW


def chunks(text: str) -> list[str]:
    """Paragraph chunks (blank-line split), for the long-document variant of step 21."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _paid(step, smoke=False):
    B.load_key()
    H.require_key()
    H.set_cache_dir(D)
    name = f"{step}_smoke" if smoke else step
    log = UsageLog(D / "usage.jsonl", name, cap_usd=SMOKE_CAP if smoke else max(0.5, 1.5 * EST[step]),
                   estimate_usd=None if smoke else EST[step])
    H.use_log(log)
    return log


def cmd_embed() -> int:
    from hypothesaes.embedding import get_openai_embeddings
    log = _paid("embed")
    L = B.letters()
    texts = L.text.tolist()
    e = get_openai_embeddings(texts, model=H.EMBED_MODEL, cache_name="exp1_letters",
                              show_progress=False)
    np.save(D / "letter_embeddings.npy", np.array([e[t.strip()] if t.strip() in e else e[t]
                                                   for t in texts], dtype=np.float32))
    ch = [(lid, c) for lid, t in zip(L.index, texts) for c in chunks(t)]
    ce = get_openai_embeddings([c for _, c in ch], model=H.EMBED_MODEL, cache_name="exp1_chunks",
                               show_progress=False)
    np.save(D / "chunk_embeddings.npy", np.array([ce[c] for _, c in ch], dtype=np.float32))
    B.write_json(D / "chunks.json", {"letter_id": [l for l, _ in ch], "n_chunks": len(ch)})
    print(f"letters {len(texts)}, chunks {len(ch)}; {json.dumps(log.summary())}")
    return 0


def cmd_train() -> int:
    E = np.load(D / "letter_embeddings.npy")
    sae, info = H.train_sae(E, M, K, SEED, D / "sae")
    Z = H.activations(sae, E)
    np.save(D / f"activations_M{M}_K{K}_seed{SEED}.npy", Z)
    fires = (Z > 0).sum(0)
    keep = [int(i) for i in np.where(fires >= MIN_FIRE)[0]]
    B.write_json(D / "selection.json", {
        "sae": info, "rule": f"interpret every neuron firing on >= {MIN_FIRE} letters (no target)",
        "fires_per_neuron": fires.tolist(), "n_alive": int((fires > 0).sum()),
        "interpreted": keep, "n_interpreted": len(keep)})
    print(f"alive {(fires > 0).sum()}/{M}; firing on >= {MIN_FIRE}: {len(keep)}")
    return 0


def _interp():
    from hypothesaes.interpret_neurons import NeuronInterpreter
    return NeuronInterpreter(interpreter_model=H.INTERPRETER, annotator_model=H.ANNOTATOR,
                             n_workers_interpretation=8, n_workers_annotation=24,
                             cache_name="exp1_primary")


def cmd_interpret(smoke) -> int:
    from hypothesaes.interpret_neurons import InterpretConfig, LLMConfig, SamplingConfig
    log = _paid("interpret", smoke)
    sel = json.loads((D / "selection.json").read_text())
    Z = np.load(D / f"activations_M{M}_K{K}_seed{SEED}.npy")
    texts = B.letters().text.tolist()
    neurons = sel["interpreted"][: 1 if smoke else None]
    cfg = InterpretConfig(sampling=SamplingConfig(n_examples=20, random_seed=0,
                                                  max_words_per_example=512),
                          llm=LLMConfig(reasoning_effort=H.INTERPRETER_EFFORT),
                          n_candidates=3, task_specific_instructions=TSI)
    run = lambda: _interp().interpret_neurons(texts, Z, neurons, config=cfg)  # noqa: E731
    it = run() if smoke else H.run_batched(run, D / "batch_interpret", log)[0]
    B.write_json(D / ("interpretations_smoke.json" if smoke else "interpretations.json"),
                 {"interpretations": {str(k): v for k, v in it.items()},
                  "config": {"sampling": "sample_top_zero", "n_examples": 20, "n_candidates": 3,
                             "max_words_per_example": 512, "random_seed": 0,
                             "task_specific_instructions": TSI}, "usage": log.summary()})
    print(json.dumps(log.summary(), indent=1))
    return 0


def cmd_fidelity(smoke) -> int:
    from hypothesaes.interpret_neurons import ScoringConfig
    log = _paid("fidelity", smoke)
    Z = np.load(D / f"activations_M{M}_K{K}_seed{SEED}.npy")
    texts = B.letters().text.tolist()
    src = D / ("interpretations_smoke.json" if smoke else "interpretations.json")
    it = {int(k): v for k, v in json.loads(src.read_text())["interpretations"].items()}
    scfg = ScoringConfig(n_examples=30 if smoke else 100, max_words_per_example=512)
    run = lambda: _interp().score_interpretations(  # noqa: E731
        texts, Z, it, config=scfg, reasoning_effort=H.ANNOTATOR_EFFORT)
    sc = run() if smoke else H.run_batched(run, D / "batch_fidelity", log)[0]
    B.write_json(D / ("fidelity_smoke.json" if smoke else "fidelity.json"),
                 {"scores": {str(n): v for n, v in sc.items()},
                  "config": {"sampling": "sample_top_zero", "n_examples": scfg.n_examples,
                             "max_words_per_example": 512}, "usage": log.summary()})
    print(json.dumps(log.summary(), indent=1))
    return 0


def cmd_finalize() -> int:
    sel = json.loads((D / "selection.json").read_text())
    it = json.loads((D / "interpretations.json").read_text())
    fid = json.loads((D / "fidelity.json").read_text())
    Z = np.load(D / f"activations_M{M}_K{K}_seed{SEED}.npy")
    rows = []
    for n in sel["interpreted"]:
        cands = [{"text": c, **(fid["scores"][str(n)].get(c) or {})} if c else {"text": None, "f1": 0.0}
                 for c in it["interpretations"][str(n)]]
        best = max(cands, key=lambda c: c.get("f1", 0.0))
        rows.append({"neuron": n, "fires_on": int((Z[:, n] > 0).sum()),
                     "prevalence": float((Z[:, n] > 0).mean()), "candidates": cands,
                     "hypothesis": best["text"], "f1": best.get("f1")})
    usage = [json.loads(l) for l in (D / "usage.jsonl").read_text().splitlines() if l.strip()]
    spent = {k: sum(r["usd_real"] for r in usage if r["step"] == k) for k in EST}
    paper = {k: sum(r["usd_paper"] for r in usage if r["step"] == k) for k in EST}
    B.write_json(B.HS_OUT / "hypotheses.json", {
        "provenance": H.provenance(), "adaptation": "unsupervised: no target-based selection",
        "sae": sel["sae"], "selection_rule": sel["rule"], "n_alive": sel["n_alive"],
        "interpretation": it["config"], "fidelity_scoring": fid["config"],
        "n_hypotheses": len(rows), "hypotheses": rows, "cost_usd_real": spent,
        "cost_usd_paper_basis": paper})
    print(f"{len(rows)} hypotheses; mean F1 {np.mean([r['f1'] or 0 for r in rows]):.3f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["embed", "train", "interpret", "fidelity", "finalize"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    return {"embed": lambda: cmd_embed(), "train": lambda: cmd_train(),
            "interpret": lambda: cmd_interpret(a.smoke), "fidelity": lambda: cmd_fidelity(a.smoke),
            "finalize": lambda: cmd_finalize()}[a.phase]()


if __name__ == "__main__":
    raise SystemExit(main())

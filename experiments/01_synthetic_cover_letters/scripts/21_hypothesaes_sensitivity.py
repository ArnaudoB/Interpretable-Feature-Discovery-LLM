"""HypotheSAEs on the letters: sensitivity of H-act to the SAE configuration. No LLM call.

Needs the ``hsae`` extra (hypothesaes, torch); the SAE checkpoints are shipped in
raw/hypothesaes/sae_sensitivity/ and are loaded rather than retrained.

    python scripts/21_hypothesaes_sensitivity.py

Name-free metrics only (Tracked, Stat.R., Attrib., LK; Sem.R. needs interpretations):
  * (M, K) in {(16, 4), (32, 4), (64, 4)}, seed 0;
  * 5 SAE seeds (0-4) of the primary (32, 4);
  * paragraph-chunked variant (HypotheSAEs FAQ for long documents): SAE (32, 4), seed 0,
    trained on the blank-line paragraph chunks; a letter's score = max activation over its chunks.
Features = neurons firing on >= 10 letters (the rule of step 18).
Writes results/hypothesaes/sensitivity.json.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

import _baselines as B
from core import metrics
from core.baselines import hsae as H

warnings.filterwarnings("ignore")
D = B.HS_RAW
MIN_FIRE = 10


def namefree(F, G, dials) -> dict:
    Gc = G.loc[F.index, dials]
    sf, sm, _ = metrics.statistical_recovery(F, Gc, B.TAU)
    af, _ = metrics.attributable_features(F, Gc, B.TAU)
    return {"K": int(F.shape[1]), "SF": float(sf), "SM": float(sm), "AF": float(af),
            "LK": float(metrics.leakage(F, Gc, B.TAU))}


def frame(Z, index):
    keep = np.where((Z > 0).sum(0) >= MIN_FIRE)[0]
    return pd.DataFrame(Z[:, keep], index=index, columns=[f"n{i}" for i in keep])


def main() -> int:
    dials, G, _ = B.truth()
    L = B.letters()
    E = np.load(D / "letter_embeddings.npy")
    root = D / "sae_sensitivity"
    out = {"rule": f"neurons firing on >= {MIN_FIRE} letters", "configs": {}, "seeds": {}}
    for M_, K_ in ((16, 4), (32, 4), (64, 4)):
        sae, _ = H.train_sae(E, M_, K_, 0, root)
        out["configs"][f"M{M_}_K{K_}"] = namefree(frame(H.activations(sae, E), L.index), G, dials)
    for s in range(5):
        sae, _ = H.train_sae(E, 32, 4, s, root)
        out["seeds"][f"seed{s}"] = namefree(frame(H.activations(sae, E), L.index), G, dials)
    ch = json.loads((D / "chunks.json").read_text())
    C = np.load(D / "chunk_embeddings.npy")
    sae, _ = H.train_sae(C, 32, 4, 0, root / "chunked")
    Zc = pd.DataFrame(H.activations(sae, C)).assign(letter_id=ch["letter_id"]) \
        .groupby("letter_id").max().loc[L.index].to_numpy()
    out["chunked_max"] = namefree(frame(Zc, L.index), G, dials)
    seeds = pd.DataFrame(out["seeds"]).T
    out["seed_summary"] = {k: {"mean": float(seeds[k].mean()), "min": float(seeds[k].min()),
                               "max": float(seeds[k].max())} for k in seeds.columns}
    B.write_json(B.HS_OUT / "sensitivity.json", out)
    print(json.dumps({k: out[k] for k in ("configs", "seed_summary", "chunked_max")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

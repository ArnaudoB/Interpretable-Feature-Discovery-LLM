"""HypotheSAEs on CMV: sensitivity of H-act (SAE activations as features). No API call.

Needs the ``hsae`` extra (hypothesaes, torch); the SAE checkpoints are shipped in
raw/hypothesaes/sae/ and are loaded rather than retrained.

    python scripts/24_hypothesaes_sensitivity.py

Every variant runs step 20's train + select exactly (SAE on the 800 training-exchange embeddings with
a seeded 10% validation split, n_epochs=200, patience=5; ``select_neurons(method="lasso",
classification=True, n_select=29)`` on Z_Delta of the 400 training pairs, np.random seeded) and
step 22's fit (L1-LR on the signed differences of the 29 selected activations, random_state=0):

  (M, K) in {(32, 4), (64, 4), (128, 8)}, seed 0;
  multi-SAE: the activations of (64, 4) and (32, 4) concatenated (their ``hstack`` recipe), seed 0;
  primary (64, 4) over SAE seeds 0..4.

Reported: held-out accuracy (bootstrap CI), nnz, neurons alive; mean and range per family.
Writes results/hypothesaes/sensitivity.json.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import _baselines as B
from core.baselines import hsae as H

warnings.filterwarnings("ignore")
D = B.HS_RAW
N_SELECT = 29


def acts(E, tr, M, K, seed):
    f = D / "sae" / f"h6_acts_M{M}_K{K}_seed{seed}.npy"
    if f.exists():
        return np.load(f)
    sae, _ = H.train_sae(E[tr], M, K, seed, D / "sae")
    Z = H.activations(sae, E)
    np.save(f, Z)
    return Z


def evaluate(Z, ex, mp, train, groups, signs, y, cs, seed):
    from hypothesaes.select_neurons import select_neurons
    Xd = B.frame_design(mp, pd.DataFrame(Z, index=ex.index), signs)
    np.random.seed(seed)
    idx, _ = select_neurons(Xd[train], y[train], n_select=min(N_SELECT, Z.shape[1]), method="lasso",
                            classification=True)
    F = pd.DataFrame(Z[:, idx], index=ex.index, columns=[f"n{i}" for i in idx])
    r = B.fit(B.frame_design(mp, F, signs), y, train, groups, cs)
    c = (r["pred"] == r["y_test"]).astype(float)
    a, lo, hi = B.acc_ci(c)
    return {"acc": a, "ci": [lo, hi], "n_correct": int(c.sum()), "nnz": r["nnz"],
            "n_selected": len(idx), "alive_train": int(((Z[ex.train.to_numpy()] > 0).sum(0) > 0).sum()),
            "neurons": Z.shape[1]}


def main() -> int:
    mp, train, groups, signs, y, cs = B.setup()
    ex = B.exchanges(mp)
    assert (pd.read_parquet(D / "exchanges.parquet").index == ex.index).all()
    E = np.load(D / "embeddings.npy")
    tr = ex.train.to_numpy()
    res = {}
    for M, K in ((32, 4), (64, 4), (128, 8)):
        res[f"M{M}_K{K}_seed0"] = evaluate(acts(E, tr, M, K, 0), ex, mp, train, groups, signs, y, cs, 0)
    Zm = np.hstack([acts(E, tr, 64, 4, 0), acts(E, tr, 32, 4, 0)])
    res["multi_M64K4+M32K4_seed0"] = evaluate(Zm, ex, mp, train, groups, signs, y, cs, 0)
    for s in range(1, 5):
        res[f"M64_K4_seed{s}"] = evaluate(acts(E, tr, 64, 4, s), ex, mp, train, groups, signs, y, cs, s)
    for k, v in res.items():
        print(f"  {k:<26} {100 * v['acc']:6.2f}% [{100 * v['ci'][0]:.2f}, {100 * v['ci'][1]:.2f}] "
              f"nnz {v['nnz']:>2}/{v['n_selected']}  alive {v['alive_train']}/{v['neurons']}")
    fam = {"configs": [k for k in res if k.endswith("seed0")],
           "primary_seeds": [f"M64_K4_seed{s}" for s in range(5)]}
    summ = {name: {"mean": float(np.mean([res[k]["acc"] for k in ks])),
                   "min": float(min(res[k]["acc"] for k in ks)),
                   "max": float(max(res[k]["acc"] for k in ks))} for name, ks in fam.items()}
    print(summ)
    B.write_json(B.HS_OUT / "sensitivity.json",
                 {"runs": res, "summary": summ, "families": fam,
                  "note": "H-act only (reference arm); primary configuration (64, 4), seed 0, unchanged",
                  "provenance": H.provenance()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

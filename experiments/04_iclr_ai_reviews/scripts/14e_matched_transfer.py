"""Step 14e: transfer at equal numbers of features -- D restricted to random subsets of |L| = 9.

    python scripts/14e_matched_transfer.py      # offline, ~1 min; needs step 14d's predictions

**Subsets.** 50 random subsets of 9 of D's 30 features, drawn once with
``np.random.default_rng(1)`` (each sorted); the same subsets serve every analysis below.

**Paired.** Step 14b's transfer protocol: each subset's model is fitted on the 400 training pairs
of the training version (gpt-5.4-mini, original prompt) and tested on each version's 1,081
held-out pairs; so is L (9 features) with all its features. The table reports, per version, the
accuracy of D averaged over the 50 subsets minus L's, with a 95% percentile interval from 2,000
resamples of the held-out pairs (``core.reviews.stats.group_boot_indices``, seed 0) with the
subsets fixed.

**Single-review.** Step 14d's ``orig`` model refitted on each subset; the AUC averaged over the
subsets minus L's AUC (step 14d's L+J ``orig`` predictions), per version.

Writes results/generation_styles/analysis/{matched_subsets.json, matched_paired.csv,
matched_single.csv}.
"""

from __future__ import annotations

import argparse
import importlib.util

import numpy as np
import pandas as pd

import _config as C
from core.reviews import stats as ST

OUT = C.STYLES / "analysis"
K, N_SUBSETS, SUBSET_SEED, N_BOOT = 9, 50, 1, 2000


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, C.EXPERIMENT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("s14b", "14b_styles.py")
SD = _load("s14d", "14d_single_review_robustness.py")


def subsets(n_features: int) -> list[np.ndarray]:
    rng = np.random.default_rng(SUBSET_SEED)
    return [np.sort(rng.choice(n_features, K, replace=False)) for _ in range(N_SUBSETS)]


def cmd_paired(subs) -> pd.DataFrame:
    arms = ["D+J", "L+J"]
    mp0 = B.cond_pairs("gpt_g1")
    tr0 = mp0.train.to_numpy()
    y0 = (mp0.sign.to_numpy() == 1).astype(int)
    g0 = mp0.paper_id.to_numpy()
    X0 = {a: B.signed(B.base_panel(a), mp0) for a in arms}
    test = {}
    for v in C.VERSIONS:
        mp = B.cond_pairs(v)
        tr = mp.train.to_numpy()
        y = (mp.sign.to_numpy() == 1).astype(int)
        test[v] = (mp.paper_id[~tr].to_numpy(), y[~tr], {a: B.signed(B.cond_panel(a, v), mp)[~tr] for a in arms})

    def fitpred(arm, cols):
        m = B.fit_paired(X0[arm][tr0][:, cols], y0[tr0], g0[tr0], arm)
        return {v: (m.predict(test[v][2][arm][:, cols]) == test[v][1]).astype(float) for v in C.VERSIONS}

    full = {a: fitpred(a, np.arange(X0[a].shape[1])) for a in arms}
    res = []
    for j, c in enumerate(subs):
        res.append(fitpred("D+J", c))
        if (j + 1) % 10 == 0:
            print(f"[paired] {j + 1}/{len(subs)} subsets fitted", flush=True)
    rows = []
    for v in C.VERSIONS:
        papers = test[v][0]
        bi = ST.group_boot_indices(papers, N_BOOT, seed=0)
        Cm = np.stack([r[v] for r in res])  # subsets x pairs
        m = Cm.mean(0)
        r = full["L+J"][v]
        bd = np.array([m[i].mean() - r[i].mean() for i in bi])
        acc = Cm.mean(1)
        rows.append({"test": v, "k": K, "vs": "L+J", "D_full": full["D+J"][v].mean(), "Dk_mean": acc.mean(),
                     "Dk_min": acc.min(), "Dk_max": acc.max(), "ref": r.mean(), "diff": acc.mean() - r.mean(),
                     "lo": float(np.percentile(bd, 2.5)), "hi": float(np.percentile(bd, 97.5)),
                     "frac_beat": float((acc > r.mean()).mean())})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "matched_paired.csv", index=False)
    print(T.round(4).to_string(index=False))
    return T


def auc_rows(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC of every row of ``S`` against labels ``y``."""
    from scipy.stats import rankdata

    r = rankdata(S, axis=-1)
    n1 = y.sum()
    n0 = len(y) - n1
    return ((r * (y == 1)).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def cmd_single(subs) -> pd.DataFrame:
    I = pd.read_parquet(OUT / "single_items.parquet")
    Pr = pd.read_parquet(OUT / "single_predictions.parquet")
    PD = SD.panel("D+J")
    te = I[~I.train]
    probs = []
    for j, cols in enumerate(subs):
        p, _ = SD.fit_predict(PD, I, SD.REGIMES["orig"], cols=cols)
        probs.append(pd.Series(p, index=te.item_id.to_numpy()))
        if (j + 1) % 10 == 0:
            print(f"[single] {j + 1}/{len(subs)} subsets fitted", flush=True)
    H = SD.Heldout(I)
    pL = Pr[(Pr.arm == "L+J") & (Pr.regime == "orig")].set_index("item_id").prob
    rows = []
    for v in C.VERSIONS:
        Sm = np.stack([H.vec(p, v) for p in probs])
        a9 = auc_rows(Sm, H.lab)
        aL = float(auc_rows(H.vec(pL, v)[None, :], H.lab)[0])
        rows.append({"regime": "orig", "test": v, "D9_mean": a9.mean(), "D9_min": a9.min(), "D9_max": a9.max(),
                     "L9": aL, "diff": a9.mean() - aL, "frac_beat": float((a9 > aL).mean())})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "matched_single.csv", index=False)
    print(T.round(4).to_string(index=False))
    return T


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    n = len(B.base_panel("D+J").columns)
    subs = subsets(n)
    C.write_json(OUT / "matched_subsets.json", {"k": K, "seed": SUBSET_SEED, "n_features": n,
                                                 "subsets": [s.tolist() for s in subs]})
    cmd_paired(subs)
    cmd_single(subs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

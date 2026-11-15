"""Step 14: prediction on the training version -- paired and single-review tasks, paired tests.

    python scripts/14_predict.py paired        # every arm, and every arm + length
    python scripts/14_predict.py single        # single-review AUC per arm
    python scripts/14_predict.py tests         # paired tests, Holm
    python scripts/14_predict.py all           # the three, in that order

All offline. The models here are trained and tested on the reviews of step 02 (gpt-5.4-mini,
original prompt); step 14b applies them to the three other versions. Held-out = every one of
the 1,081 held-out pairs.

* **Paired** (CMV protocol): ``x = sign * (s_AI - s_human)``, ``y = 1[sign = +1]`` with the
  shared balanced signs of step 05; ``core.cmv.designs.fit_select`` (L1 logistic regression, no
  intercept, StandardScaler without centring, GroupKFold(5) by paper on the 400 training pairs,
  C grid logspace(-3, 3, 13)); liblinear ``random_state=42`` on every fit (``LIBLINEAR_SEED``),
  so no fit depends on the RNG state or on which arms ran before it. Emb. uses an L2 logistic
  regression on the 3,072-d differences. Zero-shot (paired) is read from step 11. 95% CIs share
  one resample matrix ``boot_indices(n, 4000, seed=0)``. "+ length": each arm refit with the
  signed difference of log word counts appended.
* **Single-review**: per-review scores; L1 logistic regression with intercept, GroupKFold(5) by
  paper on the 800 training reviews; AUC on the 2,162 held-out reviews with a 95% bootstrap CI
  resampled by paper. Emb.: L2. Zero-shot: its probability, as is.
* **Tests**: difference, paired bootstrap CI, exact McNemar, Holm across the family ``FAMILY``
  (D+J and Dr+J vs P+J, H+J, L+J, Emb., #words; H+J vs L+J: 11 contrasts). D+J and Dr+J vs
  zero-shot are descriptive (fractional correctness, outside the family).

Arms: D+J, Dr+J, P+J, H+J, L+J (Jev scores of step 10), H-act (the activations of the 30
SAE neurons HypotheSAEs selected, step 12), #words, Emb. (step 11), Zero-shot (step 11).

Writes results/prediction/{accuracy.csv, predictions/<arm>.parquet, single_auc.csv,
paired_tests.csv}.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import _config as C
from core.cmv.designs import fit_select, signed_diff_design
from core.cmv.paired import boot_indices
from core.reviews import stats as ST

OUT = C.PRED
ARM_ORDER = ["D+J", "Dr+J", "P+J", "H+J", "L+J", "H-act", "#words", "Emb."]
FAMILY = [(a, b) for a in ("D+J", "Dr+J") for b in ("P+J", "H+J", "L+J", "Emb.", "#words")] + [
    ("H+J", "L+J")
]
#: liblinear's coordinate-shuffle seed, pinned on every L1 fit.
LIBLINEAR_SEED = 42
#: Parallel CV workers of fit_select. With the seed pinned the result does not depend on it.
N_JOBS = 2


def slug(arm: str) -> str:
    return arm.replace("+", "_").replace("#", "n").replace(".", "").replace("-", "_")


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def setup():
    mp = pd.read_parquet(C.SPLITS / "matched_pairs.parquet")
    mp = mp.assign(winner_id=mp.ai_item, loser_id=mp.human_item)
    train = mp.train.to_numpy()
    signs = mp.sign.to_numpy()
    y = (signs == 1).astype(int)
    groups = mp.paper_id.to_numpy()
    cs = np.logspace(*C.cfg()["task"]["c_grid_log10"])
    return mp, train, signs, y, groups, cs


def names(fset: str) -> list[str]:
    return [c["name"] for c in C.read_json(C.FEATURES / f"{fset}.json")["criteria"]]


def panel(arm: str) -> pd.DataFrame | None:
    """item x feature frame for an arm, or None when its inputs are absent."""
    src = {"D+J": ("jev_D", "D"), "Dr+J": ("jev_D", "Dr"), "P+J": ("jev_P", "P"),
           "H+J": ("jev_H", "H"), "L+J": ("jev_L", "L")}
    if arm in src:
        f, fs = src[arm]
        p = C.SCORES / f"{f}.parquet"
        if not p.exists() or not (C.FEATURES / f"{fs}.json").exists():
            return None
        S = pd.read_parquet(p).set_index("item_id")
        return S[names(fs)]
    if arm == "#words":
        return pd.read_parquet(C.BASELINES / "words.parquet").set_index("item_id")[["log_words"]]
    if arm == "H-act":
        sel_p = C.HSAE_RAW / "selection.json"
        if not sel_p.exists():
            return None
        sel = C.read_json(sel_p)
        Z = np.load(C.HSAE_RAW / f"activations_M{sel['sae']['M']}_K4_seed0.npy")
        ids = pd.read_parquet(C.HSAE_RAW / "reviews.parquet").index
        cols = [s["neuron"] for s in sel["selected"]]
        return pd.DataFrame(Z[:, cols], index=ids, columns=[f"n{c}" for c in cols])
    if arm == "Emb.":
        p = C.BASELINES / "embeddings.npy"
        if not p.exists():
            return None
        ids = pd.read_parquet(C.BASELINES / "embeddings_index.parquet").item_id
        return pd.DataFrame(np.load(p), index=ids)
    raise KeyError(arm)


def log_words() -> pd.Series:
    return pd.read_parquet(C.BASELINES / "words.parquet").set_index("item_id").log_words


def l2_fit(X, y, train, groups, cs):
    gs = GridSearchCV(
        Pipeline([("s", StandardScaler(with_mean=False)),
                  ("c", LogisticRegression(penalty="l2", max_iter=5000, fit_intercept=False))]),
        {"c__C": list(cs)}, cv=GroupKFold(5), scoring="accuracy", n_jobs=1,
    )
    gs.fit(X[train], y[train], groups=groups[train])
    return {"pred": gs.predict(X[~train]), "y_test": y[~train], "cv_acc": float(gs.best_score_),
            "best_C": float(gs.best_params_["c__C"]), "nnz": int(X.shape[1]), "n_features": int(X.shape[1])}


def paired_fit(arm, S, mp, train, signs, y, groups, cs, extra=None):
    X = signed_diff_design(mp, S, list(S.columns), signs)
    if extra is not None:
        X = np.c_[X, extra]
    if arm == "Emb.":
        return l2_fit(X, y, train, groups, cs)
    return fit_select(X, y, train, groups, cs=cs, n_jobs=N_JOBS, random_state=LIBLINEAR_SEED)


# --------------------------------------------------------------------------- #
# Paired
# --------------------------------------------------------------------------- #
def cmd_paired() -> None:
    mp, train, signs, y, groups, cs = setup()
    ho = mp[~train].reset_index(drop=True)
    idx = boot_indices(len(ho), int(C.cfg()["task"]["n_boot"]), seed=int(C.cfg()["task"]["boot_seed"]))
    lw = log_words()
    dlen = ((lw.loc[mp.ai_item].to_numpy() - lw.loc[mp.human_item].to_numpy()) * signs)[:, None]
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in ARM_ORDER:
        S = panel(arm)
        if S is None:
            print(f"[paired] {arm}: inputs absent, skipped")
            continue
        r = paired_fit(arm, S, mp, train, signs, y, groups, cs)
        c = (r["pred"] == r["y_test"]).astype(float)
        rl = paired_fit(arm, S, mp, train, signs, y, groups, cs, extra=dlen) if arm != "#words" else r
        cl = (rl["pred"] == rl["y_test"]).astype(float)
        pd.DataFrame({"paper_id": ho.paper_id, "correct": c, "correct_plus_length": cl}).to_parquet(
            OUT / "predictions" / f"{slug(arm)}.parquet", index=False)
        boot = c[idx].mean(axis=1)
        bootl = cl[idx].mean(axis=1)
        rows.append({"arm": arm, "n_features": r["n_features"], "nnz": r["nnz"], "best_C": r["best_C"],
                     "cv_acc": r["cv_acc"], "acc": c.mean(), "lo": np.percentile(boot, 2.5),
                     "hi": np.percentile(boot, 97.5), "acc_plus_length": cl.mean(),
                     "lo_plus_length": np.percentile(bootl, 2.5), "hi_plus_length": np.percentile(bootl, 97.5),
                     "nnz_plus_length": rl["nnz"]})
        print(f"[paired] {arm:8s} {c.mean():.4f} [{np.percentile(boot, 2.5):.4f}, {np.percentile(boot, 97.5):.4f}]"
              f"  nnz {r['nnz']}/{r['n_features']}; + length {cl.mean():.4f}", flush=True)
    zp = C.BASELINES / "zeroshot_paired.parquet"
    if zp.exists():
        z = pd.read_parquet(zp).set_index("paper_id").loc[ho.paper_id, "correct"].to_numpy(float)
        pd.DataFrame({"paper_id": ho.paper_id, "correct": z}).to_parquet(
            OUT / "predictions" / "Zero_shot.parquet", index=False)
        boot = z[idx].mean(axis=1)
        rows.append({"arm": "Zero-shot", "acc": z.mean(), "lo": np.percentile(boot, 2.5),
                     "hi": np.percentile(boot, 97.5)})
    pd.DataFrame(rows).to_csv(OUT / "accuracy.csv", index=False)


# --------------------------------------------------------------------------- #
# Single-review
# --------------------------------------------------------------------------- #
def cmd_single() -> None:
    R = pd.read_parquet(C.ITEMS / "reviews.parquet").set_index("item_id")
    sp = pd.read_parquet(C.SPLITS / "splits.parquet").set_index("paper_id")
    R["train"] = sp.loc[R.paper_id, "split"].eq("train").to_numpy()
    tr, ho = R[R.train], R[~R.train]
    boot = ST.group_boot_indices(ho.paper_id.to_numpy(), int(C.cfg()["task"]["n_boot"]), seed=0)
    cs = np.logspace(*C.cfg()["task"]["c_grid_log10"])
    rows = []
    for arm in ARM_ORDER:
        S = panel(arm)
        if S is None:
            continue
        Xtr, Xho = S.loc[tr.index].to_numpy(float), S.loc[ho.index].to_numpy(float)
        pen = {"penalty": "l2"} if arm == "Emb." else {"penalty": "l1", "solver": "liblinear",
                                                         "random_state": LIBLINEAR_SEED}
        gs = GridSearchCV(Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=5000, **pen))]),
                          {"c__C": list(cs)}, cv=GroupKFold(5), scoring="roc_auc", n_jobs=1)
        gs.fit(Xtr, tr.label.to_numpy(), groups=tr.paper_id.to_numpy())
        p = gs.predict_proba(Xho)[:, 1]
        a, lo, hi = ST.auc_ci(p, ho.label.to_numpy(), boot)
        rows.append({"arm": arm, "auc": a, "lo": lo, "hi": hi, "cv_auc": float(gs.best_score_),
                     "best_C": float(gs.best_params_["c__C"])})
        print(f"[single] {arm:8s} AUC {a:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
    zs = C.BASELINES / "zeroshot_single.parquet"
    if zs.exists():
        z = pd.read_parquet(zs).set_index("item_id").loc[ho.index]
        a, lo, hi = ST.auc_ci(z.prob_ai.to_numpy(), ho.label.to_numpy(), boot)
        rows.append({"arm": "Zero-shot", "auc": a, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(OUT / "single_auc.csv", index=False)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def cmd_tests() -> None:
    preds = {p.stem: pd.read_parquet(p) for p in sorted((OUT / "predictions").glob("*.parquet"))}
    by_arm = {a: preds[slug(a)] for a in ARM_ORDER + ["Zero-shot"] if slug(a) in preds}
    ids = next(iter(by_arm.values())).paper_id.to_numpy()
    for a, d in by_arm.items():
        assert (d.paper_id.to_numpy() == ids).all(), f"{a}: pair order differs"
    idx = boot_indices(len(ids), int(C.cfg()["task"]["n_boot"]), seed=0)
    rows = []
    for a, b in FAMILY:
        if a in by_arm and b in by_arm:
            rows.append({"A": a, "B": b, **ST.paired_contrast(by_arm[a].correct, by_arm[b].correct, idx)})
    for r, q in zip(rows, ST.holm([r["p_mcnemar"] for r in rows])):
        r["p_holm"] = float(q)
    extra = []
    if "Zero-shot" in by_arm:  # descriptive: fractional correctness, no McNemar
        for a in ("D+J", "Dr+J"):
            if a in by_arm:
                d = ST.paired_contrast(by_arm[a].correct, by_arm["Zero-shot"].correct, idx)
                extra.append({"A": a, "B": "Zero-shot",
                              **{k: d[k] for k in ("acc_A", "acc_B", "diff_pp", "ci_lo_pp", "ci_hi_pp")}})
    pd.DataFrame(rows + extra).to_csv(OUT / "paired_tests.csv", index=False)
    cols = ["A", "B", "diff_pp", "ci_lo_pp", "ci_hi_pp", "b", "c", "p_mcnemar", "p_holm"]
    print(pd.DataFrame(rows)[cols].round(4).to_string())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("paired", "single", "tests", "all"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"paired": cmd_paired, "single": cmd_single, "tests": cmd_tests}
    for k in steps if a.what == "all" else [a.what]:
        steps[k]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

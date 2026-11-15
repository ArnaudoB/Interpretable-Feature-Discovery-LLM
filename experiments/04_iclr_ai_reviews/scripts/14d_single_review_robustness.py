"""Step 14d: single-review detection -- intervals on the differences, and mixed training.

    python scripts/14d_single_review_robustness.py           # fit, then metrics (offline, ~1 min)
    python scripts/14d_single_review_robustness.py metrics   # metrics only, from the saved predictions

**Items.** Every review of the 1,481 papers, in all four versions: the human review (label 0)
and the AI review of each version (label 1); training and held-out papers as in step 05.

**Fits.** For each feature set (D+J, P+J, L+J, H+J) and each training regime, step 14's
single-review model (StandardScaler, L1 logistic regression with intercept, liblinear
``random_state=42``, C over the grid by GroupKFold(5)-by-paper AUC) is fitted on the training
papers' reviews and scores every held-out review. ``class_weight="balanced"`` keeps the classes
at equal weight when several versions are pooled (with one version the classes are already
balanced and the weights are 1). Regimes:

* ``orig``: trained on the human reviews and the training version (gpt-5.4-mini, original
  prompt), the models of steps 14 and 14b;
* ``lovo:<version>``: trained on the human reviews and the three other versions (mixed
  training), tested on the held-out version.

**Metrics** (``single_differences.csv``). For each (regime, test version) and each other set
X: held-out AUC of D and of X, on one version's 1,081 AI reviews against the same 1,081 human
reviews, and D - X with a 95% percentile interval from 2,000 resamples of the held-out papers
(``core.reviews.stats.group_boot_indices``, seed 0; both reviews of a paper move together).

Writes results/generation_styles/analysis/{single_items.parquet, single_predictions.parquet,
single_fits.csv, single_differences.csv}.
"""

from __future__ import annotations

import argparse
import importlib.util

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import _config as C
from core.reviews import stats as ST

OUT = C.STYLES / "analysis"
ARMS = ["D+J", "P+J", "L+J", "H+J"]
OTHERS = ["L+J", "P+J", "H+J"]
REGIMES = {"orig": ["gpt_g1"], **{f"lovo:{v}": [u for u in C.VERSIONS if u != v] for v in C.VERSIONS}}
N_BOOT = 2000
#: GridSearchCV workers; with liblinear's seed pinned the result does not depend on it.
N_JOBS = 2


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, C.EXPERIMENT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("s14b", "14b_styles.py")


def items() -> pd.DataFrame:
    """One row per review: human reviews, then each version's AI reviews (fixed order)."""
    R = B.reviews()
    sp = pd.read_parquet(C.SPLITS / "splits.parquet").set_index("paper_id")
    rows = [
        pd.DataFrame({"item_id": R.index[R.label == 0], "paper_id": R.paper_id[R.label == 0].to_numpy(),
                      "version": "human", "label": 0}),
        pd.DataFrame({"item_id": R.index[R.label == 1], "paper_id": R.paper_id[R.label == 1].to_numpy(),
                      "version": "gpt_g1", "label": 1}),
    ]
    for v in C.VERSIONS[1:]:
        N = B.new_reviews(v)
        rows.append(pd.DataFrame({"item_id": N.index, "paper_id": N.paper_id.to_numpy(), "version": v, "label": 1}))
    I = pd.concat(rows, ignore_index=True)
    I["train"] = sp.loc[I.paper_id, "split"].eq("train").to_numpy()
    I["year"] = sp.loc[I.paper_id, "year"].to_numpy()
    assert I.groupby("version").size().eq(len(sp)).all(), I.groupby("version").size()
    return I


def panel(arm: str) -> pd.DataFrame:
    """The arm's scores of every review of every version (item_id index)."""
    P = B.base_panel(arm)
    parts = [P]
    for v in C.VERSIONS[1:]:
        N = B.new_panel(arm, v)
        N.columns = P.columns
        parts.append(N)
    return pd.concat(parts)


def fit_predict(P: pd.DataFrame, I: pd.DataFrame, train_versions: list, cols=None) -> tuple[np.ndarray, dict]:
    """Fit on the training papers' human + ``train_versions`` reviews; score every held-out review."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    tr = I[I.train & I.version.isin(["human"] + list(train_versions))]
    te = I[~I.train]
    X = P.loc[tr.item_id].to_numpy(float)
    Xte = P.loc[te.item_id].to_numpy(float)
    if cols is not None:
        X, Xte = X[:, cols], Xte[:, cols]
    pipe = Pipeline([("s", StandardScaler()),
                     ("c", LogisticRegression(max_iter=5000, class_weight="balanced", penalty="l1",
                                              solver="liblinear", random_state=B.SEED))])
    gs = GridSearchCV(pipe, {"c__C": B.cs()}, cv=GroupKFold(5), scoring="roc_auc", n_jobs=N_JOBS)
    gs.fit(X, tr.label.to_numpy(), groups=tr.paper_id.to_numpy())
    return gs.predict_proba(Xte)[:, 1], {"n_train": len(tr), "best_C": float(gs.best_params_["c__C"]),
                                         "cv_auc": float(gs.best_score_)}


def cmd_fit() -> None:
    I = items()
    OUT.mkdir(parents=True, exist_ok=True)
    I.to_parquet(OUT / "single_items.parquet", index=False)
    te = I[~I.train]
    preds, meta = [], []
    for arm in ARMS:
        P = panel(arm)
        assert set(I.item_id) <= set(P.index), arm
        for reg, tv in REGIMES.items():
            prob, info = fit_predict(P, I, tv)
            meta.append({"arm": arm, "regime": reg, "train_versions": "+".join(tv), **info})
            preds.append(pd.DataFrame({"arm": arm, "regime": reg, "item_id": te.item_id.to_numpy(), "prob": prob}))
            print(f"[fit] {arm:5s} {reg:18s} n={info['n_train']:5d} C={info['best_C']:.3g} "
                  f"cv_auc={info['cv_auc']:.4f}", flush=True)
    pd.concat(preds, ignore_index=True).to_parquet(OUT / "single_predictions.parquet", index=False)
    pd.DataFrame(meta).to_csv(OUT / "single_fits.csv", index=False)


def auc(s, y) -> float:
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


class Heldout:
    """Score vectors on one version's held-out pairs: [human reviews, AI reviews], by paper."""

    def __init__(self, I: pd.DataFrame, n_boot: int = N_BOOT):
        self.ho = I[~I.train]
        self.hum = self.ho[self.ho.version == "human"].sort_values("paper_id")
        self.papers = self.hum.paper_id.to_numpy()
        n = len(self.papers)
        self.lab = np.r_[np.zeros(n), np.ones(n)].astype(int)
        self.boot = ST.group_boot_indices(np.r_[self.papers, self.papers], n_boot, seed=0)

    def vec(self, prob: pd.Series, version: str) -> np.ndarray:
        ai = self.ho[self.ho.version == version].set_index("paper_id").loc[self.papers, "item_id"]
        return np.r_[prob.loc[self.hum.item_id].to_numpy(), prob.loc[ai].to_numpy()]


def cmd_metrics() -> pd.DataFrame:
    I = pd.read_parquet(OUT / "single_items.parquet")
    Pr = pd.read_parquet(OUT / "single_predictions.parquet")
    H = Heldout(I)

    def scores(arm, reg, v):
        return H.vec(Pr[(Pr.arm == arm) & (Pr.regime == reg)].set_index("item_id").prob, v)

    rows = []
    cases = [("orig", v) for v in C.VERSIONS] + [(f"lovo:{v}", v) for v in C.VERSIONS]
    for reg, v in cases:
        sD = scores("D+J", reg, v)
        for b in OTHERS:
            sB = scores(b, reg, v)
            bd = np.array([auc(sD[i], H.lab[i]) - auc(sB[i], H.lab[i]) for i in H.boot])
            rows.append({"regime": reg, "test": v, "vs": b, "auc_D": auc(sD, H.lab), "auc_B": auc(sB, H.lab),
                         "diff": auc(sD, H.lab) - auc(sB, H.lab), "lo": float(np.percentile(bd, 2.5)),
                         "hi": float(np.percentile(bd, 97.5))})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "single_differences.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.assign(**{k: (100 * T[k]).round(1) for k in ("diff", "lo", "hi")}).round(4).to_string(index=False))
    return T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", nargs="?", default="all", choices=("all", "fit", "metrics"))
    a = ap.parse_args()
    if a.stage in ("all", "fit"):
        cmd_fit()
    if a.stage in ("all", "metrics"):
        cmd_metrics()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

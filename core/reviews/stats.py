"""Statistics for Experiment 4's analysis, with the conventions of Experiment 2's paired tests.

``paired_contrast``, ``holm``, ``bh`` and ``logit_mle`` are copies of the functions of
``experiments/02_changemyview/scripts/15_paired_tests.py`` and ``17_length_adjusted.py`` (scripts
cannot be imported as a library). They need no statsmodels; Holm and BH agree with
``statsmodels.stats.multitest``.

Added here: the AUC (Mann-Whitney) and its bootstrap resampled by group (paper), for the
single-review task.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.stats import binomtest, rankdata


def paired_contrast(ca, cb, idx) -> dict:
    """A - B on per-pair correctness vectors (in [0, 1]) sharing the same pair order."""
    ca, cb = np.asarray(ca, float), np.asarray(cb, float)
    d = ca - cb
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    a1, b1 = ca == 1, cb == 1                       # McNemar is for binary correctness
    b = int(np.sum(a1 & ~b1))
    c = int(np.sum(~a1 & b1))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"acc_A": float(ca.mean()), "acc_B": float(cb.mean()), "diff_pp": 100 * float(d.mean()),
            "ci_lo_pp": 100 * float(lo), "ci_hi_pp": 100 * float(hi), "b": b, "c": c,
            "p_mcnemar": float(p), "n": len(d)}


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


def logit_mle(X: np.ndarray, y: np.ndarray, tol: float = 1e-10, max_iter: int = 100):
    """Unpenalised logistic regression by Newton-Raphson; returns (beta, se, z, p)."""
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(X @ b)))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    mu = 1.0 / (1.0 + np.exp(-(X @ b)))
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))))
    z = b / se
    return b, se, z, 2 * stats.norm.sf(np.abs(z))


def auc(score, y) -> float:
    """ROC AUC as the Mann-Whitney statistic (ties count one half)."""
    score, y = np.asarray(score, float), np.asarray(y, int)
    r = rankdata(score)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def group_boot_indices(groups, n_boot: int = 4000, seed: int = 0) -> list[np.ndarray]:
    """Row-index resamples drawn by group (every row of a drawn group comes along)."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_of = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows_of[g] for g in rng.integers(0, len(uniq), len(uniq))])
            for _ in range(n_boot)]


def auc_ci(score, y, boot: list[np.ndarray]) -> tuple[float, float, float]:
    score, y = np.asarray(score, float), np.asarray(y, int)
    reps = np.array([auc(score[i], y[i]) for i in boot])
    return auc(score, y), float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))

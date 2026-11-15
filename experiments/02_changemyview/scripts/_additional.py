"""Shared pieces of the additional analyses of Experiment 2 (steps 15-19).

Paired contrast between two arms on the same held-out pairs (difference of accuracies, paired
percentile bootstrap CI, exact McNemar test) and Holm's adjustment. Outputs of steps 15-19 go
to ``results/additional/``.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

import _paths  # noqa: F401
import _config as C

OUT = C.RESULTS / "additional"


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
    """Holm step-down adjusted p-values (agree with
    ``statsmodels.stats.multitest.multipletests(method="holm")``)."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def add_holm(rows: list[dict]) -> None:
    p_adj = holm([r["p_mcnemar"] for r in rows])
    for r, q in zip(rows, p_adj):
        r["p_holm"] = float(q)

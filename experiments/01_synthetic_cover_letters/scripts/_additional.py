"""Shared pieces of the additional analyses of Experiment 1 (steps 14-17).

The canonical (frozen-taxonomy) gated fit as ``04_fit_comparative.py`` and
``08d_bootstrap_ours_letters.py`` build it, the kappa/rho filter, the Table 1 scorecard of one
score frame, and the pointwise (LLM-scored) frames of ``07d_score_pointwise_canonical.py``.
Outputs of steps 14-17 go to ``results/additional/``.
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import yaml

import _paths  # noqa: F401
from core import metrics
from core.embeddings import cosine_matrix
from core.fit import build_X, kappa_rho
from core.model.gated import fit_model
from dataset.groundtruth import DIAL_TEXT, build_ground_truth, relevant_dials

ROOT = _paths.EXPERIMENT
RES = ROOT / "results"
OUT = RES / "additional"
CACHE = ROOT / ".embed_cache"
METRICS = ["SF", "SM", "SR", "AF", "LK"]


def load_module(fname: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_canonical() -> dict:
    """Everything the canonical (frozen-taxonomy) gated fit needs, as 08d / 04 build it."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    m = cfg["model"]
    phrases = pd.read_parquet(RES / "phrases.parquet")
    pairs = np.load(RES / "pairs.npy")
    pair_order = json.loads((RES / "pair_order.json").read_text())
    p2i = {str(p): i for i, p in enumerate(pair_order)}
    eidx = json.loads((RES / "essay_index.json").read_text())
    mapping = json.loads((RES / "gated/llm_taxonomy/mapping.json").read_text())
    crit = sorted(set(mapping.values()))
    tax = json.loads((RES / "gated/llm_taxonomy/taxonomy.json").read_text())
    ak = pd.read_parquet(RES / "answer_key.parquet").set_index("letter_id")
    dials = relevant_dials(ak)
    ctext = {c["name"]: f"{c['name']}. {c['definition']}" for c in tax["criteria"]}
    M = cosine_matrix([ctext[c] for c in crit], [DIAL_TEXT[d] for d in dials], cache_dir=CACHE)
    return dict(
        cfg=cfg, phrases=phrases, pairs=pairs, pair_order=pair_order, p2i=p2i, eidx=eidx,
        n=len(eidx), id2l={i: lid for lid, i in eidx.items()}, crit=crit, K=len(crit),
        X=build_X(phrases, {nm: crit.index(c) for nm, c in mapping.items()}, len(crit), p2i),
        ctext=ctext, dials=dials, G=build_ground_truth(ak),
        cos_all=pd.DataFrame(M, index=crit, columns=dials),
        ridge=float(m["ridge"]), tol=float(m["tol"]), mi=int(m["max_iter"]),
        kmax=float(m["kappa_max"]), rthr=float(m["rho_threshold"]),
        theta=float(cfg["metrics"]["theta"]), tau=float(cfg["metrics"]["tau"]),
        kept21=json.loads((RES / "fit_summary.json").read_text())["kept"])


def fit(D, Xs, ps, K, n):
    return fit_model(Xs, ps, K=K, n=n, ridge=D["ridge"], tol=D["tol"], max_iter=D["mi"])


def gate_filter(D, Xs, ps, n) -> list[int]:
    f = fit(D, Xs, ps, Xs.shape[1], n)
    kap, rho = kappa_rho(f, Xs, ps, n, D["ridge"])
    return [i for i in range(Xs.shape[1]) if (kap[i] <= D["kmax"] and rho[i] > D["rthr"])]


def gated_scores(D, Xs, ps, cols, n, index) -> pd.DataFrame:
    fr = fit(D, Xs[:, cols], ps, len(cols), n)
    return pd.DataFrame(fr.s, columns=[D["crit"][i] for i in cols], index=index)


def card(D, F, Gc) -> dict:
    return metrics.scorecard(F, Gc, D["cos_all"].loc[list(F.columns)], D["theta"], D["tau"])


def llm_frame(arm: str, reps) -> pd.DataFrame:
    d = RES / f"pointwise_canonical_{arm}"
    if reps == 1:
        long = pd.read_parquet(d / "scores_long.parquet")
        return (long[long["rep"] == long["rep"].min()]
                .groupby(["letter_id", "dimension"])["score"].mean().unstack())
    F = pd.read_parquet(d / "scores.parquet")
    F.index.name = "letter_id"
    return F

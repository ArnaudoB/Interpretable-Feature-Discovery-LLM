"""Shared pieces of the HypotheSAEs (steps 18-21) and LLooM (steps 22-23) scripts of Experiment 1.

Paths, letters, ground truth, the Table 1 scorecard path (the same ``_cos`` +
``metrics.scorecard`` as 09_build_tables_figures), the template diagnostic, embedding of new
feature names with logged usage, and the 0-10 scorer of 07d_score_pointwise_canonical (1 rep).
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import _paths  # noqa: F401
from core import metrics
from core.embeddings import _key as emb_key
from core.embeddings import cosine_matrix
from dataset.groundtruth import DIAL_TEXT, build_ground_truth, relevant_dials

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
HS_OUT = RES / "hypothesaes"
LL_OUT = RES / "lloom"
HS_RAW = EXP / "raw" / "hypothesaes"
LL_RAW = EXP / "raw" / "lloom"
SHIPPED_EMB = EXP / ".embed_cache"          # read-only here (Ours / Direct LLM / dial texts)
NEW_EMB = EXP / "raw" / "baselines_embed_cache"   # new feature names + a copy of the dial vectors
CFG = yaml.safe_load((EXP / "config.yaml").read_text())
THETA, TAU = float(CFG["metrics"]["theta"]), float(CFG["metrics"]["tau"])


def load_key() -> None:
    """Export OPENAI_API_KEY (from the environment or the repository-root ``.env``) and the
    ``OPENAI_KEY_SAE`` variable HypotheSAEs reads. Only the paid stages call this."""
    from core.openai_client import load_env
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (nor in .env); this stage needs the API.")
    os.environ.setdefault("OPENAI_KEY_SAE", os.environ["OPENAI_API_KEY"])


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def letters() -> pd.DataFrame:
    """The 200 letters (letter_id-indexed): text, template_id."""
    return pd.read_parquet(RES / "letters.parquet").set_index("letter_id")


def truth():
    ak = pd.read_parquet(RES / "answer_key.parquet").set_index("letter_id")
    return relevant_dials(ak), build_ground_truth(ak), ak


# --------------------------------------------------------------------------- #
# Table 1 scorecard
# --------------------------------------------------------------------------- #
def _seed_new_cache() -> None:
    NEW_EMB.mkdir(parents=True, exist_ok=True)
    for t in DIAL_TEXT.values():
        src = SHIPPED_EMB / f"{emb_key(t)}.npy"
        dst = NEW_EMB / src.name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def embed_missing(texts, log) -> int:
    """Embed the feature texts absent from NEW_EMB (logged); same key/normalisation as core."""
    _seed_new_cache()
    miss = [t for t in dict.fromkeys(texts) if not (NEW_EMB / f"{emb_key(t)}.npy").exists()]
    if not miss:
        return 0
    load_key()
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    for i in range(0, len(miss), 256):
        log.check()
        chunk = miss[i:i + 256]
        resp = cl.embeddings.create(model="text-embedding-3-large", input=chunk, dimensions=3072)
        log.record("text-embedding-3-large", resp.usage.prompt_tokens, 0,
                   meta={"kind": "feature-name embeddings", "n": len(chunk)})
        for t, d in zip(chunk, resp.data):
            v = np.asarray(d.embedding, np.float32)
            v /= (np.linalg.norm(v) + 1e-12)
            np.save(NEW_EMB / f"{emb_key(t)}.npy", v)
    return len(miss)


def cos(ctext: dict, dials, cache=None) -> pd.DataFrame:
    crits = list(ctext)
    M = cosine_matrix([ctext[c] for c in crits], [DIAL_TEXT[d] for d in dials],
                      cache_dir=cache or NEW_EMB)
    return pd.DataFrame(M, index=crits, columns=dials)


def card(F: pd.DataFrame, ctext: dict, dials, G, cache=None) -> dict:
    """The Table 1 metrics for one arm, exactly as 09_build_tables_figures._tab_results."""
    common = sorted(set(F.index) & set(G.index))
    Fc = F.loc[common, [c for c in F.columns if c in ctext]]
    Gc = G.loc[common, dials]
    sc = metrics.scorecard(Fc, Gc, cos(ctext, dials, cache), THETA, TAU)
    _, _, per_dial = metrics.statistical_recovery(Fc, Gc, TAU)
    sc["tracked"] = sorted(per_dial.index[per_dial > TAU])
    return sc


def reproduce_table1(dials, G) -> dict:
    """Ours and Direct LLM through this code path vs results/tab_results.csv (must be exact)."""
    spec = importlib.util.spec_from_file_location("t09", EXP / "scripts/09_build_tables_figures.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.CACHE = SHIPPED_EMB
    arms = m._load_arms(EXP)
    ref = pd.read_csv(RES / "tab_results.csv").set_index("method")
    out = {}
    for name, label in (("comparative", "Ours"), ("M1", "M1")):
        F, ctext = arms[name]
        sc = card(F, ctext, dials, G, cache=SHIPPED_EMB)
        diff = max(abs(float(sc[k]) - float(ref.loc[label, k])) for k in metrics.METRIC_KEYS)
        out[label] = {"recomputed": {k: float(sc[k]) for k in metrics.METRIC_KEYS},
                      "shipped": {k: float(ref.loc[label, k]) for k in metrics.METRIC_KEYS},
                      "max_abs_diff": diff, "pass": diff < 1e-12}   # CSV round-trip ~1e-16
    return out


def template_diagnostic(F: pd.DataFrame, G, ak) -> dict:
    """Per feature: eta^2 of its score on template_id (10 templates) vs its best |r| with a dial."""
    common = sorted(set(F.index) & set(G.index))
    Fc, Gc = F.loc[common].astype(float), G.loc[common]
    tpl = ak.loc[common, "template_id"]
    r = metrics.corr_matrix(Fc, Gc).abs()
    rows = []
    for c in Fc.columns:
        x = Fc[c]
        sst = float(((x - x.mean()) ** 2).sum())
        ssb = float(sum(len(g) * (g.mean() - x.mean()) ** 2 for _, g in x.groupby(tpl)))
        eta2 = ssb / sst if sst > 0 else float("nan")
        best = float(r.loc[c].max())
        rows.append({"feature": c, "eta2_template": eta2, "best_abs_r_dial": best,
                     "best_dial": str(r.loc[c].idxmax()), "template_dominated": bool(eta2 > best ** 2)})
    n = sum(r_["template_dominated"] for r_ in rows)
    return {"rule": "template-dominated if eta^2(template_id) > (best |r| with a dial)^2",
            "n_template_dominated": n, "n_features": len(rows), "per_feature": rows}


# --------------------------------------------------------------------------- #
# 0-10 LLM scoring with the machinery and prompt of 07d (1 rep, realtime)
# --------------------------------------------------------------------------- #
def _load_07d():
    spec = importlib.util.spec_from_file_location(
        "s07d", EXP / "scripts/07d_score_pointwise_canonical.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def llm_score(criteria: list[dict], arm: str, cache_dir: Path, ids=None, workers=16,
              batch_dir: Path | None = None):
    """Letter x criterion 0-10 scores, 1 rep, 07d's specs (variant 0, seeded permutation).

    ``arm`` is the custom-id/permutation tag. With ``batch_dir`` the uncached specs go through
    the Batch API exactly as 07d's ``submit``/``collect`` (one 24h batch, resumable from
    ``batch_dir/meta.json``); otherwise realtime via ``run_concurrent``. Returns
    (scores frame, records, info).
    """
    from core.judging import cache as JC
    from core.judging.batch import (build_jsonl, collect_into_cache, poll_until_done,
                                    run_concurrent, submit_batch)
    from core.judging.requests import RESPONSES_ENDPOINT
    from core.openai_client import get_client
    m = _load_07d()
    text = m._text(CFG, EXP)
    lids = sorted(text) if ids is None else ids
    crit = sorted(criteria, key=lambda c: c["name"])
    specs = m._score_specs(CFG, text, lids, crit, 1, arm)
    todo = [s for s in specs if JC.get(cache_dir, s.cache_key()) is None]
    if todo and batch_dir is not None:
        batch_dir = Path(batch_dir)
        meta_p = batch_dir / "meta.json"
        cl = get_client()
        if not meta_p.exists():
            build_jsonl(list({s.cache_key(): s for s in todo}.values()), batch_dir / "requests.jsonl")
            submit_batch(cl, batch_dir / "requests.jsonl", RESPONSES_ENDPOINT, meta_p)
        bid = json.loads(meta_p.read_text())["batch_id"]
        b = poll_until_done(cl, bid, interval_s=60)
        collect_into_cache(cl, b, {s.custom_id: s for s in specs}, cache_dir, batch_dir)
    elif todo:
        _, errors = run_concurrent(get_client(), todo, cache_dir, max_workers=workers)
        if errors:
            print(f"[llm_score {arm}] {len(errors)} API errors: {errors[:3]}")
    from core.baselines.names import canonicalize
    names = [c["name"] for c in crit]
    rows, recs, partial, partial_strict, renamed = [], [], 0, 0, 0
    for s in specs:
        r = JC.get(cache_dir, s.cache_key())
        if not (r and r.get("text")):
            continue
        recs.append(r)
        partial_strict += len(m.PWC.parse_pointwise(r["text"], names)) != len(names)
        # tolerant name match (core/baselines/names.py): long generated criterion names come
        # back with escapes removed / a trailing ':' or '.'; scores untouched; no retry
        t, nfix = canonicalize(r["text"], names)
        renamed += nfix
        sc = m.PWC.parse_pointwise(t, names)
        partial += len(sc) != len(names)
        rows.append({"letter_id": s.meta["letter_id"], **{n: sc.get(n, np.nan) for n in names}})
    F = pd.DataFrame(rows).set_index("letter_id")
    return F, recs, {"n_specs": len(specs), "n_present": len(rows), "partial_panels": partial,
                     "partial_panels_strict_names": partial_strict, "names_canonicalized": renamed}


def usage_of(recs: list[dict], batch_equivalent_note=True) -> dict:
    from core.baselines.ledger import paper_usd, real_usd
    i = sum(int((r.get("usage") or {}).get("input_tokens", 0)) for r in recs)
    o = sum(int((r.get("usage") or {}).get("output_tokens", 0)) for r in recs)
    real = sum(real_usd(r["model"], int((r.get("usage") or {}).get("input_tokens", 0)),
                        int((r.get("usage") or {}).get("output_tokens", 0)),
                        batch=(r.get("source") == "batch")) for r in recs)
    paper = sum(paper_usd(r["model"], int((r.get("usage") or {}).get("input_tokens", 0)),
                          int((r.get("usage") or {}).get("output_tokens", 0))) for r in recs)
    return {"requests": len(recs), "input_tokens": i, "output_tokens": o, "usd_real": real,
            "usd_paper": paper}

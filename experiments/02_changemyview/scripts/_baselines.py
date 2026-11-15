"""Shared pieces of the HypotheSAEs (steps 20-24) and LLooM (steps 25-26) scripts for CMV.

Paths, the exchange table (one row per item: the challenger root reply the ``Emb.`` arm
embeds), the fit convention of the additional analyses (``fit_select`` with
``random_state=0``), and in-memory registration of the baselines' pointwise cells, which live
under raw/hypothesaes/cells/ and raw/lloom/cells/ (config.yaml is not edited).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import _paths  # noqa: F401
import _config as C
from core.cmv import pairtask as PT
from core.cmv.designs import fit_select, signed_diff_design
from core.cmv.paired import boot_indices

HS_OUT = C.RESULTS / "hypothesaes"
HS_RAW = C.EXPERIMENT / "raw" / "hypothesaes"
LL_OUT = C.RESULTS / "lloom"
LL_RAW = C.EXPERIMENT / "raw" / "lloom"
FIG_HS = C.FIGURES / "hypothesaes"
FIG_LL = C.FIGURES / "lloom"
RS = 0                                         # every fit random_state=0
SEED_SAE = 0


def setup():
    """(mp, train, groups, signs, y, cs) exactly as 09_paired_lr / 16_pooled_fits."""
    task = C.cfg()["task"]
    mp = C.matched_pairs()
    train = mp.train.to_numpy()
    groups = mp[task["group_by"]].to_numpy()
    signs = PT.assign_signs(mp, seed=int(task["seed"]))
    y = (signs == 1).astype(int)
    return mp, train, groups, signs, y, C.c_grid()


def exchanges(mp) -> pd.DataFrame:
    """One row per item (2,400): item_id, pair_id, side, reply text, train flag."""
    w = pd.DataFrame({"item_id": mp.winner_id, "pair_id": mp.pair_id, "side": "winner",
                      "text": mp.pos_text, "train": mp.train})
    l_ = pd.DataFrame({"item_id": mp.loser_id, "pair_id": mp.pair_id, "side": "loser",
                       "text": mp.neg_text, "train": mp.train})
    ex = pd.concat([w, l_], ignore_index=True).set_index("item_id")
    assert ex.index.is_unique and len(ex) == 2 * len(mp)
    return ex


def fit(X, y, train, groups, cs):
    # n_jobs=2: the default (-1) forks one worker per core, which exhausted memory on this
    # machine; the result does not depend on n_jobs.
    return fit_select(X, y, train, groups, cs=cs, random_state=RS, n_jobs=2)


def frame_design(mp, F: pd.DataFrame, signs) -> np.ndarray:
    """Signed within-pair differences of an item x feature frame (index item_id)."""
    return signed_diff_design(mp, F, list(F.columns), signs)


def acc_ci(correct: np.ndarray) -> tuple[float, float, float]:
    idx = boot_indices(len(correct), 4000, seed=0)
    m = correct[idx].mean(axis=1)
    return float(correct.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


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


def register_cells(cells: dict[str, str], graph_of: dict[str, str]) -> None:
    """Add cells to the in-memory config (``C.cfg()`` is lru-cached, so this sticks).

    ``cells`` maps name -> directory RELATIVE TO raw/cells/ (``../hypothesaes/cells/x`` keeps the
    new cells out of the shipped tree). config.yaml on disk is untouched.
    """
    cfg = C.cfg()
    cfg["cells"].update(cells)
    cfg.setdefault("graph_of", {}).update(graph_of)


# --------------------------------------------------------------------------- #
# New pointwise cells (H + PW, L + PW), cloned from pw_prior / pw_prior_rep
# --------------------------------------------------------------------------- #
def unique_names(names: list[str]) -> list[str]:
    """Feature names must be unique in a panel; suffix exact duplicates (recorded by callers)."""
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return out


def make_pw_cells(base: str, root: Path, criteria: list[dict], note: str) -> dict[str, str]:
    """Create ``<base>`` and ``<base>_rep`` cells under ``root`` (e.g. raw/hypothesaes/cells).

    Each is pw_prior's / pw_prior_rep's config.yaml with only label, features path, cache_dir
    and out_dir changed -- the same four lines that differ between pw_prior and pw_prior_rep --
    so model, prompt, effort, max_out and the item table (pw_prior's graph) are identical.
    Returns the in-memory registration ``{cell name: dir relative to raw/cells}``.
    """
    import yaml
    reg = {}
    for suffix, src in (("", "pw_prior"), ("_rep", "pw_prior_rep")):
        name = f"{base}{suffix}"
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        rel_cells = os.path.relpath(d, C.CELLS)                  # ../hypothesaes/cells/<name>
        src_cfg = C.cell_config(src)
        cfg = json.loads(json.dumps(src_cfg))
        cfg["cell"]["label"] = f"baseline_{name}"
        sp = f"experiments/winning_args/{rel_cells}"
        cfg["source"]["features"] = f"{sp}/features.json"
        cfg["judge"]["cache_dir"] = f"{sp}/cache/responses"
        cfg["judge"]["out_dir"] = f"{sp}/results"
        assert cfg["graph"]["out_dir"].endswith("pointwise_prior/results/graph")
        (d / "config.yaml").write_text(
            f"# Baseline cell cloned from {src} (only label/features/cache_dir/out_dir differ).\n"
            + yaml.safe_dump(cfg, sort_keys=False))
        (d / "features.json").write_text(json.dumps(
            {"n_features": len(criteria), "source": note, "criteria": criteria}, indent=2))
        reg[name] = rel_cells
    return reg


def register_pw(reg: dict[str, str]) -> None:
    register_cells(reg, {n: "pw_prior" for n in reg})


def run_07(name: str, stage: str, n: int = 23, allow_missing: bool = False) -> None:
    """Drive 07_score_pointwise.run_cell for a registered cell (in place, in its own dir)."""
    import argparse
    import importlib.util
    spec = importlib.util.spec_from_file_location("s07", Path(__file__).parent / "07_score_pointwise.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a = argparse.Namespace(stage=stage, out_dir=None, in_place=True, yes=True, n=n,
                           allow_missing=allow_missing, max_tries=3)
    m.run_cell(name, a)


def pw_usage(name: str) -> dict:
    """Token totals + both USD bases from a pointwise cell's cache records."""
    from core.baselines.ledger import paper_usd, real_usd
    s07 = C.cell(name) / "cache" / "responses"       # includes retry archives: those were billed
    tot = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "usd_real": 0.0, "usd_paper": 0.0,
           "by_source": {}}
    for p in s07.rglob("*.json"):
        r = json.loads(p.read_text())
        u = r.get("usage") or {}
        i, o = int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
        src = r.get("source", "?")
        tot["requests"] += 1
        tot["input_tokens"] += i
        tot["output_tokens"] += o
        tot["usd_real"] += real_usd(r["model"], i, o, batch=(src == "batch"))
        tot["usd_paper"] += paper_usd(r["model"], i, o)
        tot["by_source"][src] = tot["by_source"].get(src, 0) + 1
    return tot

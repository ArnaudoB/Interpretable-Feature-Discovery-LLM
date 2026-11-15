"""Experiment 5's LLM steps must rebuild the exact requests the shipped cache answers.

Each cached response is filed under ``sha256(canonical request)``. If a prompt in
``experiments/05_mast_traces/prompts/``, a builder in ``core/judging/requests.py``, the item
text of step 01 or a step's spec construction drifts by one byte, the rebuilt request misses and
the offline replay fails. This checks:

* the taxonomy calls of both runs (633 and 2,290 listed dimensions) and the placement call
  (203 dimensions), rebuilt from the shipped dimension tables and taxonomy, hit the cache, and
  their cached responses re-derive the shipped taxonomy outputs byte for byte;
* the comparison graphs (4,980 and 1,080 pairs) are rebuilt identically from the item ids;
* when step 01 has been run (it needs the download of step 00), every comparison request of
  both runs (4,980 + 1,080), built from the rebuilt items, hits the cache.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest

EXP = Path(__file__).resolve().parents[1] / "experiments" / "05_mast_traces"
SCRIPTS = EXP / "scripts"
pytestmark = pytest.mark.skipif(not (EXP / "raw" / "cache" / "responses").exists(),
                                reason="experiment 5 response cache not present")

_SHARED = ("_mast_paths", "_mast")


@lru_cache(maxsize=None)
def _shared(name: str):
    """This experiment's ``scripts/<name>.py``, registered under its own name while loading."""
    saved = {k: sys.modules.get(k) for k in _SHARED}
    try:
        for dep in _SHARED[: _SHARED.index(name)]:
            sys.modules[dep] = _shared(dep)
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


@lru_cache(maxsize=None)
def _step(fname: str):
    """A numbered step script, with ``_mast_paths``/``_mast`` bound to this experiment's."""
    saved = {k: sys.modules.get(k) for k in _SHARED}
    try:
        for k in _SHARED:
            sys.modules[k] = _shared(k)
        spec = importlib.util.spec_from_file_location(f"mast_test_{Path(fname).stem}",
                                                      SCRIPTS / fname)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _hit(spec):
    from core.judging import cache

    P = _shared("_mast_paths")
    rec = cache.get(P.CACHE, spec.cache_key())
    assert rec is not None, f"{spec.custom_id} misses the cache"
    assert rec["request_hash"] == spec.cache_key() and not rec.get("error")
    return rec


@pytest.mark.parametrize("run,max_out,n_dims", [("ANNOTATED", "max_out_annotated", 633),
                                                ("ALL", "max_out_all", 2290)])
def test_taxonomy_request_hits_and_rederives(run, max_out, n_dims, tmp_path):
    P = _shared("_mast_paths")
    TX = _step("04_taxonomy.py")
    cfg = P.cfg()
    shipped = getattr(P, run).taxonomy
    g = pd.read_parquet(shipped / "dimension_table.parquet")
    assert len(g) == n_dims
    spec = TX.taxonomy_spec(g, cfg["taxonomy"][max_out], cfg)
    rec = _hit(spec)
    cover = json.loads((shipped / "checks.json").read_text())["citation_coverage"]
    TX.assemble(rec, g, cover, tmp_path)
    for f in ("dimension_table.parquet", "taxonomy.json", "mapping.json", "checks.json"):
        assert (tmp_path / f).read_bytes() == (shipped / f).read_bytes(), f


def test_placement_request_hits_and_rederives(tmp_path, monkeypatch):
    P = _shared("_mast_paths")
    T6 = _step("06_taxonomy_all.py")
    spec, tax, g, un = T6.placement_spec(P.cfg())
    assert len(un) == 203
    rec = _hit(spec)
    for f in ("taxonomy.json", "dimension_table.parquet", "mapping.json"):
        shutil.copy2(T6.OUT / f, tmp_path / f)
    shipped = T6.OUT
    monkeypatch.setattr(T6, "OUT", tmp_path)
    T6.assemble_placement(rec, tax, g, un)
    for f in ("placement.json", "mapping_placed.json", "checks_placed.json"):
        assert (tmp_path / f).read_bytes() == (shipped / f).read_bytes(), f


@pytest.mark.parametrize("run,n_items,n_pairs", [("ALL", 249, 4980), ("ANNOTATED", 54, 1080)])
def test_graph_rebuilds_identically(run, n_items, n_pairs):
    from core.graph.regular import build_regular_pairs, graph_report

    P = _shared("_mast_paths")
    g = P.cfg()["graph"]
    shipped = pd.read_parquet(getattr(P, run).graph / "pairs.parquet")
    ids = sorted(set(shipped.item_a_id) | set(shipped.item_b_id))
    assert len(ids) == n_items and len(shipped) == n_pairs
    pairs = build_regular_pairs(ids, [int(g["degree"])], seed=int(g["seed"]), block=int(g["block"]))
    cols = list(pairs.columns)
    pd.testing.assert_frame_equal(pairs, shipped[cols])
    rep = graph_report(pairs, ids)
    assert rep["regular"] and rep["deg_min"] == g["degree"] and rep["components"] == 1
    assert rep["n_duplicate_pairs"] == 0 and rep["n_self_pairs"] == 0


@pytest.mark.parametrize("run,n_specs", [("ALL", 4980), ("ANNOTATED", 1080)])
def test_comparison_requests_hit_the_cache(run, n_specs):
    """Needs the items of step 01 (and, for the annotated run, ``05_annotated_run.py setup``)."""
    from core.judging import stages as S

    P = _shared("_mast_paths")
    J = _step("03_judge_discovery.py")
    rd = getattr(P, run)
    if not (rd.items / "items.parquet").exists():
        pytest.skip("items not built: run scripts/00_fetch.py, 01_build_items.py "
                    "(and 05_annotated_run.py setup)")
    specs, _ = J.build_specs(rd, P.cfg())
    assert len(specs) == n_specs
    missing = [s.custom_id for s in specs
               if S.first_good(s, P.CACHE, J.RETRY_VERSIONS, J.parse) is None]
    assert not missing, f"{len(missing)} of {len(specs)} requests miss the cache: {missing[:5]}"

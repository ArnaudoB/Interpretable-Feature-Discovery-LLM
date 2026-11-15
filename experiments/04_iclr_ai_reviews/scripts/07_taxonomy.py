"""Step 07: group the judge's cited dimensions into canonical criteria (gpt-5.4, effort high).

    python scripts/07_taxonomy.py plan             # offline: the dimension table, single vs chunked
    python scripts/07_taxonomy.py run --yes        # the billed realtime call(s), cached
    python scripts/07_taxonomy.py collect          # offline: replay from the cache -> mapping, criteria

The dimensions (by ``phrase_norm``) cited at least ``taxonomy.min_cite`` (3) times are listed
most-cited first, ties alphabetical (``core.cmv.taxonomy.dimension_table``), each with its
first-seen phrasing and description.

* Up to ``taxonomy.single_call_max_dims`` dimensions: one call with ``taxonomy.user`` (the CMV
  taxonomy prompt's analogue); an unplaced index becomes its own criterion; a duplicated index keeps its
  first group.
* Above that: ``core.cmv.taxonomy``'s map -> reduce. The dimensions are dealt round-robin into
  chunks of about ``taxonomy.chunk_dims`` (each chunk spans the frequency range), each chunk is
  grouped with the same ``taxonomy.user`` prompt, then every non-"Other" chunk criterion is
  listed once and ``taxonomy.merge`` groups those denoting the same construct; chunk-level
  "Other" goes to the final "Other".

D (step 08) = every final criterion except "Other" and the singletons (criteria holding one
cited dimension).

Writes results/taxonomy/{dimension_table.parquet, criteria.json, mapping.json, checks.json}.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging

import pandas as pd

import _config as C
from core.cmv import taxonomy as T
from core.judging import cache
from core.judging import stages as S
from core.judging.batch import realtime_call
from core.judging.requests import build_continuation_spec

CELL = "taxonomy"


def table():
    t = C.pipeline()["taxonomy"]
    phrases = pd.read_parquet(C.DISC / "phrases.parquet")
    g, total = T.dimension_table(phrases, int(t["min_cite"]))
    return g, total, phrases


def spec_for(custom_id: str, user: str):
    t = C.pipeline()["taxonomy"]
    pr = C.load_prompts("discovery")
    return build_continuation_spec(custom_id, t["model"], pr["taxonomy.system"], user,
                                   int(t["max_out"]), reasoning_effort=t["effort"])


def map_specs(g):
    t = C.pipeline()["taxonomy"]
    pr = C.load_prompts("discovery")
    if len(g) <= int(t["single_call_max_dims"]):
        return "single", [spec_for("taxonomy:build", C.fill(pr["taxonomy.user"],
                                   INDEXED_DIMENSION_LIST=T.render_dimension_listing(g)))], None
    chunks = T.round_robin_chunks(len(g), int(t["chunk_dims"]))
    specs = [spec_for(f"taxonomy:map:{k:02d}", C.fill(
        pr["taxonomy.user"], INDEXED_DIMENSION_LIST=T.render_dimension_listing(
            g.iloc[idx].reset_index(drop=True)))) for k, idx in enumerate(chunks)]
    return "chunked", specs, chunks


def reduce_spec(local):
    pr = C.load_prompts("discovery")
    return spec_for("taxonomy:reduce", C.fill(pr["taxonomy.merge"],
                                              INDEXED_CRITERION_LIST=T.render_criterion_listing(T.mergeable(local))))


def call_cached(specs, workers=4):
    cache_dir = C.cell_cache(CELL)
    timeout = float(C.pipeline()["taxonomy"]["timeout_s"])
    todo = [s for s in specs if not S.usable(cache.get(cache_dir, s.cache_key()))]
    if not todo:
        return
    cl = S.client().with_options(timeout=timeout)

    def work(s):
        rec = realtime_call(cl, s)
        if (rec.get("text") or "").strip():
            cache.put(cache_dir, s.cache_key(), rec)
        return s.custom_id, rec.get("usage")

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, use in ex.map(work, todo):
            print(f"[taxonomy] {cid}: {use}", flush=True)


def single_assemble(text, g):
    crit = T.parse_criteria(text)
    norms, names = g["phrase_norm"].tolist(), g["name"].tolist()
    final, placed = {}, set()
    dup = bad = mism = 0
    for c in crit:
        nm = str(c["name"]).strip()
        f = final.setdefault(nm, {"name": nm, "definition": c.get("definition", ""), "norms": []})
        for m in c.get("members", []):
            i = int(m["index"])
            if not 0 <= i < len(norms):
                bad += 1
                continue
            if i in placed:
                dup += 1
                continue
            placed.add(i)
            mism += str(m.get("name", "")).strip() != str(names[i]).strip()
            f["norms"].append(norms[i])
    unplaced = [i for i in range(len(norms)) if i not in placed]
    for i in unplaced:
        final.setdefault(names[i], {"name": names[i], "definition": g.iloc[i]["description"], "norms": []})
        final[names[i]]["norms"].append(norms[i])
    crits = [c for c in final.values() if c["norms"]]
    return crits, {"n_listed": len(crit), "n_unplaced": len(unplaced), "n_duplicate": dup,
                   "n_out_of_range": bad, "n_name_mismatch": int(mism)}


def assemble(mode, specs, chunks, g, total, phrases):
    cache_dir = C.cell_cache(CELL)
    recs = S.replay(specs, cache_dir, label="taxonomy map" if mode == "chunked" else "taxonomy")
    if mode == "single":
        crits, checks = single_assemble(recs[specs[0].custom_id]["text"], g)
    else:
        local, stats = [], []
        for k, (s, idx) in enumerate(zip(specs, chunks)):
            lc, st = T.local_criteria(T.parse_criteria(recs[s.custom_id]["text"]),
                                      g.iloc[idx].reset_index(drop=True), k)
            local += lc
            stats.append(st)
        rs = reduce_spec(local)
        rrec = S.replay([rs], cache_dir, label="taxonomy reduce")[rs.custom_id]
        mapping, final, cstats = T.compose(local, T.parse_criteria(rrec["text"]))
        crits = [{"name": f["name"], "definition": f["definition"], "norms": f["norms"]} for f in final]
        checks = {"map": stats, "reduce": cstats}
        recs[rs.custom_id] = rrec
    mapping = {x: c["name"] for c in crits for x in c["norms"]}
    n_cite = dict(zip(g.phrase_norm, g.n))
    for c in crits:
        c["n_dims"] = len(c["norms"])
        c["n_cite"] = int(sum(n_cite.get(x, 0) for x in c["norms"]))
        c["is_other"] = c["name"].strip().lower() == "other"
        c["is_singleton"] = c["n_dims"] == 1
    C.TAXO.mkdir(parents=True, exist_ok=True)
    g.to_parquet(C.TAXO / "dimension_table.parquet", index=False)
    C.write_json(C.TAXO / "criteria.json", crits)
    C.write_json(C.TAXO / "mapping.json", mapping)
    real, paper = 0.0, 0.0
    for r in recs.values():
        a, b = S.record_usd(r)
        real, paper = real + a, paper + b
    checks.update({"mode": mode, "n_dimensions": int(len(g)), "n_phrases": int(len(phrases)),
                   "citation_coverage": float(g.n.sum() / total), "n_criteria": len(crits),
                   "n_other_dims": sum(c["n_dims"] for c in crits if c["is_other"]),
                   "n_singletons": sum(c["is_singleton"] and not c["is_other"] for c in crits),
                   "usd_real": real, "usd_paper": paper})
    C.write_json(C.TAXO / "checks.json", checks)
    print(f"[taxonomy] {len(g)} dimensions -> {len(crits)} criteria "
          f"({checks['n_singletons']} singletons, {checks['n_other_dims']} dims in Other); ${real:.2f} list")


def main() -> int:
    ap = S.add_stage_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]),
                          stages=("plan", "run", "collect"))
    a = ap.parse_args()
    S.guard(a.stage, a.yes)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.stage == "run":
        C.load_keys()
    g, total, phrases = table()
    mode, specs, chunks = map_specs(g)
    t = C.pipeline()["taxonomy"]
    print(f"[taxonomy] {len(g)} dimensions cited >= {t['min_cite']} ({100 * g.n.sum() / total:.1f}% of "
          f"{total} citations; {phrases.phrase_norm.nunique()} unique) -> {mode}, {len(specs)} map call(s)")
    if a.stage == "plan":
        n_chars = sum(len(s.system) + len(s.user) for s in specs)
        print(f"[taxonomy] ~{n_chars / 4:.0f} input tokens over the map calls; max "
              f"{specs[0].max_output_tokens} output each")
        return 0
    if a.stage == "run":
        call_cached(specs)
        if mode == "chunked":
            cache_dir = C.cell_cache(CELL)
            local = []
            for k, (s, idx) in enumerate(zip(specs, chunks)):
                lc, _ = T.local_criteria(T.parse_criteria(cache.get(cache_dir, s.cache_key())["text"]),
                                         g.iloc[idx].reset_index(drop=True), k)
                local += lc
            call_cached([reduce_spec(local)], workers=1)
    assemble(mode, specs, chunks, g, total, phrases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

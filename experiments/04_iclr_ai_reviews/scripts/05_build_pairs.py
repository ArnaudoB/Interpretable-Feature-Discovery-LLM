"""Step 05: splits (grouped by paper), the discovery graph, the matched pairs.

    python scripts/05_build_pairs.py

* **Splits** (config.yaml ``splits``): 400 training papers, stratified by year x decision
  (largest-remainder allocation, seeded permutation per stratum); 150 of them form the discovery
  set (300 reviews), drawn the same way from the training papers; the other papers are held out.
  A paper's two reviews are always in the same split.
* **Discovery graph** (``core.cmv.graphs.build_nested_pairs``, CMV's builder): the union of 40
  random perfect matchings over the 300 discovery reviews (ids sorted), with the edge between the
  two reviews of the same paper **forbidden**, so the judge never sees the matched contrast.
  Nested degrees 5..40; A/B order seeded. Bands are all zero: the builder never sees the label.
* **Matched pairs**: one row per paper (AI item, human item, split) with the shared balanced
  signs of ``core.cmv.pairtask.assign_signs``.

Writes results/splits/{splits.parquet, counts.json, discovery_items.parquet, pairs.parquet,
build_report.json, matched_pairs.parquet}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _config as C
from core.cmv.graphs import build_nested_pairs, same_op_edges
from core.cmv.pairtask import assign_signs
from core.graph.matching import verify_budgets


def allocate(counts: dict, total: int) -> dict:
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    base = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - base[k]), str(k)))[: total - sum(base.values())]:
        base[k] += 1
    return base


def stratified_draw(df: pd.DataFrame, n: int, seed: int, salt: int) -> set:
    strata = {k: sorted(g.paper_id) for k, g in df.groupby(["year", "decision"])}
    quota = allocate({k: len(v) for k, v in strata.items()}, n)
    out = set()
    for i, k in enumerate(sorted(strata)):
        ids = strata[k]
        perm = np.random.default_rng([seed, salt, i]).permutation(len(ids))
        out |= {ids[j] for j in perm[: quota[k]]}
    return out


def main() -> int:
    s, g = C.cfg()["splits"], C.cfg()["graph"]
    R = pd.read_parquet(C.ITEMS / "reviews.parquet")
    papers = R.drop_duplicates("paper_id")[["paper_id", "year", "decision"]].sort_values("paper_id")
    train = stratified_draw(papers, int(s["n_train"]), int(s["seed"]), 0)
    disc = stratified_draw(papers[papers.paper_id.isin(train)], int(s["n_discovery"]), int(s["seed"]), 1)
    sp = papers.assign(split=np.where(papers.paper_id.isin(train), "train", "heldout"),
                       discovery=papers.paper_id.isin(disc))
    C.SPLITS.mkdir(parents=True, exist_ok=True)
    sp.to_parquet(C.SPLITS / "splits.parquet", index=False)
    counts = {
        "papers": sp.split.value_counts().to_dict(), "discovery_papers": int(sp.discovery.sum()),
        "by_split_year": sp.groupby(["split", "year"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "by_split_decision": sp.groupby(["split", "decision"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "discovery_by_year_decision": {f"{y} {d}": int(n) for (y, d), n in
                                       sp[sp.discovery].groupby(["year", "decision"]).size().items()},
    }

    # discovery graph
    items = R[R.paper_id.isin(disc)].sort_values("item_id").reset_index(drop=True)
    items[["item_id", "paper_id", "year", "decision", "label"]].to_parquet(
        C.SPLITS / "discovery_items.parquet", index=False)
    ids = items.item_id.tolist()
    forbid = same_op_edges(items.paper_id)
    full = build_nested_pairs(ids, np.zeros(len(ids)), int(g["degree"]), seed=int(g["seed"]),
                              cross_band_bias=0.0, forbid_edges=forbid)
    half = len(ids) // 2
    table, _ = verify_budgets(full, ids, [half * d for d in g["degrees"]])
    pairs = full.rename(columns={"essay_a_id": "item_a_id", "essay_b_id": "item_b_id"})[
        ["pair_index", "item_a_id", "item_b_id", "shown_first"]]
    paper_of = dict(zip(items.item_id, items.paper_id))
    label_of = dict(zip(items.item_id, items.label))
    same_paper = int(sum(paper_of[a] == paper_of[b] for a, b in zip(pairs.item_a_id, pairs.item_b_id)))
    per_degree = {int(d): {"regular": int(r.deg_min) == d == int(r.deg_max), "components": int(r.components),
                           "fiedler": float(r.fiedler)} for d, (_, r) in zip(g["degrees"], table.iterrows())}
    lab = pairs.item_a_id.map(label_of) + pairs.item_b_id.map(label_of)
    rep = {"n_items": len(ids), "n_pairs": int(len(pairs)), "degree": int(g["degree"]),
           "n_forbidden_same_paper_edges": len(forbid), "n_same_paper_pairs": same_paper,
           "n_duplicates": int(pairs.duplicated(subset=["item_a_id", "item_b_id"]).sum()),
           "per_degree": per_degree,
           "edge_label_mix": {"human-human": int((lab == 0).sum()), "human-AI": int((lab == 1).sum()),
                              "AI-AI": int((lab == 2).sum())},
           "shown_first_is_a": float((pairs.shown_first == pairs.item_a_id).mean())}
    rep["all_ok"] = bool(same_paper == 0 and rep["n_duplicates"] == 0
                         and all(v["regular"] and v["components"] == 1 for v in per_degree.values()))
    pairs.to_parquet(C.SPLITS / "pairs.parquet", index=False)
    C.write_json(C.SPLITS / "build_report.json", rep)

    # matched pairs (one per paper) with the shared balanced signs
    ai = R[R.label == 1].set_index("paper_id").item_id
    hu = R[R.label == 0].set_index("paper_id").item_id
    mp = sp.assign(ai_item=sp.paper_id.map(ai), human_item=sp.paper_id.map(hu),
                   train=sp.split.eq("train")).reset_index(drop=True)
    mp = pd.concat([mp[mp.train], mp[~mp.train]]).reset_index(drop=True)   # train block first
    mp["sign"] = assign_signs(mp, seed=int(C.cfg()["task"]["seed"]))
    mp.to_parquet(C.SPLITS / "matched_pairs.parquet", index=False)
    counts["graph"] = rep
    C.write_json(C.SPLITS / "counts.json", counts)
    print(f"[splits] {counts['papers']}, discovery {counts['discovery_papers']} papers")
    print(f"[graph] {rep['n_items']} items x {rep['degree']} -> {rep['n_pairs']} comparisons; "
          f"same-paper {same_paper}; label mix {rep['edge_label_mix']}; "
          f"{'ALL INVARIANTS HOLD' if rep['all_ok'] else 'INVARIANT FAILURE'}")
    return 0 if rep["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

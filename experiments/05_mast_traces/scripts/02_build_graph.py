"""Step 2: the comparison graph -- one random regular graph over the 249 retained traces.

    python scripts/02_build_graph.py

Every trace is compared with ``graph.degree`` = 40 others: 249 x 40 / 2 = 4,980 comparisons.
249 is odd, so a union of perfect matchings (the construction of the synthetic experiment)
does not exist; ``core.graph.regular.build_regular_pairs`` builds the graph in blocks of 20
instead: each block is 20 near-perfect matchings, each leaving out a different trace, plus one
closing matching among the 20 left-out traces, so the graph is exactly regular after every
block. Edges join any two traces, within or across systems. Each pair's presentation order
(which trace is shown as A) is drawn with ``RandomState(seed + 1)`` and logged in
``shown_first``.

Step 05 builds the graph of the 54 annotated traces with the same function (even n: 40 plain
perfect matchings, 1,080 comparisons).

Writes results/graph/{pairs.parquet, build_report.json}.
"""

from __future__ import annotations

import json

import pandas as pd

import _mast_paths as P
from core.graph.regular import build_regular_pairs, graph_report

EDGE_TYPE = {"AG2-AG2": "AG2-AG2", "HyperAgent-HyperAgent": "HA-HA", "AG2-HyperAgent": "cross"}


def build(run: P.RunDirs) -> int:
    g = P.cfg()["graph"]
    d = int(g["degree"])
    items = pd.read_parquet(run.items / "items.parquet")
    ids = sorted(items["item_id"])
    fw = items.set_index("item_id")["framework"]
    pairs = build_regular_pairs(ids, [d], seed=int(g["seed"]), block=int(g["block"]))
    pairs["framework_a"] = pairs["item_a_id"].map(fw)
    pairs["framework_b"] = pairs["item_b_id"].map(fw)
    kind = pairs[["framework_a", "framework_b"]].apply(lambda r: "-".join(sorted(r)), axis=1)
    pairs["edge_type"] = kind.map(EDGE_TYPE)
    n = len(ids)
    rep = graph_report(pairs, ids)
    rep["edge_types"] = pairs["edge_type"].value_counts().to_dict()
    rep["share_A_is_lower_id"] = float((pairs.shown_first == pairs.item_a_id).mean())
    rep["all_ok"] = bool(rep["regular"] and rep["deg_min"] == d and rep["components"] == 1
                         and rep["n_duplicate_pairs"] == 0 and rep["n_self_pairs"] == 0
                         and rep["n_pairs"] == n * d // 2)
    report = {"n_items": n, "degree": d, "seed": int(g["seed"]), "block": int(g["block"]), **rep}
    print(f"[graph] {run.name}: {rep['n_pairs']} pairs over {n} traces, d={d}, "
          f"regular={rep['regular']}, connected={rep['components'] == 1}, "
          f"fiedler={rep['fiedler']:.2f}, edges {rep['edge_types']}")
    run.graph.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(run.graph / "pairs.parquet", index=False)
    (run.graph / "build_report.json").write_text(json.dumps(report, indent=2))
    return 0 if rep["all_ok"] else 1


def main() -> int:
    return build(P.ALL)


if __name__ == "__main__":
    raise SystemExit(main())

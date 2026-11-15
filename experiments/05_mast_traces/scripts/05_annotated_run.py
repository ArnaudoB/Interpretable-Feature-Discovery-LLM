"""Step 5: discovery on the 54 traces the MAST researchers annotated.

    python scripts/05_annotated_run.py setup                  # free: items and graph
    python scripts/05_annotated_run.py judge collect          # offline replay of the judge
    python scripts/05_annotated_run.py taxonomy collect       # offline replay of the taxonomy
    # paid: judge smoke --yes | estimate | run --yes | audit | retry --yes
    #       taxonomy plan | run --yes

The pipeline of steps 02-04 runs unchanged on exactly the traces the researchers labelled: the
26 AG2 and 28 HyperAgent traces among the 249 retained ones that carry a filled annotation form.
The items are those of step 01 (same text, same ids), the prompts those of
``prompts/discovery.md``, the models and settings those of config.yaml:

* **graph:** degree 40 over 54 traces (even n: 40 plain perfect matchings in two blocks of 20,
  seed 42), i.e. 1,080 comparisons;
* **taxonomy:** every dimension cited at least twice, output cap ``taxonomy.max_out_annotated``.

Only the discovered features are used: there is no fit and no reliability filter, so every
feature of the taxonomy is reported. The response cache is shared with the 249-trace run
(content-addressed, so a comparison of the same two traces in the same order is the same
request and is answered once).

Writes results/annotated54/{run_config.json, items/, graph/, discovery/, taxonomy/}; ``items/``
is derived from the downloaded traces and is not redistributed.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

import _mast_paths as P
import _mast as MS

RUN = P.ANNOTATED
EXPECTED = {"AG2": 26, "HyperAgent": 28}


def setup() -> int:
    ann = set(pd.read_parquet(P.LABELS / "early_human.parquet").index)
    items = pd.read_parquet(P.ALL.items / "items.parquet")
    items = items[items.item_id.isin(ann)].reset_index(drop=True)
    idx = pd.read_parquet(P.ALL.items / "trace_index.parquet")
    idx = idx[idx.item_id.isin(ann)].reset_index(drop=True)
    n_fw = items.framework.value_counts().to_dict()
    assert n_fw == EXPECTED and bool(idx.retained.all()) and len(idx) == 54, n_fw
    RUN.items.mkdir(parents=True, exist_ok=True)
    items.to_parquet(RUN.items / "items.parquet", index=False)
    idx.to_parquet(RUN.items / "trace_index.parquet", index=False)
    tok = items.groupby("framework")["tokens_item"].agg(["count", "mean", "max"]).round(0)
    print(f"[setup] {len(items)} annotated traces -> {RUN.items}\n{tok.to_string()}")
    cfg = P.cfg()
    (RUN.items.parent / "run_config.json").write_text(json.dumps(
        {"n_items": len(items), "by_framework": EXPECTED, "degree": cfg["graph"]["degree"],
         "taxonomy_min_cite": cfg["taxonomy"]["min_cite"],
         "taxonomy_max_output_tokens": cfg["taxonomy"]["max_out_annotated"]}, indent=2))
    return MS.step("02_build_graph.py").build(RUN)


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("setup", "judge", "taxonomy"):
        raise SystemExit(__doc__)
    if argv[0] == "setup":
        return setup()
    if argv[0] == "judge":
        return MS.step("03_judge_discovery.py").main(argv[1:], run=RUN)
    tx = MS.step("04_taxonomy.py")
    if len(argv) < 2 or argv[1] not in tx.STAGES:
        raise SystemExit(f"taxonomy stage: one of {tx.STAGES}")
    if argv[1] == "run" and "--yes" not in argv:
        raise SystemExit("`taxonomy run` can issue a paid API call -- pass --yes to confirm.")
    return tx.stage(argv[1], RUN, int(P.cfg()["taxonomy"]["max_out_annotated"]),
                    label="taxonomy annotated54")


if __name__ == "__main__":
    raise SystemExit(main())

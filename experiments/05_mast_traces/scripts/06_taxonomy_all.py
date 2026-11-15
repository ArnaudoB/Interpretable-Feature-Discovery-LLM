"""Step 6: the features discovered on all 249 traces (taxonomy and placement calls).

    python scripts/06_taxonomy_all.py collect          # offline: replay the taxonomy call
    python scripts/06_taxonomy_all.py place-collect    # offline: replay the placement call
    python scripts/06_taxonomy_all.py table            # features.csv
    # paid: plan | run --yes; place-plan | place --yes

**Taxonomy.** The taxonomy call of step 04 on the 4,980 comparisons of step 03: the 2,290
dimensions cited at least twice (83% of the citations), output cap ``taxonomy.max_out_all``
(128,000 tokens), since the answer lists every dimension.

**Placement.** The call leaves 203 of the 2,290 dimensions unplaced, scattered through the list.
Instead of making each one its own single-dimension feature, one follow-up call
(``prompts/placement.md``, same model and settings, output cap ``taxonomy.max_out_placement``)
assigns them, under the taxonomy prompt's own rules, to the features of the first call, to
"Other", or to a new feature shared by several of them. Its membership rules are checked like
the taxonomy's; a dimension it fails to assign validly stays a single-dimension feature.
``table`` lists the features with the placed mapping.

Writes results/taxonomy_all/{dimension_table.parquet, taxonomy.json, mapping.json, checks.json,
placement.json, mapping_placed.json, checks_placed.json, features.csv}.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

import _mast_paths as P
import _mast as MS

RUN = P.ALL
OUT = RUN.taxonomy
STAGES = ("plan", "run", "collect", "place-plan", "place", "place-collect", "table")


# ---------------------------------------------------------------- placement
def placement_spec(cfg: dict):
    from core.judging.requests import build_continuation_spec

    t = cfg["taxonomy"]
    pr = MS.prompt_blocks(P.PLACEMENT_PROMPTS)
    tax = json.loads((OUT / "taxonomy.json").read_text())["criteria"]
    g = pd.read_parquet(OUT / "dimension_table.parquet")
    placed = {int(m["index"]) for c in tax for m in c.get("members", [])
              if 0 <= int(m["index"]) < len(g)}
    un = [i for i in range(len(g)) if i not in placed]
    crit_list = "\n".join(f"- {c['name']}: {c['definition']}" for c in tax)
    dims = "\n".join(f"[{i}] {g['name'][i]} — {g['description'][i]} (cited {int(g['n'][i])})"
                     for i in un)
    user = (pr["placement.user"].replace("[[CRITERIA_LIST]]", crit_list)
            .replace("[[INDEXED_DIMENSION_LIST]]", dims))
    spec = build_continuation_spec("taxonomy:placement", t["reasoning_model"],
                                   pr["placement.system"], user, int(t["max_out_placement"]),
                                   reasoning_effort=t["effort"])
    return spec, tax, g, un


def assemble_placement(rec: dict, tax: list, g: pd.DataFrame, un: list) -> None:
    d = MS.step("04_taxonomy.py").response_json(rec)
    new = [c for c in d.get("new_criteria", []) if str(c.get("name", "")).strip()]
    valid = {c["name"] for c in tax} | {"Other"} | {c["name"] for c in new}
    mapping = json.loads((OUT / "mapping.json").read_text())
    todo, done = set(un), {}
    dup, oor, mism, bad = [], [], [], []
    for a in d.get("assignments", []):
        i = int(a["index"])
        if i not in todo:
            oor.append(i)
            continue
        if i in done:
            dup.append(i)
        if str(a.get("name", "")).strip() != str(g["name"][i]).strip():
            mism.append({"index": i, "given": a.get("name"), "expected": g["name"][i]})
        if a.get("criterion") not in valid:
            bad.append({"index": i, "criterion": a.get("criterion")})
            continue
        done[i] = a["criterion"]
    for i, c in done.items():
        mapping[g["phrase_norm"][i]] = c
    left = sorted(todo - set(done))
    counts = pd.Series(list(done.values())).value_counts().to_dict()
    (OUT / "placement.json").write_text(json.dumps(
        {"new_criteria": new, "assignments": d.get("assignments", []), "usage": rec.get("usage")},
        indent=2))
    (OUT / "mapping_placed.json").write_text(json.dumps(mapping, indent=2))
    checks = {"n_unplaced_in": len(un), "n_assigned": len(done), "n_left_unplaced": len(left),
              "left_unplaced": [g["name"][i] for i in left], "n_new_criteria": len(new),
              "new_criteria": new, "assigned_by_criterion": counts,
              "n_duplicate_indices": len(dup), "n_out_of_range_or_not_unplaced": len(oor),
              "n_name_mismatches": len(mism), "name_mismatches": mism[:50],
              "n_invalid_criterion": len(bad), "invalid_criterion": bad[:50]}
    (OUT / "checks_placed.json").write_text(json.dumps(checks, indent=2))
    print(f"[placement] {len(un)} unplaced -> {len(done)} assigned ({len(new)} new criteria), "
          f"{len(left)} left; dup {len(dup)}, out-of-range {len(oor)}, name mismatches "
          f"{len(mism)}, invalid criterion {len(bad)}")
    print(f"[placement] by criterion: {counts}")


def place(stage: str) -> int:
    tx = MS.step("04_taxonomy.py")
    cfg = P.cfg()
    spec, tax, g, un = placement_spec(cfg)
    print(f"[placement] {len(un)} unplaced dimensions, {len(tax)} criteria")
    rec = tx.obtain(spec, {"place-plan": "plan", "place": "run",
                           "place-collect": "collect"}[stage], cfg, "placement")
    if rec is not None:
        assemble_placement(rec, tax, g, un)
    return 0


# ---------------------------------------------------------------- table
def table() -> int:
    placed = (OUT / "mapping_placed.json").exists()
    mapping = json.loads((OUT / ("mapping_placed.json" if placed else "mapping.json")).read_text())
    new = json.loads((OUT / "placement.json").read_text())["new_criteria"] if placed else []
    ph = pd.read_parquet(RUN.discovery / "phrases.parquet", columns=["phrase_norm"])
    df = MS.step("04_taxonomy.py").features_table(ph, OUT, mapping, new)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 100)
    print(f"[table] {'placed' if placed else 'unplaced'} mapping: {len(df)} features")
    print(df.drop(columns=["definition"]).head(40).to_string(index=False))
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] not in STAGES:
        raise SystemExit(__doc__)
    st = argv[0]
    if st in ("run", "place") and "--yes" not in argv:
        raise SystemExit(f"`{st}` can issue a paid API call -- pass --yes to confirm.")
    if st == "table":
        return table()
    if st.startswith("place"):
        return place(st)
    return MS.step("04_taxonomy.py").stage(st, RUN, int(P.cfg()["taxonomy"]["max_out_all"]),
                                           label="taxonomy all", features=False)


if __name__ == "__main__":
    raise SystemExit(main())

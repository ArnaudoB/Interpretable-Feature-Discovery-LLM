"""Step 4 (library): the taxonomy call that groups the judge's dimensions into features.

Used by step 05 (the 54 annotated traces) and step 06 (all 249 traces); run those, not this file:

    python scripts/05_annotated_run.py taxonomy collect
    python scripts/06_taxonomy_all.py collect

The dimensions of a run (``phrase_norm`` of its cited phrases) cited at least
``taxonomy.min_cite`` (2) times are listed once each, most-cited first (stable sort, ties
alphabetical), with their first-seen phrasing and description
(``core.cmv.taxonomy.render_dimension_listing``). One gpt-5.4 call (high reasoning, chat
completions, no schema; ``taxonomy.system`` / ``taxonomy.user`` of ``prompts/discovery.md``)
groups the phrasings of one construct into a feature with a name and a definition, and sends
idiosyncratic dimensions to a catch-all "Other". A listed dimension the call leaves unplaced
becomes its own single-dimension feature, named by its phrasing. The membership rules the prompt
states are checked and reported (duplicates, out-of-range indices, name mismatches).

:func:`features_table` lists the features of a run, most cited first: the named features, then
"Other", then the single dimensions with the judge's own description.

Writes <run>/{dimension_table.parquet, taxonomy.json, mapping.json, checks.json, features.csv}.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import _mast_paths as P
import _mast as MS
from core.cmv.taxonomy import render_dimension_listing
from core.judging import cache
from core.judging import stages as S
from core.judging.batch import realtime_call
from core.judging.requests import build_continuation_spec
from core.traces.condense import tiktoken_codec

STAGES = ("plan", "run", "collect")


def dimension_table(phrases: pd.DataFrame, min_cite: int) -> pd.DataFrame:
    g = (phrases.groupby("phrase_norm")
         .agg(name=("phrase", "first"), description=("description", "first"),
              n=("phrase", "size"))
         .reset_index().sort_values("n", ascending=False, kind="mergesort")
         .reset_index(drop=True))
    return g[g["n"] >= min_cite].reset_index(drop=True)


def taxonomy_spec(g: pd.DataFrame, max_out: int, cfg: dict):
    """The taxonomy request listing the dimension table ``g``."""
    t = cfg["taxonomy"]
    pr = MS.load_prompts()
    user = pr["taxonomy.user"].replace("[[INDEXED_DIMENSION_LIST]]", render_dimension_listing(g))
    return build_continuation_spec("taxonomy:build", t["reasoning_model"], pr["taxonomy.system"],
                                   user, int(max_out), reasoning_effort=t["effort"])


def build_spec(phrases: pd.DataFrame, max_out: int, cfg: dict):
    """The taxonomy request over ``phrases``; returns ``(spec, dimension table, coverage)``."""
    t = cfg["taxonomy"]
    g = dimension_table(phrases, int(t["min_cite"]))
    spec = taxonomy_spec(g, max_out, cfg)
    cover = g["n"].sum() / len(phrases)
    print(f"[taxonomy] {len(g)} dimensions cited >= {t['min_cite']} "
          f"({100 * cover:.1f}% of {len(phrases)} citations; "
          f"{phrases['phrase_norm'].nunique()} unique phrase_norm)")
    return spec, g, cover


def obtain(spec, stage: str, cfg: dict, label: str) -> dict | None:
    """``plan``: print the request size (None); ``run``: call unless cached; ``collect``: replay."""
    if stage == "plan":
        enc, _ = tiktoken_codec(cfg["items"]["tokenizer"])
        print(f"[{label}] request: ~{len(enc(spec.system)) + len(enc(spec.user))} input tokens, "
              f"max {spec.max_output_tokens} output")
        return None
    if stage == "run":
        rec = cache.get(P.CACHE, spec.cache_key())
        if rec is None or not (rec.get("text") or "").strip():
            cl = S.client().with_options(timeout=float(cfg["taxonomy"]["timeout_s"]))
            rec = realtime_call(cl, spec)
            if (rec.get("text") or "").strip():
                cache.put(P.CACHE, spec.cache_key(), rec)
        return rec
    return S.replay([spec], P.CACHE, label=label)[spec.custom_id]


def response_json(rec: dict) -> dict:
    txt = (rec.get("text") or "").strip()
    if not txt:
        raise SystemExit(f"the response is empty (usage={rec.get('usage')})")
    if txt.startswith("```"):
        txt = txt[txt.find("{"):txt.rfind("}") + 1]
    return json.loads(txt)


def assemble(rec: dict, g: pd.DataFrame, cover: float, out: Path) -> None:
    crit = response_json(rec)["criteria"]
    norms, names = g["phrase_norm"].tolist(), g["name"].tolist()
    mapping, placed = {}, {}
    dup, oor, mism = [], [], []
    for c in crit:
        for mem in c.get("members", []):
            i = int(mem["index"])
            if not 0 <= i < len(norms):
                oor.append(i)
                continue
            if i in placed:
                dup.append(i)
            if str(mem.get("name", "")).strip() != str(names[i]).strip():
                mism.append({"index": i, "given": mem.get("name"), "expected": names[i]})
            mapping[norms[i]] = c["name"]
            placed[i] = c["name"]
    unplaced = [i for i in range(len(norms)) if i not in placed]
    for i in unplaced:
        mapping[norms[i]] = names[i]
    out.mkdir(parents=True, exist_ok=True)
    g.to_parquet(out / "dimension_table.parquet", index=False)
    (out / "taxonomy.json").write_text(json.dumps({"criteria": crit, "usage": rec.get("usage")},
                                                  indent=2))
    (out / "mapping.json").write_text(json.dumps(mapping, indent=2))
    checks = {"n_dimensions": len(norms), "citation_coverage": float(cover),
              "n_criteria_listed": len(crit), "n_criteria_in_mapping": len(set(mapping.values())),
              "n_unplaced": len(unplaced), "unplaced": [names[i] for i in unplaced],
              "n_duplicate_indices": len(dup), "n_out_of_range": len(oor),
              "n_name_mismatches": len(mism), "name_mismatches": mism[:50],
              "has_other": any(c["name"] == "Other" for c in crit)}
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    print(f"[taxonomy] {len(norms)} dimensions -> {len(crit)} criteria listed, {len(unplaced)} "
          f"unplaced -> {checks['n_criteria_in_mapping']} in the mapping; dup {len(dup)}, "
          f"out-of-range {len(oor)}, name mismatches {len(mism)}")


def features_table(phrases: pd.DataFrame, out: Path, mapping: dict,
                   new_criteria: list[dict] = ()) -> pd.DataFrame:
    """Every feature of ``mapping``, most cited first; written to ``out/features.csv``.

    Order: the named features of the taxonomy call (and of ``new_criteria``), then "Other",
    then the dimensions left as single-dimension features. Within each block, by citations
    (descending); ties keep the taxonomy's listing order, or for single dimensions the order of
    the dimension table.
    """
    tax = json.loads((out / "taxonomy.json").read_text())["criteria"]
    dt = pd.read_parquet(out / "dimension_table.parquet")
    cites = phrases["phrase_norm"].map(mapping).value_counts()
    n_dims = pd.Series(list(mapping.values())).value_counts()
    defs = {c["name"]: c.get("definition", "") for c in [*tax, *new_criteria]}
    new = {c["name"] for c in new_criteria}
    listed = [c["name"] for c in [*tax, *new_criteria] if c["name"] != "Other"]
    singles = [n for n in dict.fromkeys(dt["name"]) if n in set(mapping.values())
               and n not in defs]
    desc = dt.drop_duplicates("name").set_index("name")["description"]

    def by_cites(names):
        return sorted(names, key=lambda c: -int(cites.get(c, 0)))  # stable

    rows = [(c, defs[c], "taxonomy") for c in by_cites(listed) if c in set(mapping.values())]
    if "Other" in defs:
        rows.append(("Other", defs["Other"], "catch-all"))
    rows += [(c, desc[c], "unplaced single dimension") for c in by_cites(singles)]
    df = pd.DataFrame([{"feature": c, "definition": str(d).strip(), "kind": k,
                        "citations": int(cites.get(c, 0)), "n_dimensions": int(n_dims.get(c, 0)),
                        "new_in_placement": c in new} for c, d, k in rows])
    df.to_csv(out / "features.csv", index=False)
    return df


def stage(name: str, run: P.RunDirs, max_out: int, label: str, features: bool = True) -> int:
    """``plan`` / ``run`` / ``collect`` of the taxonomy call of ``run`` (and its features.csv)."""
    cfg = P.cfg()
    phrases = pd.read_parquet(run.discovery / "phrases.parquet")
    spec, g, cover = build_spec(phrases, max_out, cfg)
    rec = obtain(spec, name, cfg, label)
    if rec is None:
        return 0
    assemble(rec, g, cover, run.taxonomy)
    if not features:
        return 0
    mapping = json.loads((run.taxonomy / "mapping.json").read_text())
    df = features_table(phrases, run.taxonomy, mapping)
    print(f"[taxonomy] {int((df.kind == 'taxonomy').sum())} named features, "
          f"{int((df.kind == 'catch-all').sum())} catch-all, "
          f"{int((df.kind == 'unplaced single dimension').sum())} single dimensions")
    return 0


if __name__ == "__main__":
    raise SystemExit("04_taxonomy.py is used by 05_annotated_run.py and 06_taxonomy_all.py; "
                     "run one of those (see the README).")

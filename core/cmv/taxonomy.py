"""Taxonomy helpers: the cited-dimension listing, and a batched (map -> reduce) taxonomy.

A single taxonomy call lists every cited dimension in one prompt, and the model's output
enumerates each member index; that fits several hundred dimensions but not the several thousand a
large discovery run produces (Experiment 4). The batched variant splits the work:

1. **Map.** Dimensions (cited >= ``min_cite``) are sorted by citation count and dealt round-robin
   into chunks, so every chunk spans the full frequency range and the chunk taxonomies describe
   comparable construct sets. Each chunk is grouped with the unchanged single-call prompt.
2. **Reduce.** Every non-"Other" chunk-local criterion is listed once, and a merge prompt groups
   the ones denoting the same construct into final criteria.
3. **Compose.** dimension -> chunk-local criterion -> final criterion. Chunk-local "Other" goes to
   the final "Other". The result has the same ``{phrase_norm: criterion}`` mapping shape as the
   single-call taxonomy.

Pure functions: no I/O, no API calls (the scripts own both).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

OTHER = "Other"


def _is_other(name: str) -> bool:
    return str(name).strip().lower() == OTHER.lower()


def dimension_table(phrases: pd.DataFrame, min_cite: int) -> tuple[pd.DataFrame, int]:
    """Unique cited dimensions with ``n >= min_cite``, most-cited first; plus total citations.

    Same aggregation as the single-call taxonomy (first phrase / description per ``phrase_norm``).
    """
    g = (phrases.groupby("phrase_norm")
         .agg(name=("phrase", "first"), description=("description", "first"), n=("phrase", "size"))
         .reset_index().sort_values(["n", "phrase_norm"], ascending=[False, True])
         .reset_index(drop=True))
    total = int(g["n"].sum())
    return g[g["n"] >= int(min_cite)].reset_index(drop=True), total


def round_robin_chunks(n: int, chunk_size: int) -> list[np.ndarray]:
    """Deal indices ``0..n-1`` (already sorted by citations) into ``ceil(n / chunk_size)`` chunks."""
    c = max(1, int(np.ceil(n / chunk_size)))
    return [np.arange(k, n, c) for k in range(c)]


def render_dimension_listing(g: pd.DataFrame) -> str:
    """The ``[[INDEXED_DIMENSION_LIST]]`` block: one ``[i] name — description (cited n)`` line
    per row of the dimension table, in table order."""
    return "\n".join(f"[{i}] {r.name} — {r.description} (cited {int(r.n)})"
                     for i, r in enumerate(g.itertuples(index=False)))


def parse_criteria(text: str) -> list[dict]:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t[t.find("{"):t.rfind("}") + 1]
    return json.loads(t)["criteria"]


def local_criteria(crit: list[dict], g_chunk: pd.DataFrame, chunk_id: int) -> tuple[list[dict], dict]:
    """Chunk-local criteria with their member ``phrase_norm``s, plus placement stats.

    Duplicated indices keep their first group; out-of-range indices are ignored; indices the model
    left unplaced become their own single-member criterion (the single-call rule), so every
    dimension is carried into the reduce step.
    """
    norms = g_chunk["phrase_norm"].tolist(); names = g_chunk["name"].tolist()
    n_cite = dict(zip(norms, g_chunk["n"].astype(int)))
    out, placed = [], set()
    dup = bad = mismatch = 0
    for c in crit:
        members = []
        for m in c.get("members", []):
            i = int(m["index"])
            if not 0 <= i < len(norms):
                bad += 1; continue
            if i in placed:
                dup += 1; continue
            placed.add(i); members.append(norms[i])
            if str(m.get("name", "")).strip() != str(names[i]).strip():
                mismatch += 1
        if members:
            out.append({"chunk": chunk_id, "name": c["name"], "definition": c.get("definition", ""),
                        "is_other": _is_other(c["name"]), "norms": members,
                        "n_cite": int(sum(n_cite[x] for x in members))})
    leftovers = [i for i in range(len(norms)) if i not in placed]
    for i in leftovers:
        out.append({"chunk": chunk_id, "name": names[i],
                    "definition": g_chunk.iloc[i]["description"], "is_other": False,
                    "norms": [norms[i]], "n_cite": int(n_cite[norms[i]])})
    stats = {"chunk": chunk_id, "n_dims": len(norms), "n_groups": len(crit),
             "n_leftover": len(leftovers), "n_duplicate": dup, "n_out_of_range": bad,
             "n_name_mismatch": mismatch}
    return out, stats


def mergeable(local: list[dict]) -> list[dict]:
    """The chunk-local criteria listed in the reduce prompt (everything except "Other")."""
    return [c for c in local if not c["is_other"]]


def render_criterion_listing(items: list[dict]) -> str:
    """The ``[[INDEXED_CRITERION_LIST]]`` block for the merge prompt."""
    return "\n".join(f"[{i}] {c['name']} — {c['definition']} (cited {c['n_cite']})"
                     for i, c in enumerate(items))


def compose(local: list[dict], merged: list[dict]) -> tuple[dict, list[dict], dict]:
    """Final ``{phrase_norm: criterion}`` mapping, final criteria, and stats.

    ``merged`` indexes into :func:`mergeable` ``(local)``. Final groups sharing a name are one
    column (criteria are keyed by name). Local criteria the merge left unplaced stay as their
    own criterion under their own name (the count is reported).
    """
    items = mergeable(local)
    final: dict[str, dict] = {}
    placed = set()
    dup = bad = mismatch = 0
    for g in merged:
        nm = str(g["name"]).strip()
        f = final.setdefault(nm, {"name": nm, "definition": g.get("definition", ""),
                                  "local": [], "norms": []})
        for m in g.get("members", []):
            i = int(m["index"])
            if not 0 <= i < len(items):
                bad += 1; continue
            if i in placed:
                dup += 1; continue
            placed.add(i)
            if str(m.get("name", "")).strip() != str(items[i]["name"]).strip():
                mismatch += 1
            f["local"].append(f"{items[i]['chunk']}:{items[i]['name']}")
            f["norms"].extend(items[i]["norms"])
    unplaced = [i for i in range(len(items)) if i not in placed]
    for i in unplaced:
        c = items[i]
        f = final.setdefault(c["name"], {"name": c["name"], "definition": c["definition"],
                                         "local": [], "norms": []})
        f["local"].append(f"{c['chunk']}:{c['name']}"); f["norms"].extend(c["norms"])
    other = [x for c in local if c["is_other"] for x in c["norms"]]
    if other:
        f = final.setdefault(OTHER, {"name": OTHER, "definition": "Idiosyncratic dimensions.",
                                     "local": [], "norms": []})
        f["norms"].extend(other)

    mapping = {x: f["name"] for f in final.values() for x in f["norms"]}
    stats = {"n_local": len(local), "n_mergeable": len(items), "n_final": len(final),
             "n_unplaced_local": len(unplaced), "n_duplicate": dup, "n_out_of_range": bad,
             "n_name_mismatch": mismatch, "n_other_dims": len(other)}
    return mapping, list(final.values()), stats

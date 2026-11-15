"""Step 1: the trace set, the judge's items, the researchers' label table, the leakage check.

    python scripts/01_build_items.py

1. **Trace set.** All 38 AG2 and 223 HyperAgent top-level traces of the MAST release; only the
   failed executions are kept. Excluded: AG2 traces whose task was solved
   (``other_data.correct``) and HyperAgent traces whose SWE-bench outcome is ``resolved`` or
   ``no_logs`` (no evaluation log: outcome undetermined). This leaves 249 traces (33 AG2, 216
   HyperAgent). The counts of the pinned sources are asserted, so a different download is an
   error.
2. **Items** (what the judge sees): ``[TASK]`` = the problem statement cut after 600 words, then
   ``[EXECUTION TRACE]`` = the condensed trajectory (``core.traces.condense``): noise stripped
   (ANSI codes, timestamps, logger prefixes), one block per message labelled with its speaker,
   any message longer than 4,000 characters cut to its first 2,400 and last 800 characters
   around an explicit marker, then a 24,000-token cap (``o200k_base``) keeping the first and last
   45% around a marker. Messages are never merged or deduplicated. Framework names become
   ``[system]`` and the instance id ``[task-id]``; item ids ``t000``.. are opaque (seeded hash
   order). ``note``, ``other_data`` and file names never enter an item.
3. **Labels.** The researchers' early-taxonomy flags (``note.options``) of the annotated traces
   (``*_human.json``; the other files carry a blank form and are unlabelled). A key absent from
   an annotated file counts as "no"; a category outside a framework's form is NaN for its traces.
   The 14 final MAST modes are read from ``definitions.txt``.
4. **Leakage check.** Every occurrence in an item of a label phrase (early category, final mode)
   or of a label stem must come from the agents' own text; no 40+ character fragment of any
   annotator note and no file name or instance id may appear in any item.

Writes results/items/{trace_index.parquet, items.parquet, exclusions.csv, condensation.json,
leakage.json, data_card.json} and results/labels/{early_human.parquet, early_categories.json,
final_modes.json}. These are derived from the downloaded traces and are not redistributed.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import _mast_paths as P
import _mast as MS
from core.traces.condense import condense, tiktoken_codec

EXPECTED = {  # counts of the pinned sources
    "n_traces": {"AG2": 38, "HyperAgent": 223}, "n_human": {"AG2": 31, "HyperAgent": 30},
    "outcomes": {"AG2": {"correct": 5, "incorrect": 33},
                 "HyperAgent": {"no_generation": 35, "no_logs": 7, "patch_unresolved": 181}},
    "retained": {"AG2": 33, "HyperAgent": 216}, "retained_human": {"AG2": 26, "HyperAgent": 28},
}

STEMS = ["derail", "withh", "repetit", "repeat", "restart", "invent", "verif", "ambigu",
         "clarif", "blurr", "prematur", "terminat", "critical", "misalign", "discontinu",
         "overachiev", "redundan", "ignor", "assumption", "contradict"]


def _check(name, got, want):
    if got != want:
        raise SystemExit(f"[items] {name}: got {got}, expected {want} -- not the pinned source")


def leakage_check(items: pd.DataFrame, traces_by_item: dict, all_traces, early_raw_names,
                  final: list[dict]) -> dict:
    """Label phrases/stems in items, each hit traced back to the agents' own text."""
    phrases = sorted({n.lower().rstrip(".") for n in early_raw_names}
                     | {m["name"].lower() for m in final}
                     | {m["alt_name"].lower() for m in final if m["alt_name"]})
    pats = [(p, re.compile(re.escape(p), re.I)) for p in phrases] + \
           [(s, re.compile(re.escape(s), re.I)) for s in STEMS]
    hits, n_by = [], {}
    for it in items.itertuples():
        src = MS.raw_source_text(traces_by_item[it.item_id])
        for name, rx in pats:
            for m in rx.finditer(it.text):
                ls = it.text.rfind("\n", 0, m.start()) + 1
                le = it.text.find("\n", m.end())
                le = len(it.text) if le < 0 else le
                sp = re.match(r"^\[[^\]\n]*\]: ", it.text[ls:le])
                cs = ls + (sp.end() if sp else 0)
                w = it.text[max(cs, m.start() - 40): min(le, m.end() + 40)]
                n_by[name] = n_by.get(name, 0) + 1
                if w not in src:
                    hits.append({"item_id": it.item_id, "term": name, "window": w})
    # free-text notes: no 40+ character fragment of any annotator note may appear in any item
    frags = []
    for t in all_traces:
        if t.human:
            for s in re.split(r"(?<=[.!?])\s+|\n+", MS.lines(t.data["note"].get("text", ""))):
                s = s.strip()
                if len(s) >= 40:
                    frags.append((t.source_file, s))
    blob = "\n".join(items["text"]).lower()
    note_hits = [{"note_of": f, "fragment": s} for f, s in frags if s.lower() in blob]
    # file names / ids: the `_human` marker, any of the source file names, any instance id
    markers = {"_human"} | {t.source_file.lower() for t in all_traces} \
        | {t.instance_id.lower() for t in all_traces}
    name_hits = int(sum(blob.count(x) for x in markers))
    return {"terms_checked": [p for p, _ in pats], "hits_by_term": n_by,
            "n_hits": int(sum(n_by.values())),
            "n_hits_not_in_agent_text": len(hits), "hits_not_in_agent_text": hits[:200],
            "n_note_fragments_checked": len(frags), "n_note_fragments_found": len(note_hits),
            "note_fragments_found": note_hits, "n_filename_markers": name_hits,
            "annotation_hits": len(note_hits) + name_hits,
            "framework_name_residue": int(sum(len(MS.FRAMEWORK_NAMES.findall(t))
                                              for t in items["text"])),
            "verdict": ("zero annotation hits" if not note_hits and not name_hits else "LEAK")}


def main() -> int:
    c = P.cfg()["items"]
    traces = MS.load_traces()
    swe = MS.swebench_outcomes()
    for fw in MS.FRAMEWORKS:
        _check(f"{fw} traces", sum(t.framework == fw for t in traces), EXPECTED["n_traces"][fw])
        _check(f"{fw} annotated", sum(t.framework == fw and t.human for t in traces),
               EXPECTED["n_human"][fw])
        oc = pd.Series([MS.outcome(t, swe) for t in traces if t.framework == fw])
        _check(f"{fw} outcomes", dict(sorted(oc.value_counts().to_dict().items())),
               EXPECTED["outcomes"][fw])

    rows, excl = [], []
    for t in traces:
        o = MS.outcome(t, swe)
        reason = MS.EXCLUDE.get(o)
        rows.append({"framework": t.framework, "instance_id": t.instance_id,
                     "source_file": t.source_file, "human": t.human, "outcome": o,
                     "perturbation_type": MS.perturbation(t),
                     "retained": reason is None, "exclusion_reason": reason})
        if reason:
            excl.append({"framework": t.framework, "instance_id": t.instance_id,
                         "human": t.human, "outcome": o, "reason": reason})
    idx = pd.DataFrame(rows)
    retained = MS.opaque_order([t for t in traces if MS.EXCLUDE.get(MS.outcome(t, swe)) is None],
                               int(c["id_seed"]))
    item_of = {(t.framework, t.instance_id): f"t{i:03d}" for i, t in enumerate(retained)}
    idx["item_id"] = [item_of.get((r.framework, r.instance_id)) for r in idx.itertuples()]
    for fw in MS.FRAMEWORKS:
        _check(f"{fw} retained", int((idx.retained & (idx.framework == fw)).sum()),
               EXPECTED["retained"][fw])
        _check(f"{fw} retained annotated",
               int((idx.retained & idx.human & (idx.framework == fw)).sum()),
               EXPECTED["retained_human"][fw])

    # ---- items ----
    enc, dec = tiktoken_codec(c["tokenizer"])
    items, by_item = [], {}
    for t in retained:
        iid = item_of[(t.framework, t.instance_id)]
        by_item[iid] = t
        msgs = MS.messages(t)
        traj, st = condense(msgs, encode=enc, decode=dec, max_chars=int(c["block_max_chars"]),
                            head=int(c["block_head"]), tail=int(c["block_tail"]),
                            cap=int(c["cap_tokens"]), keep=float(c["cap_keep"]))
        task, n_words, task_cut = MS.task_statement(t, int(c["task_max_words"]))
        text = MS.item_text(task, traj)
        src = MS.raw_source_text(t)
        raw_chars = sum(len(m.text) for m in msgs)
        _, n_id, n_fw = MS.mask(MS.lines(t.data["problem_statement"]) + "\n" +
                                "\n".join(MS.lines(m["content"]) if isinstance(m, dict) else m
                                          for m in t.data["trajectory"]), t.instance_id)
        items.append({"item_id": iid, "text": text, "framework": t.framework,
                      "chars_raw_trajectory": raw_chars, "task_words": n_words,
                      "task_truncated": task_cut, "n_masked_id": n_id, "n_masked_framework": n_fw,
                      "tokens_item": len(enc(text)), **st})
        assert "[task-id]" in src or n_id == 0
    items = pd.DataFrame(items)

    # ---- labels ----
    tpl = MS.early_templates(traces)
    cats = list(dict.fromkeys(tpl["AG2"] + tpl["HyperAgent"]))
    ga = []
    for t in retained:
        if t.human:
            lab = MS.early_labels(t, tpl[t.framework])
            ga.append({"item_id": item_of[(t.framework, t.instance_id)],
                       **{k: lab.get(k, np.nan) for k in cats}})
    GA = pd.DataFrame(ga).set_index("item_id").sort_index()
    raw_names = sorted({k for t in traces if t.human for k in t.data["note"]["options"]})
    fw_of = idx.set_index("item_id")["framework"].dropna()
    early_meta = []
    for k in cats:
        e = {"category": k, "frameworks": [fw for fw in MS.FRAMEWORKS if k in tpl[fw]],
             "raw_names": sorted({r for r in raw_names if MS.early_name(r) == k})}
        for fw in MS.FRAMEWORKS:
            sub = GA.loc[fw_of.loc[GA.index] == fw, k]
            e[f"pos_{fw}"] = int(np.nansum(sub)) if k in tpl[fw] else None
            e[f"n_{fw}"] = int(sub.notna().sum())
        e["pos_pooled"] = int(np.nansum(GA[k]))
        e["n_pooled"] = int(GA[k].notna().sum())
        early_meta.append(e)
    final = MS.final_modes()

    # ---- leakage ----
    leak = leakage_check(items, by_item, traces, raw_names, final)

    # ---- condensation statistics ----
    cond = {}
    for fw in MS.FRAMEWORKS:
        s = items[items.framework == fw]
        cond[fw] = {"n": int(len(s)),
                    "share_hit_truncate": float(s.hit_truncate.mean()),
                    "share_hit_cap": float(s.hit_cap.mean()),
                    "share_task_truncated": float(s.task_truncated.mean()),
                    "median_raw_trajectory_chars": float(s.chars_raw_trajectory.median()),
                    "median_tokens_precap": float(s.tokens_precap.median()),
                    "median_tokens_trajectory": float(s.tokens_final.median()),
                    "median_tokens_item": float(s.tokens_item.median()),
                    "max_tokens_item": int(s.tokens_item.max()),
                    "median_messages": float(s.n_messages.median()),
                    "mean_truncated_blocks": float(s.n_truncated_blocks.mean()),
                    "n_items_masked_framework_name": int((s.n_masked_framework > 0).sum()),
                    "n_items_masked_instance_id": int((s.n_masked_id > 0).sum())}

    # ---- data card ----
    man = json.loads((P.MAST / "MANIFEST.json").read_text())
    card = {
        "sources": man["sources"],
        "counts": {fw: {"traces": int((idx.framework == fw).sum()),
                        "annotated": int((idx.human & (idx.framework == fw)).sum()),
                        "outcomes": idx[idx.framework == fw].outcome.value_counts().to_dict(),
                        "retained": int((idx.retained & (idx.framework == fw)).sum()),
                        "retained_annotated": int((idx.retained & idx.human
                                                   & (idx.framework == fw)).sum())}
                   for fw in MS.FRAMEWORKS},
        "n_items": int(len(items)), "n_excluded": len(excl),
        "early_forms": {fw: len(v) for fw, v in tpl.items()},
        "early_missing_key_rule": "a key absent from an annotated file counts as 'no' "
                                  "(affects 'Blurring role' in HyperAgent: present in 4/30 "
                                  "files, all 'yes')",
        "condensation": cond, "leakage_verdict": leak["verdict"],
    }

    for d in (P.ALL.items, P.LABELS):
        d.mkdir(parents=True, exist_ok=True)
    idx.to_parquet(P.ALL.items / "trace_index.parquet", index=False)
    items.sort_values("item_id").to_parquet(P.ALL.items / "items.parquet", index=False)
    pd.DataFrame(excl).to_csv(P.ALL.items / "exclusions.csv", index=False)
    (P.ALL.items / "condensation.json").write_text(json.dumps(cond, indent=2))
    (P.ALL.items / "leakage.json").write_text(json.dumps(leak, indent=2))
    (P.ALL.items / "data_card.json").write_text(json.dumps(card, indent=2, default=str))
    GA.to_parquet(P.LABELS / "early_human.parquet")
    (P.LABELS / "early_categories.json").write_text(json.dumps(
        {"templates": tpl, "categories": early_meta}, indent=2))
    (P.LABELS / "final_modes.json").write_text(json.dumps(final, indent=2))

    print(f"[items] {len(items)} items ({cond['AG2']['n']} AG2, {cond['HyperAgent']['n']} "
          f"HyperAgent); {len(excl)} excluded")
    for fw in MS.FRAMEWORKS:
        print(f"  {fw}: {json.dumps(cond[fw])}")
    print(f"[labels] early taxonomy: {GA.shape[0]} annotated traces x {GA.shape[1]} categories")
    print(f"[leakage] {leak['n_hits']} term hits, {leak['n_hits_not_in_agent_text']} not traced "
          f"to agent text; {leak['n_note_fragments_found']}/{leak['n_note_fragments_checked']} "
          f"note fragments found; {leak['n_filename_markers']} file-name markers -> "
          f"{leak['verdict']}; framework-name residue {leak['framework_name_residue']}")
    if leak["framework_name_residue"]:
        raise SystemExit("[items] framework names survived the masking")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

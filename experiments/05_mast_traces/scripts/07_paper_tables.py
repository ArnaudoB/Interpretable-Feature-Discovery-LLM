"""Step 7: every MAST table and number of the paper, recomputed from the outputs of steps 01-06.

    python scripts/07_paper_tables.py

Reads the trace index, items and researchers' labels of step 01, the discovery reports of steps
03 and 05, the taxonomy outputs of steps 05 and 06, and the authors' match assessments in
``annotations/`` (``category_matches.csv``: each researcher category's closest discovered
feature; ``final_mode_matches.csv``: each final MAST mode's early categories and discovered
features). The flag counts in the annotation files are checked against the labels, and every
feature they name against the taxonomy of step 05.

Definitions:

* a category's **flags** are the annotated traces on which it was ticked; a final mode's flags
  are the sum of the flags of its early categories;
* the **condensation** statistics are over the 216 HyperAgent items (``items.parquet``): messages
  cut (``n_truncated_blocks``) out of all messages (``n_messages``); traces past the token cap
  (``hit_cap``), their median length before the cap (``tokens_precap``) and the median share of
  it removed (``1 - tokens_final / tokens_precap``);
* **costs** are on the paper's basis (``core.judging.stages.record_usd``: the rates of
  ``core.judging.pricing`` at Batch-API prices): the comparisons from the discovery collect
  reports, the taxonomy and placement calls from the token usage of their cached responses.

Writes results/tables/{tab_mast_categories, tab_mast_features_annotated, tab_mast_features_all,
tab_mast_match, tab_mast_comparison}.tex and results/paper_numbers.json (schema: ``core.ledger``).
"""

from __future__ import annotations

import json

import pandas as pd

import _mast_paths as P
from core.judging.stages import record_usd
from core.ledger import Ledger

SEC = "Sec. sec:mast"
DATA = "App. app:mast-dataset"
METHODS = "App. app:mast-methods"
FEATS = "App. app:mast-features"
MARK = {"direct": r"\cmark", "partial": r"\cmark$^{*}$", "none": r"\xmark"}
WORDS = dict(enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                       "thirteen fourteen fifteen sixteen".split()))
NO_MODE = "Discovered by our method, with no MAST failure mode"
OMITTED = "Omitted from the table"


def esc(s: str) -> str:
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def split(s: str) -> list[str]:
    return [x.strip() for x in s.split(";") if x.strip()]


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def load_annotations():
    def read(name):
        return pd.read_csv(P.ANNOTATIONS / name, comment="#", dtype=str, keep_default_na=False)

    cm = read("category_matches.csv")
    cm["flags"] = cm["flags"].astype(int)
    fm = read("final_mode_matches.csv")
    return cm, fm


def write_table(name: str, lines: list[str]) -> None:
    P.TABLES.mkdir(parents=True, exist_ok=True)
    (P.TABLES / name).write_text("\n".join(lines) + "\n")


def features_block(df: pd.DataFrame) -> list[str]:
    """Rows ``Feature & Definition``: named features, then "Other", then single dimensions."""
    out = []
    for i, r in df.reset_index(drop=True).iterrows():
        if r.kind != "taxonomy" and (i == 0 or df.kind.iloc[i - 1] != r.kind):
            out.append(r"\midrule")
        out.append(f"{esc(cap(r.feature))} & {esc(r.definition)} \\\\")
    return out


def main() -> int:
    cfg = P.cfg()
    L = Ledger("05_mast_traces")
    idx = pd.read_parquet(P.ALL.items / "trace_index.parquet")
    items = pd.read_parquet(P.ALL.items / "items.parquet")
    leak = json.loads((P.ALL.items / "leakage.json").read_text())
    GA = pd.read_parquet(P.LABELS / "early_human.parquet")
    early = json.loads((P.LABELS / "early_categories.json").read_text())
    final = json.loads((P.LABELS / "final_modes.json").read_text())
    cm, fm = load_annotations()
    ret = idx[idx.retained]
    fw_of = ret.set_index("item_id")["framework"]

    # ---------------------------------------------------------------- data
    n_ret = ret.framework.value_counts()
    L.record("data.retained", f"{SEC}; {DATA}", "failed executions kept: AG2, HyperAgent, total",
             {"AG2": int(n_ret["AG2"]), "HyperAgent": int(n_ret["HyperAgent"]),
              "total": int(len(ret))})
    ha = ret[ret.framework == "HyperAgent"].outcome.value_counts()
    L.record("data.hyperagent_outcomes", DATA,
             "retained HyperAgent traces: patch produced but failed the tests, no patch",
             {"patch_failed": int(ha["patch_unresolved"]), "no_patch": int(ha["no_generation"])})
    ex = idx[~idx.retained].outcome.value_counts()
    L.record("data.excluded", DATA,
             "excluded: AG2 traces with the correct answer, HyperAgent traces without a SWE-bench "
             "evaluation log", {"AG2_correct": int(ex["correct"]),
                                "HyperAgent_no_eval_log": int(ex["no_logs"])})
    ag = ret[ret.framework == "AG2"]
    L.record("data.ag2_unsolvable_or_ambiguous", DATA,
             "retained AG2 traces whose problem was perturbed to be unsolvable or ambiguous "
             "(perturbation_type 'critical thinking')",
             int((ag.perturbation_type == "critical thinking").sum()))
    n_ann = fw_of.loc[GA.index].value_counts()
    L.record("data.annotated", f"{SEC}; {DATA}", "annotated traces among the retained ones",
             {"AG2": int(n_ann["AG2"]), "HyperAgent": int(n_ann["HyperAgent"]),
              "total": int(len(GA))})
    tot = GA.sum()
    flagged = [c for c in GA.columns if tot[c] > 0]
    L.record("data.categories", f"{SEC}; {DATA}; Table tab:reb-mast-categories",
             "early-taxonomy categories flagged at least once, never flagged; total flags",
             {"flagged": len(flagged), "never_flagged": int(len(GA.columns) - len(flagged)),
              "flags": int(tot.sum())})

    # ---------------------------------------------------------------- items
    hai = items[items.framework == "HyperAgent"]
    agi = items[items.framework == "AG2"]
    ic = cfg["items"]
    L.record("items.task_cut", DATA, "task statements cut after 600 words, HyperAgent and AG2",
             {"max_words": int(ic["task_max_words"]),
              "HyperAgent": int(hai.task_truncated.sum()), "AG2": int(agi.task_truncated.sum())})
    L.record("items.message_cut", DATA,
             "messages longer than 4,000 characters cut to the first 2,400 and last 800: messages "
             "cut, of all HyperAgent messages, in how many of the HyperAgent traces",
             {"max_chars": int(ic["block_max_chars"]), "head": int(ic["block_head"]),
              "tail": int(ic["block_tail"]), "messages_cut": int(hai.n_truncated_blocks.sum()),
              "messages": int(hai.n_messages.sum()), "traces": int(hai.hit_truncate.sum()),
              "of_traces": int(len(hai))})
    capped = hai[hai.hit_cap]
    lost = 1 - capped.tokens_final / capped.tokens_precap
    L.record("items.token_cap", DATA,
             "traces past the 24,000-token cap (first and last 10,800 kept), of the HyperAgent "
             "traces; their median length before the cap and median share removed",
             {"cap": int(ic["cap_tokens"]), "keep_each_end": int(ic["cap_keep"] * ic["cap_tokens"]),
              "traces": int(len(capped)), "of_traces": int(len(hai)),
              "median_tokens_before": float(capped.tokens_precap.median()),
              "median_share_removed": round(float(lost.median()), 2)})
    L.record("items.ag2", DATA, "AG2 items: maximum length in tokens; messages cut, traces "
             "capped, tasks cut", {"max_tokens": int(agi.tokens_item.max()),
                                   "messages_cut": int(agi.n_truncated_blocks.sum()),
                                   "capped": int(agi.hit_cap.sum()),
                                   "tasks_cut": int(agi.task_truncated.sum())})
    L.record("items.hyperagent_median_tokens", DATA, "median length of a HyperAgent item, tokens",
             float(hai.tokens_item.median()))
    L.record("items.leakage", DATA,
             "label terms in items not traced to the agents' own text; annotator-note fragments "
             "and file names or instance ids found in items",
             {"terms_not_in_agent_text": leak["n_hits_not_in_agent_text"],
              "note_fragments": leak["n_note_fragments_found"],
              "file_name_markers": leak["n_filename_markers"]})

    # ---------------------------------------------------------------- design and costs
    rep_a = json.loads((P.ANNOTATED.discovery / "collect_report.json").read_text())
    rep_all = json.loads((P.ALL.discovery / "collect_report.json").read_text())
    L.record("design.comparisons", f"{SEC}; {METHODS}",
             "comparisons judged and parsed: 54 annotated traces, all 249 (degree 40)",
             {"degree": int(cfg["graph"]["degree"]), "annotated": rep_a["n_parsed"],
              "all": rep_all["n_parsed"]})
    model = cfg["taxonomy"]["reasoning_model"]

    def usd(path):
        u = json.loads(path.read_text())["usage"]
        return record_usd({"model": model, "usage": u, "source": "realtime"})[1]

    tx_a = usd(P.ANNOTATED.taxonomy / "taxonomy.json")
    tx_all = usd(P.ALL.taxonomy / "taxonomy.json") + usd(P.ALL.taxonomy / "placement.json")
    L.record("cost.annotated", f"{SEC}; {METHODS}",
             "USD, paper basis (Batch API): the 54-trace run, its comparisons, its taxonomy",
             {"total": round(rep_a["usd_paper"] + tx_a, 2),
              "comparisons": round(rep_a["usd_paper"], 2), "taxonomy": round(tx_a, 2)})
    L.record("cost.all", f"{SEC}; {METHODS}",
             "USD, paper basis (Batch API): the 249-trace run, its comparisons, its taxonomy and "
             "placement calls", {"total": round(rep_all["usd_paper"] + tx_all, 2),
                                 "comparisons": round(rep_all["usd_paper"], 2),
                                 "taxonomy_and_placement": round(tx_all, 2)})

    # ---------------------------------------------------------------- features
    fa = pd.read_csv(P.ANNOTATED.taxonomy / "features.csv", keep_default_na=False)
    fall = pd.read_csv(P.ALL.taxonomy / "features.csv", keep_default_na=False)
    named_a = fa.loc[fa.kind == "taxonomy", "feature"].tolist()
    L.record("features.annotated", f"{FEATS}; Table tab:reb-mast-features-annotated",
             "features on the 54 annotated traces: named features (most cited first), catch-all, "
             "single dimensions left unplaced, total",
             {"min_cite": int(cfg["taxonomy"]["min_cite"]), "named": named_a,
              "n_named": len(named_a), "other": int((fa.kind == "catch-all").sum()),
              "single_dimensions": fa.loc[fa.kind == "unplaced single dimension",
                                          "feature"].tolist(),
              "total": int(len(fa))})
    chk = json.loads((P.ALL.taxonomy / "checks.json").read_text())
    chp = json.loads((P.ALL.taxonomy / "checks_placed.json").read_text())
    named_all = fall.loc[fall.kind == "taxonomy", "feature"].tolist()
    L.record("features.all", f"{FEATS}; Table tab:reb-mast-features-all",
             "features on all 249 traces: dimensions cited at least twice, left unplaced by the "
             "taxonomy call, placed by the second call (new groups), named features, catch-all",
             {"dimensions": chk["n_dimensions"], "unplaced": chk["n_unplaced"],
              "placed": chp["n_assigned"], "left_unplaced": chp["n_left_unplaced"],
              "new_groups": chp["n_new_criteria"], "named": named_all, "n_named": len(named_all),
              "other": int((fall.kind == "catch-all").sum()),
              "single_dimensions": int((fall.kind == "unplaced single dimension").sum())})

    # ---------------------------------------------------------------- checks of the annotations
    by_name = {c.rstrip("."): c for c in GA.columns}
    flags = {c.rstrip("."): int(tot[c]) for c in flagged}
    assert sorted(cm.category) == sorted(flags), "category_matches.csv lists other categories"
    bad = {r.category: (r.flags, flags[r.category]) for r in cm.itertuples()
           if r.flags != flags[r.category]}
    assert not bad, f"flags in category_matches.csv differ from the labels: {bad}"
    known = set(named_a)
    used = set(cm.closest_feature) - {""} | {f for s in fm.features for f in split(s)}
    assert used <= known, f"unknown features in annotations/: {used - known}"
    modes = fm[fm.code != ""]
    assert [(m["code"], m["name"]) for m in final] == list(zip(modes.code, modes["mode"])), \
        "final_mode_matches.csv modes differ from definitions.txt"
    early_cats = [c for s in fm.early_categories for c in split(s)]
    assert sorted(early_cats) == sorted(flags), "each flagged category must appear once"

    # ---------------------------------------------------------------- tab:mast-match numbers
    m = cm.match.value_counts()
    L.record("match.categories", f"{SEC}; Table tab:mast-match",
             "researcher categories: with a direct / partial / no counterpart; flags they carry",
             {"categories": int(len(cm)), "direct": int(m.get("direct", 0)),
              "partial": int(m.get("partial", 0)), "none": int(m.get("none", 0)),
              "flags": int(cm["flags"].sum()),
              "flags_matched": int(cm.loc[cm.match != "none", "flags"].sum()),
              "flags_direct": int(cm.loc[cm.match == "direct", "flags"].sum()),
              "flags_missed": int(cm.loc[cm.match == "none", "flags"].sum())})

    def mode_flags(s: str) -> int:
        return int(sum(flags[c] for c in split(s)))

    # traces on which at least one of a mode's categories was ticked (equals the sum when the
    # categories of a mode never co-occur on one trace)
    def mode_traces(s: str) -> int:
        cols = [by_name[c] for c in split(s)]
        return int(GA[cols].fillna(0).max(axis=1).sum()) if cols else 0

    fm["flags"] = fm.early_categories.map(mode_flags)
    assert all(mode_flags(r.early_categories) == mode_traces(r.early_categories)
               for r in modes.itertuples())
    modes = fm[fm.code != ""]
    mm = modes.match.value_counts()
    rec = modes[modes.match != "none"]
    L.record("match.final_modes", f"{SEC}; {FEATS}; Table tab:mast-comparison",
             "final MAST modes: with a counterpart (direct / partial), missed; flags mapped to a "
             "mode, to the recovered modes, to the missed modes",
             {"modes": int(len(modes)), "with_counterpart": int(len(rec)),
              "direct": int(mm.get("direct", 0)), "partial": int(mm.get("partial", 0)),
              "missed": int(mm.get("none", 0)), "flags_to_a_mode": int(modes["flags"].sum()),
              "flags_recovered": int(rec["flags"].sum()),
              "flags_missed": int(modes.loc[modes.match == "none", "flags"].sum())})
    nm = fm[fm.group == NO_MODE].set_index("mode")
    L.record("match.dropped_categories", FEATS,
             "flags on early categories dropped from the final taxonomy: total; Grounding "
             "(Invented content + Proceed with incorrect assumptions); Problem understanding "
             "(Fail to detect ambiguities/contradictions)",
             {"flags": int(nm["flags"].sum()), "grounding": int(nm.loc["Grounding", "flags"]),
              "invented_content": flags["Invented content"],
              "proceed_with_incorrect_assumptions": flags["Proceed with incorrect assumptions"],
              "problem_understanding": int(nm.loc["Problem understanding", "flags"])})

    # ---------------------------------------------------------------- tab:reb-mast-categories
    forms = {c["category"]: c for c in early["categories"]}
    order = {c: i for i, c in enumerate(cm.category)}
    rows = sorted(flagged, key=lambda c: (-int(tot[c]), order[c.rstrip(".")]))
    n_a, n_h = int(n_ann["AG2"]), int(n_ann["HyperAgent"])
    width = max(len(c.rstrip(".")) for c in rows) + 1
    T = [r"\begin{table}[!htbp]", r"\centering", r"\small", r"\begin{tabular}{@{}l r r r@{}}",
         r"\toprule", r"Category & AG2 & HyperAgent & Total \\",
         rf" & ($n={n_a}$) & ($n={n_h}$) & \\", r"\midrule"]
    for c in rows:
        e = forms[c]
        a = "--" if e["pos_AG2"] is None else f"{e['pos_AG2']:2d}"
        h = "--" if e["pos_HyperAgent"] is None else f"{e['pos_HyperAgent']:2d}"
        T.append(f"{esc(c.rstrip('.')):<{width}} & {a:<2} & {h:<3} & {int(tot[c]):2d} \\\\")
    n_never = len(GA.columns) - len(flagged)
    T += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Failure categories that the MAST researchers flagged on the traces we "
          r"analysed. Each entry counts the annotated traces on which the category was ticked. "
          rf"The traces are {n_a} AG2 traces (\textsc{{GPT-4o}} on GSM maths word problems) and "
          rf"{n_h} HyperAgent traces (SWE-bench Lite): the annotated subset of our {len(ret)} "
          r"failed executions. The categories are the researchers' early-taxonomy labels as "
          r"released, which come without definitions. ``--'' marks a category absent from that "
          rf"system's annotation form. {cap(WORDS[n_never])} further categories on the forms were "
          r"never flagged on these traces.}", r"\label{tab:reb-mast-categories}", r"\end{table}"]
    write_table("tab_mast_categories.tex", T)

    # ---------------------------------------------------------------- feature tables
    n_single = int((fa.kind == "unplaced single dimension").sum())
    T = [r"\begin{table}[!htbp]", r"\centering", r"\footnotesize",
         r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.25\linewidth} X@{}}",
         r"\toprule", r"Feature & Definition \\", r"\midrule", *features_block(fa),
         r"\bottomrule", r"\end{tabularx}",
         rf"\caption{{Features found by our pipeline on the {len(GA)} MAST traces annotated by "
         rf"the researchers ({n_a} AG2, {n_h} HyperAgent; {rep_a['n_parsed']:,} pairwise "
         r"comparisons; taxonomy over the dimensions cited at least twice). "
         rf"All {len(fa)} features of the taxonomy are listed with the definitions it gave, most "
         r"cited first. ``Other'' is the taxonomy's catch-all. "
         rf"The last {WORDS[n_single]} are single dimensions the taxonomy left unplaced, shown "
         r"with the judge's own description.}", r"\label{tab:reb-mast-features-annotated}",
         r"\end{table}"]
    write_table("tab_mast_features_annotated.tex", T)
    placed_all = ("all of them" if chp["n_assigned"] == chp["n_unplaced_in"]
                  else f"{chp['n_assigned']} of them")
    T = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
         r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.25\linewidth} X@{}}",
         r"\toprule", r"Feature & Definition \\", r"\midrule", *features_block(fall),
         r"\bottomrule", r"\end{tabularx}",
         rf"\caption{{Features found by our pipeline on all {len(ret)} failed MAST traces "
         rf"({rep_all['n_parsed']:,} pairwise",
         r"comparisons) when the taxonomy groups every dimension cited at least twice, listed "
         r"with the",
         r"definitions the taxonomy gave, most cited first. No reliability gate is applied. "
         r"``Other'' is",
         rf"the taxonomy's catch-all. The taxonomy call left {chk['n_unplaced']} of the "
         rf"{chk['n_dimensions']:,} dimensions unplaced; a second call assigned {placed_all} to "
         r"these groups.}", r"\label{tab:reb-mast-features-all}", r"\end{table}"]
    write_table("tab_mast_features_all.tex", T)

    # ---------------------------------------------------------------- tab:mast-match
    hit = cm[cm.match != "none"]
    miss = cm[cm.match == "none"]
    width = max(len(x) for x in hit.table_label) + 1
    fw_ = max(len(x) for x in hit.closest_feature) + 1
    linked = set(cm.closest_feature) | {f for r in modes.itertuples() if split(r.early_categories)
                                        for f in split(r.features)} \
        | {f for s in fm.loc[fm.group == OMITTED, "features"] for f in split(s)}
    beyond = [f for f in named_a if f not in linked]
    miss_txt = ", ".join(f"{esc(r.table_label)} ({r.flags}{' flags' if i == 0 else ''})"
                         for i, r in enumerate(miss.itertuples()))
    T = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabularx}{\linewidth}{@{}X r l c@{}}", r"\toprule",
         r"Researchers' category & Flags & Closest discovered feature (54 traces) & Match \\",
         r"\midrule"]
    for r in hit.itertuples():
        T.append(f"{esc(r.table_label):<{width}} & {r.flags:2d} & {esc(r.closest_feature):<{fw_}}"
                 f" & {MARK[r.match]} \\\\")
    T += [r"\midrule",
          r"\multicolumn{4}{@{}p{\linewidth}@{}}{\xmark: " + miss_txt + r".} \\",
          r"\multicolumn{4}{@{}p{\linewidth}@{}}{\emph{Our features with no MAST category:} "
          + ", ".join(esc(f) for f in beyond) + r".} \\",
          r"\bottomrule", r"\end{tabularx}",
          r"\caption{MAST researchers' failure categories on the 54 annotated traces, and the "
          r"closest features our method discovers on the same traces without labels (taxonomy "
          r"features only, not unplaced single dimensions). \cmark: same failure; "
          r"\cmark$^{*}$: partial (our feature is broader, including when it is the closest for "
          r"several categories, or does not blame a specific agent); \xmark: none. Flags: traces "
          r"on which the category was ticked. Matches assessed by the authors.}",
          r"\label{tab:mast-match}", r"\end{table}"]
    write_table("tab_mast_match.tex", T)
    L.record("match.features_without_category", "Table tab:mast-match",
             "named features on the 54 traces linked to no researcher category (directly or "
             "through a final mode), the outcome feature excluded", beyond)

    # ---------------------------------------------------------------- tab:mast-comparison
    width = max(len(f"{r.code} {r.mode}") for r in modes.itertuples())
    T = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.27\linewidth} r "
         r">{\raggedright\arraybackslash}X c@{}}", r"\toprule",
         r"MAST failure mode & Flags & Our discovered feature(s), 54 traces & Match \\"]
    for g, sub in fm[fm.group != OMITTED].groupby("group", sort=False):
        T.append(r"\midrule")
        if g == NO_MODE:
            T.append(r"\multicolumn{4}{@{}l}{\textbf{" + esc(g) + r"}} \\")
            for r in sub.itertuples():
                fl = str(r.flags) if split(r.early_categories) else "--"
                T.append(rf"\textbf{{{esc(r.mode)}}} & {fl} & "
                         rf"\textbf{{{esc('; '.join(split(r.features)))}}} & \\")
        else:
            T.append(r"\multicolumn{4}{@{}l}{\emph{" + esc(g) + r"}} \\")
            for r in sub.itertuples():
                feats = "; ".join(split(r.features)) or "---"
                T.append(f"{esc(r.code + ' ' + r.mode):<{width}} & {r.flags:2d} & "
                         f"{esc(feats)} & {MARK[r.match]} \\\\")
    omitted = "; ".join(f for s in fm.loc[fm.group == OMITTED, "features"] for f in split(s))
    dropped = fm[(fm.group == NO_MODE) & (fm.early_categories != "")]
    drop_txt = ", and ".join(
        " and ".join(rf"\emph{{{esc(c)}}}" for c in split(r.early_categories)) + f" ({r.mode})"
        for r in dropped.itertuples())
    T += [r"\bottomrule", r"\end{tabularx}",
          r"\caption{Correspondence between the 14 failure modes of the final MAST taxonomy "
          r"(Table~\ref{tab:mast-taxonomy}) and the features our method discovers, without "
          r"labels, on the 54 annotated traces (Table~\ref{tab:reb-mast-features-annotated}). "
          r"Only features of the taxonomy are listed, not the single dimensions it left unplaced.",
          r"\emph{Flags}: number of annotated traces on which the researchers ticked an "
          r"early-taxonomy category corresponding to the mode. We map each early category to its "
          r"final mode (e.g.\ \emph{Trajectory restart} to 2.1, \emph{Evaluator agent fails to be "
          r"critical} to 3.2).",
          r"In the bottom block, flags count early categories that were dropped from the final "
          rf"taxonomy: {drop_txt}.",
          r"\cmark: our feature describes the same failure. \cmark$^{*}$: partial counterpart, our "
          r"feature being broader (including when it is the closest feature for several modes) or "
          r"not attributing the failure to a specific agent. \xmark: no counterpart. Matches are "
          r"assessed by the authors.",
          rf"\emph{{{esc(omitted)}}}, which records the outcome rather than a reason for failure, "
          r"is omitted.}", r"\label{tab:mast-comparison}", r"\end{table}"]
    write_table("tab_mast_comparison.tex", T)

    L.write(P.RES / "paper_numbers.json")
    print(f"[tables] 5 tables -> {P.TABLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

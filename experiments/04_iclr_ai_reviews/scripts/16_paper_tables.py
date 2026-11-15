"""Step 16: the paper's ICLR tables, the cost ledger and every number the ICLR sections quote.

    python scripts/16_paper_tables.py

Offline; reads the outputs of steps 01-14e. Writes

* ``results/tables/tab_iclr_main.tex`` (Table ``tab:iclr-main``), ``tab_iclr_transfer_paired.tex``,
  ``tab_iclr_transfer_single.tex`` and ``tab_iclr_transfer_matched.tex``
  (``tab:iclr-transfer-{paired,single,matched}``): the ``tabular`` bodies;
* ``results/cost_ledger.json``: spend at list prices (Batch at half price) by part, with the
  per-cell breakdown (``_judge.cost_parts``);
* ``results/paper_numbers.json`` (schema: ``core.ledger``): the numbers quoted in Sec.
  ``sec:iclr`` and App. ``app:experiment-details-iclr``.

Paired columns: held-out accuracy of D (step 14b ``transfer``) and D minus each other set, in
points, with ``*`` when the Holm-adjusted exact McNemar test within the version is below 0.05,
and 95% intervals from 4,000 resamples of the held-out pairs. Single-review columns: AUC of D
(step 14b ``single``) and D minus each other set in AUC points, with 95% intervals from 2,000
resamples of the held-out papers (step 14d). Size-matched columns: step 14e.
"""

from __future__ import annotations

import math

import pandas as pd

import _config as C
import _judge as J
from core.ledger import Ledger

SEC = "Sec. sec:iclr"
MAIN = "Table tab:iclr-main"
DATA = "App. app:iclr-dataset"
METH = "App. app:methods-iclr"
ADD = "App. app:iclr-additional-results"
TP = "Table tab:iclr-transfer-paired"
TS = "Table tab:iclr-transfer-single"
TM = "Table tab:iclr-transfer-matched"

VERS = C.VERSIONS
OTHERS = ["L+J", "P+J", "H+J"]
SHORT = {"L+J": "L", "P+J": "P", "H+J": "H"}
ROW = {"gpt_g1": r"\textsc{GPT}, original", "gpt_voice": r"\textsc{GPT}, voice",
       "haiku_g1": "Haiku, original", "haiku_voice": "Haiku, voice"}
AN = C.STYLES / "analysis"


def f1(x: float) -> str:
    s = f"{x:.1f}"
    return "0.0" if s == "-0.0" else s


def s1(x: float) -> str:
    s = f"{x:+.1f}"
    return "+0.0" if s == "-0.0" else s


def r1(x: float) -> float:
    return float(f1(x))


def inputs() -> dict:
    T = pd.read_csv(AN / "transfer.csv")
    TT = pd.read_csv(AN / "tests_transfer.csv")
    SG = pd.read_csv(AN / "single.csv")
    SDf = pd.read_csv(AN / "single_differences.csv")
    paired, single = {}, {}
    for v in VERS:
        acc = T[(T.condition == v) & (T.arm == "D+J")].acc.iloc[0]
        paired[v] = {"D": 100 * acc}
        aucD = SG[(SG.condition == v) & (SG.arm == "D+J")].auc.iloc[0]
        single[v] = {"D": 100 * aucD}
        for b in OTHERS:
            t = TT[(TT.condition == v) & (TT.A == "D+J") & (TT.B == b) & TT.in_family].iloc[0]
            paired[v][b] = {"diff": t.diff_pp, "lo": t.ci_lo_pp, "hi": t.ci_hi_pp, "p_holm": t.p_holm,
                            "star": bool(t.p_holm < 0.05)}
            aucB = SG[(SG.condition == v) & (SG.arm == b)].auc.iloc[0]
            d = SDf[(SDf.regime == "orig") & (SDf.test == v) & (SDf.vs == b)].iloc[0]
            # 14d's orig models are 14b's single-review models: the point values must agree
            assert abs(d.auc_D - aucD) < 1e-12 and abs(d.auc_B - aucB) < 1e-12, (v, b)
            single[v][b] = {"diff": 100 * (aucD - aucB), "lo": 100 * d.lo, "hi": 100 * d.hi}
    return {"paired": paired, "single": single, "tests": TT, "transfer": T, "single_all": SG,
            "single_diff": SDf, "matched_paired": pd.read_csv(AN / "matched_paired.csv").set_index("test"),
            "matched_single": pd.read_csv(AN / "matched_single.csv").set_index("test"),
            "length": pd.read_csv(AN / "length.csv")}


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def tab_main(X) -> str:
    def pcell(d):
        return f"${s1(d['diff'])}{'^{*}' if d['star'] else ''}$"

    lines = [r"\begin{tabular}{@{}l cccc cccc@{}}", r"\toprule",
             r"& \multicolumn{4}{c}{Paired accuracy (\%)} & \multicolumn{4}{c}{Single-review AUC ($\times 100$)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
             r"Test reviews & D & D$-$L & D$-$P & D$-$H & D & D$-$L & D$-$P & D$-$H \\", r"\midrule"]
    for v in VERS:
        p, s = X["paired"][v], X["single"][v]
        name = ROW[v] + (" (training)" if v == "gpt_g1" else "")
        cells = [f"${f1(p['D'])}$"] + [pcell(p[b]) for b in OTHERS] + [f"${f1(s['D'])}$"] + [
            f"${s1(s[b]['diff'])}$" for b in OTHERS]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _with_ci(d, star=False) -> str:
    mark = "^{*}" if star and d.get("star") else ""
    return f"${s1(d['diff'])}{mark}$ " + r"\scriptsize{$[" + f"{f1(d['lo'])},\\ {f1(d['hi'])}" + r"]$}"


def _head(unit: str, n: dict) -> list[str]:
    return [r"\begin{tabular}{@{}l c c c c@{}}", r"\toprule",
            rf"& & \multicolumn{{3}}{{c}}{{D minus each other feature set ({unit})}} \\", r"\cmidrule(l){3-5}",
            rf"Test reviews & D & L (${n['L+J']}$ features) & P (${n['P+J']}$ features) & H (${n['H+J']}$ features) \\",
            r"\midrule"]


def tab_paired(X, n) -> str:
    lines = _head("points", n)
    for v in VERS:
        p = X["paired"][v]
        lines.append(f"{ROW[v]} & ${f1(p['D'])}\\%$ & " + " & ".join(_with_ci(p[b], star=True) for b in OTHERS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def tab_single(X, n) -> str:
    lines = _head("AUC points", n)
    for v in VERS:
        s = X["single"][v]
        lines.append(f"{ROW[v]} & ${s['D'] / 100:.3f}$ & " + " & ".join(_with_ci(s[b]) for b in OTHERS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def tab_matched(X, n) -> str:
    M = X["matched_paired"]
    lines = [r"\begin{tabular}{@{}l c@{}}", r"\toprule",
             rf"Test reviews & D (${n['L+J']}$ features) $-$ L (${n['L+J']}$) \\", r"\midrule"]
    for v in VERS:
        r = M.loc[v]
        lines.append(f"{ROW[v]} & " + _with_ci({"diff": 100 * r["diff"], "lo": 100 * r.lo, "hi": 100 * r.hi}) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
def n_features(fs: str) -> int:
    return int(C.read_json(C.FEATURES / f"{fs}.json")["n_features"])


def ledger(X, costs) -> Ledger:
    L = Ledger("04_iclr_ai_reviews")
    P = pd.read_parquet(C.ITEMS / "papers.parquet")
    kept = P[P.excluded.isna()]
    counts = C.read_json(C.SPLITS / "counts.json")
    nf = {"D": n_features("D"), "L": n_features("L"), "P": n_features("P"), "H": n_features("H")}
    disc = C.read_json(C.DISC / "collect_report.json")
    tax = C.read_json(C.TAXO / "checks.json")
    fit = C.read_json(C.FIT / "fit_summary.json")
    graph = C.read_json(C.SPLITS / "build_report.json")
    pdraws = C.read_json(C.FEATURES / "P_draws.json")["summary"]
    lloom = C.read_json(C.LLOOM / "concepts.json")
    hyp = C.read_json(C.HSAE / "hypotheses.json")
    val = C.read_json(C.VALID / "summary.json")
    qual = C.read_json(C.QUALITY / "quality_report.json")
    gen = C.read_json(C.GEN / "collect_report.json")
    n_new = {c: len(pd.read_parquet(C.STYLES / f"{c}_reviews.parquet")) for c in VERS[1:]}
    n_reviews = int(len(pd.read_parquet(C.ITEMS / "reviews.parquet")) + sum(n_new.values()))
    paired, single = X["paired"], X["single"]

    # ---- Sec. sec:iclr ------------------------------------------------------- #
    L.record("data.papers", f"{SEC}; {DATA}", "papers (one human and one AI review each)", int(len(kept)))
    L.record("features.sizes", f"{SEC}; {MAIN}", "features in D, P, L, H", nf)
    L.record("discovery.reviews", SEC, "discovery reviews and papers", {"reviews": int(graph["n_items"]),
                                                                        "papers": int(counts["discovery_papers"])})
    L.record("split.heldout_papers", SEC, "held-out papers", int(counts["papers"]["heldout"]))
    nontrain = [r1(paired[v]["D"]) for v in VERS[1:]]
    L.record("transfer.D_range", SEC, "D's paired accuracy (%) when the generator or the prompt changes: min, max",
             [min(nontrain), max(nontrain)])
    L.record("H.topical", f"{SEC}; {METH}", "H hypotheses that name the paper's topic (annotations/H_topics.csv), of all",
             h_topics(nf["H"]))
    L.record("P.vs_D_paired_voice", SEC, "P ahead of D, paired, voice prompt (GPT, Haiku), points",
             [r1(-paired[v]["P+J"]["diff"]) for v in ("gpt_voice", "haiku_voice")])
    pa = [-single[v]["P+J"]["diff"] for v in VERS]
    L.record("P.vs_D_single_range", f"{SEC}; {ADD}", "P ahead of D in single-review AUC on every version: min, max (AUC points)",
             {"all_versions_ahead": all(x > 0 for x in pa), "min": r1(min(pa)), "max": r1(max(pa))})
    L.record("L.concepts", f"{SEC}; {METH}", "LLooM: maximum concepts allowed, concepts returned",
             {"allowed": int(lloom["selection"]["max_concepts"]), "returned": int(lloom["selection"]["n_generated"])})
    L.record("scoring.reviews", f"{SEC}; {METH}", "reviews scored by Jev (human + four AI versions)", n_reviews)
    L.record("cost.D_training", f"{SEC}; {METH}", "Jev scoring of D on the training version (USD)",
             round(costs["main"]["sources"]["cell jev_D"], 2))
    L.record("scale.full_discovery", SEC, "comparisons for discovery on every review at the same degree (n x 40 / 2)",
             n_reviews * int(graph["degree"]) // 2)

    # ---- Table tab:iclr-main --------------------------------------------------- #
    for v in VERS:
        L.record(f"main.{v}", MAIN, f"{v}: paired D accuracy (%), D-L, D-P, D-H (points, * = Holm significant); "
                 "single-review D AUC x 100, D-L, D-P, D-H (AUC points)",
                 {"paired": {"D": r1(paired[v]["D"]), **{f"D-{SHORT[b]}": r1(paired[v][b]["diff"]) for b in OTHERS},
                             "star": {f"D-{SHORT[b]}": paired[v][b]["star"] for b in OTHERS}},
                  "single": {"D": r1(single[v]["D"]), **{f"D-{SHORT[b]}": r1(single[v][b]["diff"]) for b in OTHERS}}})

    # ---- App. app:iclr-dataset --------------------------------------------------- #
    L.record("data.sample", DATA, "papers sampled per year; excluded (no eligible human review); kept",
             {"per_year": {str(k): int(v) for k, v in P.groupby("year").size().items()},
              "excluded": int(P.excluded.notna().sum()), "kept": int(len(kept))})
    L.record("data.pages_kept_median", DATA, "median pages of the main-text cut, over the kept papers",
             float(kept.pages_kept.median()))
    L.record("split.sizes", f"{DATA}; {METH}", "training papers, held-out papers, discovery papers",
             {"train": int(counts["papers"]["train"]), "heldout": int(counts["papers"]["heldout"]),
              "discovery": int(counts["discovery_papers"])})
    L.record("generation.failed", DATA, "papers whose generation failed (original prompt)", int(gen["n_failed"]))
    ratios = {y: round(v["median_ratio"], 2) for y, v in qual["length"].items()}
    L.record("generation.length_ratio", DATA, "median AI/human word ratio per year (original prompt): by year, min, max",
             {"by_year": ratios, "min": min(ratios.values()), "max": max(ratios.values())})
    L.record("generation.anachronisms_ai", DATA, "share of AI reviews with an anachronism",
             float(qual["anachronisms"]["rate_by_label"]["1"]))
    reps = {c: C.read_json(C.STYLES / f"{c}_collect_report.json") for c in VERS[1:]}
    L.record("versions.generated", DATA, "reviews generated per additional version, and failures",
             {c: {"n_ok": int(r["n_ok"]), "n_failed": int(r["n_failed"])} for c, r in reps.items()})
    Ln = X["length"]
    L.record("versions.haiku_2022_length", DATA, "median AI/human word ratio of Claude Haiku 5.5 on the 2022 form (original, voice)",
             [round(float(Ln[(Ln.condition == c) & (Ln.year == 2022)].median_ratio.iloc[0]), 2) for c in ("haiku_g1", "haiku_voice")])
    T, SG = X["transfer"], X["single_all"]
    dp = {c: abs(float(T[(T.condition == c) & (T.arm == "D+J")].acc.iloc[0])
                 - float(T[(T.condition == c + "~no2022") & (T.arm == "D+J")].acc.iloc[0])) for c in ("haiku_g1", "haiku_voice")}
    ds = {c: abs(float(SG[(SG.condition == c) & (SG.arm == "D+J")].auc.iloc[0])
                 - float(SG[(SG.condition == c + "~no2022") & (SG.arm == "D+J")].auc.iloc[0])) for c in ("haiku_g1", "haiku_voice")}
    mp_, ms_ = 100 * max(dp.values()), max(ds.values())
    L.record("versions.no2022", DATA, "largest change in D on Haiku reviews when 2022 is removed: paired accuracy "
             "(points) and single-review AUC, and the bound at the paper's precision (rounded up)",
             {"paired_points": round(mp_, 3), "single_auc": round(ms_, 4),
              "paired_points_at_most": math.ceil(mp_ * 10) / 10, "single_auc_at_most": math.ceil(ms_ * 1000) / 1000})

    # ---- App. app:methods-iclr --------------------------------------------------- #
    L.record("task.sizes", METH, "training pairs, held-out pairs, training reviews, held-out reviews per version",
             {"train_pairs": int(counts["papers"]["train"]), "heldout_pairs": int(counts["papers"]["heldout"]),
              "train_reviews": 2 * int(counts["papers"]["train"]), "heldout_reviews": 2 * int(counts["papers"]["heldout"])})
    L.record("task.c_grid", METH, "values in the penalty grid, CV folds",
             {"grid": int(C.cfg()["task"]["c_grid_log10"][2]), "folds": int(C.cfg()["task"]["n_folds"])})
    L.record("discovery.graph", METH, "comparison graph: degree, comparisons, same-paper comparisons",
             {"degree": int(graph["degree"]), "comparisons": int(graph["n_pairs"]),
              "same_paper": int(graph["n_same_paper_pairs"])})
    L.record("discovery.citations", METH, "dimensions per comparison, citations, distinct phrases",
             {"per_comparison": round(disc["mean_dims"], 2), "citations": int(disc["n_phrases"]),
              "distinct_phrases": int(disc["n_unique_phrase_norm"])})
    L.record("taxonomy.sizes", METH, "dimensions cited >= 3 times, their share of citations (%), criteria, D (without Other)",
             {"dimensions": int(tax["n_dimensions"]), "coverage_pct": round(100 * tax["citation_coverage"]),
              "criteria": int(tax["n_criteria"]), "D": int(fit["n_D"])})
    L.record("P.draws", METH, "features named per draw over the draws: n draws, mean, SD, min, max, draw 0",
             {"draws": len(pdraws["counts"]), "mean": round(pdraws["mean"], 1), "sd": round(pdraws["sd"], 1),
              "min": int(pdraws["min"]), "max": int(pdraws["max"]), "draw0": int(pdraws["counts"][0])})
    L.record("H.sae", METH, "HypotheSAEs: top-K, SAE training reviews, selected neurons",
             {"K": int(hyp["sae"]["K"]), "train_reviews": int(hyp["sae"]["n_train"] + hyp["sae"]["n_val"]),
              "neurons": int(hyp["n_hypotheses"])})
    L.record("validation.agreement", METH, "scorer check: reviews, median Spearman Jev vs GPT mean, GPT test-retest",
             {"reviews": int(val["n_reviews"]), "agreement": round(val["median_agreement"], 2),
              "test_retest": round(val["median_gpt_test_retest"], 2)})
    L.record("cost.parts", METH, "USD at list prices: the experiment on the training version, the three additional versions, P",
             {"experiment": round(costs["main"]["usd_real"], 2), "versions": round(costs["versions"]["usd_real"], 2),
              "P": round(costs["P"]["usd_real"], 2)})

    # ---- App. app:iclr-additional-results ----------------------------------------- #
    g = "gpt_g1"
    L.record("add.training_version", ADD, "training version: D-L paired and single; |D-P|, |D-H| below one point",
             {"D-L_paired": r1(paired[g]["L+J"]["diff"]), "D-L_single": r1(single[g]["L+J"]["diff"]),
              "within_one_point": all(abs(paired[g][b]["diff"]) < 1 and abs(single[g][b]["diff"]) < 1 for b in ("P+J", "H+J"))})
    for b in ("H+J", "L+J"):
        pv = [paired[v][b]["diff"] for v in VERS[1:]]
        sv = [single[v][b]["diff"] for v in VERS[1:]]
        L.record(f"add.lead_{SHORT[b]}", ADD, f"D's lead over {SHORT[b]} on the three other versions: paired min, max; single min, max",
                 {"paired": [r1(min(pv)), r1(max(pv))], "single": [r1(min(sv)), r1(max(sv))]})
    L.record("add.P_paired", ADD, "D-P paired: original prompt (GPT, Haiku), voice prompt (GPT, Haiku)",
             {"original": [r1(paired[v]["P+J"]["diff"]) for v in ("gpt_g1", "haiku_g1")],
              "voice": [r1(paired[v]["P+J"]["diff"]) for v in ("gpt_voice", "haiku_voice")]})
    SDf = X["single_diff"]
    lovo = {v: SDf[(SDf.regime == f"lovo:{v}") & (SDf.test == v)].set_index("vs")["diff"] for v in VERS}
    dl = [100 * lovo[v]["L+J"] for v in VERS]
    L.record("add.mixed_L", ADD, "mixed training (three versions in, the fourth held out): D-L single-review, min, max (AUC points)",
             [r1(min(dl)), r1(max(dl))])
    L.record("add.mixed_P", ADD, "mixed training: D-P single-review when GPT original is held out, and the largest |D-P| on the other three",
             {"gpt_g1": r1(100 * lovo["gpt_g1"]["P+J"]),
              "others_max_abs": r1(max(abs(100 * lovo[v]["P+J"]) for v in VERS[1:]))})
    for v in VERS:
        p, s = paired[v], single[v]
        L.record(f"paired.{v}", TP, f"{v}: D accuracy (%); D minus L, P, H (points) with 95% interval; Holm star",
                 {"D": r1(p["D"]), **{SHORT[b]: [r1(p[b]["diff"]), r1(p[b]["lo"]), r1(p[b]["hi"]), p[b]["star"]] for b in OTHERS}})
        L.record(f"single.{v}", TS, f"{v}: D AUC; D minus L, P, H (AUC points) with 95% interval",
                 {"D": round(float(s["D"]) / 100, 3), **{SHORT[b]: [r1(s[b]["diff"]), r1(s[b]["lo"]), r1(s[b]["hi"])] for b in OTHERS}})
    TT = X["tests"]
    star = TT[TT.in_family & (TT.p_holm < 0.05)]
    L.record("paired.holm_max", TP, "largest Holm-adjusted p among the starred contrasts (every version's family)",
             round(float(star.p_holm.max()), 3))
    M = X["matched_paired"]
    for v in VERS:
        L.record(f"matched.{v}", TM, f"{v}: D on 9-feature subsets minus L, paired accuracy (points) with 95% interval",
                 [r1(100 * M.loc[v, "diff"]), r1(100 * M.loc[v, "lo"]), r1(100 * M.loc[v, "hi"])])
    L.record("matched.behind_L", ADD, "versions on which size-matched D is behind L (paired)", int((M["diff"] < 0).sum()))
    MS = X["matched_single"]
    L.record("matched.single", ADD, "single-review D on 9-feature subsets minus L, per version (AUC points)",
             [r1(100 * MS.loc[v, "diff"]) for v in VERS])
    return L


def h_topics(n_h: int) -> dict:
    A = pd.read_csv(C.ANNOTATIONS / "H_topics.csv", comment="#")
    H = [c["name"] for c in C.read_json(C.FEATURES / "H.json")["criteria"]]
    assert sorted(A.hypothesis) == sorted(H), "annotations/H_topics.csv does not list H's hypotheses"
    assert set(A.topical) <= {"yes", "no"}
    return {"topical": int((A.topical == "yes").sum()), "of": n_h}


def main() -> int:
    X = inputs()
    n = {b: n_features(SHORT[b]) for b in OTHERS}
    C.TABLES.mkdir(parents=True, exist_ok=True)
    for name, tex in (("tab_iclr_main", tab_main(X)), ("tab_iclr_transfer_paired", tab_paired(X, n)),
                      ("tab_iclr_transfer_single", tab_single(X, n)), ("tab_iclr_transfer_matched", tab_matched(X, n))):
        (C.TABLES / f"{name}.tex").write_text(tex + "\n")
        print(f"\n% {name}\n{tex}")
    costs = J.cost_parts()
    C.write_json(C.RESULTS / "cost_ledger.json", {
        "basis": "list prices; OpenAI and Anthropic Batch at half price; Jev input tokens only",
        "parts": {k: {"label": J.PART_LABEL[k], "usd_real": v["usd_real"],
                      "sources": dict(sorted(v["sources"].items()))} for k, v in costs.items()},
        "total_usd_real": sum(v["usd_real"] for v in costs.values())})
    print()
    ledger(X, costs).write(C.RESULTS / "paper_numbers.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

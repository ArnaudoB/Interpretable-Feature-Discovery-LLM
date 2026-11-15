"""Statistical versus LLM scoring of the same discovered features, paired over letter resamples.

    python scripts/15_paired_scoring.py

Holding the discovered features fixed, does statistical scoring improve attribution and leakage
over LLM scoring, under the same paired letter resampling as tab:paired? The 50 letter resamples of
results/gated/m1_boot_resamples.json are shared by every arm, so differences are paired. Per
replicate, as in ``08d_bootstrap_ours_letters.py``: fits use the induced subgraph on the distinct
drawn letters (each surviving comparison once); metrics use the drawn multiset.

Arms
  A  Ours (frozen taxonomy)   ``08d --frozen-taxonomy``: fit the 33 canonical criteria, kappa/rho
                              re-filter, refit the kept ones
  B  Gated-21                 gated model on the FIXED 21 criteria kept on the full data, no re-filter
  C  LLM-21 (1 rep)           pointwise scores of those 21, rep min (as 09b)
  D  LLM-21 (n*=20)           rep mean (scores.parquet, as 09b)
  E  LLM-32 (1 rep)           the 32 canonical criteria, rep min
  F  LLM-32 (n*=14)           rep mean
Feature texts: "name. definition" from gated/llm_taxonomy/taxonomy.json for every arm (what 08d
and 09b use).

Consistency checks: (1) on all 200 letters / 4,000 comparisons, B reproduces tab:main's Ours row
and C-F the four ablation rows; (2) arm A's 50 replicates reproduce
results/bootstrap_ours_letters_frozen.json.

Writes results/additional/paired_scoring.{json,tex} (Table ``tab:rr-scoring``).
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from _additional import (OUT, RES, card, gate_filter, gated_scores, llm_frame, load_canonical,
                         load_module)
from core.metrics import DISPLAY_NAME

METRICS = ["SF", "SM", "SR", "AF", "LK"]
LLM_ARMS = {"C": ("k21", 1), "D": ("k21", None), "E": ("k32", 1), "F": ("k32", None)}
LABEL = {"A": "Ours (frozen taxonomy)", "B": "Gated-21 (fixed features)",
         "C": "LLM-21 (1 rep)", "D": "LLM-21 (n*=20)", "E": "LLM-32 (1 rep)", "F": "LLM-32 (n*=14)"}


def latex(contrasts: dict, deg: float) -> str:
    def num(x, n=3):
        return f"${x:+.{n}f}$".replace("+-", "-")

    def ci(lo, hi, n=3):
        return f"$[{lo:+.{n}f},\\ {hi:+.{n}f}]$"

    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l r c r}", r"\toprule",
         r"& Difference & 95\% CI & Statistical better \\"]
    for key, c in contrasts.items():
        a, b = key.split("-")
        L += [r"\midrule", rf"\multicolumn{{4}}{{l}}{{\textbf{{{LABEL[a]} $-$ {LABEL[b]}}}}} \\",
              r"\midrule"]
        k = c["K"]
        L.append(f"$\\Delta K$ & {num(k[0], 2)} & {ci(k[1], k[2], 2)} & --- \\\\")
        for m in METRICS:
            mu, lo, hi, w, sig = c[m]
            nm = DISPLAY_NAME[m]
            nm = f"\\textbf{{{nm}}}$^{{*}}$" if sig else nm
            L.append(f"$\\Delta$ {nm} & {num(mu)} & {ci(lo, hi)} & ${w * 100:.0f}\\%$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Statistical versus LLM scoring of the same discovered features, paired over "
          r"the $B=50$ letter resamples of tab:paired. Mean difference, $95\%$ percentile CI "
          r"($^{*}$: excludes zero), share of replicates in which the statistical arm wins in the "
          r"metric's preferred direction. Gated arms are fitted on comparisons with both endpoints "
          rf"drawn (average degree ${deg:.1f}$ against the designed $40$); LLM arms are unaffected.}}",
          r"\label{tab:rr-scoring}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main() -> int:
    warnings.filterwarnings("ignore", message=".*gradient.*")
    OUT.mkdir(parents=True, exist_ok=True)
    D = load_canonical()
    paired = load_module("10_paper_tables.py", "paper_tables")._paired
    n, pairs, X, G, dials = D["n"], D["pairs"], D["X"], D["G"], D["dials"]
    kept_idx = [D["crit"].index(c) for c in D["kept21"]]
    llm = {a: llm_frame(*spec) for a, spec in LLM_ARMS.items()}
    for a, F in llm.items():
        F.drop(columns=[c for c in F.columns if c not in D["ctext"]], inplace=True)

    # ---- gate 1: full data ------------------------------------------------------------- #
    letters = [D["id2l"][i] for i in range(n)]
    B_full = gated_scores(D, X, pairs, kept_idx, n, letters)
    full = {"B": card(D, B_full, G.loc[letters, dials])}
    for a, F in llm.items():
        common = sorted(set(F.index) & set(G.index))
        full[a] = card(D, F.loc[common], G.loc[common, dials])
    ours = pd.read_csv(RES / "tab_results.csv").set_index("method").loc["Ours"]
    abl = pd.read_csv(RES / "tab_pointwise_ablation.csv").set_index("method")
    ref = {"B": ours, "C": abl.loc["PW-21 (1 rep)"], "D": abl.loc["PW-21 (n*)"],
           "E": abl.loc["PW-32 (1 rep)"], "F": abl.loc["PW-32 (n*)"]}
    gate1 = {a: {k: {"observed": float(full[a][k]), "published": float(ref[a][k]),
                     "abs_diff": abs(float(full[a][k]) - float(ref[a][k]))}
                 for k in ["K"] + METRICS} for a in full}
    ok1 = all(v["abs_diff"] < 1e-6 for g in gate1.values() for v in g.values())
    print(f"[gate 1] full-data B and C-F reproduce tab:main rows: {ok1}")
    for a in full:
        print(f"    {a}: max |diff| = {max(v['abs_diff'] for v in gate1[a].values()):.2e}")
    if not ok1:
        (OUT / "paired_scoring.json").write_text(json.dumps({"gate1": gate1}, indent=2))
        return 1

    # ---- paired replicates ---------------------------------------------------------- #
    resamp = json.loads((RES / "gated/m1_boot_resamples.json").read_text())
    letter_ids, resamples = resamp["letter_ids"], resamp["resamples"]
    rows = {a: [] for a in "ABCDEF"}
    for b, draw in enumerate(resamples):
        drawn = [letter_ids[i] for i in draw]
        mult = np.bincount([D["eidx"][l] for l in drawn], minlength=n)
        inset = mult > 0
        idx = np.flatnonzero(inset[pairs[:, 0]] & inset[pairs[:, 1]])
        sub = np.flatnonzero(inset)
        remap = np.full(n, -1, dtype=int)
        remap[sub] = np.arange(len(sub))
        n_sub = len(sub)
        Xb, pb = X[idx], remap[pairs[idx]]
        index = [D["id2l"][g] for g in sub]
        Gc = G.loc[drawn, dials].reset_index(drop=True)
        extra = {"b": b, "n_pairs": int(len(idx)), "n_letters": int(inset.sum()),
                 "degree": 2.0 * len(idx) / max(int(inset.sum()), 1)}

        keep = gate_filter(D, Xb, pb, n_sub)                           # A
        if len(keep) >= 2:
            S = gated_scores(D, Xb, pb, keep, n_sub, index)
            rows["A"].append(card(D, S.loc[drawn].reset_index(drop=True), Gc) | extra)
        S = gated_scores(D, Xb, pb, kept_idx, n_sub, index)            # B
        rows["B"].append(card(D, S.loc[drawn].reset_index(drop=True), Gc) | extra)
        for a, F in llm.items():                                       # C-F
            rows[a].append(card(D, F.loc[drawn].reset_index(drop=True), Gc) | {"b": b})
        print(f"  b={b:02d} deg={extra['degree']:.1f} K_A={len(keep)}", end="\r")
    print()

    # ---- gate 2: arm A vs the shipped frozen-taxonomy bootstrap ---------------------- #
    shipped = json.loads((RES / "bootstrap_ours_letters_frozen.json").read_text())["per_replicate"]
    keys = ["K"] + METRICS + ["b", "n_pairs", "n_letters", "degree"]
    sA = {r["b"]: r for r in shipped}
    mism = []
    for r in rows["A"]:
        for k in keys:
            x, y = r[k], sA.get(r["b"], {}).get(k)
            if y is None or not ((np.isnan(x) and np.isnan(y)) or abs(x - y) < 1e-9):
                mism.append({"b": r["b"], "key": k, "observed": x, "shipped": y})
    ok2 = len(rows["A"]) == len(shipped) and not mism
    print(f"[gate 2] arm A replicates == bootstrap_ours_letters_frozen.json: {ok2} "
          f"({len(rows['A'])} vs {len(shipped)} rows, {len(mism)} mismatches)")
    if not ok2:
        (OUT / "paired_scoring.json").write_text(json.dumps(
            {"gate1": gate1, "gate2_mismatches": mism[:50]}, indent=2, default=float))
        return 1

    pairs_ = ["B-C", "B-D", "A-C", "A-D", "A-E", "A-F"]
    contrasts = {}
    for key in pairs_:
        a, b = key.split("-")
        c = paired(rows[a], rows[b])
        c["K"] = paired(rows[a], rows[b], ["K"])["K"]
        contrasts[key] = c
        print(f"  {key}: " + "  ".join(
            f"{m} {c[m][0]:+.3f} [{c[m][1]:+.3f},{c[m][2]:+.3f}] win {c[m][3]:.0%}"
            for m in ["K"] + METRICS))
    deg = float(np.mean([r["degree"] for r in rows["B"]]))
    means = {a: {k: float(np.nanmean([r[k] for r in rows[a]])) for k in ["K"] + METRICS}
             for a in rows}
    nan_lk = {a: int(sum(np.isnan(r["LK"]) for r in rows[a])) for a in rows}

    def as_dict(c):
        return {k: (v if k == "_n" else dict(zip(["mean", "lo", "hi", "share_stat_better", "ci_excludes_0"], v)))
                for k, v in c.items()}

    (OUT / "paired_scoring.json").write_text(json.dumps({
        "arms": LABEL,
        "sanity_gates": {"gate1_full_data": {"passed": ok1, "per_arm": gate1},
                         "gate2_armA_vs_shipped_frozen": {"passed": ok2, "n": len(rows["A"])}},
        "contrasts": {k: as_dict(v) for k, v in contrasts.items()},
        "contrast_note": "_paired from 10_paper_tables.py: mean of per-replicate A-B, 2.5/97.5 "
                         "percentiles, share of replicates won (LK: lower wins; ties not wins)",
        "replicate_means": means, "n_replicates_LK_nan": nan_lk,
        "mean_degree_gated_arms": deg,
        "caveats": [
            "letter resampling keeps only comparisons with both endpoints drawn (average degree "
            f"{deg:.1f} vs 40): this handicaps the gated arms A and B only",
            "1-rep LLM frames have NaN cells (k21: L0116 x {Security assessment experience, "
            "Security philosophy}; k32: L0118 x {AI experience, Python experience, Role "
            "alignment}); corr_matrix zeroes the correlations of such a column in replicates "
            "that draw that letter, as in the shipped 09b numbers"],
        "per_replicate": rows,
    }, indent=2, default=float))
    (OUT / "paired_scoring.tex").write_text(latex(contrasts, deg))
    print("[15] wrote results/additional/paired_scoring.{json,tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

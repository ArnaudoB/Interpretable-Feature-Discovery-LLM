"""The kappa/rho reliability filter against a frequency filter (full data).

    python scripts/16_frequency_filter.py

Point estimates on the full data. Freq21 = the 21 of the 32 canonical criteria (excluding
"Other") most often cited, i.e. with the most non-zero cells of X (X built as in
``04_fit_comparative.py``). Reports |Freq21 n kept21| and scores Freq21
  (i)  by the LLM: columns of the k32 pointwise frames, 1 rep (rep min) and the n*=14 mean;
  (ii) by the gated model: refit on those 21 criteria with all 4,000 comparisons, no re-filter;
next to tab:main's "Reliable features + LLM scoring" rows (PW-21) and Ours.

Writes results/additional/frequency_filter.json (Table ``tab:rr-freq``).
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from _additional import OUT, RES, card, gated_scores, llm_frame, load_canonical

METRICS = ["K", "SF", "SM", "SR", "AF", "LK"]


def main() -> int:
    warnings.filterwarnings("ignore", message=".*gradient.*")
    OUT.mkdir(parents=True, exist_ok=True)
    D = load_canonical()
    X, crit, n, G, dials = D["X"], D["crit"], D["n"], D["G"], D["dials"]
    cited = pd.Series((X != 0).sum(0), index=crit)
    diag = pd.read_parquet(RES / "criterion_diagnostics.parquet").set_index("criterion")
    assert np.allclose(cited.to_numpy(), diag.citation_rate.reindex(crit).to_numpy() * X.shape[0])
    c32 = cited.drop("Other").sort_values(ascending=False, kind="stable")
    assert len(c32) == 32
    freq21 = list(c32.index[:21])
    kept21 = D["kept21"]
    tie = bool(c32.iloc[20] == c32.iloc[21])
    overlap = sorted(set(freq21) & set(kept21))
    print(f"[16] |Freq21 n kept21| = {len(overlap)}/21; 21st/22nd citation counts "
          f"{c32.iloc[20]}/{c32.iloc[21]} (tie: {tie})")

    out = {"citation_counts_32": {k: int(v) for k, v in c32.items()},
           "Freq21": freq21, "kept21": kept21,
           "Freq21_intersect_kept21": {"n": len(overlap), "features": overlap,
                                       "Freq21_only": sorted(set(freq21) - set(kept21)),
                                       "kept21_only": sorted(set(kept21) - set(freq21)),
                                       "tie_at_rank_21": tie}}
    if set(freq21) != set(kept21):
        letters = [D["id2l"][i] for i in range(n)]
        cards = {}
        for label, reps in (("Freq21 + LLM scoring (1 rep, k32 frame)", 1),
                            ("Freq21 + LLM scoring (n*=14 mean, k32 frame)", None)):
            F = llm_frame("k32", reps)[freq21]
            common = sorted(set(F.index) & set(G.index))
            cards[label] = card(D, F.loc[common], G.loc[common, dials])
        S = gated_scores(D, X, D["pairs"], [crit.index(c) for c in freq21], n, letters)
        cards["Freq21 + gated model (refit, no re-filter)"] = card(D, S, G.loc[letters, dials])

        abl = pd.read_csv(RES / "tab_pointwise_ablation.csv").set_index("method")
        ours = pd.read_csv(RES / "tab_results.csv").set_index("method").loc["Ours"]
        ref = {"Ours (kept21 + gated model, tab:main)": ours,
               "Reliable features + LLM scoring (PW-21 1 rep, tab:main)": abl.loc["PW-21 (1 rep)"],
               "Reliable features + LLM scoring-Multi-score (PW-21 n*=20, tab:main)":
                   abl.loc["PW-21 (n*)"]}
        out["scorecards"] = {k: {m: float(v[m]) for m in METRICS} for k, v in cards.items()}
        out["reference_rows"] = {k: {m: float(v[m]) for m in METRICS} for k, v in ref.items()}
        for k, v in {**out["scorecards"], **out["reference_rows"]}.items():
            print(f"  {k:<70} " + " ".join(f"{m}={v[m]:.3f}" for m in METRICS))
    else:
        out["note"] = "Freq21 == kept21: the contrast is void"
    (OUT / "frequency_filter.json").write_text(json.dumps(out, indent=2))
    print("[16] wrote results/additional/frequency_filter.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

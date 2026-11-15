"""Is the kappa/rho reliability filter better than naive filters?

    python scripts/19_filter_controls.py

D_r keeps 16 of the 29 discovered challenger-side features. Two controls:
  Freq16     the 16 of the 29 most often cited in the discovery comparisons (non-zero cells of
             the verdict tensor X, rebuilt with the discovery cell's mapping as in
             ``04_fit_discovery.py``)
  Dropped13  the 13 features the filter drops

Fits (pipeline of ``09_paired_lr.py``, ``random_state=0`` for every fit, references refitted here):
Freq16 + PW/BT, Dropped13 + PW/BT, D_r + PW/BT. PW panels are two-run means. Freq16 and
Dropped13 columns are taken from the D panels (29 columns), which agree with the D_r panels on D_r's
columns (asserted). Paired test D_r vs Freq16 (the statistics of step 15). Dropped13 is reported next to
D_r's matched-size accuracy at k = 13 (results/matched_k/accuracy_curves.parquet: mean over 50
random 13-subsets of D_r, joint pair+subset bootstrap interval).

Writes results/additional/filter_controls.json (App. ``app:reb-cmv-filter``).
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

import _paths  # noqa: F401
import _config as C
from core.cmv import pairtask as PT
from core.cmv.designs import fit_select, signed_diff_design
from core.cmv.paired import average_runs, boot_indices, marginal_cis
from core.fit import build_X
from _additional import OUT, add_holm, paired_contrast

warnings.filterwarnings("ignore")
RS = 0


def arm_panel(arm: str) -> pd.DataFrame:
    run_a, run_b = C.SCORE_ARMS[arm]
    S = C.panel(run_a)
    if run_b is not None:
        S = average_runs(S, C.panel(run_b))
    return S


def citation_counts(d29: list[str]) -> pd.Series:
    src = C.cell("discovery") / "results"
    phrases = pd.read_parquet(src / "phrases.parquet")
    p2i = {str(p): i for i, p in enumerate(json.loads((src / "pair_order.json").read_text()))}
    mapping = json.loads((src / "gated/llm_taxonomy/mapping.json").read_text())
    crit = sorted(set(mapping.values()))
    X = build_X(phrases, {nm: crit.index(c) for nm, c in mapping.items()}, len(crit), p2i)
    cited = pd.Series((X != 0).sum(0), index=crit)
    sw = pd.read_csv(src / "criterion_gamma_sandwich.csv").set_index("criterion")
    assert np.allclose(cited.to_numpy(), (sw.citation_rate.reindex(crit) * X.shape[0]).to_numpy()), \
        "citation counts disagree with criterion_gamma_sandwich.csv"
    assert set(d29) <= set(crit)
    return cited.loc[d29].sort_values(ascending=False, kind="stable")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    task = C.cfg()["task"]
    mp = C.matched_pairs()
    train = mp.train.to_numpy()
    groups = mp[task["group_by"]].to_numpy()
    signs = PT.assign_signs(mp, seed=int(task["seed"]))
    y = (signs == 1).astype(int)
    test_ids = mp.loc[~mp.train, "pair_id"].to_numpy()
    cs = C.c_grid()
    acc_pub = pd.read_csv(C.RESULTS / "accuracy.csv").set_index("arm")

    D = {"PW": arm_panel("D + PW"), "BT": arm_panel("D + BT")}
    Dr = {"PW": arm_panel("Dr + PW"), "BT": arm_panel("Dr + BT")}
    d29 = list(D["PW"].columns)
    kept = C.reliable_features()
    for m in ("PW", "BT"):
        assert set(D[m].columns) == set(d29) and set(Dr[m].columns) == set(kept)
        sub = D[m].loc[Dr[m].index, kept]
        assert np.allclose(sub.to_numpy(float), Dr[m][kept].to_numpy(float), equal_nan=True), m

    cited = citation_counts(d29)
    freq16 = list(cited.index[:16])
    dropped13 = [f for f in d29 if f not in kept]
    overlap = sorted(set(freq16) & set(kept))
    tie = bool(cited.iloc[15] == cited.iloc[16])
    print(f"[19] |Freq16 n Dr| = {len(overlap)}/16; 16th/17th citation counts "
          f"{cited.iloc[15]}/{cited.iloc[16]} (tie: {tie})")

    sets = {"Dr": kept, "Freq16": freq16, "Dropped13": dropped13}
    correct, fits = {}, {}
    for m in ("PW", "BT"):
        for name, feats in sets.items():
            S = Dr[m] if name == "Dr" else D[m][feats]
            r = fit_select(signed_diff_design(mp, S, list(S.columns), signs), y, train, groups,
                           cs=cs, random_state=RS)
            key = f"{name} + {m}"
            correct[key] = pd.Series((r["pred"] == r["y_test"]).astype(float), index=test_ids)
            fits[key] = {"dims": len(feats), "nnz": int(r["nnz"]), "best_C": float(r["best_C"]),
                         "n_correct": int(correct[key].sum()), "acc": float(correct[key].mean())}
            print(f"  {key:<16} dims={len(feats):>2} nnz={r['nnz']:>2} "
                  f"{fits[key]['n_correct']}/800 = {100 * fits[key]['acc']:.2f}%")

    gate = {}
    for m in ("PW", "BT"):
        pub = int(round(acc_pub.loc[f"Dr + {m}", "n_correct"]))
        gate[f"Dr + {m}"] = {"refit_n_correct": fits[f"Dr + {m}"]["n_correct"],
                             "published_n_correct": pub,
                             "within_1_pair": abs(fits[f"Dr + {m}"]["n_correct"] - pub) <= 1}
    passed = all(g["within_1_pair"] for g in gate.values())
    print(f"[gate] refitted Dr within 1 pair of published: {passed} {gate}")
    if not passed:
        return 1

    idx = boot_indices(800, 4000, seed=0)
    rows = [{"A": f"Dr + {m}", "B": f"Freq16 + {m}",
             **paired_contrast(correct[f"Dr + {m}"], correct[f"Freq16 + {m}"], idx)}
            for m in ("PW", "BT")]
    add_holm(rows)
    for r in rows:
        print(f"  {r['A']} - {r['B']}: {r['diff_pp']:+.2f} pp [{r['ci_lo_pp']:+.2f}, "
              f"{r['ci_hi_pp']:+.2f}] b/c={r['b']}/{r['c']} p={r['p_mcnemar']:.3f}")

    mk = pd.read_parquet(C.RESULTS / "matched_k" / "accuracy_curves.parquet")
    marg = marginal_cis(pd.DataFrame({k: v.to_numpy() for k, v in correct.items()}), idx) \
        .set_index("arm")
    matched = {}
    for m in ("PW", "BT"):
        row = mk[(mk.arm == f"Dr + {m}") & (mk.k == 13)].iloc[0]
        rowD = mk[(mk.arm == f"D + {m}") & (mk.k == 13)].iloc[0]
        key = f"Dropped13 + {m}"
        matched[m] = {
            "Dropped13_full_set": {"acc": float(marg.loc[key, "acc"]), "ci_lo": float(marg.loc[key, "lo"]),
                                   "ci_hi": float(marg.loc[key, "hi"])},
            "Dr_matched_k13": {"acc": float(row.acc), "ci_lo": float(row.lo), "ci_hi": float(row.hi),
                               "n_subsets": int(row.n_subsets)},
            "context_D_matched_k13": {"acc": float(rowD.acc), "ci_lo": float(rowD.lo),
                                      "ci_hi": float(rowD.hi)},
        }
        print(f"  {m}: Dropped13 {100 * matched[m]['Dropped13_full_set']['acc']:.2f}% vs Dr@k=13 "
              f"{100 * row.acc:.2f}%")

    (OUT / "filter_controls.json").write_text(json.dumps({
        "sanity_gate": {"passed": passed, "per_arm": gate},
        "citation_counts_29": {k: int(v) for k, v in cited.items()},
        "Freq16": freq16, "Dr": kept, "Dropped13": dropped13,
        "Freq16_intersect_Dr": {"n": len(overlap), "features": overlap,
                                "Freq16_only": sorted(set(freq16) - set(kept)),
                                "Dr_only": sorted(set(kept) - set(freq16)),
                                "tie_at_rank_16": tie},
        "fits": fits, "contrasts_Dr_vs_Freq16": rows,
        "Dropped13_vs_Dr_matched_size": matched,
        "note": "Dropped13 vs Dr at matched size is descriptive: the matched-k value is a mean over "
                "50 random 13-subsets of Dr with a joint pair+subset interval, so no paired test",
    }, indent=2))
    print("[19] wrote results/additional/filter_controls.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Cost versus recovery as a function of the comparison budget.

    python scripts/17_budget_curve.py

For d in {1, 2, 3, 5, 10, 15, 20, 25, 30, 40} matchings (each matching is a perfect matching of the
200 letters, 100 comparisons; layout of ``08b``), draw R = 20 random d-subsets of the 40 matchings
without replacement (one ``default_rng(0)`` stream, d in grid order, draws in order; d = 40 is the
single full set). Per draw: X from the canonical mapping (frozen taxonomy), fit the 33 criteria,
kappa/rho filter with the config thresholds, refit the kept ones, scorecard. This is the loop of
``08b_bootstrap_taxonomy.py`` without its ``kept >= len(dials)`` guard: metrics are computed
whenever kept >= 1; kept = 0 scores Tracked = Sem.R. = Stat.R. = 0 and Attrib. = LK = NaN.

Cost per draw: batch-basis USD of the drawn comparisons' cached usage (``_usage_by_id``/``_usd``
of 08b) + the canonical taxonomy call (cached as ``taxonomy_v2:build``). The taxonomy is the one
built from all 40 matchings.

Writes results/additional/budget_curve.{csv,json} (Table ``tab:rr-budget``).
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from _additional import OUT, RES, ROOT, gate_filter, gated_scores, load_canonical, load_module
from core import metrics

GRID = [1, 2, 3, 5, 10, 15, 20, 25, 30, 40]
R = 20
N_MATCH = 40
METRICS = ["SF", "SM", "SR", "AF", "LK"]


def main() -> int:
    warnings.filterwarnings("ignore", message=".*gradient.*")
    OUT.mkdir(parents=True, exist_ok=True)
    D = load_canonical()
    b08 = load_module("08b_bootstrap_taxonomy.py", "boot08b")
    usage = b08._usage_by_id(ROOT)
    tax_usage = usage["taxonomy_v2:build"]
    usd_tax = b08._usd([tax_usage])
    cm = json.loads((RES / "rubric_stability/taxo_pool/cost_match.json").read_text())
    print(f"[17] taxonomy call ${usd_tax:.6f} (cost_match target_breakdown: "
          f"${cm['target_breakdown']['taxonomy']:.6f})")

    pairs, X, n, G, dials = D["pairs"], D["X"], D["n"], D["G"], D["dials"]
    per = len(pairs) // N_MATCH
    letters = [D["id2l"][i] for i in range(n)]
    Gl = G.loc[letters, dials]
    rng = np.random.default_rng(0)
    ours = pd.read_csv(RES / "tab_results.csv").set_index("method").loc["Ours"]
    rows = []
    # d = 40 first so the sanity gate fails fast; it draws nothing, so the RNG stream of the
    # other d (taken in grid order) is unchanged.
    for d in [N_MATCH] + [g for g in GRID if g != N_MATCH]:
        draws = [np.arange(N_MATCH)] if d == N_MATCH else \
            [np.sort(rng.choice(N_MATCH, d, replace=False)) for _ in range(R)]
        for r, sel in enumerate(draws):
            idx = np.concatenate([np.arange(p * per, (p + 1) * per) for p in sel])
            Xb, pb = X[idx], pairs[idx]
            keep = gate_filter(D, Xb, pb, n)
            row = {"d": d, "draw": r, "matchings": " ".join(map(str, sel)), "n_pairs": len(idx),
                   "kept": len(keep)}
            if keep:
                F = gated_scores(D, Xb, pb, keep, n, letters)
                row |= metrics.scorecard(F, Gl, D["cos_all"].loc[list(F.columns)],
                                         D["theta"], D["tau"])
            else:
                row |= {"K": 0, "SF": 0.0, "SM": 0.0, "SR": 0.0, "AF": np.nan, "LK": np.nan}
            ids = [f"cmp:{str(D['pair_order'][i]).zfill(6)}" for i in idx]
            missing = [c for c in ids if c not in usage]
            assert not missing, f"{len(missing)} drawn comparisons have no cached usage"
            row["USD_judging"] = b08._usd([usage[c] for c in ids])
            row["USD"] = row["USD_judging"] + usd_tax
            row["tracked_of_16"] = row["SF"] * len(dials)
            rows.append(row)
            print(f"  d={d:2d} draw={r:2d} kept={len(keep):2d} SF={row['SF']:.3f} "
                  f"${row['USD']:.3f}", flush=True)
            if d == N_MATCH:
                bad = {k: (row[k], float(ours[k])) for k in ["K"] + METRICS
                       if abs(row[k] - float(ours[k])) > 1e-6}
                if bad or abs(row["USD"] - float(cm["target_ours_usd"])) > 0.005:
                    print(f"[check] FAILED at d=40: {bad}, USD {row['USD']}")
                    return 1

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "budget_curve.csv", index=False)

    df = df.sort_values(["d", "draw"], kind="stable").reset_index(drop=True)
    df.to_csv(OUT / "budget_curve.csv", index=False)
    full = df[df.d == N_MATCH].iloc[0]
    gate = {k: {"observed": float(full[k]), "published": float(ours[k])} for k in ["K"] + METRICS}
    gate["USD"] = {"observed": float(full.USD), "published": float(cm["target_ours_usd"])}
    ok = all(abs(v["observed"] - v["published"]) < 1e-6 for k, v in gate.items() if k != "USD") \
        and abs(gate["USD"]["observed"] - gate["USD"]["published"]) < 0.005
    print(f"[check] d=40 reproduces Ours row and ~$3.45: {ok}  {gate}")

    per_d = {}
    for d, g in df.groupby("d"):
        per_d[int(d)] = {k: {"mean": float(np.nanmean(g[k])) if g[k].notna().any() else None,
                             "min": float(np.nanmin(g[k])) if g[k].notna().any() else None,
                             "max": float(np.nanmax(g[k])) if g[k].notna().any() else None}
                         for k in ["USD", "K", "kept", "SF", "tracked_of_16", "SM", "SR", "AF", "LK"]}
        per_d[int(d)]["n_draws"] = int(len(g))
        per_d[int(d)]["n_draws_kept0"] = int((g.kept == 0).sum())
        per_d[int(d)]["n_draws_AF_nan"] = int(g.AF.isna().sum())
    m = pd.DataFrame({d: {"usd": v["USD"]["mean"], "tr": v["tracked_of_16"]["mean"],
                          "sr": v["SR"]["mean"]} for d, v in per_d.items()}).T.sort_values("usd")

    def first_cost(th):
        hit = m[m.tr >= th]
        return None if hit.empty else {"d": int(hit.index[0]), "mean_USD": float(hit.usd.iloc[0]),
                                       "mean_tracked": float(hit.tr.iloc[0])}
    dc = int((m.usd - 0.26).abs().idxmin())
    summary = {"smallest_mean_cost_mean_tracked_ge_13": first_cost(13),
               "smallest_mean_cost_mean_tracked_ge_15": first_cost(15),
               "at_cost_closest_to_0.26": {"d": dc, "mean_USD": float(m.loc[dc, "usd"]),
                                           "mean_tracked": float(m.loc[dc, "tr"]),
                                           "mean_SemR": float(m.loc[dc, "sr"])},
               "note": "the taxonomy call alone costs $0.235 and one matching ~$0.08, so no draw "
                       "can cost $0.26; the cheapest budget is d = 1"}
    print("[17] summary:", json.dumps(summary, indent=1))

    (OUT / "budget_curve.json").write_text(json.dumps({
        "sanity_gate": {"passed": ok, "d40": gate},
        "design": {"grid": GRID, "R": R, "rng": "numpy.random.default_rng(0), d in grid order",
                   "taxonomy": "frozen canonical (gated/llm_taxonomy, 33 incl. Other)",
                   "guard": "08b's kept >= 16 guard removed; kept = 0 -> SF=SR=SM=0, AF/LK NaN"},
        "cost": {"taxonomy_call_usd": usd_tax, "basis": "Batch-API prices, core/judging/pricing.py"},
        "per_d": per_d, "summary": summary,
        "caveat": "the taxonomy is frozen at the one built from all 40 matchings, so small-budget "
                  "draws inherit a vocabulary they did not discover themselves; low-d recovery is "
                  "therefore optimistic",
    }, indent=2, default=float))

    print("[17] wrote results/additional/budget_curve.{csv,json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

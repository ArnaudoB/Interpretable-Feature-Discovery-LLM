"""Measurement reliability of the 29 discovered features.

    python scripts/18_reliability.py

Per feature of D (29):
  * test-retest PW: Spearman between the two pointwise runs over the heldout exchanges, read back
    from results/dimensionality/reliability.parquet (arm "D + PW", not recomputed);
  * test-retest BT: split-half Spearman of the BT refits, read back from the same file (arm
    "D + BT", half data), and its Spearman-Brown full-data value 2r/(1+r);
  * cross-protocol (new): Spearman between the feature's PW score (two-run mean) and its BT score
    over the 1,600 heldout exchanges. The PW and BT panels are different cells, so they are
    joined on (pair_id, side), as raw/cells/README.md prescribes, not on item_id.
Plus the kept-by-filter flag (D_r) and medians for D_r and D minus D_r.

Writes results/additional/reliability.{csv,json} (Table ``tab:rr-reliability``).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

import _paths  # noqa: F401
import _config as C
from core.cmv.paired import average_runs

OUT = C.RESULTS / "additional"


def test_panel(arm: str) -> pd.DataFrame:
    """Heldout-exchange scores of an arm (PW: two-run mean), indexed by (pair_id, side)."""
    run_a, run_b = C.SCORE_ARMS[arm]
    S = C.panel(run_a)
    if run_b is not None:
        S = average_runs(S, C.panel(run_b))
    it = C.items_for(*run_a)
    te = it[it.split == "test"]
    assert len(te) == 1600
    return S.loc[te.item_id].set_axis(pd.MultiIndex.from_frame(te[["pair_id", "side"]]))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rel = pd.read_parquet(C.RESULTS / "dimensionality" / "reliability.parquet")
    pw_rr = rel[rel.arm == "D + PW"].set_index("feature").reliability
    bt_half = rel[rel.arm == "D + BT"].set_index("feature").reliability
    med = {"D + PW": float(pw_rr.median()), "D + BT (half)": float(bt_half.median())}
    med["D + BT (Spearman-Brown of median)"] = 2 * med["D + BT (half)"] / (1 + med["D + BT (half)"])
    gate = {"observed": med, "paper_values": {"D + PW": 0.83, "D + BT (half)": 0.76,
                                                 "D + BT (Spearman-Brown of median)": 0.86},
            "passed": round(med["D + PW"], 2) == 0.83 and round(med["D + BT (half)"], 2) == 0.76
            and round(med["D + BT (Spearman-Brown of median)"], 2) == 0.86}
    print(f"[gate] medians {', '.join(f'{k}={v:.4f}' for k, v in med.items())}: {gate['passed']}")
    if not gate["passed"]:
        return 1

    PW, BT = test_panel("D + PW"), test_panel("D + BT")
    assert set(PW.columns) == set(BT.columns) == set(pw_rr.index) == set(bt_half.index)
    BT = BT.reindex(PW.index)
    assert not BT.isna().all(axis=1).any(), "(pair_id, side) join left unmatched exchanges"
    kept = set(C.reliable_features())

    rows = []
    for f in PW.columns:
        a, b = PW[f].to_numpy(float), BT[f].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        r_half = float(bt_half[f])
        rows.append({"feature": f, "kept_by_gate": f in kept,
                     "test_retest_PW": float(pw_rr[f]),
                     "test_retest_BT_half": r_half,
                     "test_retest_BT_spearman_brown": 2 * r_half / (1 + r_half),
                     "cross_protocol_PW_vs_BT": float(stats.spearmanr(a[ok], b[ok]).statistic),
                     "n_exchanges": int(ok.sum())})
    df = pd.DataFrame(rows).sort_values(["kept_by_gate", "cross_protocol_PW_vs_BT"],
                                        ascending=[False, False])
    df.to_csv(OUT / "reliability.csv", index=False)

    cols = ["test_retest_PW", "test_retest_BT_half", "test_retest_BT_spearman_brown",
            "cross_protocol_PW_vs_BT"]
    medians = {grp: {c: float(d[c].median()) for c in cols} | {"n": int(len(d))}
               for grp, d in (("D (29)", df), ("Dr (16, kept)", df[df.kept_by_gate]),
                              ("D minus Dr (13, dropped)", df[~df.kept_by_gate]))}
    mins = {c: {"min": float(df[c].min()), "feature": df.loc[df[c].idxmin(), "feature"]} for c in cols}
    (OUT / "reliability.json").write_text(json.dumps({
        "sanity_gate": gate, "medians": medians, "minimum": mins,
        "notes": "test-retest values read back from results/dimensionality/reliability.parquet; "
                 "cross-protocol Spearman over the 1,600 heldout exchanges, PW two-run mean vs BT, "
                 "joined on (pair_id, side)"}, indent=2))
    for g, m in medians.items():
        print(f"  {g:<26} " + "  ".join(f"{c}={v:.3f}" for c, v in m.items() if c != "n"))
    print("[18] wrote results/additional/reliability.{csv,json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

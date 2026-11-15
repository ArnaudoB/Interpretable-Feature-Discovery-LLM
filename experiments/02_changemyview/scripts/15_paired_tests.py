"""Paired tests between the arms of tab:cmv-predictive.

    python scripts/15_paired_tests.py

No refit and no API call: every contrast is computed from the per-pair predictions in
results/predictions/ (800 held-out pairs). Per contrast A - B: the two accuracies, their
difference, a 95% paired percentile bootstrap CI from the resample matrix that backs the table
(``boot_indices(800, 4000, seed=0)``) applied to the per-pair difference, an exact McNemar test
(b = A right / B wrong, c = the reverse, two-sided binomial), and Holm's adjustment across the
whole family. Also reports the number of non-zero L1 coefficients of the score arms.

Writes results/additional/paired_tests.{csv,json} (Table ``tab:rr-paired``).
"""
from __future__ import annotations

import json

import pandas as pd

from _additional import OUT, add_holm, paired_contrast
import _config as C
from core.cmv.paired import boot_indices

ARMS = ["D + PW", "Dr + PW", "D + BT", "Dr + BT", "P + PW", "P + BT", "S + PW", "Tan", "Emb.",
        "Emb. (full)", "BOW (full)", "POS (full)", "#words", "Zero--shot"]
CONTRASTS = (
    [("D + PW", b) for b in ("Tan", "Emb.", "Emb. (full)", "P + PW", "S + PW", "#words", "Dr + PW")]
    + [("Dr + PW", b) for b in ("Tan", "Emb.", "Emb. (full)", "P + PW", "S + PW", "#words")]
    + [("D + BT", "P + BT"), ("Dr + BT", "P + BT"), ("Dr + BT", "D + BT")]
)


def load_predictions() -> pd.DataFrame:
    cols, ids = {}, None
    for arm in ARMS:
        d = pd.read_parquet(C.RESULTS / "predictions" / f"{C.slug(arm)}.parquet")
        assert len(d) == 800 and d.pair_id.is_unique, arm
        if ids is None:
            ids = d.pair_id.to_numpy()
        assert (d.pair_id.to_numpy() == ids).all(), f"{arm}: pair order differs"
        cols[arm] = d.correct.to_numpy(float)
    return pd.DataFrame(cols, index=ids)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    Cm = load_predictions()
    acc = pd.read_csv(C.RESULTS / "accuracy.csv").set_index("arm")
    gate = {a: {"mean_correct": float(Cm[a].mean()), "published_acc": float(acc.loc[a, "acc"])}
            for a in ARMS}
    bad = {a: g for a, g in gate.items() if abs(g["mean_correct"] - g["published_acc"]) > 1e-12}
    print(f"[check] 14 arms share 800 pair_ids; mean(correct) == accuracy.csv acc: {not bad}")
    if bad:
        print("[check] FAILED", bad)
        return 1

    idx = boot_indices(800, 4000, seed=0)
    rows = [{"A": a, "B": b, **paired_contrast(Cm[a], Cm[b], idx)} for a, b in CONTRASTS]
    add_holm(rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "paired_tests.csv", index=False)
    for r in rows:
        print(f"  {r['A']:<8} - {r['B']:<12} {r['diff_pp']:+6.2f} pp [{r['ci_lo_pp']:+6.2f}, "
              f"{r['ci_hi_pp']:+6.2f}]  b/c={r['b']}/{r['c']}  p={r['p_mcnemar']:.3f}  "
              f"Holm={r['p_holm']:.3f}")

    nnz = {a: {"dims": int(acc.loc[a, "dims"]), "nnz": int(acc.loc[a, "nnz"]),
               "best_C": float(acc.loc[a, "best_C"])}
           for a in ("D + PW", "Dr + PW", "D + BT", "Dr + BT", "P + PW", "P + BT", "S + PW")}
    print("  nnz:", {a: v["nnz"] for a, v in nnz.items()})
    (OUT / "paired_tests.json").write_text(json.dumps({
        "sanity_gate": {"passed": True, "per_arm": gate},
        "bootstrap": "boot_indices(800, 4000, seed=0) on per-pair correct_A - correct_B; 2.5/97.5 pct",
        "test": "exact McNemar (two-sided binomial on discordant pairs), Holm across all contrasts",
        "contrasts": rows,
        "selected_model_sparsity": nnz,
    }, indent=2))
    print(f"[15] wrote {OUT.relative_to(C.EXPERIMENT)}/paired_tests.{{csv,json}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

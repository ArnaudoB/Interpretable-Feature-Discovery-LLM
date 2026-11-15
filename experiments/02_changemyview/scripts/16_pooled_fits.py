"""Pooled feature sets: do the discovered features add signal beyond the prior features?

    python scripts/16_pooled_fits.py

New L1 fits with the pipeline of ``09_paired_lr.py`` (same matched pairs, seed-42 sign deck,
GroupKFold by OP author, 13-value C grid), every fit with ``random_state=0``:

  P u D (PW)          two-run-mean panels of P+PW and D+PW side by side (45 columns)
  P u D (BT)          P+BT and D+BT side by side (45 columns)
  All interpretable   D u P u S two-run means (PW) + the #words column (87 columns)

and, in the same script and with the same ``random_state``, the reference arms D+PW, P+PW, D+BT,
P+BT. New arms are compared only with these refitted references (paired, as in step 15), never with
the stored predictions. Columns are prefixed by arm (D and S share "Confrontational tone").

The #words column is the reply word count ``path_wc`` (items table), which is the variable the
#words arm uses (``core.cmv.features`` ``words:n_words`` = ``len(text.split())``); a consistency
check verifies that a #words-only refit reproduces the stored #words predictions.

Writes results/additional/pooled_fits.json (App. ``app:reb-cmv-paired``).
"""
from __future__ import annotations

import json
import warnings

import pandas as pd

import _paths  # noqa: F401
import _config as C
from core.cmv import pairtask as PT
from core.cmv.designs import fit_select, signed_diff_design
from core.cmv.paired import average_runs, boot_indices
from _additional import OUT, add_holm, paired_contrast

warnings.filterwarnings("ignore")
RS = 0
TAN_2016 = 0.651   # quoted, not recomputed: Tan et al. (2016), root replies, full training set


def arm_panel(arm: str, prefix: str) -> pd.DataFrame:
    run_a, run_b = C.SCORE_ARMS[arm]
    S = C.panel(run_a)
    if run_b is not None:
        S = average_runs(S, C.panel(run_b))
    return S.add_prefix(prefix)


def check_same_items(cells) -> None:
    """Joining panels of different graph owners on item_id is valid only if the ids agree."""
    ref = C.items(cells[0]).set_index(["pair_id", "side"]).item_id
    for c in cells[1:]:
        other = C.items(c).set_index(["pair_id", "side"]).item_id.reindex(ref.index)
        assert (other == ref).all(), f"item ids of {c} differ from {cells[0]}"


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

    check_same_items(["pw_discovered", "bt_discovered", "pw_prior", "bt_prior", "pw_sample"])
    words = C.items("pw_discovered").set_index("item_id")[["path_wc"]].astype(float) \
        .rename(columns={"path_wc": "W:n_words"})

    P = {a: arm_panel(a, f"{a.split()[0]}:") for a in ("D + PW", "P + PW", "S + PW",
                                                         "D + BT", "P + BT")}
    panels = {
        "D + PW": P["D + PW"], "P + PW": P["P + PW"], "D + BT": P["D + BT"], "P + BT": P["P + BT"],
        "#words": words,
        "P u D (PW)": P["P + PW"].join(P["D + PW"], how="outer"),
        "P u D (BT)": P["P + BT"].join(P["D + BT"], how="outer"),
        "All interpretable (PW)": P["D + PW"].join(P["P + PW"], how="outer")
                                             .join(P["S + PW"], how="outer").join(words, how="left"),
    }
    correct, meta = {}, {}
    for arm, S in panels.items():
        cols = list(S.columns)
        assert S.columns.is_unique and not S.loc[list(mp.winner_id) + list(mp.loser_id)].isna().any().any(), arm
        r = fit_select(signed_diff_design(mp, S, cols, signs), y, train, groups, cs=cs,
                       random_state=RS)
        correct[arm] = pd.Series((r["pred"] == r["y_test"]).astype(float), index=test_ids)
        meta[arm] = {"dims": len(cols), "nnz": int(r["nnz"]), "best_C": float(r["best_C"]),
                     "acc": float(correct[arm].mean()), "n_correct": int(correct[arm].sum())}
        print(f"  {arm:<24} dims={len(cols):>3} nnz={r['nnz']:>3} C={r['best_C']:.4g} "
              f"{meta[arm]['n_correct']}/800 = {100 * meta[arm]['acc']:.2f}%")

    # Sanity gate: refitted references vs published (tolerance: about one pair).
    shipped_words = pd.read_parquet(C.RESULTS / "predictions" / "nwords.parquet").set_index("pair_id")
    gate = {}
    for arm in ("D + PW", "P + PW", "D + BT", "P + BT", "#words"):
        pub = int(round(acc_pub.loc[arm, "n_correct"]))
        gate[arm] = {"refit_n_correct": meta[arm]["n_correct"], "published_n_correct": pub,
                     "refit_acc": meta[arm]["acc"], "published_acc": float(acc_pub.loc[arm, "acc"]),
                     "within_1_pair": abs(meta[arm]["n_correct"] - pub) <= 1}
    gate["#words"]["identical_to_shipped_predictions"] = bool(
        (shipped_words.correct.reindex(test_ids).to_numpy() == correct["#words"].to_numpy()).all())
    passed = all(g["within_1_pair"] for g in gate.values()) and \
        gate["#words"]["identical_to_shipped_predictions"]
    print(f"[gate] refitted refs within 1 pair of published, #words identical: {passed}")
    for a, g in gate.items():
        print(f"    {a:<8} refit {g['refit_n_correct']} vs published {g['published_n_correct']}")
    if not passed:
        print("[gate] FAILED -- not computing contrasts (seed sweep would be required)")
        (OUT / "pooled_fits.json").write_text(json.dumps({"sanity_gate": gate}, indent=2))
        return 1

    idx = boot_indices(800, 4000, seed=0)
    pairs = [("P u D (PW)", "P + PW"), ("P u D (PW)", "D + PW"), ("P u D (BT)", "P + BT"),
             ("P u D (BT)", "D + BT"), ("All interpretable (PW)", "D + PW")]
    rows = [{"A": a, "B": b, **paired_contrast(correct[a], correct[b], idx)} for a, b in pairs]
    add_holm(rows)
    for r in rows:
        print(f"  {r['A']:<22} - {r['B']:<7} {r['diff_pp']:+6.2f} pp [{r['ci_lo_pp']:+6.2f}, "
              f"{r['ci_hi_pp']:+6.2f}] b/c={r['b']}/{r['c']} p={r['p_mcnemar']:.3f} "
              f"Holm={r['p_holm']:.3f}")

    # Descriptive headroom: share of the attainable gain over length that an arm captures.
    a_words = float(acc_pub.loc["#words", "acc"])
    refs = {"Emb. (full)": float(acc_pub.loc["Emb. (full)", "acc"]),
            "All interpretable (PW, refit)": meta["All interpretable (PW)"]["acc"]}
    headroom = {arm: {ref: (float(acc_pub.loc[arm, "acc"]) - a_words) / (acc_ref - a_words)
                      for ref, acc_ref in refs.items()}
                for arm in ("D + PW", "Dr + PW", "P + PW")}
    print("  headroom (descriptive):", json.dumps(headroom, indent=None))

    (OUT / "pooled_fits.json").write_text(json.dumps({
        "protocol": "09_paired_lr.py pipeline, fit_select(..., random_state=0) for every arm "
                    "(new and reference); contrasts vs refitted references only",
        "sanity_gate": {"passed": passed, "per_arm": gate,
                        "note": "every reference within one pair at random_state=0, so the "
                                "5-seed fallback was not triggered"},
        "fits": meta,
        "contrasts": rows,
        "headroom_descriptive": {
            "definition": "(acc - acc_#words) / (acc_ref - acc_#words); arm accuracies and "
                          "acc_#words are the published ones",
            "acc_#words": a_words, "acc_ref": refs, "share": headroom,
            "context_quoted_not_recomputed": {"Tan et al. 2016 root replies, full training "
                                              "set, different eligibility filter": TAN_2016},
        },
    }, indent=2))
    print(f"[16] wrote {OUT.relative_to(C.EXPERIMENT)}/pooled_fits.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

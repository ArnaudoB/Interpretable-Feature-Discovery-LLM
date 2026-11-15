"""HypotheSAEs and LLooM on CMV: the held-out accuracy protocol for the baseline arms. No API call.

    python scripts/22_baselines_predict.py

L1 logistic regression on the signed within-pair differences (``fit_select``: 400 train /
800 held-out pairs, GroupKFold by OP author, 13-value C grid, ``random_state=0``), accuracy with
the 95% bootstrap CI (``boot_indices(800, 4000, seed=0)``), nnz. Arms, when their scores exist:

  H + PW     pw_hsae + pw_hsae_rep, two-run mean        (results/hypothesaes)
  H-native   binary annotations, 2,400 x 29             (raw/hypothesaes/scores_native.parquet)
  H-act      SAE activations of the 29 selected neurons (reference only)
  L + PW     pw_lloom + pw_lloom_rep, two-run mean      (results/lloom)

References are refitted here under the same convention (step 16): D+PW, Dr+PW, P+PW, S+PW and
Emb. (raw/hypothesaes/embeddings.npy); check: each within +-1 pair of the stored accuracy
(results/accuracy.csv). Paired family (statistics of step 15: difference, paired bootstrap CI,
exact McNemar, Holm over the whole family):
  H+PW vs D+PW, Dr+PW, P+PW, S+PW, Emb.;  H-native vs D+PW, P+PW;
  L+PW vs D+PW, Dr+PW, P+PW;  L+PW vs H+PW.   (LLooM's own scorer is not run on CMV.)

Writes results/{hypothesaes,lloom}/predict.json, table2_rows.tex and
raw/hypothesaes/predictions.parquet (per-pair correctness, all arms). Step 13 adds these arms
to tab:cmv-predictive and tab:cmv-predictive-2; the contrasts are Table ``tab:rr-baselines-cmv``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import _baselines as B
import _config as C
from core.cmv.paired import average_runs, boot_indices
from _additional import add_holm, paired_contrast

warnings.filterwarnings("ignore")
REFS = ["D + PW", "Dr + PW", "P + PW", "S + PW"]
CONTRASTS = ([("H + PW", b) for b in ("D + PW", "Dr + PW", "P + PW", "S + PW", "Emb.")]
             + [("H-native", b) for b in ("D + PW", "P + PW")]
             + [("L + PW", b) for b in ("D + PW", "Dr + PW", "P + PW")]
             + [("L + PW", "H + PW")])


def ref_panel(arm):
    a, b = C.SCORE_ARMS[arm]
    S = C.panel(a)
    return average_runs(S, C.panel(b)) if b is not None else S


def cell_panel(a, b):
    return average_runs(C.panel((a,)), C.panel((b,)))


def register():
    reg = {}
    for base, root in (("pw_hsae", B.HS_RAW / "cells"), ("pw_lloom", B.LL_RAW / "cells")):
        for n in (base, f"{base}_rep"):
            if (root / n / "results" / "scores_test.parquet").exists():
                import os
                reg[n] = os.path.relpath(root / n, C.CELLS)
    B.register_pw(reg)
    return reg


def half_up(x: float, nd: int = 2) -> str:
    """As 13_paper_tables.half_up: accuracies are k/800, so ties are rounded up (55.625 -> 55.63)."""
    s = 10**nd
    return f"{np.floor(s * x + 0.5 + 1e-6) / s:.{nd}f}"


def tex_row(name, r):
    a, lo, hi = (half_up(100 * v) for v in (r["acc"], r["ci"][0], r["ci"][1]))
    return f"    {name} & {r['dims']} & {a}\\% \\scriptsize{{$[{lo}, {hi}]$}} \\\\"


def main() -> int:
    mp, train, groups, signs, y, cs = B.setup()
    te = mp.loc[~mp.train, "pair_id"].to_numpy()
    idx = boot_indices(800, 4000, seed=0)
    reg = register()
    acc_pub = pd.read_csv(C.RESULTS / "accuracy.csv").set_index("arm")
    ex = B.exchanges(mp)

    panels = {a: ref_panel(a) for a in REFS}
    # text-embedding-3-large vectors of the 2,400 replies (row order = exchanges.parquet)
    meta = pd.read_parquet(B.HS_RAW / "exchanges.parquet")
    assert (meta.index == ex.index).all()
    panels["Emb."] = pd.DataFrame(np.load(B.HS_RAW / "embeddings.npy"), index=ex.index)
    if {"pw_hsae", "pw_hsae_rep"} <= set(reg):
        panels["H + PW"] = cell_panel("pw_hsae", "pw_hsae_rep")
    if (B.HS_RAW / "scores_native.parquet").exists():
        panels["H-native"] = pd.read_parquet(B.HS_RAW / "scores_native.parquet")
    if (B.HS_RAW / "scores_act.parquet").exists():
        panels["H-act"] = pd.read_parquet(B.HS_RAW / "scores_act.parquet")
    if {"pw_lloom", "pw_lloom_rep"} <= set(reg):
        panels["L + PW"] = cell_panel("pw_lloom", "pw_lloom_rep")

    res, corr, gate = {}, {}, {}
    for arm, F in panels.items():
        X = B.frame_design(mp, F, signs)
        r = B.fit(X, y, train, groups, cs)
        c = (r["pred"] == r["y_test"]).astype(float)
        a, lo, hi = B.acc_ci(c)
        corr[arm] = c
        res[arm] = {"acc": a, "ci": [lo, hi], "n_correct": int(c.sum()), "nnz": r["nnz"],
                    "dims": int(X.shape[1]), "best_C": r["best_C"], "cv_acc": r["cv_acc"],
                    "nan_cells": int(np.isnan(X).sum())}
        if arm in acc_pub.index:
            d = int(c.sum()) - int(acc_pub.loc[arm, "n_correct"])
            gate[arm] = {"refit": int(c.sum()), "shipped": int(acc_pub.loc[arm, "n_correct"]),
                         "diff_pairs": d, "pass": abs(d) <= 1}
        print(f"  {arm:<9} {100 * a:6.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]  nnz {r['nnz']:>3} "
              f"/ {X.shape[1]}" + (f"  (shipped {acc_pub.loc[arm, 'n_correct']:.0f}, refit "
                                   f"{int(c.sum())})" if arm in acc_pub.index else ""))
    rows = []
    for a_, b_ in CONTRASTS:
        if a_ in corr and b_ in corr:
            rows.append({"A": a_, "B": b_, **paired_contrast(corr[a_], corr[b_], idx)})
    add_holm(rows)
    for r in rows:
        print(f"  {r['A']:<8} - {r['B']:<8} {r['diff_pp']:+5.2f} pp [{r['ci_lo_pp']:+.2f}, "
              f"{r['ci_hi_pp']:+.2f}]  b/c {r['b']}/{r['c']}  p {r['p_mcnemar']:.3f}  "
              f"Holm {r['p_holm']:.3f}")
    pd.DataFrame(corr, index=te).to_parquet(B.HS_RAW / "predictions.parquet")
    common = {"protocol": "fit_select L1, random_state=0, signed within-pair differences, "
                          "boot_indices(800, 4000, seed=0); references refitted here",
              "gate_refs_within_1_pair": gate, "arms": res, "contrasts": rows,
              "holm_family": [f"{r['A']} - {r['B']}" for r in rows],
              "not_run": {"L-native": "LLooM's own scorer is not run on CMV"}}
    B.write_json(B.HS_OUT / "predict.json", common)
    B.write_json(B.LL_OUT / "predict.json", common)
    hs = [tex_row(a, res[a]) for a in ("H + PW", "H-native", "H-act") if a in res]
    (B.HS_OUT / "table2_rows.tex").write_text(
        "% HypotheSAEs rows for tab:cmv-predictive (22_baselines_predict.py); H-act is a reference only\n"
        + "\n".join(hs) + "\n")
    if "L + PW" in res:
        (B.LL_OUT / "table2_rows.tex").write_text(
            "% LLooM rows for tab:cmv-predictive (22_baselines_predict.py)\n"
            + tex_row("L + PW", res["L + PW"]) + "\n")
    bad = [k for k, v in gate.items() if not v["pass"]]
    print(f"check: {'PASS' if not bad else 'FAIL ' + str(bad)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

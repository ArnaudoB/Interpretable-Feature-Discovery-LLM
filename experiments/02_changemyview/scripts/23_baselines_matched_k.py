"""HypotheSAEs and LLooM on CMV: matched-k accuracy and redundancy of H + PW and L + PW. No API call.

    python scripts/23_baselines_matched_k.py fits      # ~10 min, resumable; fits are shipped
    python scripts/23_baselines_matched_k.py analyse   # curves, contrasts, PR, figure

Matched-k exactly as 10b_matched_k.py: for k = 1..K, up to 50 random k-subsets of the arm's
features (all of them when C(K, k) <= 50; subset draw rng = default_rng([0, crc32(arm)])), each
fitted with the paired L1-LR of step 9 on the two-run mean panel; subset-averaged held-out
accuracy; joint bootstrap over the 800 held-out pairs and the drawn subsets (4,000 replicates,
``boot_indices(800, 4000, 0)``, one pair resample shared by every set). The new fits use
``random_state=0`` (n_jobs=2); the D + PW, Dr + PW and P + PW fits are those of step 10b
(raw/cells/matched_k/fits). Contrasts (difference = baseline - reference): H+PW vs D+PW
(k = 1..29); H+PW vs Dr+PW, P+PW (k = 1..16); L+PW vs Dr+PW, P+PW, H+PW (k = 1..4: LLooM kept
4 concepts).

Redundancy: participation ratio and effective rank with 10_dimensionality.measure (Spearman,
cross-run noise correction against the _rep cell, subset-averaged, 95% bootstrap bands), read at
k = 16 for H + PW next to the shipped D/Dr/P/S curves (results/dimensionality/curves.parquet),
and at k = 4 for every arm (L + PW has 4 features).

Writes raw/hypothesaes/matched_k/fits/*.npz, results/{hypothesaes,lloom}/matched_k.json,
results/hypothesaes/{accuracy_curves,dimensionality_curves}.parquet and
figures/cmv_matched_k_baselines.{pdf,png} (Figure ``fig:rr-matchedk``; Table
``tab:rr-baselines-cmv``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import _baselines as B
import _config as C
from core.cmv import matched_k as MK
from core.cmv.designs import signed_diff_design
from core.cmv.paired import average_runs, boot_indices

warnings.filterwarnings("ignore")
FITS = B.HS_RAW / "matched_k" / "fits"
M_SUBSETS, N_BOOT, SEED = 50, 4000, 0
NEW = {"H + PW": ("pw_hsae", "pw_hsae_rep", B.HS_RAW / "cells"),
       "L + PW": ("pw_lloom", "pw_lloom_rep", B.LL_RAW / "cells")}
SHIPPED = ["D + PW", "Dr + PW", "P + PW", "S + PW"]
CONTRASTS = [("H + PW", "D + PW"), ("H + PW", "Dr + PW"), ("H + PW", "P + PW"),
             ("L + PW", "Dr + PW"), ("L + PW", "P + PW"), ("L + PW", "H + PW")]


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), Path(__file__).parent / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def register():
    reg = {}
    for a, b, root in NEW.values():
        for n in (a, b):
            reg[n] = os.path.relpath(root / n, C.CELLS)
    B.register_pw(reg)


def tag(arm):
    return arm.replace(" + ", "").upper()


def cmd_fits() -> int:
    register()
    mp, train, groups, signs, y, cs = B.setup()
    FITS.mkdir(parents=True, exist_ok=True)
    for arm, (a, b, _) in NEW.items():
        S = average_runs(C.panel((a,)), C.panel((b,)))
        feats = list(S.columns)
        rng = np.random.default_rng([SEED, zlib.crc32(arm.encode())])
        for k in range(1, len(feats) + 1):
            subs, exact = MK.draw_subsets(feats, k, M_SUBSETS, rng)   # drawn even if cached: keeps rng in step
            f = FITS / f"{tag(arm)}_k{k:02d}.npz"
            if f.exists():
                continue
            corr = []
            for sub in subs:
                r = B.fit(signed_diff_design(mp, S, sub, signs), y, train, groups, cs)
                corr.append((r["pred"] == r["y_test"]).astype(np.int8))
            np.savez(f, correct=np.array(corr), exact=exact, subsets=json.dumps(subs))
            print(f"  {arm} k={k:>2}: {len(subs)} subsets, mean acc {np.mean(corr):.4f}", flush=True)
    return 0


def load_new(arm):
    corr, exact = {}, {}
    for f in sorted(FITS.glob(f"{tag(arm)}_k*.npz")):
        z = np.load(f)
        k = int(f.stem.split("_k")[1])
        corr[k], exact[k] = z["correct"], bool(z["exact"])
    return corr, exact


def cmd_analyse() -> int:
    register()
    m10b = _load("10b_matched_k.py")
    fits = {a: m10b.load_fits(a) for a in SHIPPED} | {a: load_new(a) for a in NEW}
    idx = boot_indices(800, N_BOOT, SEED)
    curves = pd.concat([MK.marginal_curve(c, e, idx, seed=SEED).assign(arm=a)
                        for a, (c, e) in fits.items()], ignore_index=True)
    curves.to_parquet(B.HS_OUT / "accuracy_curves.parquet", index=False)
    out = {"protocol": __doc__.split("\n\n")[1], "contrasts": {}, "accuracy_at_k": {}}
    for a in fits:
        c = curves[curves.arm == a].set_index("k")
        out["accuracy_at_k"][a] = {int(k): [float(c.acc[k]), float(c.lo[k]), float(c.hi[k])]
                                   for k in (1, 4, 8, 16, int(c.index.max())) if k in c.index}
    for a, b in CONTRASTS:
        ks = sorted(set(fits[a][0]) & set(fits[b][0]))
        corr = {(arm, k): fits[arm][0][k] for arm in (a, b) for k in ks}
        exact = {(arm, k): fits[arm][1][k] for arm in (a, b) for k in ks}
        curve, D = MK.matched_k_bootstrap(corr, exact, (a, b), idx, seed=SEED)
        kk = curve.k.tolist()
        s = {"difference": f"{a} minus {b}", "k": [kk[0], kk[-1]],
             "mean_over_k": MK.summarize(curve, D),
             "at_kmax": MK.summarize(curve, D, cols=[len(kk) - 1]),
             "k_simul_excludes_0": curve.loc[(curve.hi_simul < 0) | (curve.lo_simul > 0), "k"].tolist(),
             "k_pointwise_excludes_0": curve.loc[(curve.hi < 0) | (curve.lo > 0), "k"].tolist(),
             "delta_by_k": dict(zip(map(int, kk), map(float, curve.delta)))}
        out["contrasts"][f"{a} - {b}"] = s
        p = s["mean_over_k"]
        print(f"  {a} - {b}: mean over k={kk[0]}..{kk[-1]} {100 * p['estimate']:+.2f} "
              f"[{100 * p['lo']:+.2f}, {100 * p['hi']:+.2f}]; at k={kk[-1]} "
              f"{100 * s['at_kmax']['estimate']:+.2f} [{100 * s['at_kmax']['lo']:+.2f}, "
              f"{100 * s['at_kmax']['hi']:+.2f}]")

    # redundancy: 10_dimensionality.measure with the new arms injected
    m10 = _load("10_dimensionality.py")
    m10.ARMS = {"H + PW": (("pw_hsae",), "pw", ("pw_hsae_rep",)),
                "L + PW": (("pw_lloom",), "pw", ("pw_lloom_rep",))}
    n_boot = int(C.cfg()["dimensionality"]["n_boot"])
    rows, cur = [], []
    for arm in m10.ARMS:
        r, _, cv = m10.measure(arm, 0, n_boot)
        rows.append(r)
        cur += cv
    cur = pd.DataFrame(cur)
    cur.to_parquet(B.HS_OUT / "dimensionality_curves.parquet", index=False)
    shipped = pd.read_parquet(C.RESULTS / "dimensionality" / "curves.parquet")
    allc = pd.concat([shipped[shipped.arm.isin(SHIPPED)], cur], ignore_index=True)
    red = {}
    for kread in (4, 16):
        red[f"k{kread}"] = {f"{a} {met}": [float(v.value.iloc[0]), float(v.ci_lo.iloc[0]), float(v.ci_hi.iloc[0])]
                            for (a, met), g in allc.groupby(["arm", "metric"])
                            if not (v := g[g.k == kread]).empty}
    out["redundancy"] = {"summary": rows, "at_k": red,
                         "note": "noise-corrected PR / effective rank, value [95% band]; shipped "
                                 "rows from results/dimensionality/curves.parquet"}
    B.write_json(B.HS_OUT / "matched_k.json", out)
    B.write_json(B.LL_OUT / "matched_k.json", out)
    figure(curves, allc)
    return 0


def figure(acc, pr):
    sys.path.insert(0, str(C.EXPERIMENT / "figures"))
    import matplotlib.pyplot as plt
    from paper_style import BLUE, FULL_W, PURPLE, RED, apply_style, save
    apply_style()
    AMBER, GREEN, GREY = "#C4861C", "#2E8B57", "#555555"
    dash = (0, (4, 1.6))
    style = {"D + PW": (BLUE, dash, "D + PW"), "Dr + PW": (AMBER, dash, r"D$_{\mathrm{r}}$ + PW"),
             "P + PW": (RED, dash, "P + PW"), "S + PW": (PURPLE, dash, "S + PW"),
             "H + PW": (GREEN, "-", "H + PW (HypotheSAEs)"), "L + PW": (GREY, "-", "L + PW (LLooM)")}
    words = 100 * float(pd.read_csv(C.RESULTS / "accuracy.csv").set_index("arm").loc["#words", "acc"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.9))
    p = pr[pr.metric == "pr"]
    for arm, (col, ls, lab) in style.items():
        d = p[p.arm == arm].sort_values("k")
        ax1.fill_between(d.k, d.ci_lo, d.ci_hi, color=col, alpha=0.13, lw=0)
        ax1.plot(d.k, d.value, color=col, ls=ls, lw=1.3, label=lab)
        d = acc[acc.arm == arm].sort_values("k")
        ax2.fill_between(d.k, 100 * d.lo, 100 * d.hi, color=col, alpha=0.06, lw=0)
        ax2.plot(d.k, 100 * d.acc, color=col, ls=ls, lw=1.3)
    kmax = int(acc.k.max())
    ax1.plot([1, kmax], [1, kmax], color="0.6", lw=0.6, ls=":")
    ax1.set_ylim(0, None)
    ax1.set_ylabel("Participation ratio\n(noise-corrected)")
    ax2.axhline(words, color="0.6", lw=0.6, ls=":")
    ax2.set_ylabel("Held-out accuracy (%)")
    for ax in (ax1, ax2):
        ax.set_xlim(1, kmax)
        ax.set_xticks(sorted({1, 4, 16, 29, kmax}))
        ax.set_xlabel("Number of features")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(*ax1.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=7)
    save(fig, C.FIGURES, "cmv_matched_k_baselines")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fits", "analyse", "figure"])
    a = ap.parse_args()
    if a.what == "figure":       # redraw from the saved curves (no refit, no bootstrap)
        shipped = pd.read_parquet(C.RESULTS / "dimensionality" / "curves.parquet")
        allc = pd.concat([shipped[shipped.arm.isin(SHIPPED)],
                          pd.read_parquet(B.HS_OUT / "dimensionality_curves.parquet")], ignore_index=True)
        figure(pd.read_parquet(B.HS_OUT / "accuracy_curves.parquet"), allc)
        return 0
    return cmd_fits() if a.what == "fits" else cmd_analyse()


if __name__ == "__main__":
    raise SystemExit(main())

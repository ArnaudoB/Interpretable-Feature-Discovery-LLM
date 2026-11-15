"""Length-adjusted feature effectiveness.

    python scripts/17_length_adjusted.py

fig:cmv-win-rates reports, per feature, the fraction of the 800 heldout pairs in which the
Delta-winning reply scores higher; reply length alone reaches 59.3%. This script asks whether the
features' ranking and significance survive adjusting for length.

Panels (29 features each):
  PW  exactly the panel of ``11_win_rates.py``: ``pw_discovered_full`` + ``pw_dropped_full``
  BT  ``bt_discovered`` + ``bt_dropped`` (one item graph, checked by ``items_for``)

Length is the reply word count ``path_wc`` of the panel's own item table. It is the variable of
the #words arm (``core.cmv.features`` ``len(text.split())``) and of ``length_reference``; its log
is used here.

Per feature k, on the heldout pairs with the shared balanced seed-42 signs and y = 1[sign = +1]:
  unadjusted  logit P(y=1) = b_k * sign*dz_k
  adjusted    logit P(y=1) = b_k * sign*dz_k + b_len * sign*dlog(words)
no intercept, unpenalised maximum likelihood, 95% Wald intervals. dz_k is the winner - loser
difference of feature k divided by its SD over the 1,600 heldout exchanges; pairwise-complete per
feature, as in ``win_rate_table``. BH q across the 29 features within each model.

The logit is a small Newton solver (``logit_mle``, no statsmodels dependency); its
coefficients are checked here against sklearn's unpenalised LogisticRegression.

Writes results/additional/length_adjusted.{csv,json} and figures/length_adjusted.pdf
(Figure ``fig:rr-length``).
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

import _paths  # noqa: F401
import _config as C
from core.cmv import pairtask as PT
from core.cmv.win_rates import length_reference, matched_pair_diffs, panel_scores, win_rate_table

warnings.filterwarnings("ignore")
OUT = C.RESULTS / "additional"
FIG = C.FIGURES
PANELS = {"PW": ("pw_discovered_full", "pw_dropped_full"), "BT": ("bt_discovered", "bt_dropped")}


def logit_mle(X: np.ndarray, y: np.ndarray, tol: float = 1e-10, max_iter: int = 100):
    """Unpenalised logistic regression by Newton-Raphson; returns (beta, se, z, p)."""
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(X @ b)))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    mu = 1.0 / (1.0 + np.exp(-(X @ b)))
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))))
    z = b / se
    return b, se, z, 2 * stats.norm.sf(np.abs(z))


def bh(p) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


def analyse(method: str, cells, sign_of: pd.Series):
    S = panel_scores([C.cell(c) for c in cells])
    items = C.items_for(*cells)
    diffs = matched_pair_diffs(S, items)
    wr = win_rate_table(diffs).set_index("feature")

    te = items[items.split == "test"]
    assert len(te) == 1600
    S_te = S.loc[te.item_id]
    sd = S_te.std(ddof=1)                                   # SD over the heldout exchanges
    w = te[te.delta == 1].set_index("pair_id")
    l = te[te.delta == 0].set_index("pair_id").reindex(w.index)
    assert (w.index == diffs.index).all()
    dlog = np.log(w.path_wc.to_numpy(float)) - np.log(l.path_wc.to_numpy(float))
    s = sign_of.reindex(diffs.index).to_numpy(float)
    assert np.isin(s, (-1, 1)).all()
    y = (s == 1).astype(float)
    loglen = pd.Series(np.log(te.path_wc.to_numpy(float)), index=te.item_id.to_numpy())

    rows = []
    for f in S.columns:
        dz = diffs[f].to_numpy(float) / sd[f]
        ok = np.isfinite(dz)
        X1 = (s * dz)[ok, None]
        X2 = np.column_stack([s * dz, s * dlog])[ok]
        b1, se1, _, p1 = logit_mle(X1, y[ok])
        b2, se2, _, p2 = logit_mle(X2, y[ok])
        chk = LogisticRegression(penalty=None, fit_intercept=False, tol=1e-12, max_iter=10000) \
            .fit(X2, y[ok]).coef_[0]
        assert np.allclose(chk, b2, atol=1e-5), (f, chk, b2)
        col = S_te[f].to_numpy(float)
        okc = np.isfinite(col)
        rho_len = stats.spearmanr(col[okc], loglen.to_numpy()[okc]).statistic
        rows.append({"method": method, "feature": f, "n": int(ok.sum()),
                     "win_rate": float(wr.loc[f, "win_rate"]), "win_rate_q": float(wr.loc[f, "q"]),
                     "b_unadj": b1[0], "b_unadj_lo": b1[0] - 1.96 * se1[0],
                     "b_unadj_hi": b1[0] + 1.96 * se1[0], "p_unadj": p1[0],
                     "b_adj": b2[0], "b_adj_lo": b2[0] - 1.96 * se2[0],
                     "b_adj_hi": b2[0] + 1.96 * se2[0], "p_adj": p2[0],
                     "b_len": b2[1], "b_len_lo": b2[1] - 1.96 * se2[1],
                     "b_len_hi": b2[1] + 1.96 * se2[1], "p_len": p2[1],
                     "spearman_with_log_length": float(rho_len)})
    df = pd.DataFrame(rows)
    df["q_unadj"] = bh(df.p_unadj)
    df["q_adj"] = bh(df.p_adj)
    return df, S, items, diffs


def summary(df: pd.DataFrame) -> dict:
    sig0, sig1 = df.q_unadj < 0.05, df.q_adj < 0.05
    changed = df[(sig0 != sig1) | (np.sign(df.b_unadj) != np.sign(df.b_adj))]
    return {
        "n_features": int(len(df)),
        "rank_corr_raw_effectiveness_vs_b_adj": {
            "spearman": float(stats.spearmanr(df.win_rate, df.b_adj).statistic),
            "kendall": float(stats.kendalltau(df.win_rate, df.b_adj).statistic)},
        "rank_corr_b_unadj_vs_b_adj": {
            "spearman": float(stats.spearmanr(df.b_unadj, df.b_adj).statistic),
            "kendall": float(stats.kendalltau(df.b_unadj, df.b_adj).statistic)},
        "n_bh05_unadjusted": int(sig0.sum()), "n_bh05_adjusted": int(sig1.sum()),
        "n_bh05_win_rate_sign_test": int((df.win_rate_q < 0.05).sum()),
        "changed_significance_or_sign": [
            {"feature": r.feature, "q_unadj": r.q_unadj, "q_adj": r.q_adj, "b_unadj": r.b_unadj,
             "b_adj": r.b_adj} for r in changed.itertuples()],
        "median_spearman_with_log_length": float(df.spearman_with_log_length.median()),
        "median_b_len": float(df.b_len.median()),
        "median_ratio_b_adj_over_b_unadj": float((df.b_adj / df.b_unadj).median()),
    }


def figure(df: pd.DataFrame) -> None:
    sys.path.insert(0, str(C.FIGURES))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import paper_style as ps
    ps.apply_style()
    d = df[df.method == "PW"]
    sig = d.q_adj < 0.05
    fig, ax = plt.subplots(figsize=(ps.HALF_W * 1.3, ps.HALF_W * 1.1))
    ax.errorbar(d.win_rate, d.b_adj, yerr=[d.b_adj - d.b_adj_lo, d.b_adj_hi - d.b_adj],
                fmt="none", ecolor=ps.GREY, lw=0.5, zorder=1)
    ax.scatter(d.win_rate[sig], d.b_adj[sig], s=14, color=ps.BLUE, zorder=3,
               label="BH $q<0.05$ (length-adjusted)")
    ax.scatter(d.win_rate[~sig], d.b_adj[~sig], s=14, facecolors="white", edgecolors=ps.BLUE,
               lw=0.8, zorder=3, label="not significant")
    ax.axhline(0, color=ps.GREY, lw=0.5)
    ax.axvline(0.5, color=ps.GREY, lw=0.5)
    ax.set_xlabel("raw effectiveness (win rate, Fig. 3)")
    ax.set_ylabel(r"length-adjusted $b_k$ (per SD)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "length_adjusted.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    task = C.cfg()["task"]
    mp = C.matched_pairs()
    sign_of = pd.Series(PT.assign_signs(mp, seed=int(task["seed"])), index=mp.pair_id.to_numpy())

    dfs, gate = [], {}
    for method, cells in PANELS.items():
        df, S, items, diffs = analyse(method, cells, sign_of)
        dfs.append(df)
        if method == "PW":
            ref = pd.read_csv(C.RESULTS / "win_rates.csv")
            meta = json.loads((C.RESULTS / "win_rates_meta.json").read_text())
            tab = win_rate_table(diffs)
            tab["cell"] = tab.feature.map(S.attrs["source"])
            num = ["win_rate", "lo", "hi", "p", "q", "n", "n_tie"]
            same = list(tab.feature) == list(ref.feature) and \
                np.allclose(tab[num].to_numpy(float), ref[num].to_numpy(float), rtol=0, atol=1e-12)
            lr = length_reference(items)
            gate = {"win_rates_csv_reproduced": bool(same),
                    "length_reference": lr, "published_length_reference": meta["length_reference_win_rate"],
                    "length_reference_equal": lr == meta["length_reference_win_rate"]}
            print(f"[check] win_rates.csv reproduced: {same}; length ref {lr} vs "
                  f"{meta['length_reference_win_rate']}")
            if not (same and gate["length_reference_equal"]):
                print("[check] FAILED")
                return 1
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(OUT / "length_adjusted.csv", index=False)

    pw, bt = (df[df.method == m].set_index("feature") for m in ("PW", "BT"))
    common = pw.index.intersection(bt.index)
    out = {"sanity_gate": gate,
           "length_variable": "log(path_wc): reply word count of the panel's item table; the same "
                              "variable as the #words arm (len(text.split())) and length_reference",
           "model": "unpenalised logit, no intercept, y=1[sign=+1], x=sign*dz_k (+ sign*dlog words); "
                    "Wald 95% CI; BH over 29 features; pairwise-complete",
           "per_method": {m: summary(df[df.method == m]) for m in ("PW", "BT")},
           "across_methods": {"n_common_features": int(len(common)),
                              "spearman_b_adj_PW_vs_BT": float(stats.spearmanr(
                                  pw.loc[common, "b_adj"], bt.loc[common, "b_adj"]).statistic)}}
    (OUT / "length_adjusted.json").write_text(json.dumps(out, indent=2))
    for m, s in out["per_method"].items():
        print(f"  {m}: BH<.05 {s['n_bh05_unadjusted']} -> {s['n_bh05_adjusted']}; "
              f"rho(raw, b_adj) = {s['rank_corr_raw_effectiveness_vs_b_adj']['spearman']:.3f}; "
              f"rho(b_unadj, b_adj) = {s['rank_corr_b_unadj_vs_b_adj']['spearman']:.3f}; "
              f"changed: {[c['feature'] for c in s['changed_significance_or_sign']]}")
    print(f"  across methods: {out['across_methods']}")
    figure(df)
    print("[17] wrote results/additional/length_adjusted.{csv,json}, figures/length_adjusted.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

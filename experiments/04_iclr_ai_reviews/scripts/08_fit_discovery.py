"""Step 08: the gated Bradley-Terry fit on the discovery graph, the kappa/rho gate, D and Dr.

    python scripts/08_fit_discovery.py [--sandwich]

As CMV step 04: tally each comparison into ``X in {-1,0,+1}^(T x K)``
(``core.fit.build_X``), fit the gated symmetric model on every taxonomy criterion
(``core.model.gated.fit_model``), compute identification kappa and reliability rho
(``core.fit.kappa_rho``), and keep ``kappa <= model.kappa_max`` (50) and ``rho > 0.75``.
The Experiment 1 gate (kappa <= 10) is reported as a sensitivity variant.

* **D** = every criterion except "Other" and the singletons (one cited dimension). D is what
  Jev scores (D+J); no gate is applied to it.
* **Dr** = the criteria of D passing the primary gate (Dr+J is a column subset of D+J).

The discovery set's labels are not used here. As a report-only diagnostic (not used for any
selection), each criterion's discovery-set AUC for the AI label is written alongside.

Writes results/fit/{criterion_diagnostics.parquet, scores_ungated.parquet, scores_Dr.parquet,
fit_summary.json[, criterion_gamma_sandwich.csv]} and results/features/{D,Dr,Dr_k10}.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import _config as C
from core.fit import build_X, eff_rank, kappa_rho
from core.model.gated import fit_model

Z95 = 1.959963984540054


def features_json(crits: list[dict], source: str) -> dict:
    return {"n_features": len(crits), "source": source,
            "criteria": [{"name": c["name"], "definition": c["definition"]} for c in crits]}


def auc(x, y) -> float:
    from scipy.stats import rankdata
    r = rankdata(x)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sandwich", action="store_true")
    a = ap.parse_args()
    m = C.cfg()["model"]
    phrases = pd.read_parquet(C.DISC / "phrases.parquet")
    pairs = np.load(C.DISC / "pairs.npy")
    p2i = {str(p): i for i, p in enumerate(json.loads((C.DISC / "pair_order.json").read_text()))}
    eidx = json.loads((C.DISC / "essay_index.json").read_text())
    n = len(eidx)
    ids = [iid for iid, _ in sorted(eidx.items(), key=lambda kv: kv[1])]
    crits = C.read_json(C.TAXO / "criteria.json")
    mapping = C.read_json(C.TAXO / "mapping.json")
    names = [c["name"] for c in crits]
    K = len(names)
    X = build_X(phrases, {nm: names.index(c) for nm, c in mapping.items()}, K, p2i)
    ridge = float(m["ridge"])
    print(f"[fit] K={K} criteria, T={X.shape[0]} comparisons, n={n} reviews; citation rate {(X != 0).mean():.3f}")
    fit = fit_model(X, pairs, K=K, n=n, ridge=ridge, tol=float(m["tol"]), max_iter=int(m["max_iter"]))
    kappa, rho = kappa_rho(fit, X, pairs, n, ridge)
    thr = float(m["rho_threshold"])
    keep = (kappa <= float(m["kappa_max"])) & (rho > thr)
    keep10 = (kappa <= float(m["kappa_max_sensitivity"])) & (rho > thr)
    in_D = np.array([not c["is_other"] and not c["is_singleton"] for c in crits])
    items = pd.read_parquet(C.SPLITS / "discovery_items.parquet").set_index("item_id")
    y = items.loc[ids, "label"].to_numpy()
    diag = pd.DataFrame({"criterion": names, "kappa": kappa, "rho": rho, "keep": keep, "keep_k10": keep10,
                         "in_D": in_D, "n_dims": [c["n_dims"] for c in crits],
                         "n_cite": [c["n_cite"] for c in crits], "citation_rate": (X != 0).mean(0),
                         "gamma": fit.gamma,
                         "discovery_auc_ai_report_only": [auc(fit.s[:, k], y) for k in range(K)]})
    C.FIT.mkdir(parents=True, exist_ok=True)
    diag.to_parquet(C.FIT / "criterion_diagnostics.parquet", index=False)
    ung = pd.DataFrame(fit.s, columns=names)
    ung.insert(0, "item_id", ids)
    ung.to_parquet(C.FIT / "scores_ungated.parquet", index=False)
    if a.sandwich:
        from core.model.sandwich import gamma_beta_V
        V = gamma_beta_V(fit.s, np.asarray(fit.gamma, float), float(fit.beta), X, pairs, ridge)
        se = np.sqrt(np.clip(np.diag(V), 0.0, None))
        diag.assign(se_gamma=se[:K], gamma_lo=fit.gamma - Z95 * se[:K],
                    gamma_hi=fit.gamma + Z95 * se[:K]).to_csv(C.FIT / "criterion_gamma_sandwich.csv", index=False)

    D = [c for c, d in zip(crits, in_D) if d]
    Dr = [c for c, d, k in zip(crits, in_D, keep) if d and k]
    Dr10 = [c for c, d, k in zip(crits, in_D, keep10) if d and k]
    kept_idx = [i for i in range(K) if in_D[i] and keep[i]]
    er = float("nan")
    if kept_idx:
        f2 = fit_model(X[:, kept_idx], pairs, K=len(kept_idx), n=n, ridge=ridge, tol=float(m["tol"]),
                       max_iter=int(m["max_iter"]))
        sc = pd.DataFrame(f2.s, columns=[names[i] for i in kept_idx])
        sc.insert(0, "item_id", ids)
        sc.to_parquet(C.FIT / "scores_Dr.parquet", index=False)
        er = eff_rank(f2.s) if len(kept_idx) > 1 else 1.0
    C.FEATURES.mkdir(parents=True, exist_ok=True)
    C.write_json(C.FEATURES / "D.json", features_json(D, "taxonomy minus Other and singletons (ungated)"))
    C.write_json(C.FEATURES / "Dr.json", features_json(Dr, f"D with kappa<={m['kappa_max']} and rho>{thr}"))
    C.write_json(C.FEATURES / "Dr_k10.json", features_json(Dr10, f"D with kappa<={m['kappa_max_sensitivity']} and rho>{thr}"))
    summ = {"K_total": K, "n_D": len(D), "n_Dr": len(Dr), "n_Dr_k10": len(Dr10),
            "D": [c["name"] for c in D], "Dr": [c["name"] for c in Dr], "Dr_k10": [c["name"] for c in Dr10],
            "n_other_or_singleton": int((~in_D).sum()), "n_kept_all_criteria": int(keep.sum()),
            "beta": float(fit.beta), "converged": bool(fit.converged), "eff_rank_Dr": er,
            "kappa_max": float(m["kappa_max"]), "rho_threshold": thr,
            "n_pairs": int(X.shape[0]), "n_reviews": n, "citation_rate": float((X != 0).mean())}
    C.write_json(C.FIT / "fit_summary.json", summ)
    print(f"[fit] beta={fit.beta:+.4f}; D={len(D)}, Dr={len(Dr)} (kappa<={m['kappa_max']}, rho>{thr}), "
          f"Dr(kappa<=10)={len(Dr10)}; converged={fit.converged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

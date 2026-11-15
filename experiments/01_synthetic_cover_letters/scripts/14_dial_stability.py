"""Per-dial stability of the dial recovery, with discovery re-run in every bootstrap replicate.

    python scripts/14_dial_stability.py

16/16 dials tracked is the full-data point estimate. This re-runs, without changing them, the
replicate loops of
  * ``08b_bootstrap_taxonomy.py``      Ours, matching resampling, per-replicate taxonomy
                                       (taxo_boot_groupings.json; 49 usable replicates; its
                                       ``kept >= 16`` guard is kept)
  * ``08d_bootstrap_ours_letters.py``  Ours, letter resampling, per-replicate taxonomy
                                       (letterboot_groupings.json; 50 replicates)
  * ``08_bootstrap.py``                Direct LLM, letter resampling (50 replicates)
and saves, per replicate and per dial, max_k |r_kd| and the tracked flag (max_k |r_kd| > tau).
Tracked needs no semantic matching, so no embedding is looked up.

Consistency check: per-replicate Tracked recomputed from the per-dial flags equals the SF of
bootstrap_discovery_counts.json, bootstrap_ours_letters.json and tab_runvar.json.

Writes results/additional/dial_stability{,_per_replicate}.csv and .json (Table ``tab:rr-dials``).
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import yaml

from _additional import OUT, RES, ROOT, load_module
from core import metrics
from core.fit import build_X, kappa_rho
from core.model.gated import fit_model
from dataset.groundtruth import build_ground_truth, relevant_dials

ARMS = {"ours_matchings": "Ours (matching resampling, 08b)",
        "ours_letters": "Ours (letter resampling, 08d)",
        "direct_llm_letters": "Direct LLM (letter resampling, 08)"}


def cof_from(crits, norms):
    return {norms[mem["index"]]: ci for ci, g in enumerate(crits)
            for mem in g.get("members", []) if 0 <= mem["index"] < len(norms)}


def main() -> int:
    warnings.filterwarnings("ignore", message=".*gradient.*")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    m = cfg["model"]
    ridge, tol, mi = float(m["ridge"]), float(m["tol"]), int(m["max_iter"])
    kmax, rthr = float(m["kappa_max"]), float(m["rho_threshold"])
    tau = float(cfg["metrics"]["tau"])
    phrases = pd.read_parquet(RES / "phrases.parquet")
    pairs = np.load(RES / "pairs.npy")
    pair_order = json.loads((RES / "pair_order.json").read_text())
    p2i = {str(p): i for i, p in enumerate(pair_order)}
    eidx = json.loads((RES / "essay_index.json").read_text())
    n = len(eidx)
    id2l = {i: lid for lid, i in eidx.items()}
    ak = pd.read_parquet(RES / "answer_key.parquet").set_index("letter_id")
    dials = relevant_dials(ak)
    G = build_ground_truth(ak)

    def fit(Xs, ps, K, nn):
        return fit_model(Xs, ps, K=K, n=nn, ridge=ridge, tol=tol, max_iter=mi)

    recs = []                                   # one row per (arm, replicate, dial)

    def record(arm, b, per_dial):
        for d in dials:
            recs.append({"arm": arm, "b": b, "dial": d, "max_abs_r": float(per_dial[d]),
                         "tracked": bool(per_dial[d] > tau)})

    # ---- 08b: Ours, matchings ------------------------------------------------------- #
    sel = json.loads((RES / "gated/taxo_boot_sel.json").read_text())
    doc = json.loads((RES / "gated/taxo_boot_groupings.json").read_text())
    groupings = {int(k): v for k, v in doc["groupings"].items()}
    per_match = len(pairs) // int(cfg["graph"]["n_matchings"])
    for b in sorted(groupings):
        crits = groupings[b]
        K = len(crits)
        X_full = build_X(phrases, cof_from(crits, sel["norms"][b]), K, p2i)
        idx = np.concatenate([np.arange(p * per_match, (p + 1) * per_match) for p in sel["sels"][b]])
        Xb, pb = X_full[idx], pairs[idx]
        f0 = fit(Xb, pb, K, n)
        kap, rho = kappa_rho(f0, Xb, pb, n, ridge)
        keep = [i for i in range(K) if (kap[i] <= kmax and rho[i] > rthr)]
        if len(keep) >= len(dials):
            fr = fit(Xb[:, keep], pb, len(keep), n)
            F = pd.DataFrame(fr.s, columns=[crits[i]["name"] for i in keep],
                             index=[id2l[i] for i in range(n)])
            F = F.loc[:, ~F.columns.duplicated()]
            record("ours_matchings", b, metrics.statistical_recovery(F, G.loc[F.index, dials], tau)[2])
        print(f"  [08b] b={b:02d} kept={len(keep)}", end="\r", flush=True)
    print()

    # ---- 08d: Ours, letters, per-replicate taxonomy --------------------------------- #
    lbd = json.loads((RES / "gated/letterboot_groupings.json").read_text())
    lb_g = {int(k): v for k, v in lbd["groupings"].items()}
    lb_n = {int(k): v for k, v in lbd["norms"].items()}
    resamp = json.loads((RES / "gated/m1_boot_resamples.json").read_text())
    letter_ids, resamples = resamp["letter_ids"], resamp["resamples"]
    for b, draw in enumerate(resamples):
        if b not in lb_g:
            continue
        drawn = [letter_ids[i] for i in draw]
        inset = np.bincount([eidx[l] for l in drawn], minlength=n) > 0
        idx = np.flatnonzero(inset[pairs[:, 0]] & inset[pairs[:, 1]])
        crits = lb_g[b]
        K = len(crits)
        X_b = build_X(phrases, cof_from(crits, lb_n[b]), K, p2i)
        names_all = [c["name"] for c in crits]
        ctext_b = {c["name"]: f"{c['name']}. {c.get('definition', '')}" for c in crits}
        sub = np.flatnonzero(inset)
        remap = np.full(n, -1, dtype=int)
        remap[sub] = np.arange(len(sub))
        Xb, pb = X_b[idx], remap[pairs[idx]]
        f0 = fit(Xb, pb, K, len(sub))
        kap, rho = kappa_rho(f0, Xb, pb, len(sub), ridge)
        keep = [i for i in range(K) if (kap[i] <= kmax and rho[i] > rthr)]
        if len(keep) < 2:
            continue
        fr = fit(Xb[:, keep], pb, len(keep), len(sub))
        names = [names_all[i] for i in keep]
        S = pd.DataFrame(fr.s, columns=names, index=[id2l[g] for g in sub])
        S = S[list({c: ctext_b[c] for c in names if c in ctext_b})]
        F = S.loc[drawn].reset_index(drop=True)
        Gc = G.loc[drawn, dials].reset_index(drop=True)
        record("ours_letters", b, metrics.statistical_recovery(F, Gc, tau)[2])
        print(f"  [08d] b={b:02d} kept={len(keep)}", end="\r", flush=True)
    print()

    # ---- 08: Direct LLM, letters --------------------------------------------------- #
    b08 = load_module("08_bootstrap.py", "boot08")
    rubrics = json.loads((RES / "gated/m1_boot_rubrics.json").read_text())
    scores = b08._parse_m1_scores(ROOT)
    B = int(cfg["bootstrap"]["B"])
    m1_b = []
    for b in range(min(B, len(resamples))):
        dims = list({f["name"]: None for f in rubrics[str(b)]})
        sc_b = scores.get(b, {})
        table = pd.DataFrame({lid: sc_b.get(lid, {}) for lid in sc_b}).T.reindex(columns=dims)
        drawn = [letter_ids[i] for i in resamples[b] if letter_ids[i] in table.index]
        if len(drawn) < 20:
            continue
        F = table.loc[drawn].reset_index(drop=True).astype(float)
        Gc = G.loc[drawn, dials].reset_index(drop=True)
        record("direct_llm_letters", b, metrics.statistical_recovery(F, Gc, tau)[2])
        m1_b.append(b)

    df = pd.DataFrame(recs)

    # ---- sanity gate ------------------------------------------------------------------ #
    sf = df.groupby(["arm", "b"]).tracked.mean()
    ship_b = {r["b"]: r["SF"] for r in json.loads((RES / "bootstrap_discovery_counts.json")
                                                   .read_text())["per_replicate"] if "SF" in r}
    ship_d = {r["b"]: r["SF"] for r in json.loads((RES / "bootstrap_ours_letters.json")
                                                   .read_text())["per_replicate"]}
    m1_rows = json.loads((RES / "tab_runvar.json").read_text())["M1_per_replicate"]
    ship_m = {b: r["SF"] for b, r in zip(m1_b, m1_rows)} if len(m1_rows) == len(m1_b) else {}
    gate = {}
    for arm, ship in (("ours_matchings", ship_b), ("ours_letters", ship_d),
                      ("direct_llm_letters", ship_m)):
        mine = sf.loc[arm].to_dict()
        mism = {b: (mine.get(b), ship.get(b)) for b in set(mine) | set(ship)
                if mine.get(b) is None or ship.get(b) is None or abs(mine[b] - ship[b]) > 1e-12}
        gate[arm] = {"n_replicates": len(mine), "n_shipped": len(ship), "mismatches": mism,
                     "passed": not mism and len(ship) > 0}
    ok = all(g["passed"] for g in gate.values())
    print(f"[check] per-replicate Tracked == shipped SF: {ok}  "
          f"{ {a: (g['n_replicates'], len(g['mismatches'])) for a, g in gate.items()} }")
    df.to_csv(OUT / "dial_stability_per_replicate.csv", index=False)
    if not ok:
        (OUT / "dial_stability.json").write_text(json.dumps({"sanity_gate": gate}, indent=2,
                                                               default=str))
        return 1

    freq = df.pivot_table(index="dial", columns="arm", values="tracked", aggfunc="mean")[list(ARMS)]
    mr = df.pivot_table(index="dial", columns="arm", values="max_abs_r", aggfunc="median")[list(ARMS)]
    tab = freq.add_prefix("track_freq_").join(mr.add_prefix("median_max_abs_r_"))
    tab.to_csv(OUT / "dial_stability.csv")
    n_tracked = df.groupby(["arm", "b"]).tracked.sum()
    dist = {a: {int(k): int(v) for k, v in n_tracked.loc[a].value_counts().sort_index(ascending=False).items()}
            for a in ARMS}
    missed = json.loads((RES / "tracked_dials.json").read_text())["M1"]["missed"]
    out = {"arms": ARMS, "tau": tau, "sanity_gate": gate,
           "n_dials_tracked_distribution": dist,
           "share_replicates_16_of_16": {a: float((n_tracked.loc[a] == 16).mean()) for a in ARMS},
           "mean_dials_tracked": {a: float(n_tracked.loc[a].mean()) for a in ARMS},
           "direct_llm_full_run_missed_dials": {d: {a: float(freq.loc[d, a]) for a in ARMS}
                                                for d in missed},
           "per_dial_tracking_frequency": {d: {a: float(freq.loc[d, a]) for a in ARMS}
                                           for d in freq.index},
           "note": "08b keeps its shipped kept>=16 guard (all 49 replicates pass it); 08d skips "
                   "replicates with <2 kept criteria (none in the shipped run)"}
    (OUT / "dial_stability.json").write_text(json.dumps(out, indent=2))
    print("  distribution:", json.dumps(dist))
    print("  missed-by-Direct-LLM dials:", json.dumps(out["direct_llm_full_run_missed_dials"]))
    print("[14] wrote results/additional/dial_stability{,_per_replicate}.csv and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

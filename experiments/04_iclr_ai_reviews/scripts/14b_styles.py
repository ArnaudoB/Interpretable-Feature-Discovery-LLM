"""Step 14b: transfer to the three other versions of the AI review (two generators x two prompts).

    python scripts/14b_styles.py score            # offline: Jev D, P, L, H and embeddings of the new reviews, from the caches
    python scripts/14b_styles.py score --yes      # API: the same, calling Jev / the embeddings API on a cache miss
    python scripts/14b_styles.py zeroshot         # offline: zero-shot paired + single on each new version, from the caches
    python scripts/14b_styles.py zeroshot --yes   # API: the same, Batch on a cache miss
    python scripts/14b_styles.py length           # median AI/human word ratio, version x year
    python scripts/14b_styles.py transfer         # paired: arms trained on the training version, tested on every version
    python scripts/14b_styles.py single           # single-review AUC, same models
    python scripts/14b_styles.py all              # length, transfer, single (offline)

**Versions.**
- ``gpt_g1``: step 02's reviews (gpt-5.4-mini, original prompt), the training version.
- ``gpt_voice``, ``haiku_g1``, ``haiku_voice``: step 02b, from
  ``results/generation_styles/<version>_reviews.parquet``.
- ``<version>~no2022``: the same test pairs without the 2022 papers.

**Items.** A new AI review is item ``<version>:<paper_id>``. Every version pairs it with the
paper's human review, the same as in ``gpt_g1``. Pairs keep step 05's signs and splits. A paper
whose review failed in a version would be dropped from that version only.

**Fits** are step 14's, reimplemented so a fitted model can be applied to another version:
- L1 logistic regression on signed differences (mean imputer, StandardScaler without centring, no
  intercept, liblinear ``random_state=42``), with GroupKFold(5) by paper over the C grid;
- Emb. uses L2.
Every model is fitted once, on the 400 training pairs (800 training reviews) of ``gpt_g1``, and
tested on each version's 1,081 held-out pairs (2,162 held-out reviews). On ``gpt_g1`` the
numbers must reproduce step 14's; the script checks this.

**Tests** (``tests_transfer.csv``): step 14's family (D+J and Dr+J vs P+J, H+J, L+J, Emb.,
#words; H+J vs L+J), exact McNemar with Holm within each version; differences with paired
bootstrap intervals (4,000 resamples of the held-out pairs). D+J and Dr+J vs zero-shot are
descriptive.

Writes results/generation_styles/scores/{jev_<set>_<version>.parquet,
zeroshot_{paired,single}_<version>.parquet} and results/generation_styles/analysis/{length.csv,
transfer.csv, tests_transfer.csv, single.csv, reproduction_check*.json, predictions/}.
"""

from __future__ import annotations

import argparse
import importlib.util

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import _config as C
import _judge as J
from core.cmv.paired import boot_indices
from core.judging import jev as JV
from core.judging import stages as S
from core.judging.requests import build_scoring_spec
from core.reviews import stats as ST

STY = C.STYLES
OUT = STY / "analysis"
SC = STY / "scores"
SEED = 42
JEV_ARMS = {"D+J": ("D", "D"), "Dr+J": ("D", "Dr"), "P+J": ("P", "P"), "H+J": ("H", "H"), "L+J": ("L", "L")}
ARMS = ["D+J", "Dr+J", "P+J", "H+J", "L+J", "Emb.", "#words"]
FAMILY_A = ("D+J", "Dr+J")
JEV_SETS = ("D", "P", "L", "H")
NO22 = "~no2022"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, C.EXPERIMENT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M14 = _load("p14", "14_predict.py")
Q10 = _load("s10", "10_score_jev.py")


def new_conds() -> list[str]:
    return list(C.pipeline()["generation_styles"]["conditions"])


def base(cond: str) -> str:
    return cond.split("~")[0]


def conds() -> list[str]:
    real = ["gpt_g1"] + [c for c in new_conds() if (STY / f"{c}_reviews.parquet").exists()]
    return real + [c + NO22 for c in real]


def new_reviews(cond: str) -> pd.DataFrame:
    cond = base(cond)
    df = pd.read_parquet(STY / f"{cond}_reviews.parquet")
    return df.assign(item_id=cond + ":" + df.paper_id).set_index("item_id")


# --------------------------------------------------------------------------- #
# panels and pairs
# --------------------------------------------------------------------------- #
_R = None


def reviews() -> pd.DataFrame:
    global _R
    if _R is None:
        _R = pd.read_parquet(C.ITEMS / "reviews.parquet").set_index("item_id")
    return _R


def fset_exists(fs: str) -> bool:
    return (C.FEATURES / f"{fs}.json").exists() and (
        C.SCORES / f"jev_{'D' if fs == 'Dr' else fs}.parquet"
    ).exists()


def base_panel(arm: str) -> pd.DataFrame | None:
    return M14.panel(arm)


def embedding_store():
    from core.cmv.embeddings import EmbeddingStore

    return EmbeddingStore(C.EMBED_CACHE, model=C.pipeline()["embeddings"]["model"])


def new_panel(arm: str, cond: str) -> pd.DataFrame | None:
    cond = base(cond)
    N = new_reviews(cond)
    if arm in JEV_ARMS:
        s, fs = JEV_ARMS[arm]
        p = SC / f"jev_{s}_{cond}.parquet"
        if not p.exists() or not fset_exists(fs):
            return None
        J_ = pd.read_parquet(p).set_index("paper_id")
        J_.index = cond + ":" + J_.index
        return J_[M14.names(fs)]
    if arm == "#words":
        return pd.DataFrame({"log_words": np.log(N.words.clip(lower=1))}, index=N.index)
    if arm == "Emb.":
        st = embedding_store()
        if st.missing(list(N.text)):
            return None
        vec = st.lookup()
        return pd.DataFrame(np.stack([vec(t) for t in N.text]), index=N.index)
    return None


def cond_panel(arm: str, cond: str) -> pd.DataFrame | None:
    B = base_panel(arm)
    if B is None or base(cond) == "gpt_g1":
        return B
    Nw = new_panel(arm, cond)
    if Nw is None:
        return None
    Nw.columns = B.columns
    hum = reviews().index[reviews().label == 0]
    return pd.concat([B.loc[B.index.intersection(hum)], Nw])


def cond_pairs(cond: str) -> pd.DataFrame:
    mp = pd.read_parquet(C.SPLITS / "matched_pairs.parquet")
    if NO22 in cond:
        yr = pd.read_parquet(C.ITEMS / "papers.parquet").set_index("paper_id").year
        mp = mp[mp.paper_id.map(yr) != 2022]
    if base(cond) == "gpt_g1":
        return mp.reset_index(drop=True)
    have = set(new_reviews(cond).paper_id)
    mp = mp[mp.paper_id.isin(have)].copy()
    mp["ai_item"] = base(cond) + ":" + mp.paper_id
    return mp.reset_index(drop=True)


def signed(S_: pd.DataFrame, mp: pd.DataFrame) -> np.ndarray:
    return (S_.loc[mp.ai_item].to_numpy(float) - S_.loc[mp.human_item].to_numpy(float)) * mp.sign.to_numpy()[:, None]


def cs() -> list:
    return list(np.logspace(*C.cfg()["task"]["c_grid_log10"]))


def fit_paired(X, y, groups, arm: str):
    if arm == "Emb.":  # step 14 l2_fit
        pipe = Pipeline([("s", StandardScaler(with_mean=False)),
                         ("c", LogisticRegression(penalty="l2", max_iter=5000, fit_intercept=False))])
    else:  # core.cmv.designs.fit_select with random_state pinned (step 14)
        pipe = Pipeline([("i", SimpleImputer(strategy="mean")), ("s", StandardScaler(with_mean=False)),
                         ("c", LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000,
                                                  fit_intercept=False, random_state=SEED))])
    gs = GridSearchCV(pipe, {"c__C": cs()}, cv=GroupKFold(5), scoring="accuracy", n_jobs=1)
    gs.fit(X, y, groups=groups)
    return gs


def fit_single(X, y, groups, arm: str, class_weight=None):
    """Step 14's single-review model (StandardScaler + L1 liblinear seeded / L2 for Emb.)."""
    pen = {"penalty": "l2"} if arm == "Emb." else {"penalty": "l1", "solver": "liblinear", "random_state": SEED}
    gs = GridSearchCV(
        Pipeline([("s", StandardScaler()),
                  ("c", LogisticRegression(max_iter=5000, class_weight=class_weight, **pen))]),
        {"c__C": cs()}, cv=GroupKFold(5), scoring="roc_auc", n_jobs=1,
    )
    return gs.fit(X, y, groups=groups)


# --------------------------------------------------------------------------- #
# scores of the new reviews: Jev and embeddings
# --------------------------------------------------------------------------- #
def jev_specs(s: str, c: str) -> list:
    feats = Q10.features(s)
    qs = Q10.questions(feats)
    model = C.pipeline()["jev"]["model"]
    return [JV.JevSpec(custom_id=f"jev-{s}-{c}-{r.paper_id}", model=model, state=r.text, questions=qs,
                       meta={"paper_id": r.paper_id}) for r in new_reviews(c).itertuples()]


def jev_cell(s: str) -> str:
    """P has its own cell (every version's scores of P); D, L and H share ``jev_styles``."""
    return "jev_P" if s == "P" else "jev_styles"


def cmd_score(yes: bool, only=None) -> None:
    sets = [s for s in JEV_SETS if (C.FEATURES / f"{s}.json").exists()]
    if only:
        sets = [s for s in sets if s in only]
    have = [c for c in new_conds() if (STY / f"{c}_reviews.parquet").exists()]
    if yes:
        C.load_keys()
        todo = sum(S.cache.get(C.cell_cache(jev_cell(s)), sp.cache_key()) is None
                   for s in sets for c in have for sp in jev_specs(s, c))
        J.budget_check(0.0003 * todo, f"Jev {'/'.join(sets)} on the new AI reviews ({todo} calls)")
    SC.mkdir(parents=True, exist_ok=True)
    for c in have:
        for s in sets:
            specs = jev_specs(s, c)
            cd = C.cell_cache(jev_cell(s))
            if yes:
                n, err = JV.run_concurrent(JV.JevClient(), specs, cd, max_workers=int(C.pipeline()["jev"]["workers"]))
                print(f"[score] {c} {s}: {n} called, {len(err)} errors", flush=True)
            feats = Q10.features(s)
            parse = Q10.parse_fn(len(feats), int(C.pipeline()["jev"]["levels"]))
            recs = S.replay(specs, cd, parse=parse, allow_missing=False, label=f"jev {s} {c}")
            names = [f["name"] for f in feats]
            rows = []
            for sp in specs:
                sc = parse(recs[sp.custom_id]["text"])
                rows.append({"paper_id": sp.meta["paper_id"], **{names[k]: v["expected"] for k, v in enumerate(sc.values())}})
            pd.DataFrame(rows).to_parquet(SC / f"jev_{s}_{c}.parquet", index=False)
            print(f"[score] {c} {s}: {len(rows)}/{len(specs)} scored", flush=True)
    st = embedding_store()
    texts = [t for c in have for t in new_reviews(c).text]
    if yes and st.missing(texts):
        from core.cmv.embeddings import embed_missing

        use = embed_missing(st, texts, S.client(), workers=4)
        C.write_json(SC / "embed_usage.json", use)
        print(f"[score] embeddings: {use}")
    miss = st.missing(texts)
    print(f"[score] embeddings: {len(texts) - len(miss)}/{len(texts)} new reviews have a vector"
          + ("" if not miss else " (run `score --yes` to embed the rest)"))


def zs_specs(cond: str) -> dict:
    """Step 11's zero-shot specs with the version's AI text (same prompts, coin, model)."""
    z = C.pipeline()["zeroshot"]
    pr = C.load_prompts("zeroshot")
    R = reviews()
    N = new_reviews(cond)
    txt = lambda i: N.loc[i, "text"] if i in N.index else R.loc[i, "text"]  # noqa: E731
    mp0 = pd.read_parquet(C.SPLITS / "matched_pairs.parquet")
    ho0 = mp0[~mp0.train].sort_values("paper_id").reset_index(drop=True)
    coin = dict(zip(ho0.paper_id, np.random.default_rng(int(z["seed"])).random(len(ho0)) < 0.5))
    ho = cond_pairs(cond)
    ho = ho[~ho.train].sort_values("paper_id").reset_index(drop=True)
    paired = []
    for r in ho.itertuples():
        a, b = (r.ai_item, r.human_item) if coin[r.paper_id] else (r.human_item, r.ai_item)
        for o, (x, y) in enumerate(((a, b), (b, a)), 1):
            paired.append(build_scoring_spec(
                f"zsp:{cond}:{r.paper_id}:{o}", z["model"], pr["paired.system"],
                C.fill(pr["paired.user"], REVIEW_A=txt(x), REVIEW_B=txt(y)), pr["paired.schema"],
                int(z["max_out"]), reasoning_effort=z["effort"],
                meta={"paper_id": r.paper_id, "order": o, "ai_slot": "A" if x == r.ai_item else "B"}))
    single = [build_scoring_spec(f"zss:{i}", z["model"], pr["single.system"], C.fill(pr["single.user"], REVIEW=txt(i)),
                                 pr["single.schema"], int(z["max_out"]), reasoning_effort=z["effort"],
                                 meta={"item_id": i, "label": int(i in N.index)})
              for i in sorted(set(ho.ai_item) | set(ho.human_item))]
    return {"paired": paired, "single": single}


def cmd_zeroshot(yes: bool, allow_missing: bool = False) -> None:
    M11 = _load("b11", "11_baselines.py")
    if yes:
        C.load_keys()
    SC.mkdir(parents=True, exist_ok=True)
    for cond in [c for c in conds() if c != "gpt_g1" and NO22 not in c]:
        sp = zs_specs(cond)
        for kind in ("paired", "single"):
            cdir = C.cell_cache(M11.CELLS[kind])
            if yes:
                _, todo = S.cache.partition_cached(cdir, sp[kind])
                if todo:  # Batch, step 11's per-request estimate, chunked and spend-guarded
                    per = C.read_json(C.BASELINES / "zeroshot_estimate.json")[kind]["usd_real_per_request"]
                    J.budget_check(per * len(todo), f"zero-shot {kind} {cond} (Batch)")
                    S.run_chunked(sp[kind], cdir, C.cell(M11.CELLS[kind]) / "batch" / f"styles_{cond}",
                                  chunk_size=2500, est_real_per_spec=per,
                                  max_ratio=float(C.pipeline()["budget"]["max_overspend_ratio"]))
            recs = S.replay(sp[kind], cdir, parse=M11.PARSE[kind], allow_missing=yes or allow_missing,
                            label=f"zs {kind} {cond}")
            rows = []
            for s in sp[kind]:
                r = recs.get(s.custom_id)
                if r is None:
                    continue
                rows.append({**s.meta, "answer": M11.PARSE[kind](r["text"])})
            pd.DataFrame(rows).to_parquet(SC / f"zeroshot_{kind}_{cond}.parquet", index=False)
            print(f"[zeroshot] {cond} {kind}: {len(rows)}/{len(sp[kind])}", flush=True)


def zs_correct(cond: str, ho: pd.DataFrame) -> np.ndarray | None:
    cond = base(cond)
    if cond == "gpt_g1":
        p = C.BASELINES / "zeroshot_paired.parquet"
        return pd.read_parquet(p).set_index("paper_id").loc[ho.paper_id, "correct"].to_numpy(float) if p.exists() else None
    p = SC / f"zeroshot_paired_{cond}.parquet"
    if not p.exists():
        return None
    Z = pd.read_parquet(p)
    Z["hit"] = (Z.answer == Z.ai_slot).astype(float)
    per = Z.groupby("paper_id").hit.mean()  # both orders averaged (0, 0.5, 1), as step 11
    if not set(ho.paper_id) <= set(per.index):
        return None
    return per.loc[ho.paper_id].to_numpy(float)


# --------------------------------------------------------------------------- #
# analyses
# --------------------------------------------------------------------------- #
def cmd_length() -> pd.DataFrame:
    lo, hi = C.cfg()["quality"]["length_ratio_bounds"]
    R = reviews()
    hw = R[R.label == 0].set_index("paper_id").words
    rows = []
    for cond in [c for c in conds() if NO22 not in c]:
        A = R[R.label == 1][["paper_id", "year", "words"]] if cond == "gpt_g1" else new_reviews(cond)[["paper_id", "year", "words"]]
        A = A.assign(ratio=A.words / A.paper_id.map(hw).to_numpy())
        for y, g in A.groupby("year"):
            med_ratio = float(np.median(g.words) / np.median(hw.loc[g.paper_id]))
            rows.append({"condition": cond, "year": int(y), "n": len(g), "median_ai_words": float(g.words.median()),
                         "median_human_words": float(hw.loc[g.paper_id].median()), "median_ratio": med_ratio,
                         "median_pairwise_ratio": float(g.ratio.median()), "within_bounds": lo <= med_ratio <= hi})
    L = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    L.to_csv(OUT / "length.csv", index=False)
    print(L.round(3).to_string(index=False))
    return L


def _accuracy_rows(store: dict, mode: str) -> pd.DataFrame:
    rows = []
    for (cond, arm), (c, extra) in store.items():
        idx = boot_indices(len(c), int(C.cfg()["task"]["n_boot"]), seed=int(C.cfg()["task"]["boot_seed"]))
        b = c[idx].mean(axis=1)
        rows.append({"mode": mode, "condition": cond, "arm": arm, "n": len(c), "acc": float(c.mean()),
                     "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), **extra})
    return pd.DataFrame(rows)


def cmd_transfer() -> pd.DataFrame:
    mode = "transfer"
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    store = {}
    mp0 = cond_pairs("gpt_g1")
    tr0 = mp0.train.to_numpy()
    y0 = (mp0.sign.to_numpy() == 1).astype(int)
    for arm in ARMS:
        B = base_panel(arm)
        if B is None:
            continue
        model0 = fit_paired(signed(B, mp0)[tr0], y0[tr0], mp0.paper_id.to_numpy()[tr0], arm)
        for cond in conds():
            Sx = cond_panel(arm, cond)
            if Sx is None:
                continue
            mp = cond_pairs(cond)
            tr = mp.train.to_numpy()
            y = (mp.sign.to_numpy() == 1).astype(int)
            c = (model0.predict(signed(Sx, mp)[~tr]) == y[~tr]).astype(float)
            store[(cond, arm)] = (c, {"best_C": float(model0.best_params_["c__C"]), "cv_acc": float(model0.best_score_)})
            pd.DataFrame({"paper_id": mp.paper_id[~tr].to_numpy(), "correct": c}).to_parquet(
                pred_dir / f"{mode}_{cond}_{M14.slug(arm)}.parquet", index=False)
        print(f"[transfer] {arm} done", flush=True)
    for cond in conds():
        ho = cond_pairs(cond)
        ho = ho[~ho.train]
        z = zs_correct(cond, ho)
        if z is not None:
            store[(cond, "Zero-shot")] = (z, {})
            pd.DataFrame({"paper_id": ho.paper_id.to_numpy(), "correct": z}).to_parquet(
                pred_dir / f"{mode}_{cond}_Zero_shot.parquet", index=False)
    A = _accuracy_rows(store, mode)
    A.to_csv(OUT / f"{mode}.csv", index=False)
    ref = pd.read_csv(C.PRED / "accuracy.csv").set_index("arm")
    g1 = A[A.condition == "gpt_g1"].set_index("arm")
    chk = {a: (float(g1.loc[a, "acc"]), float(ref.loc[a, "acc"])) for a in g1.index if a in ref.index}
    bad = {a: v for a, v in chk.items() if abs(v[0] - v[1]) > 1e-12}
    C.write_json(OUT / "reproduction_check.json", {"checked": chk, "mismatch": bad})
    print(f"[transfer] reproduction of step 14 on gpt_g1: {'OK' if not bad else 'MISMATCH ' + str(bad)}")
    tests(store, mode)
    print(A.pivot(index="arm", columns="condition", values="acc").reindex(columns=conds()).round(3).to_string())
    if bad:
        raise SystemExit("step 14 not reproduced on gpt_g1")
    return A


def tests(store: dict, mode: str) -> None:
    """Step 14's family per version, exact McNemar inside ``paired_contrast``, Holm within the
    version. Zero-shot contrasts are descriptive (outside the Holm family)."""
    rows = []
    for cond in conds():
        have = {a for (c, a) in store if c == cond}
        cv = {a: store[(cond, a)][0] for a in have}
        n = len(next(iter(cv.values()))) if cv else 0
        idx = boot_indices(n, int(C.cfg()["task"]["n_boot"]), seed=0)
        fam = [(a, b) for a, b in M14.FAMILY if a in have and b in have]
        frows = [{"mode": mode, "condition": cond, "A": a, "B": b, "in_family": True,
                  **ST.paired_contrast(cv[a], cv[b], idx)} for a, b in fam]
        for r, q in zip(frows, ST.holm([r["p_mcnemar"] for r in frows]) if frows else []):
            r["p_holm"] = float(q)
        desc = [{"mode": mode, "condition": cond, "A": a, "B": "Zero-shot", "in_family": False,
                 **{k: v for k, v in ST.paired_contrast(cv[a], cv["Zero-shot"], idx).items()
                    if k in ("acc_A", "acc_B", "diff_pp", "ci_lo_pp", "ci_hi_pp")}}
                for a in FAMILY_A if a in have and "Zero-shot" in have]
        rows += frows + desc
    pd.DataFrame(rows).to_csv(OUT / f"tests_{mode}.csv", index=False)


def cmd_single() -> None:
    R = reviews()
    sp = pd.read_parquet(C.SPLITS / "splits.parquet").set_index("paper_id")
    base_tr = R[sp.loc[R.paper_id, "split"].eq("train").to_numpy()]
    rows = []
    for arm in ARMS:
        B = base_panel(arm)
        if B is None:
            continue
        gs = fit_single(B.loc[base_tr.index].to_numpy(float), base_tr.label.to_numpy(), base_tr.paper_id.to_numpy(), arm)
        for cond in conds():
            Sx = cond_panel(arm, cond)
            if Sx is None:
                continue
            ho = cond_pairs(cond)
            ho = ho[~ho.train]
            items = list(ho.ai_item) + list(ho.human_item)
            lab = np.r_[np.ones(len(ho)), np.zeros(len(ho))].astype(int)
            grp = np.r_[ho.paper_id.to_numpy(), ho.paper_id.to_numpy()]
            boot = ST.group_boot_indices(grp, int(C.cfg()["task"]["n_boot"]), seed=0)
            p = gs.predict_proba(Sx.loc[items].to_numpy(float))[:, 1]
            a, lo, hi = ST.auc_ci(p, lab, boot)
            rows.append({"mode": "transfer", "condition": cond, "arm": arm, "auc": a, "lo": lo, "hi": hi})
        print(f"[single] {arm} done", flush=True)
    for cond in conds():
        ho = cond_pairs(cond)
        ho = ho[~ho.train]
        if base(cond) == "gpt_g1":
            p_ = C.BASELINES / "zeroshot_single.parquet"
            if not p_.exists():
                continue
            z = pd.read_parquet(p_).set_index("item_id").prob_ai
        else:
            p_ = SC / f"zeroshot_single_{base(cond)}.parquet"
            if not p_.exists():
                continue
            z = pd.read_parquet(p_).set_index("item_id").answer
        items = list(ho.ai_item) + list(ho.human_item)
        if not set(items) <= set(z.index):
            continue
        lab = np.r_[np.ones(len(ho)), np.zeros(len(ho))].astype(int)
        grp = np.r_[ho.paper_id.to_numpy(), ho.paper_id.to_numpy()]
        a, lo, hi = ST.auc_ci(z.loc[items].to_numpy(float), lab,
                              ST.group_boot_indices(grp, int(C.cfg()["task"]["n_boot"]), seed=0))
        rows.append({"mode": "zero-shot", "condition": cond, "arm": "Zero-shot", "auc": a, "lo": lo, "hi": hi})
    A = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "single.csv", index=False)
    ref = pd.read_csv(C.PRED / "single_auc.csv").set_index("arm")
    g1 = A[A.condition == "gpt_g1"].set_index("arm")
    chk = {a: (float(g1.loc[a, "auc"]), float(ref.loc[a, "auc"])) for a in g1.index if a in ref.index}
    bad = {a: v for a, v in chk.items() if abs(v[0] - v[1]) > 1e-9}
    C.write_json(OUT / "reproduction_check_single.json", {"checked": chk, "mismatch": bad})
    print(f"[single] reproduction of step 14 on gpt_g1: {'OK' if not bad else 'MISMATCH ' + str(bad)}")
    print(A.pivot_table(index="arm", columns="condition", values="auc").reindex(columns=conds()).round(3).to_string())
    if bad:
        raise SystemExit("step 14 not reproduced on gpt_g1")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("score", "zeroshot", "length", "transfer", "single", "all"))
    ap.add_argument("--yes", action="store_true", help="score / zeroshot: call the APIs on a cache miss")
    ap.add_argument("--allow-missing", action="store_true", help="zeroshot: write whatever is cached")
    ap.add_argument("--sets", nargs="*", default=None, help="score: only these feature sets")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "score":
        cmd_score(a.yes, a.sets)
    elif a.stage == "zeroshot":
        cmd_zeroshot(a.yes, a.allow_missing)
    elif a.stage == "length":
        cmd_length()
    elif a.stage == "transfer":
        cmd_transfer()
    elif a.stage == "single":
        cmd_single()
    else:
        cmd_length()
        cmd_transfer()
        cmd_single()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

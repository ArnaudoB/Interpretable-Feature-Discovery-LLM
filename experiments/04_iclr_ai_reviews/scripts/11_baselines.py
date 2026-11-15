"""Step 11: simple baselines -- #words, embeddings, zero-shot (paired and single).

    python scripts/11_baselines.py words                       # offline
    python scripts/11_baselines.py embeddings embed --yes      # text-embedding-3-large, every review
    python scripts/11_baselines.py embeddings                  # offline: vectors from raw/embed_cache
    python scripts/11_baselines.py zeroshot smoke --yes        # 1% (>= 10) of each kind, realtime
    python scripts/11_baselines.py zeroshot estimate
    python scripts/11_baselines.py zeroshot run --yes          # Batch, chunked, spend-guarded
    python scripts/11_baselines.py zeroshot audit | retry --yes
    python scripts/11_baselines.py zeroshot                    # offline: collect from the cache

* **#words**: log word count (``core.reviews.normalize.word_count`` over the text fields).
* **Emb.**: ``text-embedding-3-large`` vectors of the normalized review, kept in
  ``raw/embed_cache`` (``core.cmv.embeddings.EmbeddingStore``); 14_predict fits an L2 logistic
  regression on them (the CMV ``Emb.`` arm's analogue).
* **Zero-shot, paired** (held-out pairs): "one of these two reviews of the same paper was
  written by an AI system; which one?", asked in both orders (the first order from a seeded coin),
  verdicts averaged (an order-inconsistent pair scores 0.5), as CMV.
* **Zero-shot, single** (held-out reviews): the probability (0-100) that a review is AI-written,
  for the single-review AUC.
gpt-5.4-mini, no reasoning, ``prompts/zeroshot.md``.

Writes results/baselines/{words.parquet, embeddings.npy, embeddings_index.parquet,
zeroshot_paired.parquet, zeroshot_single.parquet, zeroshot_report.json} (and, from the API
stages, zeroshot_estimate.json, embed_usage.json).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import _config as C
import _judge as J
from core.baselines.ledger import paper_usd, real_usd
from core.judging import stages as S
from core.judging.requests import build_scoring_spec

CELLS = {"paired": "zeroshot_paired", "single": "zeroshot_single"}


def build_specs():
    z = C.pipeline()["zeroshot"]
    pr = C.load_prompts("zeroshot")
    R = pd.read_parquet(C.ITEMS / "reviews.parquet").set_index("item_id")
    mp = pd.read_parquet(C.SPLITS / "matched_pairs.parquet")
    ho = mp[~mp.train].sort_values("paper_id").reset_index(drop=True)
    coin = np.random.default_rng(int(z["seed"])).random(len(ho)) < 0.5
    paired = []
    for r, ai_first in zip(ho.itertuples(), coin):
        a, b = (r.ai_item, r.human_item) if ai_first else (r.human_item, r.ai_item)
        for o, (x, y) in enumerate(((a, b), (b, a)), 1):
            paired.append(build_scoring_spec(
                f"zsp:{r.paper_id}:{o}", z["model"], pr["paired.system"],
                C.fill(pr["paired.user"], REVIEW_A=R.loc[x, "text"], REVIEW_B=R.loc[y, "text"]),
                pr["paired.schema"], int(z["max_out"]), reasoning_effort=z["effort"],
                meta={"paper_id": r.paper_id, "order": o, "ai_slot": "A" if x == r.ai_item else "B"}))
    items = sorted(set(ho.ai_item) | set(ho.human_item))
    single = [build_scoring_spec(f"zss:{i}", z["model"], pr["single.system"],
                                 C.fill(pr["single.user"], REVIEW=R.loc[i, "text"]), pr["single.schema"],
                                 int(z["max_out"]), reasoning_effort=z["effort"],
                                 meta={"item_id": i, "label": int(R.loc[i, "label"])}) for i in items]
    return {"paired": paired, "single": single}


def parse_paired(t):
    v = json.loads(t)["ai_review"]
    if v not in ("A", "B"):
        raise ValueError(v)
    return v


def parse_single(t):
    v = json.loads(t)["probability_ai"]
    if not isinstance(v, int):
        raise ValueError(v)
    return max(0, min(100, v))


PARSE = {"paired": parse_paired, "single": parse_single}


def zeroshot(stage: str, yes: bool, allow_missing: bool) -> None:
    specs = build_specs()
    if stage in ("smoke", "estimate"):
        est = {}
        for k, sp in specs.items():
            sm = J.smoke_sample(sp, frac=0.01, min_n=10, seed=0)
            cd = C.cell_cache(CELLS[k])
            if stage == "smoke":
                S.smoke(sm, cd, workers=8)
            recs = S.replay(sm, cd, allow_missing=True, label=f"zs {k} smoke")
            ins = np.mean([r["usage"]["input_tokens"] for r in recs.values()])
            outs = np.mean([r["usage"]["output_tokens"] for r in recs.values()])
            m = C.pipeline()["zeroshot"]["model"]
            n = len(sp)
            est[k] = {"requests": n, "smoke_usable": sum(S.usable(r, PARSE[k]) for r in recs.values()),
                      "mean_input": float(ins), "mean_output": float(outs),
                      "usd_real_batch": real_usd(m, ins * n, outs * n, batch=True),
                      "usd_paper": paper_usd(m, ins * n, outs * n)}
            est[k]["usd_real_per_request"] = est[k]["usd_real_batch"] / n
        C.write_json(C.BASELINES / "zeroshot_estimate.json", est)
        print(json.dumps(est, indent=1))
        return
    if stage == "run":
        est = C.read_json(C.BASELINES / "zeroshot_estimate.json")
        J.budget_check(sum(v["usd_real_batch"] for v in est.values()), "zero-shot")
        for k, sp in specs.items():
            S.run_chunked(sp, C.cell_cache(CELLS[k]), C.cell(CELLS[k]) / "batch" / "run", chunk_size=2500,
                          est_real_per_spec=est[k]["usd_real_per_request"],
                          max_ratio=float(C.pipeline()["budget"]["max_overspend_ratio"]),
                          ledger_path=C.BASELINES / f"zeroshot_{k}_run_ledger.json")
        return
    if stage in ("audit", "retry"):
        for k, sp in specs.items():
            if stage == "audit":
                rep = S.audit(sp, C.cell_cache(CELLS[k]), parse=PARSE[k], versions=J.RETRY_VERSIONS)
                print(f"[audit] {k}: {({x: len(v) for x, v in rep.items()})}")
            else:
                J.retry_stage(sp, C.cell_cache(CELLS[k]), PARSE[k])
        return
    # collect
    rp = S.replay(specs["paired"], C.cell_cache(CELLS["paired"]), parse=parse_paired,
                  versions=J.RETRY_VERSIONS, allow_missing=allow_missing, label="zs paired")
    rows = [{"paper_id": s.meta["paper_id"], "order": s.meta["order"],
             "correct": float(parse_paired(rp[s.custom_id]["text"]) == s.meta["ai_slot"])}
            for s in specs["paired"] if s.custom_id in rp]
    P = pd.DataFrame(rows).groupby("paper_id").agg(correct=("correct", "mean"), n_orders=("order", "size"))
    P["consistent"] = P.correct.isin([0.0, 1.0])
    P.reset_index().to_parquet(C.BASELINES / "zeroshot_paired.parquet", index=False)
    rs = S.replay(specs["single"], C.cell_cache(CELLS["single"]), parse=parse_single,
                  versions=J.RETRY_VERSIONS, allow_missing=allow_missing, label="zs single")
    Sg = pd.DataFrame([{"item_id": s.meta["item_id"], "label": s.meta["label"],
                        "prob_ai": parse_single(rs[s.custom_id]["text"]) / 100.0}
                       for s in specs["single"] if s.custom_id in rs])
    Sg.to_parquet(C.BASELINES / "zeroshot_single.parquet", index=False)
    real = sum(J.spend(r.values())[0] for r in (rp, rs))
    rep = {"paired_acc": float(P.correct.mean()), "paired_consistency": float(P.consistent.mean()),
           "n_pairs": int(len(P)), "single_n": int(len(Sg)), "usd_real": real}
    C.write_json(C.BASELINES / "zeroshot_report.json", rep)
    print(rep)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("words", "embeddings", "zeroshot"))
    ap.add_argument("stage", nargs="?", default="collect",
                    choices=("smoke", "estimate", "run", "audit", "retry", "collect", "embed"))
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    C.BASELINES.mkdir(parents=True, exist_ok=True)
    R = pd.read_parquet(C.ITEMS / "reviews.parquet")
    if a.what == "words":
        R[["item_id"]].assign(log_words=np.log(R.words.clip(lower=1))).to_parquet(
            C.BASELINES / "words.parquet", index=False)
        print(f"[words] {len(R)} reviews")
    elif a.what == "embeddings":
        from core.cmv.embeddings import EmbeddingStore, embed_missing
        st = EmbeddingStore(C.EMBED_CACHE, model=C.pipeline()["embeddings"]["model"])
        if a.stage == "embed":
            if not a.yes:
                raise SystemExit("`embed` calls the embeddings API -- pass --yes to confirm.")
            C.load_keys()
            todo = st.missing(list(R.text))
            J.budget_check(sum(len(t) for t in todo) / 4.0 / 1e6 * 0.13, "embeddings")
            use = embed_missing(st, list(R.text), S.client(), workers=4)
            C.write_json(C.BASELINES / "embed_usage.json", use)
            print(f"[embed] {use}")
        elif st.missing(list(R.text)):
            raise SystemExit(f"{len(st.missing(list(R.text)))} reviews have no vector: run `embeddings embed --yes`")
        vec = st.lookup()
        E = np.stack([vec(t) for t in R.text])
        np.save(C.BASELINES / "embeddings.npy", E)
        R[["item_id"]].to_parquet(C.BASELINES / "embeddings_index.parquet", index=False)
        print(f"[embeddings] {E.shape}")
    else:
        J.guard(a.stage, a.yes)
        if a.stage in ("smoke", "run", "retry"):
            C.load_keys()
        zeroshot(a.stage, a.yes, a.allow_missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Experiment 4 — AI-written vs human-written ICLR reviews

Application of the feature-discovery pipeline to a detection task with clean labels: telling
an AI-written peer review from a human-written one. Each sampled ICLR 2020–2022 submission
gets one human review, written before ChatGPT's release, and one review that `gpt-5.4-mini`
writes from the submitted PDF, prompted as a reviewer of that year. Features are discovered from
300 reviews of 150 training papers, by a judge that is never told about AI authorship, and are
compared with features from other sources on held-out papers, including reviews written by a
second generator (`claude-haiku-5-5`) and with a second prompt.

Paper: Sec. `sec:iclr` and Table `tab:iclr-main`, with details in App.
`app:experiment-details-iclr` (`app:iclr-dataset`, `app:methods-iclr`,
`app:iclr-additional-results`; Tables `tab:iclr-transfer-paired`, `tab:iclr-transfer-single`,
`tab:iclr-transfer-matched`).

## What is compared

Feature sets (every one scored pointwise by the same rubric scorer, TypeSafe Jev `jev-1.13.0`,
from one template: `prompts/jev_score_template.md`):

| set | features | origin |
|---|---:|---|
| **D** | 30 | discovered: 6,000 pairwise comparisons (a 40-regular graph) of the 300 discovery reviews, the judge's free-text dimensions grouped by a gpt-5.4 taxonomy (chunked map → reduce), "Other" excluded |
| D_r | 18 | the subset of D passing the reliability gate (κ ≤ 50, ρ > 0.75) of the gated model; part of the test family, not shown in the paper |
| **P** | 18 | named by gpt-5.4 with no data, the number left to the model; draw 0 of 10 |
| **L** | 9 | LLooM concepts from the same 300 reviews, no labels (up to 30 allowed) |
| **H** | 30 | HypotheSAEs: a top-K SAE (K = 4) on `text-embedding-3-large` embeddings of the 800 training reviews, 30 neurons selected by lasso on the 400 training pairs, interpreted by gpt-5.4 |

Baselines in the same test family: Emb. (`text-embedding-3-large`, L2), #words (log length),
zero-shot (gpt-5.4-mini asked directly), and H-act (the selected SAE neurons' activations).

Tasks (models trained on the reviews of gpt-5.4-mini with the original prompt):

* **paired** — which review of a paper is AI-written: L1 logistic regression on the signed
  within-pair score difference, 400 training pairs, 1,081 held-out pairs;
* **single-review** — is this review AI-written: L1 logistic regression on standardized scores,
  800 training reviews, AUC on 2,162 held-out reviews (one version's 1,081 AI reviews against
  the same 1,081 human reviews).

Test versions of the AI review: {gpt-5.4-mini, Claude Haiku 5.5} × {original prompt
(`prompts/generate_review.md`), "voice" prompt (`prompts/generate_review_voice.md`)}.

## Data

ICLR 2020, 2021 and 2022 submissions and their official reviews, from OpenReview (API v1):
500 papers per year, stratified by decision; 1,481 papers kept (19 have no eligible human
review). What is shipped is **text only**:

* the selected human review of each paper (`results/items/human_reviews.parquet`) and every
  normalized review (`results/items/reviews.parquet`, `results/generation_styles/*_reviews.parquet`);
* the paper metadata the steps read (`results/items/papers.parquet`: OpenReview ids, year,
  decision, revision ids and dates, page counts, the PDF content key `pdf_key`, length targets);
* every LLM response (`raw/cells/*/cache/`), the review embeddings (`raw/embed_cache/`) and the
  HypotheSAEs / LLooM files the later steps read.

The PDFs and OpenReview notes are not shipped. Step 00 re-fetches them with an OpenReview login
(`OPENREVIEW_USERNAME`, `OPENREVIEW_PASSWORD`), and `raw/openreview/MANIFEST.json` holds the
SHA-256 of every downloaded file. No offline step after 01 reads a PDF or a note: the
generation cache keys hash the PDF's content key, not the file, so the generations replay
without them.

## Models

| role | model |
|---|---|
| generator (original and voice prompts) | `gpt-5.4-mini-2026-03-17`, no reasoning, PDF input |
| second generator | `claude-haiku-5-5`, thinking disabled, PDF input |
| discovery judge, GPT pointwise reference scorer (10b), zero-shot, HypotheSAEs annotator, LLooM distill/score | `gpt-5.4-mini-2026-03-17`, no reasoning |
| taxonomy, P elicitation, HypotheSAEs interpretation, LLooM synthesis | `gpt-5.4-2026-03-05`, reasoning effort high |
| scorer of every feature set | TypeSafe Jev `jev-1.13.0` |
| embeddings (Emb., HypotheSAEs, LLooM clustering) | `text-embedding-3-large` |

## Layout

```
config.yaml         analysis settings (data, splits, graph, gate, task, quality, validation)
pipeline.yaml       API settings (models, cells, prompts, OpenReview invitations, budget)
prompts/            every prompt sent to an LLM: one fenced block per `## name` heading
annotations/        H_topics.csv: which H hypotheses name the paper's topic (read by step 16)
scripts/            numbered steps (below); _config.py, _judge.py, _paths.py are shared helpers
raw/cells/<cell>/   one LLM run each, with its content-addressed response cache
raw/embed_cache/    text-embedding-3-large vectors of the 7,405 reviews (core.cmv.embeddings.EmbeddingStore)
raw/hypothesaes/    SAE activations, neuron selection, interpretations, fidelity scores, usage log
raw/lloom/          LLooM's request cache and usage log
raw/costs/          token usage of the API calls whose responses are not in raw/cells
raw/openreview/     MANIFEST.json (SHA-256 of the step-00 downloads)
results/            everything the steps write; tables/ and paper_numbers.json are step 16's
```

Cells: `generation`, `generation_gpt_voice`, `generation_haiku_g1`, `generation_haiku_voice`
(steps 02, 02b), `discovery` (06), `taxonomy` (07), `prior` (09), `jev_D`, `jev_P`, `jev_H`,
`jev_L` (10), `jev_styles` (D, L and H on the three additional versions, 14b; P's scores of
every version are in `jev_P`), `pw_valid_A`, `pw_valid_B` (10b), `zeroshot_paired`,
`zeroshot_single` (11, 14b).

Library code: `core/reviews/` (OpenReview client, PDF cut, normalizer, quality checks, costs,
statistics), `core/judging/{jev,pdf_requests,anthropic_pdf}.py` (Jev client and PDF request
specs), `core/baselines/` (HypotheSAEs and LLooM adapters), and the CMV machinery in
`core/cmv/` and `core/model/`.

## Steps

Run from this directory with the repository's Python environment. "API" marks steps that can
call a paid API; those stages refuse to run without `--yes`. Every API step but 00, 12
(`interpret`, `fidelity`) and 13 has an offline replay that rebuilds each request and reads the
response from the shipped cache. Runtimes are wall-clock for the offline replay with two CPU
cores (about 22 minutes in all, most of it in step 14b's fits of the 3,072-d Emb. arm).

| step | command | produces | paper artifact | API? | runtime |
|---|---|---|---|---|---|
| 00 | `scripts/00_fetch_openreview.py discover`, `metadata`, `sample`, `pdfs`, `verify` | OpenReview notes and submitted PDFs, sample | App. `app:iclr-dataset` | OpenReview login | hours |
| 01 | `scripts/01_build_items.py` | main-text cuts, paper table, human reviews, length targets | App. `app:iclr-dataset` | no (needs 00) | minutes |
| 02 | `scripts/02_generate_ai_reviews.py collect` | `results/generation/ai_reviews.parquet` | App. `app:iclr-dataset` | yes (`smoke`, `run`, `retry`) | ~10 s |
| 03 | `scripts/03_normalize.py` | `results/items/reviews.parquet` | App. `app:iclr-dataset` | no | ~1 min |
| 04 | `scripts/04_quality_checks.py` | length ratios, anachronisms, failures | App. `app:iclr-dataset` | no | ~10 s |
| 05 | `scripts/05_build_pairs.py` | splits, discovery graph, matched pairs | App. `app:methods-iclr` | no | ~10 s |
| 06 | `scripts/06_judge_discovery.py collect` | 6,000 comparisons, cited phrases | App. `app:methods-iclr` | yes (`smoke`, `run`, `retry`) | ~10 s |
| 07 | `scripts/07_taxonomy.py collect` | 31 criteria and the phrase mapping | App. `app:methods-iclr` | yes (`run`) | seconds |
| 08 | `scripts/08_fit_discovery.py` | gated fit, D (30) and D_r (18) | App. `app:methods-iclr` | no | ~1 min |
| 09 | `scripts/09_elicit_prior.py collect` | P (18) and the 10 draws | App. `app:methods-iclr` | yes (`run`) | seconds |
| 10b | `scripts/10b_scorer_validation.py subset` | the 150 validation reviews | App. `app:methods-iclr` | no | seconds |
| 11 | `scripts/11_baselines.py words`; `embeddings`; `zeroshot` | #words, Emb. vectors, zero-shot answers | baseline arms | yes (`embeddings embed`, `zeroshot smoke/run/retry`) | ~15 s |
| 12 | `scripts/12_hypothesaes.py finalize` | H (30 hypotheses) | App. `app:methods-iclr` | `train`: no (CPU); `interpret`, `fidelity`: yes | ~30 s |
| 13 | `scripts/13_lloom.py` (LLooM environment) | L (9 concepts) | App. `app:methods-iclr` | yes | — |
| 10 | `scripts/10_score_jev.py collect --set all` | Jev scores of D, P, H, L | App. `app:methods-iclr` | yes (`smoke`, `run`, `retry`) | ~35 s |
| 10b | `scripts/10b_scorer_validation.py report` | Jev vs GPT agreement, GPT test–retest | App. `app:methods-iclr` | yes (`smoke`, `run`, `retry`) | seconds |
| 02b | `scripts/02b_generate_styles.py collect` | the three additional versions' reviews | App. `app:iclr-dataset` | yes (`smoke`, `run`, `retry`) | ~1 min |
| 14b | `scripts/14b_styles.py score`; `zeroshot` | Jev scores, embeddings and zero-shot answers of the new reviews | — | yes (with `--yes`) | ~1.5 min |
| 14 | `scripts/14_predict.py all` | paired accuracy, single-review AUC, paired tests (training version) | — | no | ~2 min |
| 14b | `scripts/14b_styles.py all` | length ratios, transfer to every version (paired, single), tests | `tab:iclr-main`, `tab:iclr-transfer-paired`, App. `app:iclr-dataset` | no | ~9 min |
| 14d | `scripts/14d_single_review_robustness.py` | single-review differences with intervals, mixed training | `tab:iclr-transfer-single`, App. `app:iclr-additional-results` | no | ~2.5 min |
| 14e | `scripts/14e_matched_transfer.py` | D on 9-feature subsets vs L, paired and single-review | `tab:iclr-transfer-matched`, App. `app:iclr-additional-results` | no | ~2 min |
| 16 | `scripts/16_paper_tables.py` | `results/tables/*.tex`, `results/cost_ledger.json`, `results/paper_numbers.json` | the four tables and every quoted number | no | ~30 s |

## Offline path (0 API calls)

Everything the paper reports is recomputed from the shipped caches and inputs, with no API key
and no network:

```
python scripts/02_generate_ai_reviews.py collect
python scripts/03_normalize.py
python scripts/04_quality_checks.py
python scripts/05_build_pairs.py
python scripts/06_judge_discovery.py collect
python scripts/07_taxonomy.py collect
python scripts/08_fit_discovery.py
python scripts/09_elicit_prior.py collect
python scripts/10b_scorer_validation.py subset
python scripts/11_baselines.py words
python scripts/11_baselines.py embeddings
python scripts/11_baselines.py zeroshot
python scripts/12_hypothesaes.py finalize
python scripts/10_score_jev.py collect --set all
python scripts/10b_scorer_validation.py report
python scripts/02b_generate_styles.py collect
python scripts/14b_styles.py score
python scripts/14b_styles.py zeroshot
python scripts/14_predict.py all
python scripts/14b_styles.py all
python scripts/14d_single_review_robustness.py
python scripts/14e_matched_transfer.py
python scripts/16_paper_tables.py
```

Steps 00 and 01 need the OpenReview downloads; their outputs (`results/openreview/invitations.json`
and `results/items/{papers,human_reviews}.parquet` with the length pool, form fields and data
card) are shipped. Step 13 runs LLooM, whose clustering calls the embeddings API; its outputs
(`results/lloom/concepts.json`, `results/features/L.json`) are shipped. Step 12's `finalize`
reads the shipped neuron selection, interpretations and fidelity scores; `12_hypothesaes.py
train` (CPU, a few minutes, no API) retrains the SAE from `raw/embed_cache` and selects the same
30 neurons.

`tests/test_iclr_replay.py` (run with `pytest` from the repository root) rebuilds every LLM
request of steps 02, 02b, 06, 07, 09, 10, 10b, 11 and 14b and checks that each one hits the
shipped cache, and unit-tests the shared code.

## Full API path

To regenerate the cells, run the steps' API stages with `--yes`: `smoke` measures cost on a few
requests, `estimate` projects the full run, `run` submits (OpenAI and Anthropic Batch APIs, Jev
realtime), `audit` lists unusable records and `retry` re-asks them once, e.g.

```
python scripts/02_generate_ai_reviews.py smoke --yes
python scripts/02_generate_ai_reviews.py run --yes
python scripts/02_generate_ai_reviews.py collect
```

Each run is chunked and stops when its spend exceeds 1.5 times its estimate; the whole
experiment is capped at `budget.total_usd_cap`. Keys are read from the environment or from `.env`
at the repository root: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` (step 02b), `TYPESAFE_API_KEY`
(Jev), and the OpenReview login (step 00). The generation steps need the main-text PDFs of step
01 (`raw/openreview/main_text/`). Steps 00–01 and 02b need the `reviews` extra
(`openreview-py`, `pymupdf`, `anthropic`); step 12's `train`, `interpret` and `fidelity` need
the `hsae` extra (`hypothesaes`, `torch`); step 13 runs in LLooM's own environment
(`environment/lloom-requirements.txt`). The offline path needs none of them.

**Cost** at list prices (Batch at half price), from `results/cost_ledger.json`: $47.64 for the
experiment on the training version (generation, discovery, D, L, H and every baseline, the
scorer validation, smokes and retries included), $25.32 for the three additional versions,
and $1.95 for eliciting P and scoring it on every version. Scoring D on the 2,962 reviews of the
training version cost $0.79. The ledger reads the token usage of every cached response, the
HypotheSAEs and LLooM usage logs, and `raw/costs/other_calls.json` (the embedding requests and
the calls whose outputs no reported number reads).

## Determinism

* **Fits.** Every L1 fit pins liblinear's `random_state` (42), so no result depends on the RNG
  state, the order in which arms are fitted, or the number of parallel CV workers. Emb. uses
  lbfgs (deterministic).
* **Intervals.** Paired intervals resample the held-out pairs (4,000 resamples, seed 0, one
  matrix shared by every arm); single-review intervals resample held-out papers (step 14b: 4,000;
  steps 14d and 14e: 2,000; seed 0).
* **Size-matched subsets.** Step 14e draws its 50 subsets of 9 of D's features once
  (`np.random.default_rng(1)`) and keeps them fixed across versions and analyses.

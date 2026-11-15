# Experiment 5 — Failure modes of multi-agent LLM systems (MAST traces)

Application of the feature-discovery pipeline to execution traces of LLM-based multi-agent
systems that failed their task. Cemri et al. (2025) built MAST, a taxonomy of the reasons such
systems fail, by annotating these traces by hand; the experiment asks whether the features our
pipeline discovers on the same traces, without labels, recover the researchers' failure
categories.

Paper: Sec. `sec:mast` (Table `tab:mast-match`), with details in App. `app:mast_experiment`:
`app:mast-dataset` (traces, annotations, item construction; `tab:reb-mast-categories`),
`app:mast-methods` (design, prompts `prm:mast-comp` and `prm:mast-taxo`, cost) and
`app:mast-features` (`tab:reb-mast-features-annotated`, `tab:reb-mast-features-all`,
`tab:mast-comparison`).

## What is compared

The pipeline runs unchanged except for the judge prompt, which asks why each of the two
executions failed and how they differ in that respect. Only discovery is used: there is no fit
and no reliability filter, so every feature the taxonomy returns is reported.

| run | traces | comparisons | taxonomy | features |
|---|---:|---:|---|---|
| annotated (step 05) | the 54 traces the researchers annotated (26 AG2, 28 HyperAgent) | 1,080 | dimensions cited ≥ 2 (633) | 24 named + "Other" + 3 single dimensions left unplaced |
| all (steps 03, 06) | the 249 failed executions (33 AG2, 216 HyperAgent) | 4,980 | dimensions cited ≥ 2 (2,290); a second call places the 203 the first left unplaced | 18 named + "Other" |

Both runs use a 40-regular comparison graph, gpt-5.4-mini as the judge (no reasoning) and one
gpt-5.4 call (high reasoning) for the taxonomy. The references are the researchers'
early-taxonomy categories, flagged on the 54 annotated traces (16 of them at least once, 108
flags), and the 14 failure modes of the final MAST taxonomy. Which discovered feature
corresponds to which category or mode was assessed by the authors and is shipped as data in
`annotations/` (`category_matches.csv` for Table `tab:mast-match`, `final_mode_matches.csv` for
Table `tab:mast-comparison`); step 07 counts from these files.

## Data

The traces are not redistributed. Step 00 downloads them from pinned upstream URLs and checks
every file against the SHA-256 listed in `raw/mast/MANIFEST.json` (263 files, about 53 MB):

* **MAST traces** (Cemri et al., 2025): the repository
  `multi-agent-systems-failure-taxonomy/MAST` at commit `a70542e5`, top-level execution traces of
  AG2 (`traces/AG2/*.json`, 38) and HyperAgent (`traces/HyperAgent/*.json`, 223), and the
  definitions of the 14 final failure modes (`taxonomy_definitions_examples/definitions.txt`).
  The repository declares no licence; the files are used under its original terms.
* **SWE-bench results**: `results/results.json` of the HyperAgent SWE-bench Lite submission in
  `swe-bench/experiments` at commit `ac9138ac` (`evaluation/lite/20240925_hyperagent_lite1/`),
  which gives each HyperAgent task's outcome.

Everything derived from these files that contains their content (the judge's items, the trace
index, the researchers' labels) is rebuilt by step 01 and not shipped either. Shipped: the LLM
responses (`raw/cache/`), the comparison graphs, the discovery reports, the taxonomy outputs of
both runs, the tables and `results/paper_numbers.json`.

## Layout

```
config.yaml        item construction, graph, judge and taxonomy settings
prompts/           discovery.md: judge and taxonomy prompts; placement.md: the placement call
annotations/       the authors' match assessments (category_matches.csv, final_mode_matches.csv)
scripts/           numbered steps (below); _mast_paths.py (paths, run directories), _mast.py
                   (trace parsing, labels, prompt loader)
raw/mast/          MANIFEST.json (pinned URLs, SHA-256); the downloads land here
raw/cache/         LLM responses, content-addressed (core.judging.cache): 5,996 records
results/           graph/, discovery/, taxonomy_all/ (249 traces); annotated54/ (54 traces);
                   tables/, paper_numbers.json; items/ and labels/ once step 01 has run
```

Shared code: `core/traces/condense.py` (trace condensation), `core/graph/regular.py` (exactly
regular graphs for an odd number of items), `core/judging/stages.py` (paid-stage mechanics,
replay, audit, retries), `core/cmv/taxonomy.py` (the dimension listing of the taxonomy prompt).

## Steps

Run from this directory with the repository's Python environment and `tiktoken` (the
`traces` extra). "API" marks steps that can call a paid API; those stages refuse to run without
`--yes`, and each has an offline replay (`collect`) that reads the shipped cache. Runtimes are
wall-clock on a laptop CPU.

| step | command | produces | paper artifact | API? | runtime |
|---|---|---|---|---|---|
| 00 | `scripts/00_fetch.py` | `raw/mast/github/`, `raw/mast/swebench/` (download, 53 MB) | App. `app:mast-dataset` | download | ~1 min |
| 01 | `scripts/01_build_items.py` | `results/items/` (249 items, trace index, condensation, leakage check), `results/labels/` | App. `app:mast-dataset` | no | ~2.5 min |
| 02 | `scripts/02_build_graph.py` | `results/graph/` (4,980 pairs) | App. `app:mast-methods` | no | seconds |
| 03 | `scripts/03_judge_discovery.py collect` | `results/discovery/` (cited dimensions) | Prompt `prm:mast-comp` | yes | ~2 min (replay) |
| 04 | library of steps 05 and 06 | the taxonomy call | Prompt `prm:mast-taxo` | — | — |
| 05 | `scripts/05_annotated_run.py setup`, `judge collect`, `taxonomy collect` | `results/annotated54/` | `tab:reb-mast-features-annotated` | yes | ~1 min (replay) |
| 06 | `scripts/06_taxonomy_all.py collect`, `place-collect`, `table` | `results/taxonomy_all/` | `tab:reb-mast-features-all` | yes | seconds (replay) |
| 07 | `scripts/07_paper_tables.py` | `results/tables/*.tex` (5 tables), `results/paper_numbers.json` | `tab:reb-mast-categories`, `tab:reb-mast-features-annotated`, `tab:reb-mast-features-all`, `tab:mast-match`, `tab:mast-comparison`; numbers in Sec. `sec:mast` and App. `app:mast_experiment` | no | seconds |

## Offline path (0 API calls)

After the download of step 00, everything replays from the shipped cache with no API key:

```
python scripts/00_fetch.py
python scripts/01_build_items.py
python scripts/02_build_graph.py
python scripts/03_judge_discovery.py collect
python scripts/05_annotated_run.py setup
python scripts/05_annotated_run.py judge collect
python scripts/05_annotated_run.py taxonomy collect
python scripts/06_taxonomy_all.py collect
python scripts/06_taxonomy_all.py place-collect
python scripts/06_taxonomy_all.py table
python scripts/07_paper_tables.py
```

Each `collect` rebuilds every request exactly (item text, prompt, model, limits) and reads its
response from `raw/cache/`, keyed by the SHA-256 of the request; a missing response is an error,
not an API call. The replay regenerates the shipped `results/` byte for byte.
`tests/test_mast_replay.py` (run with `pytest` from the repository root) checks that the
taxonomy and placement requests hit the cache and re-derive the shipped taxonomy outputs, that
the graphs rebuild identically, and, once step 01 has run, that all 6,060 comparison requests
hit the cache. `tiktoken` downloads its `o200k_base` encoding file on first use.

## Full paid path

To re-ask the LLM, run the paid stages with `--yes` (the key is read from the environment or
from `.env` at the repository root, and only when a request is not cached):

```
python scripts/03_judge_discovery.py smoke --yes      # 1% of the comparisons, realtime; then `estimate`
python scripts/03_judge_discovery.py run --yes        # Batch API, chunked, stops at 1.5 x the estimate
python scripts/03_judge_discovery.py audit            # then `retry --yes` for empty/unparseable records
python scripts/05_annotated_run.py judge run --yes    # same stages: smoke, estimate, run, audit, retry
python scripts/05_annotated_run.py taxonomy run --yes
python scripts/06_taxonomy_all.py run --yes
python scripts/06_taxonomy_all.py place --yes
```

followed by the offline path from step 03 on. `plan` (steps 05 and 06) and `place-plan` print
the size of a taxonomy or placement request without calling the API. Cost of a full re-run from
the token usage recorded in the cache: about $22.9 on the paper's basis (`core.judging.pricing`
rates at Batch-API prices: $19.58 and $2.59 for the comparisons, $0.18, $0.37 and $0.13 for the
taxonomy and placement calls), about $67 at current list prices ($57.80 and $7.58 for the
comparisons through the Batch API, about $1.9 for the three realtime gpt-5.4 calls).

## Determinism

* **Items** are a deterministic function of the pinned downloads and config.yaml (token counts
  with `tiktoken`'s `o200k_base`).
* **Graphs**: `core.graph.regular.build_regular_pairs` with `RandomState(42)` (structure) and
  `RandomState(43)` (presentation order).
* **Feature order** in the tables: by citations; ties keep the taxonomy's listing order (single
  dimensions: the order of the dimension table). Rows of `tab:reb-mast-categories` are ordered by
  flags, ties in the order of `annotations/category_matches.csv`.

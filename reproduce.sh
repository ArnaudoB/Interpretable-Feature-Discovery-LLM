#!/usr/bin/env bash
# Reproduce every table, figure and quoted number of the paper from the shipped LLM response
# caches. No API key is needed and no API call is made (Experiment 5 downloads its pinned input
# traces once, ~53 MB).
#
#   ./reproduce.sh all            # the five experiments, then collect figures into figures/
#   ./reproduce.sh exp1|...|exp5  # one experiment
#   ./reproduce.sh baselines-sae  # the SAE-sensitivity steps of the HypotheSAEs baseline (hsae extra)
#   ./reproduce.sh figures        # only collect the figure PDFs into figures/
#
# Set PYTHON to choose the interpreter (default: python).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
export MPLBACKEND=Agg

run() { echo "+ $*"; "$PY" "$@"; }

exp1() {
  cd "$ROOT/experiments/01_synthetic_cover_letters"
  local C=(--config config.yaml)
  run scripts/00_generate_dataset.py "${C[@]}"
  run scripts/01_build_pairs.py "${C[@]}"
  run scripts/04_fit_comparative.py "${C[@]}"
  run scripts/10a_sandwich_ci.py "${C[@]}"
  run scripts/06d_cost_match.py "${C[@]}"
  run scripts/06e_calibrate_theta.py "${C[@]}"
  run scripts/06f_tau_robustness.py "${C[@]}"
  run scripts/08_bootstrap.py "${C[@]}"
  run scripts/08b_bootstrap_taxonomy.py "${C[@]}"
  run scripts/08c_bootstrap_taxo_arm.py "${C[@]}"
  run scripts/08d_bootstrap_ours_letters.py "${C[@]}"
  run scripts/08d_bootstrap_ours_letters.py "${C[@]}" --frozen-taxonomy
  run scripts/08e_bootstrap_1b_letters.py "${C[@]}"
  run scripts/08e_bootstrap_1b_letters.py "${C[@]}" --arm 2b
  run scripts/08f_bootstrap_2a_letters.py "${C[@]}"
  run scripts/07d_score_pointwise_canonical.py collect "${C[@]}"
  run scripts/09b_ablation_table.py "${C[@]}"
  run scripts/09_build_tables_figures.py "${C[@]}"
  run scripts/10_paper_tables.py "${C[@]}"
  run scripts/11_beta_per_criterion.py "${C[@]}"
  run scripts/11b_beta_k_metrics.py "${C[@]}"
  run scripts/12_calibration.py "${C[@]}"
  # Additional analyses (App. app:reb-synth-extra) and the HypotheSAEs / LLooM baselines
  run scripts/14_dial_stability.py
  run scripts/15_paired_scoring.py
  run scripts/16_frequency_filter.py
  run scripts/17_budget_curve.py
  run scripts/19_hypothesaes_score.py act
  run scripts/19_hypothesaes_score.py llm
  run scripts/20_hypothesaes_scorecard.py
  local r
  for r in primary noseed seed1 seed2; do run scripts/23_lloom_scorecard.py llm --run "$r"; done
  run scripts/23_lloom_scorecard.py card
  run scripts/24_cache_inventory.py
  run scripts/13_claim_ledger.py "${C[@]}"
  run figures/make_recovery_heatmap_comparative.py
  run figures/make_recovery_heatmap_pointwise.py
  run figures/make_threshold_pair.py
  run figures/make_paired_panels.py
  run figures/make_calibration_figures.py "${C[@]}"
}

exp2() {
  cd "$ROOT/experiments/02_changemyview"
  run scripts/09_paired_lr.py
  run scripts/10_dimensionality.py
  run scripts/10b_matched_k.py
  run scripts/11_win_rates.py
  run scripts/12_contamination.py
  # Additional analyses (App. app:reb-cmv) and the HypotheSAEs / LLooM baselines
  run scripts/15_paired_tests.py
  run scripts/16_pooled_fits.py
  run scripts/17_length_adjusted.py
  run scripts/18_reliability.py
  run scripts/19_filter_controls.py
  run scripts/21_hypothesaes_score.py act
  run scripts/22_baselines_predict.py
  run scripts/23_baselines_matched_k.py analyse
  run scripts/13_paper_tables.py
  run scripts/14_paper_numbers.py
  run figures/make_cmv_dimension_accuracy.py
  run figures/make_cmv_dimension_curve.py
  run figures/make_cmv_diff_grid.py
  run figures/make_cmv_win_rates.py
  run figures/make_cmv_win_rates.py --full
}

exp3() {
  cd "$ROOT/experiments/03_interpretable_scoring"
  run scripts/00_build_pairs.py --run all
  run scripts/01_judge.py collect --run all
  run scripts/02_taxonomy.py --replay --run all
  run scripts/03_build_tensors.py --run all
  run scripts/04_fit.py --run all
  run scripts/05_diagnostics.py --run all
  run scripts/06_fit_reliable.py --run all
  run scripts/07_cross_judge_cluster.py --corpus all
  run scripts/08_calibration.py
  run figures/make_cross_judge_radar.py
  run figures/make_radar_panels.py
  run figures/make_total_score_distributions.py
  run figures/make_calibration_figures.py
  run scripts/09_paper_numbers.py
}

exp4() {
  cd "$ROOT/experiments/04_iclr_ai_reviews"
  run scripts/02_generate_ai_reviews.py collect
  run scripts/03_normalize.py
  run scripts/04_quality_checks.py
  run scripts/05_build_pairs.py
  run scripts/06_judge_discovery.py collect
  run scripts/07_taxonomy.py collect
  run scripts/08_fit_discovery.py
  run scripts/09_elicit_prior.py collect
  run scripts/10b_scorer_validation.py subset
  run scripts/11_baselines.py words
  run scripts/11_baselines.py embeddings
  run scripts/11_baselines.py zeroshot
  run scripts/12_hypothesaes.py finalize
  run scripts/10_score_jev.py collect --set all
  run scripts/10b_scorer_validation.py report
  run scripts/02b_generate_styles.py collect
  run scripts/14b_styles.py score
  run scripts/14b_styles.py zeroshot
  run scripts/14_predict.py all
  run scripts/14b_styles.py all
  run scripts/14d_single_review_robustness.py
  run scripts/14e_matched_transfer.py
  run scripts/16_paper_tables.py
}

# Experiment 5 needs one download (~53 MB): step 00 fetches the MAST traces and the SWE-bench
# results at pinned revisions and checks their SHA-256; no LLM call is made.
exp5() {
  cd "$ROOT/experiments/05_mast_traces"
  run scripts/00_fetch.py
  run scripts/01_build_items.py
  run scripts/02_build_graph.py
  run scripts/03_judge_discovery.py collect
  run scripts/05_annotated_run.py setup
  run scripts/05_annotated_run.py judge collect
  run scripts/05_annotated_run.py taxonomy collect
  run scripts/06_taxonomy_all.py collect
  run scripts/06_taxonomy_all.py place-collect
  run scripts/06_taxonomy_all.py table
  run scripts/07_paper_tables.py
}

# The two SAE-sensitivity analyses of the HypotheSAEs baseline. They load the shipped SAE
# checkpoints and need the hsae extra (hypothesaes, torch); not part of `all`.
baselines_sae() {
  cd "$ROOT/experiments/01_synthetic_cover_letters"
  run scripts/21_hypothesaes_sensitivity.py
  cd "$ROOT/experiments/02_changemyview"
  run scripts/24_hypothesaes_sensitivity.py
}

# Every figure of the paper, under the file name the paper includes.
figures() {
  local out="$ROOT/figures"
  mkdir -p "$out"
  local e1="$ROOT/experiments/01_synthetic_cover_letters/figures"
  local e2="$ROOT/experiments/02_changemyview/figures"
  local e3="$ROOT/experiments/03_interpretable_scoring/figures"
  local f
  for f in paired_a paired_b recovery_heatmap_comparative recovery_heatmap_m1 threshold_pair \
           calibration_reliability calibration_skill; do
    cp "$e1/$f.pdf" "$out/"
  done
  for f in cmv_dimension_accuracy cmv_dimension_curve cmv_diff_grid cmv_win_rates \
           cmv_win_rates_full length_adjusted cmv_matched_k_baselines; do
    cp "$e2/$f.pdf" "$out/"
  done
  for f in cross_judge_denoised_sigma total_score_distributions \
           radar_std_s_denoised_reliable_4judge_llm radar_std_s_denoised_reliable_asap_4judge_llm \
           calibration_reliability_4judge_llm calibration_reliability_asap_4judge_llm \
           calibration_brier_skill_4judge_llm; do
    cp "$e3/$f.pdf" "$out/"
  done
  echo "collected $(ls "$out"/*.pdf | wc -l) figures in $out"
}

case "${1:-all}" in
  exp1) exp1 ;;
  exp2) exp2 ;;
  exp3) exp3 ;;
  exp4) exp4 ;;
  exp5) exp5 ;;
  baselines-sae) baselines_sae ;;
  figures) figures ;;
  all) exp1; exp2; exp3; exp4; exp5; figures ;;
  *) echo "usage: $0 [all|exp1|exp2|exp3|exp4|exp5|baselines-sae|figures]" >&2; exit 2 ;;
esac

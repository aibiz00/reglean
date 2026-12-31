#!/bin/bash
# Recompute the tables, the figures and the appendix numbers of the paper from the stored results. No GPU, no benchmark data.
#   bash scripts/reproduce_paper.sh [processes]        (default 4; two to five minutes with 4 processes)
# Reports: paper/tables/reports/, paper/rowscores/report.md, paper/analysis/reports/ (what a script prints: *.log); figures:
# paper/figures/out/. paper/README.md says which report belongs to which table, figure or section.
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3
export PYTHON PYTHONPATH=. PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
LOG=paper/analysis/reports/logs; export LOG; mkdir -p "$LOG"
run() { n=$(basename "$1" .py); [ $# -gt 1 ] && n="$n.${2#--}"; "$PYTHON" "$@" > "$LOG/$n.log" 2>&1 && echo "ok      $*" || echo "FAILED  $*  ($LOG/$n.log)"; }
export -f run
xargs -P "${1:-4}" -L 1 bash -c 'run "$@"' _ <<'JOBS'
paper/rowscores/evaluate_rules.py
paper/rowscores/low_false_positives.py
paper/rowscores/local_share_typings.py
paper/tables/table2_main.py
paper/tables/table3_training.py
paper/tables/table7_robust.py
paper/tables/table8_alternatives.py
paper/tables/table9_union.py
paper/tables/table15_timing.py
paper/tables/head_alone.py
paper/analysis/published_values_table.py --main
paper/analysis/published_values_table.py --multi
paper/analysis/published_values_table.py --ofatad
paper/analysis/table1_types.py
paper/analysis/head_on_detectors.py paper
paper/analysis/refitted_head.py
paper/analysis/head_vs_reglean.py
paper/analysis/neighbour_score_alone.py
paper/analysis/gain_by_type.py
paper/analysis/local_share_cut.py
paper/analysis/types_public.py summary
paper/analysis/encoder_training_strategies.py
paper/analysis/encoder_controls_table.py
paper/analysis/encoder_loss_controls.py
paper/analysis/encoder_loss_ladder.py
paper/analysis/backbone_loss_ladder.py bb
paper/analysis/backbone_loss_ladder.py bo
paper/analysis/encoder_alone_after_joint.py report
paper/analysis/encoder_distance_moved.py report
paper/analysis/prior_share.py
paper/analysis/probe_row_token.py report
paper/analysis/row_token_readout.py report
paper/analysis/inject_summary.py
paper/analysis/evidence_choice_probes.py report
paper/analysis/coltype_checks.py strata
paper/analysis/coltype_checks.py probe
paper/analysis/encoder_axes_off.py
paper/analysis/normal_row_statistics.py report
paper/analysis/stage2_ablations.py
paper/analysis/stage2_settings.py
paper/analysis/contamination.py report
paper/analysis/training_rows.py report
paper/analysis/irrelevant_columns.py report
paper/analysis/copies_adbench.py
paper/analysis/copies_odd_ovr.py
paper/analysis/copies_removed_both.py
paper/analysis/copied_outlier_rank.py --judge
paper/analysis/cluster_boot.py
paper/analysis/tactic_on_densbench.py report
paper/analysis/lemma1_check.py
paper/analysis/example_a2_check.py
JOBS
# the two that read what the jobs above wrote
xargs -P 2 -L 1 bash -c 'run "$@"' _ <<'JOBS'
paper/rowscores/report.py
paper/figures/make_figures.py
JOBS

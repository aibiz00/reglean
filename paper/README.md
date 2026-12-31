# From the paper to the code

`bash scripts/reproduce_paper.sh` runs every script marked ● from the stored results (no GPU, no benchmark data). Run single scripts
from the repository root with `PYTHONPATH=.`. Reports are written to `paper/tables/reports/` (T), `paper/rowscores/report.md` (R)
and `paper/analysis/reports/` (A); figures to `paper/figures/out/`.

## Figures

| Figure | Script | Input |
|---|---|---|
| 1 overview | ● `figures/make_figures.py` | `runs/rowscores/`, `runs/bench/`, `results/` |
| 2 architecture | `figures/figure2_architecture.tex` (TikZ) | |
| 3 training generators | `figures/generators.py` (needs `third_party/outformer`) | `reglean/gen.py`, `checkpoints/reglean_stage2/probe.json` |
| 4 learned head against fixed statistics | ● `figures/make_figures.py` | `runs/rowscores/` |
| 5 ablations | ● `analysis/stage2_ablations.py`, then `figures/make_figures.py` | `runs/bench/<benchmark>/ab-ab_*.csv` |
| 7 contamination | ● `figures/make_figures.py` | `figures/ablation_contamination.json` (summary numbers) |
| 6 average ranks | ● `figures/make_figures.py` | as Table 2 |

## Tables

| Table | Script | Report |
|---|---|---|
| 1 outlier types, LOF and KDE typing | ● `analysis/table1_types.py` (types and scores: `analysis/typed_auroc.py`) | A `table1_types.md` |
| 2 main comparison, 14 methods | ● `tables/table2_main.py` | T `table2_main.md` |
| 3 how the evidence enters; 14 same start | ● `tables/table3_training.py`; the retraining: `scripts/retrain_backbones.sh` | T `table3_training.md` |
| 4 neighbour term and fusion; 11, 12, 13 | ● `rowscores/report.py` | R |
| 5 list of generators | `checkpoints/reglean_stage2/{probe,allocation}.json` | |
| 6 published values | ● `analysis/published_values_table.py --main` | A |
| 7 breadth of the lead | ● `tables/table7_robust.py` | T `table7_robust.md` |
| 8 simpler alternatives | ● `tables/table8_alternatives.py` | T `table8_alternatives.md` |
| 9 tail statistics against the untrained union | ● `tables/table9_union.py` | T `table9_union.md` |
| 10 gain by the share of local outliers | ● `analysis/gain_by_type.py`, `analysis/local_share_cut.py` | A |
| 15 inference time | ● `tables/table15_timing.py` (measured by `python -m bench.timing`, GPU) | T `table15_timing.md` |

## Sections and appendices

| Where | What | Script |
|---|---|---|
| 3, 4.1 | share of local outliers in the public priors and in all stage-1 generators | `analysis/generator_types.py`, with `--density` for the three density generators (CPU, under a minute, needs `third_party/outformer`; A `generator_types.md`, `generator_types_density.md`) |
| 3, 5.6 | recall at 5% false positives | ● `rowscores/low_false_positives.py` |
| 3 | neighbour score alone; neighbours from the encoder's own contexts | ● `analysis/neighbour_score_alone.py`; `tables/table8_alternatives.py` (last line of its report) |
| 4.3, A.2 | can probes or statistics of the normal rows choose the evidence? | ● `analysis/evidence_choice_probes.py report`, `analysis/normal_row_statistics.py report` |
| 4.4, B.3, D.3 | hand-chosen mixture, number of stage-2 tables, training seeds, head without local generators | ● `analysis/stage2_settings.py` |
| 5.2 | against detectors trained on each dataset | ● `tables/table2_main.py` (last lines of its report) |
| 5.3, D.5 | what the shared loss does to each backbone | ● `tables/table3_training.py`, `analysis/{encoder_loss_controls,encoder_loss_ladder,backbone_loss_ladder,encoder_controls_table,encoder_alone_after_joint,encoder_distance_moved}.py` |
| 5.3 | our encoder: prior enrichment, joint, frozen; other shares | ● `analysis/encoder_training_strategies.py`, `analysis/prior_share.py` |
| 5.4, D.4 | the factorial of neighbour terms and fusions | ● `rowscores/evaluate_rules.py`, then `rowscores/report.py` |
| D.4 | split by the share of local outliers, LOF and KDE typing | ● `rowscores/local_share_typings.py` (`rowscores/local_share_typings.md`) |
| 5.5 | head on 11 other detectors, refitted head, head alone | ● `analysis/head_on_detectors.py paper`, `analysis/refitted_head.py`, `analysis/head_vs_reglean.py`, `tables/head_alone.py` |
| 5.6 | training rows, irrelevant columns | ● `analysis/training_rows.py report`, `analysis/irrelevant_columns.py report` |
| 5.6 | ablations | ● `analysis/stage2_ablations.py` |
| A.1, A.2 | numerical checks of the lemma and the example | ● `analysis/lemma1_check.py`, `analysis/example_a2_check.py` |
| B.1 | discrete columns; probe of the column type | ● `analysis/coltype_checks.py strata`, `analysis/coltype_checks.py probe` |
| B.3 | difficulty of the weak-cue generators | `analysis/stage1_density_types.py` (CPU, under a minute, needs `third_party/outformer`; A `stage1_density_types.md`) |
| C | duplicated rows | ● `analysis/copies_{adbench,odd_ovr,removed_both}.py`, `analysis/copied_outlier_rank.py --judge` |
| C | related datasets, OFA-TAD | ● `analysis/cluster_boot.py`, `analysis/published_values_table.py --ofatad` |
| C | TaskBridge | `analysis/taskbridge_comparison.py` (needs TaskBridge's released results, see its header) |
| D.2 | what the encoder reads, encoder with half of its tables from local generators, one axis off, injected outliers | ● `analysis/probe_row_token.py report`, `analysis/row_token_readout.py report`, `analysis/prior_share.py`, `analysis/encoder_axes_off.py`, `analysis/inject_summary.py`; `analysis/cell_loc.py` |
| D.2 | local share of the public priors under nine settings of the LOF rule | `analysis/typing_sensitivity.py` (CPU, under a minute, needs `third_party/outformer`; A `typing_sensitivity.md`) |
| D.6 | context contamination | ● `analysis/contamination.py report` |
| D.8 | DensBench | `python -m bench.comprehensive --dens`; ● `analysis/tactic_on_densbench.py report` |

`rowscores/store_scores.py` writes the row scores from the benchmark data (CPU, several hours), and `rowscores/fit_fusion.py` fits the
six coefficients of Table 11.

## Numbers without stored results

- TaskBridge: its released results are not redistributed (`analysis/taskbridge_comparison.py` reads them).

## Weights that are not included

Our encoder after enriched, joint or continued training is here (`runs/reglean/{jx,jxa,rv1,m5}*/model.pt`, 39 files, 84 MB). The retrained
FoMo-0D and OutFormer-L4 (`runs/bb`, `runs/bo`: 49 files, 2.3 GB) are not, because of their size; their logs, their heads and their
scores on every dataset are. No table or figure needs these weights, only scoring the two backbones again.
`scripts/retrain_backbones.sh` trains them from scratch, and `runs/WEIGHTS.sha256` lists the checksums of the original files.

## Notes on single rows

- Table 8, neighbour statistics in the encoder's contexts: the head is fitted again on statistics computed within 512-row contexts
  (`runs/reglean/reglean_ctx512`). It is not the released head run on fewer rows, which would mix the effect of the smaller
  reference set with a head fitted to other statistics.
- Table 15 (`runs/bench/timing_rerun/`) was measured with no other computation on the GPU and one setting for every method:
  `OMP_NUM_THREADS=8 python -m bench.timing --method <m>`, ReGlean's members scored one after another (`REGLEAN_THREADS=1`, the default),
  8 workers for LOF and IForest, CPU governor `performance` and CPU sleep state C2 off. The methods ran one at a time, except that DTE-NP
  (CPU only) ran on the second processor at the same time. `runs/bench/timing/` keeps an earlier measurement during which another process
  used the same GPU; the report shows both.

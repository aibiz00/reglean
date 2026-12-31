# Stored results

`results/` and `runs/bench/` hold one csv for each benchmark and method: `file, dataset, seed, auroc, auprc, ...`, one row for each file
and seed. `bench/run.py` writes this format. Seeds change the split on ADBench and only the model's randomness elsewhere.

## runs/bench/{adbench,oddbench,ovrbench,densbench}

| Name | Method |
|---|---|
| `<m>@t1b`, `<m>+h10f` | detector alone, and with the frozen head, from the same run |
| `<m>+h10f-rf` | with a head refitted to that detector |
| `reglean-localonly` | neighbour score alone |
| `reglean-s1`, `reglean-s2` | ReGlean with the head from training seed 1 and 2 |
| `reglean-ctx512` | ReGlean with a head fitted again and run on neighbours from 512-row contexts (8, averaged); not the released head |
| `reglean-handmix`, `reglean-nolocal`, `lc-sw_n<tables>_s0` | head from a hand-chosen mixture; without the local generators; from other numbers of stage-2 tables |
| `reglean-encoder-no{rel,pop,chip,hist}` | encoder with the relation, population or row axis, or the history features, switched off at inference |
| `ab-ab_*` | stage-2 variants of Figure 5 (labels: `paper/analysis/stage2_ablations.py`) |
| `reglean-encoder+{knn,lof,knn+lof}` | untrained union of the encoder score with kNN, LOF or both |
| `reglean-encoder+{lf10dr,lf10d,lf10r}` | untrained union U with the two tail statistics; with log d only; with log(d / kappa) only |
| `jxa_s0`, `jxa_p{00,10,20,50}_s0` | our encoder with stage-2 tables in its prior (35%, and other shares) |
| `joint-jx` | our encoder and head trained together from scratch |
| `bb_*`, `bo_*` | retrained FoMo-0D (`bb`) and OutFormer-L4 (`bo`); suffix `_s1`, `_s2`: training seeds 1 and 2 |
| `.._i`, `.._ii_x`, `.._iv_x`, `.._v_u`, `.._iii_r` | backbone alone; prior enrichment; joint training; untrained union; frozen attachment |
| `.._iii_ws`, `.._iv_wsh` | continued from the converged backbone on stage-1 and stage-2 tables: frozen attachment, joint training |
| `.._iii_w`, `.._iv_w` | the same with stage-2 tables only |
| `.._iv_wo`, `.._iv_wl`, `.._iv_wg`, `.._iv_ws`, `.._iv_wn` | backbone scored alone after continuing it on its own loss; with class balance; on the calibrated term alone; on the shared loss; on the term without centring and scaling |
| `joint-m5{mfrozen,joint,msplit,xnocenter}-s*` | our encoder from one checkpoint: frozen; shared loss; detached scores; shared loss without centring and scaling |
| `joint-rv1{iii,iv,ivb}-s*` | our encoder, same start: frozen; joint; joint with a class-balanced loss |
| `m5e_*` | our encoder scored alone after one of these runs |

`timing_rerun/<m>.csv`: seconds for each table (`bench/timing.py`), as in Table 15. `timing/<m>.csv`: an earlier measurement on a shared GPU.

`*_dedup`, `*_dedupx`: test normals (and outliers) that copy a training row removed. `*_cpu`: CPU runs used by the copy checks.
`e2_*`: outliers injected into real tables, by kind.

## runs/rowscores

Scores of every test row on the 1,386 public datasets with at most 64 columns (`*.npz`; arrays: header of
`paper/rowscores/store_scores.py`), and what the scripts there compute from them. `fitted/`: the coefficients of Table 11.

## runs/exp

| Folder | Content | Script in `paper/analysis/` |
|---|---|---|
| `fr3b`, `types_kde` | type of every test outlier (`codes.npz`) and AUROC by type: LOF typing, KDE typing | `typed_auroc.py`, `table1_types.py` |
| `types_public`, `types_backbone`, `hc1` | outlier counts of each type and scores of the union | `types_public.py`, `gain_by_type.py` |
| `c0`, `a3` | encoder and neighbour score on OddBench, probes of the normal rows | `evidence_choice_probes.py` |
| `coltype` | share of discrete columns; column representations and labels of the probe | `coltype_checks.py` |
| `normal_stats` | 14 statistics of the normal rows of 201 datasets | `normal_row_statistics.py` |
| `ax` | linear probes on the row token | `probe_row_token.py`, `prior_share.py` |
| `rg` | what the encoder's score follows | `row_token_readout.py` |
| `m5r` | how far the encoder moves | `encoder_distance_moved.py` |
| `cr` | contaminated context | `contamination.py` |
| `nt`, `nr` | number of training rows, irrelevant columns | `training_rows.py`, `irrelevant_columns.py` |
| `dr`, `copies_*` | copied rows | `copied_outlier_rank.py`, `copies_*.py` |
| `tc` | TACTIC on DensBench | `tactic_on_densbench.py` |

## runs/reglean, runs/bb, runs/bo

`runs/reglean/hr_<m>`: refitted heads; `reglean_handmix`, `reglean_nolocal`, `sw_*`: the other settings of `stage2_settings.py`;
`s2_contaminated[_k20]`: heads from contaminated stage-2 tables (Appendix D.6); `jx_s0`, `jxa_*`, `rv1_*`, `m5*`: configuration, log, weights and head of
our encoder after enriched, joint or continued training (`reglean/train.py`); `fair_jx`: the head trained jointly from scratch; `reglean_s1`, `reglean_s2`: the head from
training seeds 1 and 2; `reglean_ctx512`: the head for 512-row contexts; `ab_*`: the heads of Figure 5; `bx2_staged_{bb,bo}[_s1|_s2]`: the
heads and allocations fitted for the retrained FoMo-0D and OutFormer-L4. `runs/{bb,bo}/<condition>`: training log and, where a head was trained
along, `head.npz` of each retraining. `WEIGHTS.sha256` lists the weights of all these runs: ours are here (`model.pt`), those of the two
backbones are not included because of their size (`paper/README.md`).

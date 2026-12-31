# Published values (not run here)

`adbench/<method>.csv`: values on each dataset for the 57 ADBench datasets from the OutFormer paper (ICML 2026), Appendix
Table 35 (AUROC) and Table 34 (AUPRC). One row per dataset (`seed = -1`, mean over 5 seeds); the `source` column gives
the origin.

- The baseline values in the OutFormer table equal those of the FoMo-0D paper table (values of the DTE paper) to three
  decimals for all 57 datasets × 9 methods.
- kNN, LOF, IForest and DTE-NP values there are therefore single default configurations, not grid means (e.g. breastw
  kNN 0.990, grid mean 0.992).
- The split protocol is the same as ours (DTE / ADBench semi-supervised).

`oddbench/<method>.csv`, `ovrbench/<method>.csv`: values on each dataset from the leaderboard of the macrOData paper (Ding,
Klüttermann, Wen, Chen, Akoglu, arXiv 2602.09329; huggingface.co/spaces/MacrOData-CMU/MacrOData,
`src/results/all_aggregated_auroc_macrodata.csv` and `all_aggregated_aupr_macrodata.csv`). Despite their names, these two
files hold the values on each dataset.

- Methods: ICL, DTE-C, TabPFN-OD, kNN, DTE-NP, LOF, IForest, GOAD, FoMo-0D, OutFormer. The leaderboard has no DDPM or
  DeepSVDD.
- The leaderboard lists 756 OvRBench datasets; `TwoNorm`, which is not in our list, is dropped to give 755.
- Split check against our own runs (AUROC on each dataset):

| Bench | Method | Datasets | Our runs, mean | Published, mean | Median absolute difference | Correlation |
|---|---|---:|---:|---:|---:|---:|
| OddBench | kNN (grid) | 237 | 0.747 | 0.747 | 0.000 | 0.997 |
| OddBench | DTE-NP (grid) | 73 | 0.759 | 0.761 | 0.000 | 0.996 |
| OddBench | OutFormer | 690 | 0.744 | 0.753 | 0.006 | 0.943 |
| OddBench | FoMo-0D | 690 | 0.727 | 0.726 | 0.007 | 0.934 |
| OvRBench | OutFormer | 755 | 0.720 | 0.725 | 0.006 | 0.961 |

kNN and DTE-NP grid means agree on each dataset, so the splits are the same.

**OvRBench ICL is left out.** The leaderboard's OvRBench ICL column equals its DTE-C column for all 756 datasets; in the
macrOData paper, Table 15 (OvRBench AUPRC) also gives ICL and DTE-C the same values, while OutFormer's Table 17 gives
different ones. A direct check on three OvRBench files matched the column to DTE-C. `ovrbench/dte-c.csv` is used and
there is no `ovrbench/icl.csv`; ICL is ranked on ADBench and OddBench only.

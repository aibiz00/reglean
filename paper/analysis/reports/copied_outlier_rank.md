# Rank of test outliers identical to a training row (OddBench, 12 files, duplicated test normals removed)

AUROC of those outliers against the test normals: 0 = all ranked below every normal (scored as most normal), 0.5 = ranked like a normal at random. Mean over the 12 files (seed 0 draw from the 73 with > 20% duplicated normals); `paper/analysis/copied_outlier_rank.py`.

| Method | duplicate outliers vs normals | other outliers vs normals | all rows | all rows = stored csv |
|---|---:|---:|---:|---|
| ReGlean | 0.137 (min 0.000, max 0.672) | 0.763 | 0.581 | max diff 0.0e+00 |
| encoder alone | 0.180 (min 0.000, max 0.750) | 0.757 | 0.591 | max diff 0.0e+00 |
| OutFormer | 0.393 (min 0.104, max 0.670) | 0.724 | 0.629 | max diff 0.0e+00 |
| kNN | 0.130 (min 0.005, max 0.394) | 0.696 | 0.507 | max diff 0.0e+00 |
| DTE-NP | 0.099 (min 0.000, max 0.435) | 0.702 | 0.499 | max diff 0.0e+00 |

Files: AgilePriority, AndroidIntentMalware, BuildingInspections, CourierShipmentStatus, DevCycleAnomalies, EpidemiologyCases, HockeyPlayerStatus, MagicCardRarity, MosquitoHandling, PriorityClassification, SMSClassification, TerroristActivity; duplicate outliers per file: median 45, share of outliers 33% (median).

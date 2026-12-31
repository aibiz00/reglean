# Duplicated test normals and copied test outliers removed

Bench seed 0, CPU. Only files with such outliers were rerun (REGLEAN_NPZ_DEDUP=1 REGLEAN_NPZ_DEDUP_OUT=1); the other files keep the values of copies_odd_ovr.py values for the same files are the comparison. File-level paired bootstrap, 10,000 resamples.

## oddbench

Files with outliers identical to a training row: 134; excluded (no outlier or < 10 normals left): 7; scored by every finished method: 127 of 127. Methods finished on some files: ReGlean 127, encoder alone 127, OutFormer 127, kNN 127, DTE-NP 127.

| Difference | subset | normals removed [95%] | copied outliers also removed [95%] |
|---|---|---|---|
| ReGlean − OutFormer | share > 20% (73) | -0.0588 [-0.1041, -0.0143] | +0.0420 [+0.0034, +0.0804] |
| ReGlean − OutFormer | all affected (127) | -0.0200 [-0.0489, +0.0081] | +0.0434 [+0.0189, +0.0680] |
| ReGlean − encoder alone | share > 20% (73) | -0.0235 [-0.0474, -0.0001] | +0.0001 [-0.0236, +0.0240] |
| ReGlean − encoder alone | all affected (127) | -0.0104 [-0.0250, +0.0040] | +0.0046 [-0.0094, +0.0190] |
| ReGlean − kNN | share > 20% (73) | +0.0493 [+0.0117, +0.0885] | +0.0692 [+0.0292, +0.1103] |
| ReGlean − kNN | all affected (127) | +0.0408 [+0.0173, +0.0657] | +0.0531 [+0.0278, +0.0791] |
| ReGlean − DTE-NP | share > 20% (73) | +0.0549 [+0.0205, +0.0915] | +0.0606 [+0.0210, +0.1008] |
| ReGlean − DTE-NP | all affected (127) | +0.0420 [+0.0198, +0.0652] | +0.0446 [+0.0199, +0.0701] |

Whole benchmark (affected files: both removed; other files: duplicated normals removed):

| Method | files | mean AUROC |
|---|---:|---:|
| ReGlean | 678 | 0.7853 |
| encoder alone | 678 | 0.7712 |
| OutFormer | 678 | 0.7379 |
| kNN | 678 | 0.7469 |
| DTE-NP | 678 | 0.7573 |

ReGlean − OutFormer, whole benchmark (678 files): +0.0475 [+0.0376, +0.0577]
ReGlean − OutFormer, > 20% duplicated (130 files): normals removed -0.0270 [-0.0567, +0.0022] -> copied outliers also removed +0.0295 [+0.0036, +0.0565]
ReGlean − encoder alone, > 20% duplicated (130 files): normals removed -0.0098 [-0.0278, +0.0072] -> copied outliers also removed +0.0034 [-0.0140, +0.0209]
ReGlean − kNN, > 20% duplicated (130 files): normals removed +0.0416 [+0.0145, +0.0695] -> copied outliers also removed +0.0528 [+0.0240, +0.0820]

## ovrbench

Files with outliers identical to a training row: 154; excluded (no outlier or < 10 normals left): 5; scored by every finished method: 149 of 149. Methods finished on some files: ReGlean 149, encoder alone 149, OutFormer 149, kNN 149, DTE-NP 149.

| Difference | subset | normals removed [95%] | copied outliers also removed [95%] |
|---|---|---|---|
| ReGlean − OutFormer | share > 20% (67) | -0.0407 [-0.0834, +0.0070] | +0.0324 [-0.0045, +0.0780] |
| ReGlean − OutFormer | all affected (149) | -0.0020 [-0.0252, +0.0229] | +0.0354 [+0.0156, +0.0579] |
| ReGlean − encoder alone | share > 20% (67) | -0.0126 [-0.0332, +0.0084] | -0.0019 [-0.0226, +0.0192] |
| ReGlean − encoder alone | all affected (149) | +0.0018 [-0.0095, +0.0131] | +0.0083 [-0.0024, +0.0192] |
| ReGlean − kNN | share > 20% (67) | -0.0034 [-0.0376, +0.0364] | -0.0071 [-0.0409, +0.0326] |
| ReGlean − kNN | all affected (149) | +0.0106 [-0.0087, +0.0318] | +0.0100 [-0.0095, +0.0314] |
| ReGlean − DTE-NP | share > 20% (67) | -0.0225 [-0.0640, +0.0226] | +0.0012 [-0.0339, +0.0417] |
| ReGlean − DTE-NP | all affected (149) | +0.0013 [-0.0212, +0.0246] | +0.0119 [-0.0078, +0.0335] |

Whole benchmark (affected files: both removed; other files: duplicated normals removed):

| Method | files | mean AUROC |
|---|---:|---:|
| ReGlean | 748 | 0.7482 |
| encoder alone | 748 | 0.7327 |
| OutFormer | 748 | 0.7160 |
| kNN | 748 | 0.7307 |
| DTE-NP | 748 | 0.7355 |

ReGlean − OutFormer, whole benchmark (748 files): +0.0322 [+0.0255, +0.0395]
ReGlean − OutFormer, > 20% duplicated (94 files): normals removed -0.0225 [-0.0589, +0.0186] -> copied outliers also removed +0.0297 [-0.0030, +0.0662]
ReGlean − encoder alone, > 20% duplicated (94 files): normals removed -0.0122 [-0.0306, +0.0056] -> copied outliers also removed -0.0045 [-0.0227, +0.0131]
ReGlean − kNN, > 20% duplicated (94 files): normals removed +0.0047 [-0.0248, +0.0371] -> copied outliers also removed +0.0022 [-0.0273, +0.0344]

**Summary (OddBench share > 20%, ReGlean − OutFormer): INDISTINGUISHABLE OUTLIERS**

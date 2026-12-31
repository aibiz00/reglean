# Row-token readout (A) and type decomposition of adding vs staged (B): local evidence read from the encoder's row token (A) and type decomposition of adding vs staged (B)

A  Is the local evidence that the head reads from raw neighbour statistics recoverable from the frozen encoder's row token?
   Same pipeline as ReGlean (score_stage2 with the released stage-2 head and an all-row context), one change: the head's
   local term l = loc(local_feats) is replaced by a per-table linear readout of l from the encoder's row token g (mean over
   the 8 members). The readout is fitted on the held-out train normals R only (label-free; 2-fold cross-fit on R, so the
   calibration rows get out-of-fold values; test rows get the mean of the two fits). Everything else (encoder score,
   calibration, noisy-OR coefficients) is the released configuration.
B  Exact decomposition of an AUROC difference by outlier type: AUROC = sum over types of (share of outliers) x (AUROC of
   that type's outliers against all test normals). Types as types_public.types (global / local / neither, train normals
   as reference). Methods: encoder alone (reglean-encoder), prior enrichment (jxa_s0, Table 3), staged (ReGlean).

Files: 347 (adbench 47, densbench 100, oddbench 100, ovrbench 100).

## Reproduction (this pass vs stored bench csv, seed 0, max |diff|)

| bench | encoder | added | staged |
|---|---|---|---|
| adbench | 2.8e-04 | 2.8e-04 | 6.1e-04 |
| densbench | 5.0e-06 | 5.0e-06 | 1.0e-05 |
| oddbench | 1.1e-03 | 2.0e-03 | 7.7e-03 |
| ovrbench | 9.8e-03 | 8.7e-03 | 9.8e-03 |

## A. Readout of the local term from the row token

| bench | files | ρ(readout, l) test rows | staged − encoder | readout − encoder | readout − staged | recovered share |
|---|---|---|---|---|---|---|
| adbench | 47 | 0.89 (median) | +0.0110 [+0.0028, +0.0199] | +0.0095 [+0.0018, +0.0183] | -0.0015 [-0.0066, +0.0031] | 0.86 |
| densbench | 100 | 0.90 (median) | +0.0415 [+0.0303, +0.0540] | +0.0392 [+0.0279, +0.0517] | -0.0023 [-0.0042, -0.0007] | 0.94 |
| oddbench | 100 | 0.77 (median) | +0.0041 [-0.0122, +0.0190] | +0.0039 [-0.0085, +0.0162] | -0.0002 [-0.0103, +0.0130] | 0.96 |
| ovrbench | 100 | 0.86 (median) | +0.0141 [+0.0058, +0.0229] | +0.0076 [+0.0003, +0.0147] | -0.0065 [-0.0114, -0.0021] | 0.54 |

AUROC of the local term alone: raw-statistics l vs its row-token readout (mean): adbench 0.840 vs 0.823; densbench 0.925 vs 0.923; oddbench 0.723 vs 0.720; ovrbench 0.751 vs 0.732

**Summary A (public benchmarks): INFORMATION PRESENT** (recovered share = (readout − encoder) / (staged − encoder); ≥ 0.5 on all three: present, ≤ 0.2 on all three: lost)

## B. Type decomposition (public benchmarks pooled over outliers)

Per method and type: share-weighted contribution to the AUROC difference to the encoder alone, Σ_files n_type·(AUROC_type − AUROC_type,enc) / Σ_files n_an (exact: the per-file all-outlier AUROC is the outlier-weighted mean of the type AUROCs).

| bench | share global / local / neither | method | Δ global | Δ local | Δ neither | Δ total (sum) | mean per-file Δ AUROC |
|---|---|---|---|---|---|---|---|
| adbench | 46.9% / 3.2% / 49.9% | add | +0.0049 | +0.0004 | -0.0024 | +0.0028 | -0.0014 |
| adbench | 46.9% / 3.2% / 49.9% | staged | +0.0217 | +0.0013 | +0.0109 | +0.0339 | +0.0110 |
| oddbench | 14.1% / 4.4% / 81.5% | add | -0.0002 | -0.0001 | +0.0005 | +0.0002 | -0.0020 |
| oddbench | 14.1% / 4.4% / 81.5% | staged | +0.0005 | +0.0016 | +0.0170 | +0.0191 | +0.0041 |
| ovrbench | 26.5% / 3.0% / 70.5% | add | -0.0005 | -0.0000 | -0.0002 | -0.0007 | +0.0004 |
| ovrbench | 26.5% / 3.0% / 70.5% | staged | +0.0017 | +0.0021 | +0.0216 | +0.0254 | +0.0141 |

Mean type AUROC (files with ≥ 5 outliers of the type):

| bench | type | files | encoder | added | staged | readout |
|---|---|---|---|---|---|---|
| adbench | global | 41 | 0.966 | 0.967 | 0.970 | 0.971 |
| adbench | local | 15 | 0.906 | 0.895 | 0.934 | 0.921 |
| adbench | neither | 39 | 0.775 | 0.772 | 0.785 | 0.787 |
| densbench | global | 62 | 0.976 | 0.976 | 0.995 | 0.994 |
| densbench | local | 68 | 0.936 | 0.971 | 0.989 | 0.988 |
| densbench | neither | 59 | 0.748 | 0.773 | 0.812 | 0.802 |
| oddbench | global | 55 | 0.985 | 0.981 | 0.983 | 0.985 |
| oddbench | local | 41 | 0.901 | 0.908 | 0.949 | 0.935 |
| oddbench | neither | 90 | 0.705 | 0.703 | 0.710 | 0.709 |
| ovrbench | global | 87 | 0.973 | 0.970 | 0.978 | 0.978 |
| ovrbench | local | 62 | 0.889 | 0.892 | 0.953 | 0.917 |
| ovrbench | neither | 92 | 0.698 | 0.700 | 0.717 | 0.708 |

## Local outliers, adding vs staged (files with ≥ 5 local outliers; file bootstrap 95%)

| bench | files | encoder | added | staged | added − encoder | staged − added |
|---|---|---|---|---|---|---|
| adbench | 15 | 0.906 | 0.895 | 0.934 | -0.0113 [-0.0319, +0.0085] | +0.0389 [+0.0066, +0.0816] |
| oddbench | 41 | 0.901 | 0.908 | 0.949 | +0.0078 [-0.0040, +0.0215] | +0.0405 [+0.0206, +0.0636] |
| ovrbench | 62 | 0.889 | 0.892 | 0.953 | +0.0028 [-0.0038, +0.0090] | +0.0607 [+0.0378, +0.0901] |
| densbench | 68 | 0.936 | 0.971 | 0.989 | +0.0345 [+0.0187, +0.0517] | +0.0175 [+0.0008, +0.0395] |

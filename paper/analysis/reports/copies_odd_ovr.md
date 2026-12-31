# OddBench and OvRBench with duplicated test normals removed

Bench seed 0. Removal after the 20,000-row cap (REGLEAN_NPZ_DEDUP=1). kNN and DTE-NP: both protocols on CPU. Other methods: stored original rows. File-level paired bootstrap, 10,000 resamples.

## oddbench

Files 690; fewer than 10 test normals after removal: 8 (excluded from both protocols); compared: 682. Files with any duplicated test normal: 354 (median share among them 0.099, share > 20%: 142). Test outliers identical to a training row (kept): 26044 in 134 files.

| Method | original | deduplicated | change [95%] | max abs diff, files without duplicates |
|---|---|---|---|---|
| ReGlean | 0.7944 | 0.7622 | -0.0321 [-0.0394, -0.0253] | 4.5e-04 |
| encoder alone | 0.7798 | 0.7516 | -0.0281 [-0.0351, -0.0218] | 1.5e-04 |
| OutFormer | 0.7425 | 0.7286 | -0.0138 [-0.0179, -0.0101] | 6.0e-04 |
| kNN | 0.7578 | 0.7264 | -0.0314 [-0.0384, -0.0248] | 0.0e+00 |
| DTE-NP | 0.7679 | 0.7349 | -0.0330 [-0.0401, -0.0264] | 0.0e+00 |

kNN CPU rerun vs stored knn@t1b (original protocol, 690 files): max |diff| 0.0e+00, mean 0.0e+00

DTE-NP CPU rerun vs stored dte-np@t1b (original protocol, 690 files): max |diff| 0.0e+00, mean 0.0e+00

| Difference | subset | original [95%] | deduplicated [95%] | verdict |
|---|---|---|---|---|
| ReGlean − OutFormer | all (682) | +0.0519 [+0.0415, +0.0623] | +0.0336 [+0.0226, +0.0447] | same sign and significance |
| ReGlean − OutFormer | share > 20% (134) | +0.0512 [+0.0239, +0.0771] | -0.0351 [-0.0667, -0.0051] | CHANGED (reported only) |
| ReGlean − encoder alone | all (682) | +0.0146 [+0.0096, +0.0200] | +0.0106 [+0.0051, +0.0164] | same sign and significance |
| ReGlean − encoder alone | share > 20% (134) | +0.0066 [-0.0071, +0.0201] | -0.0126 [-0.0307, +0.0048] | CHANGED (reported only) |
| ReGlean − kNN | all (682) | +0.0366 [+0.0281, +0.0453] | +0.0359 [+0.0268, +0.0453] | same sign and significance (reported only) |
| ReGlean − kNN | share > 20% (134) | +0.0431 [+0.0217, +0.0648] | +0.0400 [+0.0138, +0.0670] | same sign and significance (reported only) |
| ReGlean − DTE-NP | all (682) | +0.0264 [+0.0187, +0.0342] | +0.0273 [+0.0192, +0.0360] | same sign and significance (reported only) |
| ReGlean − DTE-NP | share > 20% (134) | +0.0347 [+0.0159, +0.0544] | +0.0379 [+0.0129, +0.0634] | same sign and significance (reported only) |

## ovrbench

Files 755; fewer than 10 test normals after removal: 6 (excluded from both protocols); compared: 749. Files with any duplicated test normal: 330 (median share among them 0.046, share > 20%: 101). Test outliers identical to a training row (kept): 50093 in 154 files.

| Method | original | deduplicated | change [95%] | max abs diff, files without duplicates |
|---|---|---|---|---|
| ReGlean | 0.7567 | 0.7342 | -0.0224 [-0.0281, -0.0172] | 6.3e-04 |
| encoder alone | 0.7389 | 0.7202 | -0.0187 [-0.0235, -0.0142] | 8.0e-05 |
| OutFormer | 0.7191 | 0.7096 | -0.0095 [-0.0136, -0.0060] | 2.6e-05 |
| kNN | 0.7379 | 0.7166 | -0.0213 [-0.0268, -0.0163] | 0.0e+00 |
| DTE-NP | 0.7440 | 0.7237 | -0.0203 [-0.0254, -0.0156] | 0.0e+00 |

kNN CPU rerun vs stored knn@t1b (original protocol, 755 files): max |diff| 0.0e+00, mean 0.0e+00

DTE-NP CPU rerun vs stored dte-np@t1b (original protocol, 755 files): max |diff| 0.0e+00, mean 0.0e+00

| Difference | subset | original [95%] | deduplicated [95%] | verdict |
|---|---|---|---|---|
| ReGlean − OutFormer | all (749) | +0.0376 [+0.0312, +0.0443] | +0.0247 [+0.0175, +0.0323] | same sign and significance |
| ReGlean − OutFormer | share > 20% (95) | +0.0689 [+0.0426, +0.1008] | -0.0229 [-0.0597, +0.0173] | CHANGED (reported only) |
| ReGlean − encoder alone | all (749) | +0.0178 [+0.0143, +0.0214] | +0.0140 [+0.0099, +0.0182] | same sign and significance |
| ReGlean − encoder alone | share > 20% (95) | +0.0136 [+0.0043, +0.0232] | -0.0135 [-0.0325, +0.0038] | CHANGED (reported only) |
| ReGlean − kNN | all (749) | +0.0187 [+0.0123, +0.0253] | +0.0176 [+0.0106, +0.0249] | same sign and significance (reported only) |
| ReGlean − kNN | share > 20% (95) | +0.0110 [-0.0087, +0.0320] | +0.0047 [-0.0248, +0.0367] | same sign and significance (reported only) |
| ReGlean − DTE-NP | all (749) | +0.0127 [+0.0064, +0.0191] | +0.0106 [+0.0036, +0.0177] | same sign and significance (reported only) |
| ReGlean − DTE-NP | share > 20% (95) | +0.0052 [-0.0155, +0.0284] | -0.0130 [-0.0464, +0.0205] | CHANGED (reported only) |

**Leads on both benchmarks: KEEP**

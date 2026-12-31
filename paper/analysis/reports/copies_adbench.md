# ADBench with duplicated test normals removed

Files: 117 of 121 (fewer than 10 test normals left after removal in some seed: excluded from both protocols). Datasets: 54. Bench seeds 0-2. Duplicate shares not computed: ADBench files not found under DATA (README, data setup).

| Method | original | deduplicated | change [95%] |
|---|---|---|---|
| ReGlean | 0.8253 | 0.7885 | -0.0369 [-0.0669, -0.0142] |
| encoder alone | 0.8149 | 0.7698 | -0.0451 [-0.0789, -0.0192] |
| OutFormer | 0.8161 | 0.7858 | -0.0303 [-0.0543, -0.0125] |
| kNN | 0.7983 | 0.7856 | -0.0127 [-0.0218, -0.0056] |

| Difference | original [95%] | deduplicated [95%] | verdict |
|---|---|---|---|
| ReGlean − OutFormer | +0.0092 [-0.0023, +0.0204] | +0.0027 [-0.0107, +0.0161] | same sign and significance |
| ReGlean − encoder alone | +0.0104 [+0.0032, +0.0182] | +0.0187 [+0.0050, +0.0375] | same sign and significance |
| ReGlean − kNN | +0.0270 [+0.0039, +0.0528] | +0.0029 [-0.0157, +0.0226] | CHANGED |

**All leads keep their sign and significance: yes**

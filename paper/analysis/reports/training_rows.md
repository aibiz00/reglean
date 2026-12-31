# Gain over the encoder alone by the number of training rows (Section 5.6)

Differences: mean over files, file bootstrap 95% CI, files with difference > 0 / files (bold: CI excludes 0).

Files: 42; rows per (file, n) averaged over the two subsamples.

| n | encoder | ReGlean | local alone | ReGlean − encoder |
|---|---|---|---|---|
| 512 | 0.796 | 0.799 | 0.768 | +0.003 [-0.008, +0.021], 24/42 |
| 2048 | 0.792 | 0.805 | 0.785 | +0.013 [-0.000, +0.037], 27/42 |
| 8192 | 0.787 | 0.806 | 0.786 | **+0.019 [+0.005, +0.037], 28/42** |
| 16384 | 0.785 | 0.812 | 0.793 | **+0.027 [+0.009, +0.050], 29/42** |

Per-file OLS slope against log2 n (AUROC per doubling), mean over files:

- ReGlean − encoder: **+0.004 [+0.002, +0.007], 28/42**
- encoder: -0.002 [-0.005, +0.000], 25/42
- ReGlean: +0.002 [-0.001, +0.006], 28/42
- local alone: **+0.005 [+0.000, +0.010], 26/42**

By bench (slope of ReGlean − encoder):

- adbench: +0.003 [-0.000, +0.007], 7/12
- oddbench: **+0.008 [+0.002, +0.014], 8/12**
- ovrbench: **+0.003 [+0.000, +0.006], 13/18**

Rule: slope of ReGlean − encoder per doubling of n, CI > 0 → gap grows with n; CI < 0 → gap shrinks; else no trend.

**Summary: gap grows with n**

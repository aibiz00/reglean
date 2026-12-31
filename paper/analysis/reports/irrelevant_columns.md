# Irrelevant columns added (Section 5.6)

Script paper/analysis/irrelevant_columns.py.
Files with all four r: 100. Mean AUROC; differences: file bootstrap 95% CI, files > 0 / files (bold: CI excludes 0).

| r (extra columns / P) | encoder | ReGlean | local alone | ReGlean − encoder |
|---|---|---|---|---|
| 0.0 | 0.763 | 0.772 | 0.744 | +0.008 [-0.001, +0.017], 58/100 |
| 0.5 | 0.734 | 0.740 | 0.707 | +0.006 [-0.001, +0.013], 53/100 |
| 1.0 | 0.722 | 0.719 | 0.678 | -0.002 [-0.010, +0.006], 44/100 |
| 2.0 | 0.705 | 0.696 | 0.645 | **-0.009 [-0.017, -0.002], 35/100** |

Per-file OLS slope against r, mean over files:

- ReGlean − encoder: **-0.009 [-0.014, -0.004], 28/100**
- encoder: **-0.027 [-0.035, -0.020], 17/100**
- ReGlean: **-0.037 [-0.045, -0.028], 14/100**
- local alone: **-0.048 [-0.060, -0.037], 20/100**

By bench (slope of ReGlean − encoder):

- adbench: -0.004 [-0.013, +0.004], 9/18
- oddbench: **-0.009 [-0.018, -0.000], 13/45**
- ovrbench: **-0.012 [-0.018, -0.006], 6/37**

Rule: slope of ReGlean − encoder against r, CI < 0 → gain shrinks with irrelevant columns; CI includes 0 → gain holds; CI > 0 → gain grows.

**Summary: gain shrinks with irrelevant columns**

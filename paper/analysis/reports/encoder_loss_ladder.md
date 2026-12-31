# Loss ladder of our encoder, training seeds 0-2

Which part of the shared loss lowers our encoder (Appendix D.5)? The encoder alone after continuing it on its own loss (m5_alone), + class
balance (m5l_bal), the calibrated term alone (m5c_gonly) and the shared loss with the head (m5_joint). Per file: AUROC averaged over bench
seeds 0-2, then over training seeds 0-2; step = difference of adjacent arms, paired bootstrap 95% over files. A step counts when its upper
bound is below 0 on at least two of the three public benchmarks.

| bench | files (seeds) | AUROC m5_alone / m5l_bal / m5c_gonly / m5_joint | (c) +balanced | (b) +calibrated z | (a) +shared with head |
|---|---|---|---|---|---|
| adbench | 121 (0,1,2) | 0.821 / 0.821 / 0.787 / 0.777 | +0.000 [-0.000, +0.000] | -0.034 [-0.046, -0.022] | -0.009 [-0.022, +0.002] |
| oddbench | 690 (0,1,2) | 0.782 / 0.782 / 0.737 / 0.741 | +0.000 [-0.000, +0.000] | -0.045 [-0.052, -0.038] | +0.004 [-0.006, +0.014] |
| ovrbench | 755 (0,1,2) | 0.740 / 0.740 / 0.696 / 0.701 | -0.000 [-0.000, +0.000] | -0.044 [-0.051, -0.037] | +0.005 [-0.004, +0.014] |
| densbench | 352 (0,1,2) | 0.858 / 0.861 / 0.663 / 0.860 | +0.003 [+0.002, +0.004] | -0.198 [-0.216, -0.180] | +0.197 [+0.178, +0.216] |

Judgement (public 3; DensBench shown only):

- (c) +balanced: no effect ([0, 0, 0])
- (b) +calibrated z: drop ([-1, -1, -1])
- (a) +shared with head: no effect ([0, 0, 0])

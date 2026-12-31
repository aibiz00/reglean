# Loss ladder of the retrained backbone bb, training seeds 0-2

Which part of the shared loss lowers a retrained backbone (Section 5.3, Appendix D.5)? The backbone alone (head off) after continuing it on
its own loss (iv_wo), + class balance (iv_wl), the calibrated term alone (iv_wg) and the shared loss with the head (iv_ws); bo = OutFormer-L4,
bb = FoMo-0D. Per file: AUROC averaged over training seeds 0-2 (bench seed 0); step = difference of adjacent arms, paired bootstrap 95% over
files. A step counts when its interval excludes 0 with the same sign on at least two of the three public benchmarks.

| bench | files | AUROC iv_wo / iv_wl / iv_wg / iv_ws | (c) +balanced | (b) +calibrated z | (a) +shared with head |
|---|---|---|---|---|---|
| adbench | 121 (seeds 0,1,2) | 0.762 / 0.761 / 0.506 / 0.503 | -0.000 [-0.003, +0.003] | -0.255 [-0.284, -0.225] | -0.003 [-0.018, +0.012] |
| oddbench | 690 (seeds 0,1,2) | 0.734 / 0.731 / 0.499 / 0.508 | -0.003 [-0.006, -0.000] | -0.232 [-0.247, -0.217] | +0.009 [+0.001, +0.017] |
| ovrbench | 755 (seeds 0,1,2) | 0.702 / 0.702 / 0.500 / 0.497 | +0.000 [-0.002, +0.003] | -0.202 [-0.215, -0.190] | -0.002 [-0.009, +0.004] |

Judgement (>= 2 of 3 benches, same sign, interval excludes 0):

- (c) +balanced: no effect ([0, -1, 0])
- (b) +calibrated z: drop ([-1, -1, -1])
- (a) +shared with head: no effect ([0, 1, 0])

# Loss ladder of the retrained backbone bo, training seeds 0-2

Which part of the shared loss lowers a retrained backbone (Section 5.3, Appendix D.5)? The backbone alone (head off) after continuing it on
its own loss (iv_wo), + class balance (iv_wl), the calibrated term alone (iv_wg) and the shared loss with the head (iv_ws); bo = OutFormer-L4,
bb = FoMo-0D. Per file: AUROC averaged over training seeds 0-2 (bench seed 0); step = difference of adjacent arms, paired bootstrap 95% over
files. A step counts when its interval excludes 0 with the same sign on at least two of the three public benchmarks.

| bench | files | AUROC iv_wo / iv_wl / iv_wg / iv_ws | (c) +balanced | (b) +calibrated z | (a) +shared with head |
|---|---|---|---|---|---|
| adbench | 121 (seeds 0,1,2) | 0.803 / 0.806 / 0.438 / 0.677 | +0.002 [+0.001, +0.004] | -0.367 [-0.414, -0.321] | +0.238 [+0.189, +0.289] |
| oddbench | 690 (seeds 0,1,2) | 0.725 / 0.728 / 0.447 / 0.592 | +0.003 [-0.000, +0.007] | -0.281 [-0.302, -0.260] | +0.145 [+0.127, +0.164] |
| ovrbench | 755 (seeds 0,1,2) | 0.709 / 0.712 / 0.471 / 0.578 | +0.003 [+0.001, +0.005] | -0.242 [-0.259, -0.224] | +0.107 [+0.091, +0.123] |

Judgement (>= 2 of 3 benches, same sign, interval excludes 0):

- (c) +balanced: gain ([1, 0, 1])
- (b) +calibrated z: drop ([-1, -1, -1])
- (a) +shared with head: gain ([1, 1, 1])

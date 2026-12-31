# What each arm trains and what reaches the backbone (appendix)

What each arm of the joint-training controls trains, and what reaches the encoder (Appendix D.5). Encoder alone: AUROC of each file averaged
over bench seeds 0-2, difference to the encoder's own class-balanced loss (m5l_bal_s0), paired bootstrap 95% over files. Final model: mean
AUROC of the full pipeline, bench seeds 0-2. Missing results print as "pending".

| arm | backbone trained | global term trained | local term trained | centering¹ | division¹ | head gradient reaches backbone | backbone alone Δ ADBench | Δ OddBench | Δ OvRBench | final ADBench | final OddBench | final OvRBench |
|---|:-:|:-:|:-:|:-:|:-:|:-:|---|---|---|---|---|---|
| Own loss | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | +0.000 [-0.000, +0.001] | -0.000 [-0.001, +0.000] | +0.000 [+0.000, +0.001] | — | — | — |
| Own loss + class balance (reference) | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | 0 (0.821) | 0 (0.781) | 0 (0.739) | — | — | — |
| + calibrated global term (diagnostic) | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | -0.028 [-0.039, -0.016] | -0.049 [-0.058, -0.040] | -0.048 [-0.056, -0.040] | — | — | — |
|   − scale division (diagnostic) | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ | -0.032 [-0.044, -0.023] | -0.035 [-0.043, -0.027] | -0.030 [-0.036, -0.024] | — | — | — |
|   − median centering, division kept (diagnostic) | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | -0.003 [-0.007, -0.000] | -0.010 [-0.013, -0.007] | -0.009 [-0.012, -0.007] | — | — | — |
|   − median centering and division (diagnostic) | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | -0.000 [-0.001, +0.000] | -0.002 [-0.003, -0.001] | -0.000 [-0.001, +0.000] | — | — | — |
| Joint, full head (J) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | -0.043 [-0.055, -0.031] | -0.043 [-0.051, -0.036] | -0.041 [-0.047, -0.035] | 0.803 | 0.782 | 0.743 |
| Joint, head gradient stopped (S) | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | +0.000 [-0.000, +0.000] | -0.000 [-0.001, -0.000] | -0.000 [-0.001, +0.000] | 0.826 | 0.796 | 0.757 |
| Joint, no median centering or division (N) | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | -0.002 [-0.005, +0.001] | -0.008 [-0.010, -0.007] | -0.010 [-0.012, -0.008] | 0.821 | 0.791 | 0.752 |
| Staged, backbone frozen (F) | ✗ | ✓ | ✓ | — | — | — | — | — | — | 0.825 | 0.796 | 0.756 |
| ReGlean (final, 100% stage-2 tables) | ✗ | ✓ | ✓ | — | — | — | — | — | — | 0.828 | 0.796 | 0.758 |

¹ in the loss whose gradient reaches the backbone. S: the head's own loss uses both, on detached backbone scores.

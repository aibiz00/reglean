# Distance moved and simpler explanations

How far does the encoder move in the arms of the shared-loss controls, and do simpler explanations account for its drop (Appendix D.5)?
No training. Encoders head off, scored as reglean-encoder (infer.score, 8 members, context 512), OddBench every 12th file,
bench seed 0.
  (i)   distance moved: ||theta - theta_0|| / ||theta_0|| from the released encoder over backbone parameters (ev_* head parameters left out);
  (ii)  member mean vs members: AUROC of the member mean and the mean of per-member AUROCs;
  (iii) per-member robust z (label-free: median / MAD of that member's test scores) before averaging -> AUROC.
        (A per-member shift alone cannot change the mean's ranking, so only the rescaling is tested.)
  (iv)  clamp proxy: share of test rows with |a*s + b| > 13.8 for the raw-logit arms, a, b = the run's learned ev_ab[0:2]
        (bench tables, not training tables).

## (i) distance moved from the released encoder (backbone parameters)

| run | relative distance | ev_ab |
|---|---|---|
| m5l_bal_s0 | 0.0482 | [] |
| m5c_gonly_s0 | 0.2529 | [1.0141, -2.9733, 1.0, -3.0] |
| m5m_noscale_s0 | 0.1750 | [0.8824, -2.8469, 1.0, -3.0] |
| m5m_nocenter_s0 | 0.0493 | [1.0052, -2.9878, 1.0, -3.0] |
| m5m_centeronly_s0 | 0.0668 | [1.1127, -2.8337, 1.0, -3.0] |
| m5_joint_s0 | 0.2392 | [0.9957, -2.9689, 1.0384, -2.9435] |
| m5m_split_s0 | 0.0477 | [1.149, -2.849, 0.9785, -3.0062] |

## (ii)-(iii) per file, OddBench every 12th file, bench seed 0

| run | files | AUROC member mean | mean member AUROC | per-member robust z | rz − mean [95%] | mean − bal [95%] | rz − bal(rz) [95%] |
|---|---|---|---|---|---|---|---|
| m5l_bal_s0 | 58 | 0.765 | 0.759 | 0.764 | -0.000 [-0.000, +0.000] | — | — |
| m5c_gonly_s0 | 58 | 0.716 | 0.707 | 0.716 | -0.000 [-0.001, +0.000] | -0.048 [-0.077, -0.021] | -0.048 [-0.077, -0.021] |
| m5m_noscale_s0 | 58 | 0.743 | 0.734 | 0.743 | +0.000 [-0.000, +0.001] | -0.022 [-0.045, -0.000] | -0.022 [-0.045, -0.000] |
| m5m_nocenter_s0 | 58 | 0.763 | 0.758 | 0.763 | -0.000 [-0.000, +0.000] | -0.002 [-0.005, +0.001] | -0.002 [-0.005, +0.001] |
| m5m_centeronly_s0 | 58 | 0.761 | 0.755 | 0.761 | -0.000 [-0.000, +0.000] | -0.004 [-0.013, +0.005] | -0.004 [-0.013, +0.005] |
| m5_joint_s0 | 58 | 0.731 | 0.726 | 0.731 | +0.000 [-0.001, +0.001] | -0.034 [-0.054, -0.015] | -0.033 [-0.053, -0.015] |
| m5m_split_s0 | 58 | 0.764 | 0.759 | 0.764 | -0.000 [-0.000, +0.000] | -0.001 [-0.002, +0.000] | -0.001 [-0.002, +0.000] |

## (iv) clamp proxy (|a·s + b| > 13.8, test rows, all members)

- m5m_nocenter_s0: mean 0.0000, median 0.0000, max 0.0000 (58 files)

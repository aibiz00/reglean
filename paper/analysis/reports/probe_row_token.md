# Is the local density ratio readable from the encoder's row token but not used by its score?

Per table: one member (all columns, a context of 512 random train rows, rng 0); for the test rows the row token g (64-d,
net.return_g) and the encoder score s. Targets: log LOF (k = 10, train normals, novelty) and, for reference, the log mean
10-NN distance to the train normals. Within-table probe: test rows split in half (stratified by label, seed 0), ridge
g -> target fitted on one half (alpha by 3-fold CV), Spearman rho on the other half. Compared with rho(s, target) on the
same half and with the same probe on a random 64-d projection of the standardized input z (control).

tables: 352

## log LOF (local density ratio)

| subset | rho(score) | rho(probe on row token) | rho(probe on random projection) | probe − score [95%] | probe − random [95%] |
|---|---|---|---|---|---|
| all | 0.582 | 0.766 | 0.072 | +0.184 [+0.173, +0.194] | +0.694 [+0.683, +0.705] |
| without grad | 0.581 | 0.758 | 0.052 | +0.177 [+0.167, +0.187] | +0.706 [+0.693, +0.719] |
| between | 0.795 | 0.881 | 0.097 | +0.086 [+0.069, +0.102] | +0.784 [+0.758, +0.810] |
| checker | 0.629 | 0.836 | 0.049 | +0.207 [+0.187, +0.228] | +0.787 [+0.766, +0.807] |
| grad | 0.585 | 0.792 | 0.137 | +0.207 [+0.176, +0.238] | +0.655 [+0.640, +0.670] |
| manifold | 0.490 | 0.692 | 0.052 | +0.202 [+0.187, +0.217] | +0.640 [+0.622, +0.659] |
| shell | 0.539 | 0.697 | 0.039 | +0.158 [+0.147, +0.171] | +0.659 [+0.640, +0.678] |

## log mean 10-NN distance (global, reference)

| subset | rho(score) | rho(probe on row token) | rho(probe on random projection) | probe − score [95%] | probe − random [95%] |
|---|---|---|---|---|---|
| all | 0.674 | 0.915 | 0.383 | +0.241 [+0.229, +0.252] | +0.532 [+0.503, +0.559] |
| without grad | 0.643 | 0.893 | 0.269 | +0.249 [+0.236, +0.263] | +0.624 [+0.596, +0.651] |
| between | 0.799 | 0.952 | 0.500 | +0.153 [+0.136, +0.171] | +0.452 [+0.400, +0.507] |
| checker | 0.661 | 0.886 | 0.056 | +0.225 [+0.203, +0.248] | +0.831 [+0.812, +0.848] |
| grad | 0.779 | 0.991 | 0.773 | +0.212 [+0.189, +0.235] | +0.218 [+0.204, +0.233] |
| manifold | 0.584 | 0.936 | 0.582 | +0.351 [+0.329, +0.374] | +0.353 [+0.329, +0.379] |
| shell | 0.622 | 0.832 | 0.076 | +0.210 [+0.197, +0.224] | +0.756 [+0.736, +0.776] |


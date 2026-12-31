"""TabPFN-OD: TabPFN v2 repurposed for outlier detection as OutFormer did (OutFormer, ICML 2026, Appx. E.2; their code is not in
the released repository, so this follows the text):
  "for each feature j, train a TabPFN regressor to predict x_j from the remaining features x_-j using only normal training
   samples ... the absolute prediction error is recorded. Final anomaly scores are obtained by averaging prediction errors
   across selected features. For large datasets, TabPFN-OD randomly selects up to 100 features and fixes the context
   length to 5000."
Reading used here (the text leaves two details open, both written down so they can be changed in one place):
  - target features: a random subset of min(P, 100) columns (seeded); predictors: all other columns
  - context: up to 5,000 random train normals
  - each target's absolute error is divided by that column's train sd before averaging (columns are already
    standardised on the benchmarks, so this only matters for constant columns, which are skipped)
TabPFN v2 explicitly (OutFormer used the original TabPFN; tabpfn >= 9 defaults to the gated v3.5). Needs the tabpfn
environment (requirements-tabpfn.txt; TabPFN v2 regressor weights, ungated):
    bash scripts/setup_external.sh --tabpfn
    PYTHONPATH=. external/envs/tabpfn/bin/python -m bench.run --method tabpfn-od --bench adbench
One regressor fit + predict per target column, so it is slow on wide tables.
"""

import os

import numpy as np

from reglean.paths import EXTERNAL

MAX_FEATURES, MAX_CONTEXT = 100, 5000


def scorer(Xtr, Xte, seed):
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(EXTERNAL / "tabpfn" / "weights"))
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    rng = np.random.default_rng(seed)
    P = Xtr.shape[1]
    ctx = Xtr[rng.choice(len(Xtr), min(MAX_CONTEXT, len(Xtr)), replace=False)]
    sd = ctx.std(0)
    targets = [j for j in rng.permutation(P) if sd[j] > 0][:MAX_FEATURES]
    if P == 1 or not targets:
        return np.abs(Xte - ctx.mean(0)).mean(1)                              # nothing to predict from: distance to mean
    err = np.zeros(len(Xte))
    for j in targets:
        rest = np.delete(np.arange(P), j)
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, random_state=seed).fit(ctx[:, rest], ctx[:, j])
        err += np.abs(m.predict(Xte[:, rest]) - Xte[:, j]) / sd[j]
    return err / len(targets)

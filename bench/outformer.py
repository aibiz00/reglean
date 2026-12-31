"""OutFormer (Ding et al., ICML 2026; HF MacrOData-CMU/OutFormer outformer.ckpt, repo github.com/psorus/Outformer
9ae83ca, code vendored in third_party/outformer, weights in external/outformer/weights) for bench/run.py. The repo has no inference script;
settings from the paper (Appx. E.3 "Inference"): average the outlier score over 50 random contexts, each up to 1,000
training inliers and up to 100 features; inputs with d < 100 rescaled by 100 / d and zero-padded; no feature transform
(config/test/default.yaml preprocess_transform null): input = GenericScorer z (reference mean / std, no clipping;
14 ADBench Classical files, seed 0: 0.924 vs published 0.927; per-context re-standardisation 0.912 with clipping). Architecture from config/train/cl_trainer.yaml: emsize 512, nhid 1024, 8 heads, 10 layers, R 500.
More than 100 features: max(50, 2 * ceil(P / 100)) contexts so every feature is used at least twice (plan section 4).
Score: logit difference of the outlier head (same order as P(outlier)).
$PFN -m bench.run --method outformer --bench adbench   (pfn environment, scripts/setup_external.sh)
"""

import os
from pathlib import Path

import numpy as np

from bench.fomo import Scorer as FoMo
from bench.fomo import subsets
from reglean.paths import EXTERNAL, THIRD_PARTY

EXT = EXTERNAL / "outformer"                                      # weights/ (scripts/setup_external.sh)


class Scorer(FoMo):
    NET = (THIRD_PARTY / "outformer", Path(os.environ.get("OUTFORMER_CKPT") or EXT / "weights" / "outformer.ckpt"), 512, 1024, 8,
           int(os.environ.get("OUTFORMER_NLAYERS", 10)))          # BO (paper/analysis/bo_outformer.py): own 4-layer runs

    def __init__(self, n_ref=5000, n_ctx=50, rows=1000):
        super().__init__(n_ref)
        self.n_ctx, self.rows = n_ctx, rows

    def fit_z(self, Z, seed):
        rng = np.random.default_rng(seed)
        self.ctx = []
        for s in subsets(Z.shape[1], rng, self.n_ctx):
            C = Z[rng.choice(len(Z), min(self.rows, len(Z)), replace=False)][:, s]   # GenericScorer z (reference
            self.ctx.append((s, 0.0, 1.0, self.prep(np.clip(C, -100, 100))))          # StandardScaler), not re-standardised

    def inp(self, Z):
        return Z


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    R, T = rng.normal(size=(1500, 30)), rng.normal(size=(8, 30))
    T[:4] += 4
    sc = Scorer(n_ctx=3).fit(R, R, R[:2])
    a, b = sc.raw_z(sc.z(T)), sc.raw_z(sc.z(T), one_by_one=True)
    print(a.round(3), np.abs(a - b).max())
    assert np.abs(a - b).max() < 1e-3 and a[:4].min() > a[4:].max()

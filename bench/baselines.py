"""Shallow baselines: kNN, IForest, LOF. One definition for every benchmark.
Preprocessing (GenericScorer.z, shared with the FoMo-0D / OutFormer wrappers): drop columns not measured or constant in the
reference, z = (x - mean) / std of the reference, no clipping (= StandardScaler, the ADBench / FoMo-0D / OutFormer
convention), missing -> 0. Reference = all train normals on the benchmarks (n_ref=None)."""

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class GenericScorer:
    """Detector-agnostic wrapper: subclasses set fit_z(Zref, seed) and raw_z(Z) (larger = more anomalous)."""

    def __init__(self, n_ref=None):
        self.n_ref = n_ref

    def fit(self, X_context, X_history, X_calib=None, seed=0):
        n = len(X_history) if self.n_ref is None else min(self.n_ref, len(X_history))
        R = X_history[np.sort(np.random.default_rng(seed).choice(len(X_history), n, replace=False))]
        with np.errstate(all="ignore"):
            mu, sd = np.nanmean(R, 0), np.nanstd(R, 0)
        self.keep = (np.isfinite(R).sum(0) > 1) & (sd > 0)
        self.mu, self.sd = mu[self.keep], sd[self.keep]
        self.fit_z(self.z(R), seed)
        return self

    def z(self, X):
        return np.nan_to_num((X[:, self.keep] - self.mu) / self.sd).astype(np.float32)

    def raw(self, X):
        return self.raw_z(self.z(X))


class KNN(GenericScorer):
    """Euclidean distance to the k-th nearest reference row, k = 5 = pyod.models.knn.KNN() defaults (n_neighbors 5,
    method "largest"), which the ADBench / DTE / FoMo-0D / OutFormer baseline tables use untuned."""

    def fit_z(self, Z, seed, k=5):
        self.R, self.k = torch.tensor(Z, device=DEV), k

    def raw_z(self, Z, bs=1024):
        return np.concatenate([torch.cdist(torch.tensor(Z[i:i + bs], device=DEV), self.R).topk(self.k, largest=False).values
                               [:, -1].cpu().numpy() for i in range(0, len(Z), bs)])


class IForest(GenericScorer):
    def fit_z(self, Z, seed):
        from sklearn.ensemble import IsolationForest
        self.f = IsolationForest(n_estimators=100, random_state=seed, n_jobs=8).fit(Z)

    def raw_z(self, Z):
        return -self.f.score_samples(Z)


class KDE(GenericScorer):
    """Gaussian kernel density, bandwidth 1.0 = pyod.models.kde.KDE() defaults, on the standardised reference
    (an outlier score that uses no nearest-neighbour statistic)"""
    def fit_z(self, Z, seed):
        from sklearn.neighbors import KernelDensity
        self.f = KernelDensity(kernel="gaussian", bandwidth=1.0).fit(Z)

    def raw_z(self, Z):
        return -self.f.score_samples(Z)


class LOF(GenericScorer):
    def fit_z(self, Z, seed):
        from sklearn.neighbors import LocalOutlierFactor
        self.f = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=8).fit(Z)

    def raw_z(self, Z):
        return -self.f.score_samples(Z)


class ECOD(GenericScorer):
    """ECOD (Li et al., 2022), pyod.models.ecod.ECOD() defaults, on the standardised reference"""
    def fit_z(self, Z, seed):
        from pyod.models.ecod import ECOD as _E
        self.f = _E().fit(Z)

    def raw_z(self, Z):
        return self.f.decision_function(Z)


class COPOD(GenericScorer):
    """COPOD (Li et al., 2020), pyod.models.copod.COPOD() defaults, on the standardised reference"""
    def fit_z(self, Z, seed):
        from pyod.models.copod import COPOD as _C
        self.f = _C().fit(Z)

    def raw_z(self, Z):
        return self.f.decision_function(Z)

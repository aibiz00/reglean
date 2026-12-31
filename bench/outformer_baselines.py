"""The remaining OutFormer baselines (OutFormer, ICML 2026, Appx. E.2, Tables 12-13), with OutFormer's settings.

Shallow methods, AUROC averaged over OutFormer's hyperparameter grid (each config is scored, bench/run.py averages the
per-config AUROC / AUPRC):
  knn-grid       pyod KNN, k in {5, 10, 20, 50, 100}
  lof-grid       pyod LOF, n_neighbors in {10, 20, 50, 100}
  iforest-grid   pyod IForest, n_estimators in {50, 100, 200} x max_samples in {64, 128, 256}, max_features 1.0
  dte-np-grid    DTE-NP, n_neighbors in {5, 10, 20, 50, 100}
Deep methods, default hyperparameters (OutFormer Table 13; the DTE authors' code, vendored in third_party/fomo0d/DTE, MIT):
  deepsvdd       pyod DeepSVDD: hidden 64, representation 32, ReLU, batch 128, Adam, weight decay 1e-6, 50 epochs
  goad           GOAD (Bergman & Hoshen 2020): 256 transformations, embedding 32, 8 feature maps, lambda 0.1
  icl            ICL (Shenkar & Wolf 2022): DTE-repo defaults (2,000 epochs, 1,000 negatives, tau 0.1)
  ddpm           DDPM reconstruction (Graham et al. 2023): T 1000, reconstruction step 250, 400 epochs
  dte-c          DTE categorical (Livernoche et al. 2024): T 400, 7 bins, hidden [256, 512, 256], 400 epochs
  dte-np         DTE non-parametric, k = 5 (single config; dte-np-grid is OutFormer's reported version)
Every method fits on the train normals only and scores the test rows (larger = more anomalous), on the benchmark's
standardized features (bench/datasets.py).

Costs: the deep models train per
dataset (ICL 2,000 epochs, DDPM / DTE-C 400 epochs), so they are the slow part of a full run.
"""

import random
import sys

import numpy as np
import torch

from reglean.paths import THIRD_PARTY

DTE_REPO = THIRD_PARTY / "fomo0d" / "DTE"
GRIDS = {"knn-grid": [5, 10, 20, 50, 100], "lof-grid": [10, 20, 50, 100],
         "iforest-grid": [(n, m) for n in (50, 100, 200) for m in (64, 128, 256)], "dte-np-grid": [5, 10, 20, 50, 100]}
DEEP = ("deepsvdd", "goad", "icl", "ddpm", "dte-c", "dte-np")
METHODS = (*GRIDS, *DEEP)


def _seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _dte(name):
    if str(DTE_REPO) not in sys.path:
        sys.path.insert(0, str(DTE_REPO))
    if name == "goad":
        from baselines.goad import GOAD
        return GOAD
    if name == "icl":
        from baselines.icl import ICL
        return ICL
    if name == "ddpm":
        from diffusion.ddpm import DDPM
        return DDPM
    if name == "dte-c":
        from diffusion.dte import DTECategorical
        return DTECategorical
    from diffusion.non_param_dte import DTENonParametric
    return DTENonParametric


def scorer(method):
    """method -> fn(Xtr, Xte, seed) returning one score vector, or a list of them (one per grid config)."""
    if method == "knn-grid":
        from pyod.models.knn import KNN
        return lambda Xtr, Xte, s: [KNN(n_neighbors=k).fit(Xtr).decision_function(Xte) for k in GRIDS[method]]
    if method == "lof-grid":
        from pyod.models.lof import LOF
        return lambda Xtr, Xte, s: [LOF(n_neighbors=k).fit(Xtr).decision_function(Xte) for k in GRIDS[method]]
    if method == "iforest-grid":
        from pyod.models.iforest import IForest
        return lambda Xtr, Xte, s: [IForest(n_estimators=n, max_samples=min(m, len(Xtr)), max_features=1.0, random_state=s)
                                    .fit(Xtr).decision_function(Xte) for n, m in GRIDS[method]]
    if method == "deepsvdd":
        from pyod.models.deep_svdd import DeepSVDD

        def fn(Xtr, Xte, s):
            _seed(s)
            m = DeepSVDD(n_features=Xtr.shape[1], hidden_neurons=[64, 32], hidden_activation="relu", epochs=50, batch_size=128,
                         l2_regularizer=1e-6, verbose=0, random_state=s)
            return m.fit(Xtr).decision_function(Xte)
        return fn
    if method in ("goad", "icl", "ddpm", "dte-c", "dte-np", "dte-np-grid"):
        cls = _dte(method)
        ks = GRIDS["dte-np-grid"] if method == "dte-np-grid" else [None]

        def fn(Xtr, Xte, s):
            out = []
            for k in ks:
                _seed(s)
                m = cls(seed=s, K=k) if k is not None else cls(seed=s)
                m.fit(Xtr.astype(np.float32), np.zeros(len(Xtr)))
                sc = np.asarray(m.predict_score(Xte.astype(np.float32)), dtype=np.float64)
                out.append(np.nan_to_num(sc))                                # DTE run.py sets NaN scores to 0
            return out if k is not None else out[0]
        return fn
    raise KeyError(method)

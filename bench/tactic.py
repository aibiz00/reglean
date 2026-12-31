"""TACTIC-clean (Marszalek et al., 2026; github gmum/TACTIC, checkpoint clean_tactic.pt) under the benchmark protocol (ZT-1).

Context = the train normals of the split, at most 5,000 drawn with the seed (TaskBridge's cap for FoMo-0D / OutFormer; TACTIC
was pretrained with 256-1,024 context rows). MinMax [-1, 1] fitted on the context rows, as TACTIC's own pipeline. Tables
with more than 50 columns: mean over 10 random 50-column subsets (TACTIC's wrapper), seeded; at most 50 columns: one pass,
zero-padded to 50. Queries in chunks of 2,000 (each query attends to the context only, so chunking does not change scores).
CPU inference in the pfn environment:
    OMP_NUM_THREADS=16 PYTHONPATH=.:external/tactic external/envs/pfn/bin/python -m bench.run --method tactic --bench adbench
"""
import os

import numpy as np
import torch

from reglean.paths import EXTERNAL

MAX_CONTEXT, N_FEAT, BAGS, CHUNK = 5000, 50, 10, 2000
DEV = os.environ.get("TACTIC_DEVICE", "cpu")                             # timing: cuda; scores do not depend on it
_M = []


def _model():
    if not _M:
        from tactic.model.tactic import TACTIC
        m = TACTIC(n_features=N_FEAT, dim=512, n_layers=12, n_heads=4, attn_dropout=0.0, use_pretrained_weights=False, path_to_weights="")
        sd = torch.load(EXTERNAL / "tactic" / "checkpoints" / "clean_tactic.pt", map_location="cpu", weights_only=True)
        assert not m.load_state_dict(sd, strict=False).missing_keys
        _M.append(m.eval().to(DEV))
    return _M[0]


def _pad(X):
    return np.pad(X, ((0, 0), (0, N_FEAT - X.shape[1]))) if X.shape[1] < N_FEAT else X


def scorer(Xtr, Xte, seed):
    rng = np.random.default_rng(seed)
    ctx = Xtr[rng.choice(len(Xtr), min(MAX_CONTEXT, len(Xtr)), replace=False)]
    lo, hi = ctx.min(0), ctx.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    f = lambda X: 2 * (X - lo) / span - 1                                   # sklearn MinMaxScaler(-1, 1); constant column -> -1
    C, Q = f(ctx), f(Xte)
    P = C.shape[1]
    subsets = [None] if P <= N_FEAT else [rng.choice(P, N_FEAT, replace=False) for _ in range(BAGS)]
    m, out = _model(), np.zeros(len(Q))
    for cols in subsets:
        c, q = (C, Q) if cols is None else (C[:, cols], Q[:, cols])
        c = torch.from_numpy(_pad(c)).float().to(DEV)
        q = _pad(q)
        out += np.concatenate([m.predict_proba(c, torch.from_numpy(q[i:i + CHUNK]).float().to(DEV))[:, 1].cpu().numpy()
                               for i in range(0, len(q), CHUNK)])
    return out / len(subsets)

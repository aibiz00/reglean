"""ZEN, clean regime (Bershtman & Cohen, 2026; github Maximilianb1/zen-focus-tabular-anomaly-detection, MIT; frozen TabPFN-3
from tabpfn 8.1.0) under the benchmark protocol (ZT-2). Only ZEN (no fine-tuning); FOCUS fine-tunes per dataset and is out
of scope. The cell is the repository's own run_focus path up to the ZEN score: wide-column cap (200), six members
(five half-column bags + all columns, synthetic context rows), last four blocks, k = 50, readout of configs/focus_clean.json.

Context = the train normals of the split, at most 5,000 drawn with the seed (the cap used for TACTIC, ZT-1). MinMax [-1, 1]
fitted on the context rows, as ZEN's loader. GPU (the zen environment):
    PYTHONPATH=.:external/zen external/envs/zen/bin/python -m bench.run --method zen --bench adbench
"""
import importlib.util
import sys

import numpy as np

from reglean.paths import EXTERNAL

MAX_CONTEXT = 5000
_Z = {}


def _zen():
    if not _Z:
        root = EXTERNAL / "zen"
        sys.path.insert(0, str(root))
        spec = importlib.util.spec_from_file_location("zen_run_focus", root / "scripts" / "run_focus.py")
        rf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rf)
        _Z.update(rf=rf, ro=rf.load_config("clean")["readout"], K=rf.load_config("clean")["trainable_blocks"])
    return _Z


def scorer(Xtr, Xte, seed, device="cuda"):
    from sklearn.preprocessing import MinMaxScaler
    z = _zen()
    rf = z["rf"]
    rng = np.random.default_rng(seed)
    ctx = Xtr[rng.choice(len(Xtr), min(MAX_CONTEXT, len(Xtr)), replace=False)] if len(Xtr) > MAX_CONTEXT else Xtr
    sc = MinMaxScaler(feature_range=(-1, 1)).fit(ctx)
    X_ctx, X_test, _ = rf.cap_wide_features(sc.transform(ctx), sc.transform(Xte))
    cols = rf.column_subsets(X_ctx.shape[1], seed)
    state = rf.setup_ft(X_ctx, seed=seed, K=z["K"], device=device)
    s, *_ = rf.score_members(X_ctx, X_test, cols, seed, state["shared"], z["ro"], device)
    return np.asarray(s, dtype=float)

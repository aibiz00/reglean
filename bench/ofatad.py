"""OFA-TAD (Li et al., ICML 2026, arXiv 2603.14407; github Shiy-Li/OFA-TAD, cloned in external/ofa-tad at commit 0e1db28,
code untouched) under the benchmark protocol.

Training: the authors' run_experiment() with their argparse defaults (7 source tables in external/ofa-tad/Data, 15 epochs,
lr 5e-4, wd 2e-5, embed 128, hidden 64, K 80, views none/std/minmax/quan, mixed anomaly synthesis), no targets; the net it
builds is captured and cached per training seed in runs/ofatad/seed<s>/model.pt. Bench seed s uses the net of seed s.
Inference: the authors' evaluation block with our split: reference = Xtr (train normals), queries = Xte. The four view
scalers and the per-view QuantileTransformer of top-K distances are fit on Xtr only, as in their code. Our split is already
standardised, so their "none" view sees standardised features (= their std view).
Files whose rows come from a source table are not scored (EXCLUDE, found by row-content checks).
faiss is needed (their knn_faiss raises without it): pfn env has faiss-cpu 1.8.0 (their default use_gpu_knn=False = CPU kNN).
    PYTHONPATH=. external/envs/pfn/bin/python -m bench.run --method ofa-tad --bench adbench
"""
import json
import sys

import numpy as np
import torch

from reglean.paths import EXTERNAL, RUNS

REPO = EXTERNAL / "ofa-tad"
sys.path.insert(0, str(REPO))                                            # their flat modules: data, model, knn_faiss, metrics
import run_ofa_tad as R                                                  # noqa: E402
from data import split_data                                              # noqa: E402
from sklearn.preprocessing import QuantileTransformer                    # noqa: E402

SOURCES = ["vertebral", "annthyroid", "comm.and.crime", "Cardiotocography", "wine", "imgseg", "satellite"]   # run_ofa_tad.main
SCALERS = ["none", "std", "minmax", "quan"]
HP = dict(n_epochs=15, lr=5e-4, wd=2e-5, embed_dim=128, hidden_dim=64, max_k_limit=80, batch_size=8192, use_gpu_knn=False)
EXCLUDE = {   # bench -> file stems whose rows are records of a source table (row-content checks); the authors score
    # satimage-2, thyroid and cardio as targets, we do not (same records as satellite / annthyroid / Cardiotocography)
    "adbench": {"2_annthyroid", "7_Cardiotocography", "30_satellite", "39_vertebral", "45_wine",   # the source tables themselves
                "19_landsat",           # the 6,435 satellite rows, other labels
                "31_satimage-2",        # 90% of the satellite rows
                "38_thyroid",           # the first 3,772 annthyroid rows, min-max scaled
                "6_cardio"},            # CTG records (ODDS cardio = UCI Cardiotocography); no row match after its rescaling
    "oddbench": {"SatelliteAnomaly",    # 5,100 satellite rows
                 "ThyroidDisease"},     # 3,251 annthyroid rows
    "ovrbench": {"Satellite",           # 5,100 satellite rows
                 "ThyroidDisease",      # 7,133 annthyroid rows
                 "thyroid-ann",         # 3,772 annthyroid rows
                 "thyroid",             # 7,200 x 6, column quantiles match annthyroid (r >= 0.999), values perturbed
                 "SatelliteImageAnalysis"},   # 6,239 x 36, 73% of rows match satellite after min-max scaling
    "densbench": set(),                 # synthetic
}
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")    # as run_experiment
_NETS = {}


def train(seed):
    """their training procedure, unchanged; returns the trained MultiViewMoE"""
    built = []

    class Capture(R.MultiViewMoE):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            built.append(self)
    orig, R.MultiViewMoE = R.MultiViewMoE, Capture
    try:
        R.run_experiment(seed=seed, source_datasets=SOURCES, target_datasets=[], scaler_types=SCALERS,
                         data_dir=str(REPO / "Data") + "/", **HP)
    finally:
        R.MultiViewMoE = orig
    return built[0]


def net(seed):
    if seed not in _NETS:
        d = RUNS / "ofatad" / f"seed{seed}"
        m = R.MultiViewMoE(num_views=len(SCALERS), max_k=HP["max_k_limit"], embed_dim=HP["embed_dim"],
                           hidden_dim=HP["hidden_dim"], dropout=0.0)
        if (d / "model.pt").exists():
            m.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        else:
            m.load_state_dict(train(seed).state_dict())
            d.mkdir(parents=True, exist_ok=True)
            torch.save(m.state_dict(), d / "model.pt")
            (d / "config.json").write_text(json.dumps({**HP, "seed": seed, "sources": SOURCES, "views": SCALERS,
                                                       "train_device": str(DEV), "torch": torch.__version__}, indent=1))
        _NETS[seed] = m.to(DEV).eval()
    return _NETS[seed]


def score(m, Xtr, Xte, seed):
    """run_experiment's evaluation block for one target, reference = Xtr, queries = Xte"""
    Xtr, Xte = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)
    views = {st: split_data(seed, Xtr, np.zeros(len(Xtr)), Xte, np.zeros(len(Xte)), st) for st in SCALERS}  # same RNG order
    n_train, k = len(Xtr), min(HP["max_k_limit"], len(Xtr) - 1)
    cache = R.FaissIndexCache(use_gpu=False)
    feats = []
    for st in SCALERS:
        tr, te = views[st][0], views[st][4]
        mask = np.hstack([np.ones(len(tr)), np.zeros(len(te))]).astype(bool)
        dist, _ = R.find_neighbors_faiss(np.vstack([tr, te]), mask, k, cache=cache, cache_key=st)
        qt = QuantileTransformer(output_distribution="uniform")
        d = dist[:n_train].flatten()
        d = d[np.isfinite(d)]
        if len(d):
            qt.fit(d.reshape(-1, 1))
        a = np.full_like(dist, 1.0)
        f = np.isfinite(dist)
        if f.any():
            a[f] = qt.transform(dist[f].reshape(-1, 1)).flatten()
        feats.append(a[n_train:][..., None])
    x = np.stack(feats, axis=1).astype("float32")
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(x[i:i + HP["batch_size"]]).to(DEV))[0].cpu().numpy()
                               for i in range(0, len(x), HP["batch_size"])])


def scorer_for(bench):
    from bench.datasets import SEEDS
    for s in SEEDS:                                                      # train / load before timing starts
        net(s)

    def fn(Xtr, Xte, seed):
        return score(net(seed), Xtr, Xte, seed)
    fn.exclude = EXCLUDE.get(bench, set())
    return fn

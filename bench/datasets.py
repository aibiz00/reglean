"""Public benchmarks: file lists, splits and dataset names. Every method sees the same files, rows and seeds.

ADBench (Han et al., NeurIPS 2022; 47 Classical + CV_by_ResNet18 + NLP_by_BERT = 121 files = 57 datasets, BSD-2-Clause).
  Semi-supervised protocol of Livernoche et al. (DTE, ICLR 2024), which FoMo-0D and OutFormer follow: n < 1000 -> resample
  to 1000 with replacement; n > 50,000 -> subsample 50,000; train = first 50% of the inliers (file order), test = other
  inliers + all outliers; StandardScaler fit on train. Seeds 0-4 change the split (five seeds, as DTE, FoMo-0D and OutFormer). CV / NLP datasets are the mean over
  their class files (CIFAR10_0..9 -> CIFAR10).
OddBench 690 / OvRBench 755 / SynBench 800 (macrOData, KDD 2026, arXiv 2602.09329; HF MacrOData-CMU, MIT). Every .npz ships its own fixed
  split (train = normals only; test = held-out normals + all anomalies). StandardScaler fit on train. Test sets larger than
  20,000 rows are subsampled to 20,000 with the anomaly share kept (CAP, same rows for every method). Seeds 0-4 only
  change the method's own randomness (contexts, members).
OddBench 100 = select(): a stratified subset of 100 files (result key "holdout100"); the other 590 are "rest".
SynBench is the same distribution as OutFormer's training prior: report it separately, never in the 1,502 table.
"""

import os

import numpy as np

from reglean.paths import DATA

SEEDS = tuple(int(x) for x in os.environ.get("REGLEAN_SEEDS", "0,1,2,3,4").split(","))   # default: DTE / FoMo-0D / OutFormer standard
ADB_DIRS = ("Classical", "CV_by_ResNet18", "NLP_by_BERT")
SETS = {"oddbench": DATA / "oddbench" / "public", "ovrbench": DATA / "ovrbench" / "public", "synbench": DATA / "synbench", "densbench": DATA / "densbench"}
CAP = 20000


# ---- ADBench -------------------------------------------------------------------------------------------------------
def adbench_files(dirs=ADB_DIRS):
    return sorted((f for d in dirs for f in (DATA / "adbench" / d).glob("*.npz")), key=lambda f: (dirs.index(f.parent.name), f.stem))


def adbench_family(f):
    """file -> dataset name as in the published tables (FoMo-0D Table 17, OutFormer Table 35)."""
    return f.stem.split("_", 1)[1].lower() if f.parent.name == "Classical" else f.stem.split("_")[0]


def adbench_split(f, seed):
    """DTE / ADBench DataGenerator(seed, test_size=0.5, normal=True).generator(la=0, max_size=50000), same legacy RNG."""
    from sklearn.preprocessing import StandardScaler
    d = np.load(f, allow_pickle=False)                                    # untrusted download: no pickle
    X, y = d["X"].astype(np.float64), d["y"].astype(int)
    if len(y) < 1000:                                                     # protocol: duplicates small datasets
        np.random.seed(seed)
        i = np.random.choice(np.arange(len(y)), 1000, replace=True)
        X, y = X[i], y[i]
    if len(y) > 50000:
        np.random.seed(seed)
        i = np.random.choice(np.arange(len(y)), 50000, replace=False)
        X, y = X[i], y[i]
    nrm, ano = np.where(y == 0)[0], np.where(y == 1)[0]
    k = round(0.5 * len(nrm))                                             # python round as in the reference
    tr, te = nrm[:k], np.r_[nrm[k:], ano]
    if os.environ.get("REGLEAN_ADB_DEDUP") == "1":                       # Appendix C: drop test normals identical to a training row
        seen = {r.tobytes() for r in X[tr]}
        te = np.r_[[j for j in nrm[k:] if X[j].tobytes() not in seen], ano].astype(int)
    sc = StandardScaler().fit(X[tr])
    return sc.transform(X[tr]), sc.transform(X[te]), y[te]


# ---- OddBench / OvRBench / SynBench (same npz format) ----------------------------------------------------------------
def npz_files(name="oddbench"):
    return sorted(SETS[name].glob("*.npz"))


def npz_split(f, seed=0):
    """fixed split of the file, StandardScaler on train; `seed` is accepted for interface parity only."""
    from sklearn.preprocessing import StandardScaler
    d = np.load(f, allow_pickle=False)                                    # untrusted download: no pickle
    k = ("train", "test", "test_labels", "train_labels") if "train" in d.files else ("arr_0", "arr_2", "arr_3", "arr_1")  # SynBench: unnamed
    Xtr, Xte, yte = d[k[0]].astype(np.float64), d[k[1]].astype(np.float64), d[k[2]].astype(int)
    assert (d[k[3]] == 0).all()
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), yte


def split_cap(f, seed=0):
    """npz_split with the test set capped at CAP rows (anomaly share kept, fixed rows)."""
    Xtr, Xte, y = npz_split(f, seed)
    if len(y) > CAP:
        r = np.random.default_rng(0)
        i = np.r_[r.choice(np.where(y == 0)[0], round(CAP * (1 - y.mean())), replace=False),
                  r.choice(np.where(y == 1)[0], max(1, round(CAP * y.mean())), replace=False)]
        Xte, y = Xte[np.sort(i)], y[np.sort(i)]
    if os.environ.get("REGLEAN_NPZ_DEDUP") == "1":   # Appendix C: after the cap, drop test normals identical to a training row
        seen = {r.tobytes() for r in Xtr}             # (one scaler for both sets: equal raw rows stay equal)
        out = os.environ.get("REGLEAN_NPZ_DEDUP_OUT") == "1"   # Appendix C: also drop test outliers identical to a training row
        keep = np.array([(c == 1 and not out) or r.tobytes() not in seen for r, c in zip(Xte, y)], dtype=bool)
        Xte, y = Xte[keep], y[keep]
    return Xtr, Xte, y


def select(n=100, seed=0):
    """OddBench 100 subset: keep datasets with 30 <= n_train + n_test, d <= 2000 and >= 1 anomaly and >= 1 normal in test;
    3x3 strata = tercile of log(n_train) x tercile of d; round-robin over strata (shuffled with `seed`, sorted by name
    within stratum) until n reached."""
    meta = []
    for f in npz_files("oddbench"):
        d = np.load(f, allow_pickle=False)
        ntr, nte, p = len(d["train"]), len(d["test"]), d["train"].shape[1]
        yt = d["test_labels"]
        if ntr + nte >= 30 and p <= 2000 and 0 < yt.sum() < len(yt):
            meta.append((f, ntr, p))
    ln = np.log([m[1] for m in meta]); dd = np.array([m[2] for m in meta], float)
    qa, qb = (np.digitize(v, np.quantile(v, [1 / 3, 2 / 3])) for v in (ln, dd))
    rng = np.random.default_rng(seed)
    strata = []
    for a in range(3):
        for b in range(3):
            idx = [i for i in range(len(meta)) if qa[i] == a and qb[i] == b]
            idx.sort(key=lambda i: meta[i][0].name)
            strata.append(list(rng.permutation(idx)) if idx else [])
    out = []
    while len(out) < n and any(strata):
        for s in strata:
            if s and len(out) < n:
                out.append(s.pop())
    return sorted((meta[i][0] for i in out), key=lambda f: f.name)


# name -> (files(), split(f, seed), dataset(f), expected file count)
BENCHES = {
    "adbench": (adbench_files, adbench_split, adbench_family, 121),
    "oddbench": (lambda: npz_files("oddbench"), split_cap, lambda f: f.stem, 690),
    "ovrbench": (lambda: npz_files("ovrbench"), split_cap, lambda f: f.stem, 755),
    "synbench": (lambda: npz_files("synbench"), split_cap, lambda f: f.stem, 800),
    "densbench": (lambda: npz_files("densbench"), split_cap, lambda f: f.stem, 352),       # bench/densbench.py
}
for _k, _n in (("shift3", 690), ("shift5", 690), ("shift8", 690), ("relation", 393), ("mvrel", 101), ("gap", 135), ("relation_mid", 393), ("mvrel_mid", 101)):   # injected outliers: OddBench hosts with one
    BENCHES[f"e2_{_k}"] = (lambda k=_k: sorted((DATA / "e2" / k).glob("*.npz")), split_cap,  # injected kind (bench/inject.py)
                           lambda f: f.stem, _n)

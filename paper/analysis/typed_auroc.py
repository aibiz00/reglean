"""AUROC of every detector on the outliers of each type (Table 1): the KDE typing of Section 2 / Appendix D.2 and the scoring of
both typings. table1_types.py turns the stored results into the table.

KDE typing (uses neither the kNN distance score nor LOF): reference = the training rows of the bench seed-0 split (at most
20,000), standardized on themselves; Gaussian KDE with Scott's bandwidth n^(-1/(d+4)); log p(x) for every test row.
  global   log p(x) below the 1% quantile of the test normals' log p
  local    not global, and log p(x) - mean log p of its 10 nearest reference rows below the 1% quantile of the test normals' value
  neither  the rest

    PYTHONPATH=. python paper/analysis/typed_auroc.py codes [--shard i/n]    -> runs/exp/types_kde/codes/ (CPU, one file a dataset)
    PYTHONPATH=. python paper/analysis/typed_auroc.py pack                   -> runs/exp/types_kde/codes.npz (name, length, code)
    PYTHONPATH=. python paper/analysis/typed_auroc.py score --typing kde|lof --method reglean [--shard i/n]
                                         -> runs/exp/<types_kde|fr3b>/score_<method>_<i>of<n>.csv (fomo0d, outformer: pfn environment)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KernelDensity, NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reglean.paths import RUNS                              # noqa: E402

BENCH = ("adbench", "oddbench", "ovrbench")
TYPING = {"kde": ("types_kde", ("global", "local", "neither")),      # folder in runs/exp, names of the codes 0, 1, ...
          "lof": ("fr3b", ("global", "local", "marginal", "dependency", "subspace", "region", "inseparable", "unprobed"))}
K, Q, CAP, MIN_N = 10, 0.01, 20000, 5


def types_kde(Xtr, Xte, y, rng):
    R = Xtr[rng.choice(len(Xtr), min(len(Xtr), CAP), replace=False)]
    ss = StandardScaler().fit(R)
    R, T = ss.transform(R), ss.transform(Xte)
    n, d = R.shape
    kde = KernelDensity(kernel="gaussian", bandwidth=n ** (-1.0 / (d + 4))).fit(R)
    lpR, lpT = kde.score_samples(R), kde.score_samples(T)
    nb = NearestNeighbors(n_neighbors=min(K, n - 1)).fit(R).kneighbors(T, return_distance=False)
    rel = lpT - lpR[nb].mean(1)
    g = lpT < np.quantile(lpT[y == 0], Q)
    return np.where(g, 0, np.where(~g & (rel < np.quantile(rel[y == 0], Q)), 1, 2))


def jobs(shard):
    from bench.datasets import BENCHES
    i, n = map(int, shard.split("/"))
    return [(b, f) for b in BENCH for f in BENCHES[b][0]()][i::n]


def codes(shard):
    from bench.datasets import BENCHES
    out = RUNS / "exp" / "types_kde" / "codes"
    out.mkdir(parents=True, exist_ok=True)
    for b, f in jobs(shard):
        p = out / f"{b}__{f.stem}.npy"
        if p.exists():
            continue
        Xtr, Xte, y = BENCHES[b][1](f, 0)
        if y.sum() == 0 or (y == 0).sum() < 20:
            continue
        np.save(p, types_kde(Xtr, Xte, y, np.random.default_rng(0))[y == 1].astype(np.int8))


def pack():
    ps = sorted((RUNS / "exp" / "types_kde" / "codes").glob("*.npy"))
    c = [np.load(p) for p in ps]
    np.savez_compressed(RUNS / "exp" / "types_kde" / "codes.npz", name=np.array([p.stem for p in ps]), length=np.array([len(x) for x in c]), code=np.concatenate(c))


def load_codes(typing):
    """{"<bench>__<file>": code of every test outlier, in test order}"""
    z = np.load(RUNS / "exp" / TYPING[typing][0] / "codes.npz")
    return dict(zip(map(str, z["name"]), np.split(z["code"].astype(int), np.cumsum(z["length"])[:-1])))


def score(typing, method, shard):
    from bench.datasets import BENCHES
    from bench.run import scorer
    folder, names = TYPING[typing]
    fn, C = scorer(method, None), load_codes(typing)
    csv = RUNS / "exp" / folder / f"score_{method}_{shard.replace('/', 'of')}.csv"
    have = set(zip(*pd.read_csv(csv)[["bench", "file"]].values.T)) if csv.exists() else set()
    for b, f in jobs(shard):
        c = C.get(f"{b}__{f.stem}")
        if (b, f.stem) in have or c is None:
            continue
        Xtr, Xte, y = BENCHES[b][1](f, 0)
        s = fn(Xtr, Xte, 0)
        s = np.mean(s, 0) if isinstance(s, list) else np.asarray(s)
        sn, so = s[y == 0], s[y == 1]
        rows = [{"bench": b, "file": f.stem, "unit": f"{b}:{BENCHES[b][2](f)}", "method": method, "sub": "all", "n": len(so), "auroc": roc_auc_score(y, s)}]
        for k, name in enumerate(names):
            m = c == k
            if m.sum() >= MIN_N:
                rows.append({**rows[0], "sub": name, "n": int(m.sum()),
                             "auroc": roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(m.sum())], np.r_[sn, so[m]])})
        pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("codes", "pack", "score"))
    ap.add_argument("--typing", default="kde", choices=tuple(TYPING))
    ap.add_argument("--method")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    {"codes": lambda: codes(a.shard), "pack": pack, "score": lambda: score(a.typing, a.method, a.shard)}[a.step]()

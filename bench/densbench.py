"""DensBench: synthetic tables whose anomalies are density anomalies only. Every anomalous cell stays inside its column's
normal range; only the row as a whole lies in a low-density region. Same npz format as OddBench (train, train_labels,
test, test_labels; train is normal only), so bench.run scores it like the other npz benches.

Kinds (5). None is a training source of ReGlean's encoder (it trains on dens_mix / dens_local / dens_rel, reglean/gen.py):
  shell     normals on a sphere of radius 3 in a random 4-D subspace (P = 4: the whole space), noise sd 0.15 in every
            dimension; anomalies inside (radius U(0, 1.2)). Randomly rotated
  grad      one density gradient: t ~ U(0, 1) sets axis 0 (4t) and noise sd 0.05 + 0.95t; anomalies t ~ U(0, 0.15)
            with 5x the noise (sparse for the dense end, ordinary for the wide end). Randomly rotated
  between   OutFormer gmm (2-5 clusters); anomaly = l x_a + (1 - l) x_b of normals from two clusters, l ~ U(0.3, 0.7),
            outside every cluster (chi2_P 95%). P in (8, 16) only: at P = 4 the histogram detector reaches 0.82: above that the average sits closer to its neighbours
            than normals do
  manifold  normals on a random smooth 2-D surface in P dims (2-16-P tanh map, unit sd) + noise 0.05; anomaly = surface
            point + a random offset of length 4 x 0.05 x sqrt(P), kept when its nearest normal is farther than the
            normals' own 99% nearest-neighbour distance
  checker   every column U(0, 1); the columns form random pairs, each pair a 4 x 4 checkerboard: normals in the even
            squares of every pair, anomalies in the odd squares of every pair. Every column's marginal is exactly uniform
            for both (a single pair was tried first: kNN AUROC 0.5 at P >= 8, the signal drowned in the other columns)
Dropped after the validity check (per-column histogram detector AUROC, meta.csv auroc_hbos): diffuse 0.93-0.95
and local 0.96-1.00 (their cells are visible column by column); a ring in a 2-D plane 0.87-0.92 at P <= 16 (replaced by
shell). grad / between come from reglean.gen._dens_suite (the original density.py code); an earlier version of the encoder trained on those
two, so DensBench does not evaluate it.
Grid: P in (4, 8, 16, 32, 64) x 16 tables per kind (between: P 8 and 16) = 352 files. Each file: 1,000 train normals,
1,000 test normals + 100 test anomalies (9.1%).

python -m bench.densbench          build data/densbench/*.npz + data/densbench/meta.csv (validity columns)
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from reglean import gen
from reglean.paths import DATA

OUT = DATA / "densbench"
KINDS = ("shell", "grad", "between", "manifold", "checker")
PS = (4, 8, 16, 32, 64)
N_TAB, N_TR, N_TE, N_AN = 16, 1000, 1000, 100


def _manifold(P, n_in, n_an, rng):
    W1, b1, W2 = rng.normal(size=(2, 16)) * 3, rng.uniform(-np.pi, np.pi, 16), rng.normal(size=(16, P))
    f = lambda n: np.tanh(rng.uniform(0, 1, (n, 2)) @ W1 + b1) @ W2
    s = f(20_000).std(0)
    X = f(n_in) / s + 0.05 * rng.normal(size=(n_in, P))
    nn_ = NearestNeighbors(n_neighbors=2).fit(X)
    thr = np.quantile(nn_.kneighbors(X)[0][:, 1], 0.99)
    u = rng.normal(size=(20 * n_an, P))
    A = f(len(u)) / s + 0.05 * rng.normal(size=u.shape) + 4 * 0.05 * np.sqrt(P) * u / np.linalg.norm(u, axis=1, keepdims=True)
    return X, A[nn_.kneighbors(A, 1)[0][:, 0] > thr][:n_an]


def _hbos(Xtr, Xte, bins=20):
    """sum over columns of -log histogram density (train): the best a detector that reads cells one at a time can do"""
    s = np.zeros(len(Xte))
    for j in range(Xtr.shape[1]):
        h, e = np.histogram(Xtr[:, j], bins=bins)
        p = (h + 0.5) / (h.sum() + 0.5 * bins)
        i = np.clip(np.searchsorted(e, Xte[:, j]) - 1, 0, bins - 1)
        s -= np.log(np.where((Xte[:, j] < e[0]) | (Xte[:, j] > e[-1]), 0.5 / (h.sum() + 0.5 * bins), p[i]))
    return s


def table(kind, P, seed):
    gen._seed(seed)
    rng = np.random.default_rng(seed)
    n = N_TR + N_TE
    if kind == "shell":
        Q, q = np.linalg.qr(rng.normal(size=(P, P)))[0], min(P, 4)
        def draw(m, r):
            u = rng.normal(size=(m, q))
            Y = 0.15 * rng.normal(size=(m, P))
            Y[:, :q] += r[:, None] * u / np.linalg.norm(u, axis=1, keepdims=True)
            return Y @ Q.T
        return draw(n, np.full(n, 3.0)), draw(N_AN, rng.uniform(0, 1.2, N_AN))
    if kind == "checker":
        perm = rng.permutation(P)
        def draw(m, par):
            C = rng.integers(0, 4, (m, P))
            C[:, perm[1:P - P % 2:2]] = (par - C[:, perm[0:P - P % 2:2]]) % 2 + 2 * rng.integers(0, 2, (m, P // 2))
            return (C + rng.uniform(0, 1, (m, P))) / 4
        return draw(n, 0), draw(N_AN, 1)
    if kind == "manifold":
        return _manifold(P, n, N_AN, rng)
    return gen._dens_suite(kind, P, n, N_AN, seed)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, kind in enumerate(KINDS):
        for P in PS:
            if kind == "between" and P not in (8, 16):
                continue
            for k in range(N_TAB):
                seed = 30_000_000 + 100_000 * i + 1000 * k + P
                X, A = table(kind, P, seed)
                Xtr, Xte = X[:N_TR], np.r_[X[N_TR:], A]
                y = np.r_[np.zeros(len(X) - N_TR, int), np.ones(len(A), int)]
                name = f"{kind}_P{P}_{k}"
                np.savez(OUT / f"{name}.npz", train=Xtr.astype(np.float32), train_labels=np.zeros(N_TR, int),
                         test=Xte.astype(np.float32), test_labels=y)
                lo, hi = np.quantile(Xtr, 0.005, 0), np.quantile(Xtr, 0.995, 0)
                knn = NearestNeighbors(n_neighbors=5).fit(Xtr).kneighbors(Xte)[0].mean(1)
                rows.append({"file": name, "kind": kind, "P": P, "seed": seed, "n_an": len(A),
                             "an_cells_in_range": float(((A >= lo) & (A <= hi)).mean()),   # share of anomaly cells inside train 0.5-99.5%
                             "auroc_hbos": roc_auc_score(y, _hbos(Xtr, Xte)),              # cell-wise detector
                             "auroc_knn5": roc_auc_score(y, knn)})                         # density is learnable from train
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "meta.csv", index=False)
    print(m.groupby("kind")[["n_an", "an_cells_in_range", "auroc_hbos", "auroc_knn5"]].mean().round(3).to_string())
    print(m.groupby(["kind", "P"])[["auroc_hbos", "auroc_knn5"]].mean().round(2).unstack(0).to_string())
    print(len(m), "files ->", OUT)
    assert (m.n_an >= 50).all(), m[m.n_an < 50]
    assert (m.groupby(["kind", "P"]).auroc_hbos.mean() < 0.8).all(), "a kind is visible column by column"


if __name__ == "__main__":
    build()

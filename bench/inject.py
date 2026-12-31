"""Real tables with injected outliers of one known kind, to test which axis reads which kind.

Hosts: OddBench files (fixed split, train = normal rows). Per host the original test outliers are dropped and
n_an = max(10, 10% of the test normals) test normal rows become outliers; the other test normals stay as they are.
Each outlier row gets one changed cell:
  shift<k>   a column with spread > 0 and >= 90% observed train cells is set to median +- k * s of the train rows
             (s = IQR / 1.349, else the std): a value outside its column's normal range. k in 3, 5, 8.
  relation   a column whose |Pearson r| with another column is >= 0.9 on the train rows is set to the train q01 or q99,
             on the side opposite to what the partner predicts (sign(r) * sign of the partner's z in that row): every
             value stays in range and only the dependency breaks. Hosts without such a pair are skipped.
  mvrel      a multivariate dependency: a column that the other columns predict jointly
             (ridge, held-out R^2 >= 0.8) while no single column does (max |Pearson r| < 0.7) is set to the train q01
             or q99, on the side opposite to the joint prediction: every value stays in range, every pairwise
             correlation is weak, and only the joint relation breaks. Hosts without such a column are skipped.
  gap        a value in the empty gap between two modes of a bimodal column: a two-component Gaussian
             mixture fitted to the column (train rows) with weights >= 0.15 and means more than 4 component sds apart;
             the injected value is the lowest-density point between the means (jitter +-0.1 sd), where fewer than 1%
             of train values lie within 0.25 sd. The value is central in rank and range; only the shape of the column's
             distribution marks it. Hosts without such a column are skipped.
  relation_mid, mvrel_mid  as relation / mvrel, same rows, columns and seed, but set to the 25% or 75%
             quantile instead of 1% / 99%: the value is central in rank, so only the dependency marks it.
Output: data/e2/<kind>/<host>.npz (train, train_labels, test, test_labels; the OddBench format, so bench.run reads it)
and data/e2/<kind>/meta.csv (host, rows, injected, and for relation the column pair and r). Deterministic per host.
    python -m bench.inject [--hosts N]        (CPU, a few minutes; default all 690 hosts)
"""
import argparse
import zlib

import numpy as np
import pandas as pd

from bench.datasets import npz_files
from reglean.paths import DATA

KINDS = ("shift3", "shift5", "shift8", "relation")
OUT = DATA / "e2"


def scale(X):
    med = np.nanmedian(X, 0)
    q1, q3 = np.nanquantile(X, [0.25, 0.75], 0)
    s = (q3 - q1) / 1.349
    return med, np.where(s > 0, s, np.nanstd(X, 0))


def seed_kind(kind):
    """the _mid kinds replay the draws of their base kind, so only the quantile differs"""
    return kind[:-4] if kind.endswith("_mid") else kind


def inject(Xtr, Xn, kind, rng):
    """Xtr train normals, Xn test normals -> (outlier rows, normal rows kept, info) or None if the host cannot take it."""
    n_an = max(10, round(0.1 * len(Xn)))
    if len(Xn) < n_an + 10:
        return None
    med, s = scale(Xtr)
    ok = (s > 0) & (np.isfinite(Xtr).mean(0) >= 0.9)
    pick = rng.choice(len(Xn), n_an, replace=False)
    A, keep = Xn[pick].copy(), np.delete(Xn, pick, 0)
    info = {}
    q = (0.25, 0.75) if kind.endswith("_mid") else (0.01, 0.99)
    if kind.startswith("mvrel"):
        return _mvrel(Xtr, A, keep, ok, med, s, rng, q=q)
    if kind == "gap":
        return _gap(Xtr, A, keep, ok, rng)
    if kind.startswith("shift"):
        k = float(kind[5:])
        cols = np.where(ok)[0]
        if not len(cols):
            return None
        for i in range(n_an):
            j = rng.choice(cols)
            A[i, j] = med[j] + rng.choice([-1.0, 1.0]) * k * s[j]
    else:
        Z = np.nan_to_num((Xtr - med) / np.where(s > 0, s, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.nan_to_num(np.corrcoef(Z, rowvar=False))
        C[~ok] = 0
        C[:, ~ok] = 0
        np.fill_diagonal(C, 0)
        cols = np.where(np.abs(C).max(1) >= 0.9)[0]
        if not len(cols):
            return None
        qlo, qhi = np.nanquantile(Xtr, list(q), 0)
        pairs = []
        for i in range(n_an):
            j = rng.choice(cols)
            m = int(np.argmax(np.abs(C[j])))
            zp = (A[i, m] - med[m]) / s[m]
            side = np.sign(C[j, m]) * (np.sign(zp) if np.isfinite(zp) and zp != 0 else rng.choice([-1.0, 1.0]))
            A[i, j] = qlo[j] if side > 0 else qhi[j]                # partner says high (low): put the column low (high)
            pairs.append((j, m, C[j, m]))
        info = {"pairs": len({p[:2] for p in pairs}), "mean_abs_r": float(np.mean([abs(p[2]) for p in pairs]))}
    return A, keep, info


def _ridge(Z, j, cols, lam=1e-3):
    A = Z[:, cols]
    return np.linalg.solve(A.T @ A + lam * len(Z) * np.eye(len(cols)), A.T @ Z[:, j])


def _mvrel(Xtr, A, keep, ok, med, s, rng, r2_min=0.8, r_max=0.7, max_cols=100, q=(0.01, 0.99)):
    Z = np.clip(np.nan_to_num((Xtr - med) / np.where(s > 0, s, 1)), -50, 50)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.nan_to_num(np.corrcoef(Z, rowvar=False))
    np.fill_diagonal(C, 0)
    oc = np.where(ok)[0]
    if len(oc) < 3 or len(Z) < 40:
        return None
    half = len(Z) // 2
    targets = []
    for j in oc[:max_cols]:                                        # first 100 usable columns
        cols = oc[oc != j]
        if np.abs(C[j, cols]).max() >= r_max:
            continue
        w = _ridge(Z[:half], j, cols)
        e = Z[half:, j] - Z[half:, cols] @ w
        r2 = 1 - e.var() / (Z[half:, j].var() + 1e-12)
        if r2 >= r2_min:
            targets.append((j, cols, _ridge(Z, j, cols), r2, np.abs(C[j, cols]).max()))
    if not targets:
        return None
    qlo, qhi = np.nanquantile(Xtr, list(q), 0)
    for i in range(len(A)):
        j, cols, w, _, _ = targets[rng.integers(len(targets))]
        za = np.clip(np.nan_to_num((A[i, cols] - med[cols]) / np.where(s[cols] > 0, s[cols], 1)), -50, 50)
        pred = za @ w
        side = np.sign(pred) if pred != 0 else rng.choice([-1.0, 1.0])
        A[i, j] = qlo[j] if side > 0 else qhi[j]                   # the other columns jointly say high (low): put it low (high)
    return A, keep, {"targets": len(targets), "mean_r2": float(np.mean([t[3] for t in targets])),
                     "mean_max_abs_r": float(np.mean([t[4] for t in targets]))}


def _gap_point(x, seed=0, sep=4.0, w_min=0.15, max_rows=2000):
    """bimodal column x (observed train values) -> (gap value, pooled sd) or None"""
    from sklearn.mixture import GaussianMixture
    x = x[np.isfinite(x)]
    if len(x) < 40 or len(np.unique(x)) < 10:
        return None
    xs = np.random.default_rng(seed).choice(x, min(max_rows, len(x)), replace=False)[:, None]
    g = GaussianMixture(2, random_state=seed).fit(xs)
    m, sd, w = g.means_[:, 0], np.sqrt(g.covariances_.reshape(-1)), g.weights_
    if w.min() < w_min or abs(m[0] - m[1]) < sep * sd.max():
        return None
    grid = np.linspace(m.min(), m.max(), 201)[1:-1]
    v = grid[np.argmin(g.score_samples(grid[:, None]))]
    s = np.sqrt((w * sd ** 2).sum())
    if np.mean(np.abs(x - v) < 0.25 * s) >= 0.01:
        return None
    return v, s


def _gap(Xtr, A, keep, ok, rng, max_cols=50):
    cols = []
    for j in np.where(ok)[0][:max_cols]:                         # first 50 usable columns per host
        r = _gap_point(Xtr[:, j])
        if r is not None:
            cols.append((j, *r))
    if not cols:
        return None
    for i in range(len(A)):
        j, v, s = cols[rng.integers(len(cols))]
        A[i, j] = v + rng.uniform(-0.1, 0.1) * s
    return A, keep, {"gap_cols": len(cols)}


def main(hosts=None, kinds=KINDS):
    files = npz_files("oddbench")[:hosts]
    for kind in kinds:
        (OUT / kind).mkdir(parents=True, exist_ok=True)
        meta = []
        for f in files:
            d = np.load(f, allow_pickle=False)
            Xtr, Xte, y = d["train"].astype(np.float64), d["test"].astype(np.float64), d["test_labels"].astype(int)
            rng = np.random.default_rng(zlib.crc32(f"{f.stem}/{seed_kind(kind)}".encode()))
            r = inject(Xtr, Xte[y == 0], kind, rng)
            if r is None:
                meta.append({"host": f.stem, "used": False})
                continue
            A, keep, info = r
            test = np.r_[keep, A]
            np.savez(OUT / kind / f"{f.stem}.npz", train=Xtr, train_labels=np.zeros(len(Xtr), int), test=test,
                     test_labels=np.r_[np.zeros(len(keep), int), np.ones(len(A), int)])
            meta.append({"host": f.stem, "used": True, "P": Xtr.shape[1], "n_train": len(Xtr), "n_test_normal": len(keep),
                         "n_injected": len(A), **info})
        m = pd.DataFrame(meta)
        m.to_csv(OUT / kind / "meta.csv", index=False)
        print(f"{kind}: {int(m.used.sum())} of {len(m)} hosts")


def _check():
    """relation outliers must stay in range and break the sign of the dependency; shift outliers must leave the range."""
    rng = np.random.default_rng(0)
    f = rng.normal(size=600)
    X = np.c_[f, 2 * f + 0.1 * rng.normal(size=600), rng.normal(size=600)]
    Xtr, Xn = X[:400], X[400:]
    A, keep, _ = inject(Xtr, Xn, "relation", np.random.default_rng(1))
    lo, hi = np.quantile(Xtr, [0.0, 1.0], 0)
    assert ((A >= lo - 1e-9) & (A <= hi + 1e-9)).all(), "relation outliers stay in range"
    z = (A - np.median(Xtr, 0)) / scale(Xtr)[1]
    assert (np.sign(z[:, 0]) != np.sign(z[:, 1])).mean() > 0.8, "columns 0 and 1 now disagree in sign"
    A, _, _ = inject(Xtr, Xn, "shift8", np.random.default_rng(1))
    med, s = scale(Xtr)
    assert (np.abs((A - med) / s) > 7.9).any(1).all(), "every shift outlier has one cell at 8 s"
    g = rng.normal(size=(600, 4))                                   # x4 = sum of four weakly correlated columns (|r| ~ 0.5)
    X = np.c_[g, g.sum(1) + 0.1 * rng.normal(size=600)]
    A, _, info = inject(X[:400], X[400:], "mvrel", np.random.default_rng(1))
    assert info["targets"] >= 1 and info["mean_max_abs_r"] < 0.7, info
    orig = X[400:][np.random.default_rng(1).choice(200, len(A), replace=False)]     # inject's first draw = the picked rows
    ch = ~np.isclose(A, orig)
    assert (ch.sum(1) == 1).all(), "one changed cell per row"         # every column is a joint target here (x0 = x4 - x1 - x2 - x3)
    lo, hi = np.quantile(X[:400], [0.0, 1.0], 0)
    j = ch.argmax(1)
    assert ((A[ch] >= lo[j]) & (A[ch] <= hi[j])).all(), "mvrel outliers stay in range"
    x = np.r_[rng.normal(-5, 1, 300), rng.normal(5, 1, 300)]            # bimodal column next to a unimodal one
    X = np.c_[x, rng.normal(size=600)]
    p = rng.permutation(600)
    A, _, info = inject(X[p[:400]], X[p[400:]], "gap", np.random.default_rng(1))
    orig = X[p[400:]][np.random.default_rng(1).choice(200, len(A), replace=False)]
    ch = ~np.isclose(A, orig)
    assert info["gap_cols"] == 1 and (ch.sum(1) == 1).all() and ch[:, 0].all(), info
    assert (np.abs(A[:, 0]) < 1.5).all(), "gap values sit between the modes"
    print("inject ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--kinds", default=",".join(KINDS), help="also: mvrel")
    a = ap.parse_args()
    _check() if a.check else main(a.hosts, a.kinds.split(","))

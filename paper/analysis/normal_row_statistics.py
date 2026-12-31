"""Do statistics of the normal rows predict which evidence is better on a table (Section 4.3, Appendix A.2)?

201 public datasets: OddBench and OvRBench 30 for each tertile of ReGlean's AUROC, ADBench 7. 14 statistics of the training normals of
bench seed 0 (at most 2,000 rows, standardised), fitted on half A and measured on half B:
  lin_r2, knn_r2 (_max)  mean (maximum) over columns of the R^2 of predicting a column from the others, ridge and 10-NN regression
  corr, eig1, dim90      mean |r|; share of the first principal component; components for 90% of the variance / P
  nclust                 clusters of a Gaussian mixture chosen by BIC (1-8, on at most 10 principal components)
  lof_iqr, lof_q99       spread and 99% quantile of the LOF (k = 10) of B against A
  knn_tail, knn_cv       99% / 50% quantile and coefficient of variation of the 10-NN distance of B to A
  log_n, log_p           number of rows and of columns
Differences they are compared with (AUROC, mean over the stored bench seeds of each file):
  local - distance       (encoder + LOF) - (encoder + kNN), the two untrained unions
  neighbour - encoder    neighbour score alone - encoder alone

    PYTHONPATH=. python paper/analysis/normal_row_statistics.py run      -> runs/exp/normal_stats/features.csv (CPU, needs the benchmarks)
    PYTHONPATH=. python paper/analysis/normal_row_statistics.py report   -> paper/analysis/reports/normal_row_statistics.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsRegressor, LocalOutlierFactor, NearestNeighbors

from bench.datasets import BENCHES
from bench.leaderboard import load
from reglean.paths import RUNS

ROOT = Path(__file__).resolve().parents[2]
G, E = "reglean", "reglean-encoder"
U = {"knn": "reglean-encoder+knn", "lof": "reglean-encoder+lof", "both": "reglean-encoder+knn+lof"}
CSV = RUNS / "exp" / "normal_stats" / "features.csv"
STATS = ("lin_r2", "lin_r2_max", "knn_r2", "knn_r2_max", "corr", "eig1", "dim90", "nclust", "lof_iqr", "lof_q99", "knn_tail", "knn_cv", "log_n", "log_p")
rng = np.random.default_rng(0)


def per_file(R, b, m):
    d = R[b][m].groupby("file").auroc.mean()
    return d


def sample():
    R = load([ROOT / "results", ROOT / "runs" / "bench"])
    rows = []
    for b, n in (("oddbench", 30), ("ovrbench", 30), ("adbench", 20)):
        T = pd.DataFrame({k: per_file(R, b, m) for k, m in {"reg": G, "enc": E, **U}.items()}).dropna()
        T["tier"] = pd.qcut(T.reg.rank(method="first"), 3, labels=["hard", "mid", "easy"])
        for tier, g in T.groupby("tier", observed=True):
            take = g.sample(min(len(g), n if b != "adbench" else 7), random_state=0)
            rows += [dict(bench=b, file=f, tier=tier, **r.drop("tier")) for f, r in take.iterrows()]
    return pd.DataFrame(rows)


def r2_cols(A, B, model):
    out = []
    for j in range(min(A.shape[1], 30)):
        y_a, y_b = A[:, j], B[:, j]
        if np.std(y_b) < 1e-9:
            continue
        Xa, Xb = np.delete(A, j, 1), np.delete(B, j, 1)
        pred = model().fit(Xa, y_a).predict(Xb)
        out.append(1 - np.mean((y_b - pred) ** 2) / np.var(y_b))
    return np.array(out) if out else np.array([0.0])


def features(X):
    X = X[rng.permutation(len(X))[:2000]]
    X = np.nan_to_num((X - np.nanmedian(X, 0)) / (np.nanstd(X, 0) + 1e-9))
    X = X[:, np.std(X, 0) > 1e-9]
    if X.shape[1] < 2 or len(X) < 40:
        return None
    h = len(X) // 2
    A, B = X[:h], X[h:]
    f = {"log_n": np.log(len(X)), "log_p": np.log(X.shape[1])}
    lr = r2_cols(A, B, lambda: Ridge(alpha=1.0))
    kr = r2_cols(A, B, lambda: KNeighborsRegressor(10))
    f.update(lin_r2=lr.mean(), lin_r2_max=lr.max(), knn_r2=kr.mean(), knn_r2_max=kr.max())
    cm = np.corrcoef(A.T)
    f["corr"] = np.nanmean(np.abs(cm[np.triu_indices_from(cm, 1)]))
    ev = PCA().fit(A).explained_variance_ratio_
    f["eig1"], f["dim90"] = ev[0], (np.searchsorted(np.cumsum(ev), 0.9) + 1) / X.shape[1]
    Z = PCA(min(10, X.shape[1])).fit_transform(A)
    f["nclust"] = int(np.argmin([GaussianMixture(k, random_state=0).fit(Z).bic(Z) for k in range(1, 9)]) + 1)
    lof = -LocalOutlierFactor(10, novelty=True).fit(A).score_samples(B)
    f["lof_iqr"], f["lof_q99"] = np.subtract(*np.percentile(lof, [75, 25])), np.percentile(lof, 99)
    d = NearestNeighbors(n_neighbors=10).fit(A).kneighbors(B)[0].mean(1)
    f["knn_tail"], f["knn_cv"] = np.percentile(d, 99) / (np.median(d) + 1e-9), np.std(d) / (np.mean(d) + 1e-9)
    return f


def run():
    S = sample()
    files = {b: {p.stem: p for p in BENCHES[b][0]()} for b in S.bench.unique()}
    feats = [features(np.asarray(BENCHES[r.bench][1](files[r.bench][r.file], 0)[0], float)) or {} for _, r in S.iterrows()]
    F = pd.concat([S.reset_index(drop=True), pd.DataFrame(feats)], axis=1).dropna(subset=["lin_r2"])
    CSV.parent.mkdir(parents=True, exist_ok=True)
    F.to_csv(CSV, index=False)


def report():
    F = pd.read_csv(CSV)
    R = load([ROOT / "results", ROOT / "runs" / "bench"])
    alone = {b: per_file(R, b, "reglean-localonly") for b in F.bench.unique()}
    D = {"local - distance": F.lof - F.knn, "neighbour - encoder": np.array([alone[b][f] for b, f in zip(F.bench, F.file)]) - F.enc}
    rho = pd.DataFrame({t: {c: spearmanr(F[c], v)[0] for c in STATS} for t, v in D.items()})

    def ci(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        b = [spearmanr(x[i], y[i])[0] for i in (rng.integers(len(x), size=len(x)) for _ in range(500))]
        return f"[{np.nanpercentile(b, 2.5):+.2f}, {np.nanpercentile(b, 97.5):+.2f}]"
    out = ["# Statistics of the normal rows against the difference between the two kinds of evidence", "",
           f"Generated by `paper/analysis/normal_row_statistics.py report`. {len(F)} datasets. Spearman correlation [bootstrap 95%].", "",
           "| statistic | " + " | ".join(D) + " |", "|---|---|---|"]
    out += [f"| {c} | " + " | ".join(f"{rho.loc[c, t]:+.2f} {ci(F[c], v)}" for t, v in D.items()) + " |" for c in STATS]
    out.append("| **largest absolute value** | " + " | ".join(f"{rho[t].abs().max():.3f}" for t in D) + " |")
    (ROOT / "paper" / "analysis" / "reports" / "normal_row_statistics.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()

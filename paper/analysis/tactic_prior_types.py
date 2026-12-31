"""Outlier types in TACTIC's pretraining prior, counted with the
LOF typing of Section 2 as in generator_types.py (public priors: 10.3% local).

TACTIC's own generator and labelling (modules tactic.data.dataset_synthetic and tactic.data.synthetic_gmm in external/tactic), unchanged:
  class  (70% of TACTIC's tables) TabPFN classification prior; k ~ randint(max(1, c // 10), c) of the c classes are normal,
         the other classes are outliers
  gmm_cov  (10%) Gaussian mixture; outliers drawn around the same means with covariance x 5
  gmm_mean (10%) outliers around means x 5, same covariance
  gmm_same (10%) TACTIC's 'global' branch: its uniform draw is discarded, so outliers follow the normal distribution
Per table: normal rows split into 1,000 reference and the rest held out, standardised on the reference; k = 10; global =
mean 10-NN distance above the held-out normals' 99% quantile; local = not global and LOF (novelty) above theirs.
60 tables per kind (TACTIC's 2-50 columns); skipped if fewer than 1,500 normals or 20 outliers.
Not bit-reproducible: repeated runs of this script give different tables (cause not traced). Three runs gave a
weighted global share of 16.5-19.1% and a local share of 3.3-4.1%; the numbers of the paper are in reports/tactic_prior_types.md.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:external/tactic:external/envs/tabpfn010 external/envs/pfn/bin/python paper/analysis/tactic_prior_types.py
    (external/envs/tabpfn010: pip install --no-deps --target of tabpfn==0.1.10, gpytorch, linear_operator, jaxtyping,
     typeguard==2.13.3, ConfigSpace==0.4.21 -- the prior code TACTIC imports)
    -> paper/analysis/reports/tactic_prior_types.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
N, K, Q = 60, 10, 0.99
WEIGHT = {"class": 0.7, "gmm_cov": 0.1, "gmm_mean": 0.1, "gmm_same": 0.1}


def typed(X, A):
    if len(X) < 1500 or len(A) < 20:
        return None
    ss = StandardScaler().fit(X[:1000])
    tr, nt, an = ss.transform(X[:1000]), ss.transform(X[1000:]), ss.transform(A)
    knn = NearestNeighbors(n_neighbors=K).fit(tr)
    kd = lambda B: knn.kneighbors(B)[0].mean(1)
    lof = LocalOutlierFactor(n_neighbors=K, novelty=True).fit(tr)
    lf = lambda B: -lof.score_samples(B)
    gn, ga, ln, la = kd(nt), kd(an), lf(nt), lf(an)
    g = ga > np.quantile(gn, Q)
    loc = ~g & (la > np.quantile(ln, Q))
    y = np.r_[np.zeros(len(nt)), np.ones(len(an))]
    return {"P": X.shape[1], "n": len(an), "global": g.mean(), "local": loc.mean(),
            "auc_knn": roc_auc_score(y, np.r_[gn, ga]), "auc_lof": roc_auc_score(y, np.r_[ln, la])}


def class_tables(rng):
    from tactic.data.synthetic_generator_tabpfn import synthetic_dataset_generator_tabpfn
    gen = synthetic_dataset_generator_tabpfn(n_samples=4000, min_features=2, max_features=50, max_classes=10)
    rows, tries = [], 0
    while len(rows) < N and tries < 20 * N:
        tries += 1
        x, y = next(gen)
        x, y = np.asarray(x, float).reshape(len(x), -1), np.asarray(y).reshape(-1).copy()
        u = np.unique(y[y != -100])
        if len(u) < 2:
            continue
        k = rng.integers(max(1, len(u) // 10), len(u))        # TACTIC: randint(k_min, num_unique)
        normal = np.isin(y, rng.permutation(u)[:k])
        X, A = x[normal & (y != -100)], x[~normal & (y != -100)]
        X = X[rng.permutation(len(X))]
        r = typed(X, A[:200])
        if r:
            rows.append({"kind": "class", **r})
    return rows


def gmm_tables(kind, rng):
    from tactic.data.synthetic_gmm import create_gaussian_mixture
    am, ac, glob = {"gmm_cov": (1, 5, False), "gmm_mean": (5, 1, False), "gmm_same": (1, 1, True)}[kind]
    rows, tries = [], 0
    while len(rows) < N and tries < 20 * N:
        tries += 1
        x, y = create_gaussian_mixture(num_gaussians=20, cluster_min_points=50, cluster_max_points=500, dim=50,
                                       n_support_min=2000, n_support_max=9000, n_query=500, alpha_mean=am, alpha_cov=ac,
                                       is_global=glob)
        X, A = x[y == 0], x[y == 1]
        X = X[rng.permutation(len(X))]
        r = typed(X, A[:200])
        if r:
            rows.append({"kind": kind, **r})
    return rows


def main():
    import torch
    np.random.seed(0)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rows = class_tables(rng)
    for kind in ("gmm_cov", "gmm_mean", "gmm_same"):
        rows += gmm_tables(kind, rng)
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "paper" / "analysis" / "reports" / "tactic_prior_types.csv", index=False)
    g = d.groupby("kind").agg(tables=("n", "size"), P=("P", "median"), gl=("global", "mean"), lo=("local", "mean"),
                              knn=("auc_knn", "mean"), lof=("auc_lof", "mean"))
    w = pd.Series(WEIGHT)
    tot = {c: float((g[c] * w[g.index]).sum() / w[g.index].sum()) for c in ("gl", "lo")}
    out = ["# Outlier types in TACTIC's pretraining prior (LOF typing of Section 2)", "",
           "Generated by `paper/analysis/tactic_prior_types.py`. TACTIC's own generator and labelling; per table, outliers typed "
           "against 1,000 reference normals (k = 10, held-out normals' 99% quantile), as in generator_types.py.", "",
           "| kind | share of TACTIC's tables | tables | median P | global | local | neither | kNN AUROC | LOF AUROC |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in g.iterrows():
        out.append(f"| {k} | {WEIGHT[k]:.0%} | {r.tables} | {r.P:.0f} | {r.gl:.1%} | {r.lo:.1%} | {1 - r.gl - r.lo:.1%} | "
                   f"{r.knn:.3f} | {r.lof:.3f} |")
    out += ["", f"**Weighted by TACTIC's prior mix:** global {tot["gl"]:.1%}, local {tot["lo"]:.1%}, neither "
            f"{1 - tot["gl"] - tot["lo"]:.1%} (public priors: 63.2% / 10.3% / 26.5%).", ""]
    (ROOT / "paper" / "analysis" / "reports" / "tactic_prior_types.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

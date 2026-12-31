"""Stored results of single runs -> one value for each dataset, and paired bootstrap intervals over datasets.
A result file holds one row for each (benchmark file, seed): columns dataset, file, seed, auroc, auprc. On ADBench a dataset is the
mean over its files (57 datasets), on OddBench (690) and OvRBench (755) every file is a dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BENCHES = {"adbench": "ADBench", "oddbench": "OddBench", "ovrbench": "OvRBench"}
RUN, RESULT = "runs/bench/{b}/{f}.csv", "results/{b}/{f}.csv"

# the 14 ranked methods of Table 2 (default setting, bench seeds 0-2) and the two parts of ReGlean
TABLE2 = {"ReGlean": RESULT.replace("{f}", "reglean"), "Encoder alone": RESULT.replace("{f}", "reglean-encoder"), "Neighbour score alone": RUN.replace("{f}", "reglean-localonly"),
          "TACTIC": RESULT.replace("{f}", "tactic"), "OutFormer": RUN.replace("{f}", "outformer"), "FoMo-0D": RUN.replace("{f}", "fomo0d"),
          "DTE-NP": RUN.replace("{f}", "dte-np@t1b"), "kNN": RESULT.replace("{f}", "knn"), "LOF": RESULT.replace("{f}", "lof"), "KDE": RUN.replace("{f}", "kde@t1b"),
          "IForest": RESULT.replace("{f}", "iforest"), "ECOD": RUN.replace("{f}", "ecod"), "COPOD": RUN.replace("{f}", "copod"),
          "DTE-C": RUN.replace("{f}", "dte-c@t1b"), "DeepSVDD": RUN.replace("{f}", "deepsvdd@t1b"), "GOAD": RUN.replace("{f}", "goad@t1b")}
PARTS = ("Encoder alone", "Neighbour score alone")


def datasets(pattern, seeds=None):
    """AUROC and AUPRC of each dataset, averaged over the seeds; index '<benchmark>/<dataset>'"""
    out = []
    for b in BENCHES:
        d = pd.read_csv(ROOT / pattern.replace("{b}", b))
        if seeds is not None and "seed" in d:
            d = d[d.seed.isin(seeds)]
        g = d.groupby("file").agg(auroc=("auroc", "mean"), auprc=("auprc", "mean"), dataset=("dataset", "first"))
        g = g.groupby("dataset")[["auroc", "auprc"]].mean() if b == "adbench" else g[["auroc", "auprc"]]
        g.index = [f"{b}/{i}" for i in g.index]; out.append(g)
    return pd.concat(out)


def runs(names, seeds=None):
    """mean over several training runs in runs/bench"""
    return sum(datasets(RUN.replace("{f}", n), seeds) for n in names) / len(names)


def three(name):
    return [name, f"{name}_s1", f"{name}_s2"]                     # training seeds 0, 1 and 2


def table2():
    """AUROC and AUPRC of every method of Table 2 on the 1,502 datasets (bench seeds 0-2)"""
    M = {m: datasets(p, range(3)) for m, p in TABLE2.items()}
    A = pd.DataFrame({m: g.auroc for m, g in M.items()}).dropna()
    return A, pd.DataFrame({m: g.auprc for m, g in M.items()}).loc[A.index]


def bench_of(index):
    return index.str.split("/").str[0]


def draws(v, n=5000, seed=0):
    v = np.asarray(v); rng = np.random.default_rng(seed)
    return np.concatenate([v[rng.integers(0, len(v), (500, len(v)))].mean(1) for _ in range(n // 500)])


def ci(v, digits=4, n=5000):
    v = np.asarray(v); lo, hi = np.percentile(draws(v, n), [2.5, 97.5])
    return f"{v.mean():+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def write(name, lines):
    p = Path(__file__).parent / "reports" / f"{name}.md"; p.parent.mkdir(exist_ok=True)
    p.write_text("\n".join(lines) + "\n"); print("\n".join(lines))

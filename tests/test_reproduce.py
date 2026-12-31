"""Re-score a few files with bench.run and compare with the released results/<bench>/<method>.csv.
Needs the data (scripts/download_data.sh). FoMo-0D / OutFormer need the pfn environment:
    python -m pytest tests -q                                   # ReGlean + kNN / LOF / IForest
    python tests/test_reproduce.py reglean-encoder knn                 # chosen methods, prints the differences
    $PFN tests/test_reproduce.py fomo0d outformer
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bench.datasets import BENCHES
from bench.run import scorer
from reglean.paths import RESULTS, ROOT

FILES = {"adbench": ("4_breastw", "6_cardio"), "oddbench": ("AcademicAnomaly", "WineClassification"), "ovrbench": ()}
TOL = 2e-3                                                              # GPU kernels are not bit-exact across versions


def check(method, seeds=(0, 1)):
    worst, n = 0.0, 0
    for bench, stems in FILES.items():
        fn = scorer(method, bench)
        files, split, _, _ = BENCHES[bench]
        ref = RESULTS / bench / f"{method}.csv"
        ref = ref if ref.exists() else ROOT / "runs" / "bench" / bench / f"{method}.csv"           # FoMo-0D, OutFormer: our runs
        ref = pd.read_csv(ref).set_index(["file", "seed"]).auroc
        for f in (f for f in files() if f.stem in stems):
            for s in seeds:
                Xtr, Xte, y = split(f, s)
                a = roc_auc_score(y, fn(Xtr, Xte, s))
                d = abs(a - ref[(f.stem, s)])
                worst, n = max(worst, d), n + 1
                print(f"{method:14s} {bench:9s} {f.stem:20s} seed {s}  new {a:.4f}  released {ref[(f.stem, s)]:.4f}  diff {d:.1e}")
    want = sum(map(len, FILES.values())) * len(seeds)
    assert n == want, f"{method}: scored {n} of {want} files; check the data path"
    return worst


def test_reglean_and_shallow():
    for m in ("reglean", "reglean-encoder", "knn", "lof", "iforest"):
        assert check(m) < TOL, m


if __name__ == "__main__":
    w = {m: check(m) for m in sys.argv[1:] or ("reglean", "reglean-encoder", "knn", "lof", "iforest")}
    print({m: f"{v:.1e}" for m, v in w.items()})
    assert max(w.values()) < TOL
    print("ok")

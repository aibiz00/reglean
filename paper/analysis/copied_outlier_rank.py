"""Where does each method rank the test outliers that are identical to a training row (Appendix C, "Test rows that duplicate training rows")?
Duplicated test normals removed, copied outliers kept; bench seed 0, CPU, 12 OddBench files drawn (seed 0) from the 73 with > 20% duplicated
test normals. Per file: AUROC of the copied outliers against the test normals, of the other outliers against the test normals, and of all
rows (must equal runs/bench/oddbench_dedup/<method>.csv). Grid methods: mean over configurations.

    REGLEAN_NPZ_DEDUP=1 REGLEAN_SEEDS=0 CUDA_VISIBLE_DEVICES= PYTHONPATH=. python paper/analysis/copied_outlier_rank.py --method knn   (once for each method)
    PYTHONPATH=. python paper/analysis/copied_outlier_rank.py --judge   -> paper/analysis/reports/copied_outlier_rank.md
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "exp" / "dr"
METHODS = {"ReGlean": "reglean", "encoder alone": "reglean-encoder", "OutFormer": "outformer", "kNN": "knn", "DTE-NP": "dte-np"}


def files():
    F = pd.read_csv(ROOT / "runs" / "exp" / "copies_files.csv")
    X = pd.read_csv(ROOT / "runs" / "exp" / "copies_outlier_files.csv")
    X = X[(X.bench == "oddbench") & X.run]
    hi = sorted(set(X.file) & set(F[(F.bench == "oddbench") & (F.share > .2)].file))
    assert len(hi) == 73, len(hi)
    return sorted(np.random.default_rng(0).choice(hi, 12, replace=False))


def auc(pos, neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def score(method):
    assert os.environ.get("REGLEAN_NPZ_DEDUP") == "1" and os.environ.get("REGLEAN_NPZ_DEDUP_OUT") != "1"
    from bench.datasets import DATA, split_cap
    from bench.run import scorer
    fn = scorer(method, "oddbench")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files():
        Xtr, Xte, y = split_cap(DATA / "oddbench" / "public" / f"{f}.npz", 0)
        seen = {r.tobytes() for r in Xtr}
        dup = np.array([c == 1 and r.tobytes() in seen for r, c in zip(Xte, y)])
        raw = fn(Xtr, Xte, 0)
        raws = raw if isinstance(raw, list) else [raw]
        nrm, oth = y == 0, (y == 1) & ~dup
        rows.append({"file": f, "n_norm": nrm.sum(), "n_dup": dup.sum(), "n_other": oth.sum(),
                     "auroc_all": np.mean([roc_auc_score(y, s) for s in raws]),
                     "auroc_dup": np.mean([auc(s[dup], s[nrm]) for s in raws]),
                     "auroc_other": np.mean([auc(s[oth], s[nrm]) for s in raws]) if oth.any() else np.nan})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{method}.csv", index=False)


def judge():
    ref = ROOT / "runs" / "bench" / "oddbench_dedup"
    out = ["# Rank of test outliers identical to a training row (OddBench, 12 files, duplicated test normals removed)", "",
           "AUROC of those outliers against the test normals: 0 = all ranked below every normal (scored as most normal), "
           "0.5 = ranked like a normal at random. Mean over the 12 files (seed 0 draw from the 73 with > 20% duplicated "
           "normals); `paper/analysis/copied_outlier_rank.py`.", "",
           "| Method | duplicate outliers vs normals | other outliers vs normals | all rows | all rows = stored csv |", "|---|---:|---:|---:|---|"]
    for k, m in METHODS.items():
        p = OUT / f"{m}.csv"
        if not p.exists():
            out.append(f"| {k} | pending | | | |")
            continue
        d = pd.read_csv(p).set_index("file")
        r = pd.read_csv(ref / f"{m}.csv").query("seed == 0").set_index("file").auroc.loc[d.index]
        same = np.abs(r - d.auroc_all).max()
        out.append(f"| {k} | {d.auroc_dup.mean():.3f} (min {d.auroc_dup.min():.3f}, max {d.auroc_dup.max():.3f}) | "
                   f"{d.auroc_other.mean():.3f} | {d.auroc_all.mean():.3f} | max diff {same:.1e} |")
    if p.exists():
        out += ["", f"Files: {', '.join(d.index)}; duplicate outliers per file: median {int(d.n_dup.median())}, "
                f"share of outliers {(d.n_dup / (d.n_dup + d.n_other)).median():.0%} (median)."]
    (ROOT / "paper" / "analysis" / "reports" / "copied_outlier_rank.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method")
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    judge() if a.judge else score(a.method)

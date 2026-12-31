"""ADBench with the test normals that are identical to a training row removed, against the original protocol on the same files (Appendix C;
bench seeds 0-2). Means over datasets (CV / NLP: mean over class files), paired bootstrap over datasets (10,000).

    PYTHONPATH=. python paper/analysis/copies_adbench.py   -> paper/analysis/reports/copies_adbench.md

Rerun one method:  REGLEAN_SEEDS=0,1,2 REGLEAN_ADB_DEDUP=1 python -m bench.run --method <m> --bench adbench \
    --only "$(cat runs/exp/copies_adbench_files.txt)" --out runs/bench/adbench_dedup/<m>.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "runs" / "bench"
KEEP = set((ROOT / "runs" / "exp" / "copies_adbench_files.txt").read_text().split(","))
M = {"ReGlean": "reglean", "encoder alone": "reglean-encoder", "OutFormer": "outformer", "kNN": "knn"}


def table(bench, method):
    p = B / bench / f"{method}.csv"
    p = p if p.exists() else ROOT / "results" / bench / f"{method}.csv"   # reglean / reglean-encoder / knn: released in results/
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d.file.isin(KEEP) & d.seed.isin([0, 1, 2])].drop_duplicates(["file", "seed"])
    return d.groupby(["dataset", "file"]).auroc.mean().groupby("dataset").mean()


def boot(x, n=10000, seed=0):
    r = np.random.default_rng(seed)
    m = r.choice(x, (n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def dup_share():
    os.environ["REGLEAN_ADB_DEDUP"] = "0"
    import sys
    sys.path.insert(0, str(ROOT))
    from bench.datasets import adbench_files
    rows = []
    for f in adbench_files():
        if f.stem not in KEEP:
            continue
        d = np.load(f, allow_pickle=False)
        X, y = d["X"].astype(np.float64), d["y"].astype(int)
        sh = []
        for s in (0, 1, 2):
            Xs, ys = X, y
            if len(ys) < 1000:
                np.random.seed(s); i = np.random.choice(np.arange(len(ys)), 1000, replace=True); Xs, ys = Xs[i], ys[i]
            if len(ys) > 50000:
                np.random.seed(s); i = np.random.choice(np.arange(len(ys)), 50000, replace=False); Xs, ys = Xs[i], ys[i]
            nrm = np.where(ys == 0)[0]; k = round(0.5 * len(nrm))
            seen = {r.tobytes() for r in Xs[nrm[:k]]}
            sh.append(np.mean([Xs[j].tobytes() in seen for j in nrm[k:]]))
        rows.append((f.stem, np.mean(sh)))
    return pd.DataFrame(rows, columns=["file", "share"])


def main():
    orig = {k: table("adbench", v) for k, v in M.items()}
    ded = {k: table("adbench_dedup", v) for k, v in M.items()}
    ds = sorted(set.intersection(*(set(t.index) for t in list(orig.values()) + list(ded.values()) if t is not None)))
    sh = dup_share()
    out = ["# ADBench with duplicated test normals removed", "",
           f"Files: {len(KEEP)} of 121 (fewer than 10 test normals left after removal in some seed: excluded from both protocols). "
           f"Datasets: {len(ds)}. Bench seeds 0-2. " + (f"Files with any duplicated test normal: {(sh.share > 0).sum()}; "
           f"mean share over files {sh.share.mean():.3f}, median over affected files {sh.share[sh.share > 0].median():.3f}." if len(sh)
           else "Duplicate shares not computed: ADBench files not found under DATA (README, data setup)."), "",
           "| Method | original | deduplicated | change [95%] |", "|---|---|---|---|"]
    for k in M:
        if orig[k] is None or ded[k] is None:
            out.append(f"| {k} | – | – | missing |"); continue
        a, b = orig[k].loc[ds].values, ded[k].loc[ds].values
        m, lo, hi = boot(b - a)
        out.append(f"| {k} | {a.mean():.4f} | {b.mean():.4f} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    out += ["", "| Difference | original [95%] | deduplicated [95%] | verdict |", "|---|---|---|---|"]
    verdicts = []
    for other in ("OutFormer", "encoder alone", "kNN"):                 # kNN row: reported, not part of the criterion
        r = []
        for t in (orig, ded):
            m, lo, hi = boot(t["ReGlean"].loc[ds].values - t[other].loc[ds].values)
            r.append((m, lo, hi, lo > 0 or hi < 0))
        same = np.sign(r[0][0]) == np.sign(r[1][0]) and r[0][3] == r[1][3]
        if other != "kNN":
            verdicts.append(same)
        out.append(f"| ReGlean − {other} | {r[0][0]:+.4f} [{r[0][1]:+.4f}, {r[0][2]:+.4f}] | "
                   f"{r[1][0]:+.4f} [{r[1][1]:+.4f}, {r[1][2]:+.4f}] | {'same sign and significance' if same else 'CHANGED'} |")
    out += ["", f"**All leads keep their sign and significance: {'yes' if all(verdicts) else 'no'}**"]
    p = ROOT / "paper" / "analysis" / "reports" / "copies_adbench.md"
    p.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

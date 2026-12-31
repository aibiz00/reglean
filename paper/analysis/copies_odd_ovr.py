"""OddBench and OvRBench with the test normals that are identical to a training row removed, against the original protocol on the same files
(Appendix C; bench seed 0). Paired bootstrap over files (10,000). Methods without results are marked.

    PYTHONPATH=. python paper/analysis/copies_odd_ovr.py   -> paper/analysis/reports/copies_odd_ovr.md

Rerun one method:  REGLEAN_NPZ_DEDUP=1 python -m bench.run --method <m> --bench <oddbench|ovrbench> --out runs/bench/<bench>_dedup/<m>.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "runs" / "bench"
FILES = ROOT / "runs" / "exp" / "copies_files.csv"
M = {"ReGlean": "reglean", "encoder alone": "reglean-encoder", "OutFormer": "outformer", "kNN": "knn", "DTE-NP": "dte-np"}
CPU = ("kNN", "DTE-NP")                       # original protocol rerun on CPU (runs/bench/<bench>_cpu)
T1B = {"kNN": "knn@t1b", "DTE-NP": "dte-np@t1b"}


def files():
    """per file: test normals before / after removal, duplicated share, outliers identical to a training row."""
    if FILES.exists():
        return pd.read_csv(FILES)
    sys.path.insert(0, str(ROOT))
    from bench.datasets import npz_files, split_cap
    rows = []
    for b in ("oddbench", "ovrbench"):
        for f in npz_files(b):
            os.environ["REGLEAN_NPZ_DEDUP"] = "0"
            Xtr, Xte, y = split_cap(f, 0)
            seen = {r.tobytes() for r in Xtr}
            dup = np.array([r.tobytes() in seen for r in Xte])
            n0 = int((y == 0).sum())
            rows.append((b, f.stem, n0, n0 - int((dup & (y == 0)).sum()), float((dup & (y == 0)).sum() / max(n0, 1)),
                         int((dup & (y == 1)).sum())))
    d = pd.DataFrame(rows, columns=["bench", "file", "normals", "normals_dedup", "share", "dup_outliers"])
    d.to_csv(FILES, index=False)
    return d


def col(path):
    if not path.exists():
        path = ROOT / "results" / path.parent.name / path.name   # reglean / reglean-encoder: released in results/
    if not path.exists():
        return None
    d = pd.read_csv(path)
    return d[d.seed == 0].drop_duplicates("file").set_index("file").auroc


def boot(x, n=10000, seed=0):
    r = np.random.default_rng(seed)
    m = r.choice(x, (n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def bench_section(b, F):
    f = F[F.bench == b]
    keep = f[f.normals_dedup >= 10]
    orig = {k: col(B / (f"{b}_cpu" if k in CPU else b) / f"{v}.csv") for k, v in M.items()}
    ded = {k: col(B / f"{b}_dedup" / f"{v}.csv") for k, v in M.items()}
    have = [k for k in M if orig[k] is not None and ded[k] is not None]
    fs = sorted(set(keep.file).intersection(*(set(orig[k].index) & set(ded[k].index) for k in have))) if have else []
    out = [f"## {b}", "",
           f"Files {len(f)}; fewer than 10 test normals after removal: {len(f) - len(keep)} (excluded from both protocols); "
           f"compared: {len(fs)}. Files with any duplicated test normal: {(f.share > 0).sum()} "
           f"(median share among them {f.share[f.share > 0].median():.3f}, share > 20%: {(f.share > .2).sum()}). "
           f"Test outliers identical to a training row (kept): {f.dup_outliers.sum()} in {(f.dup_outliers > 0).sum()} files.", ""]
    if not fs:
        return out + ["No method finished under both protocols yet.", ""], None
    nodup = [x for x in fs if f.set_index("file").share[x] == 0]
    out += ["| Method | original | deduplicated | change [95%] | max abs diff, files without duplicates |", "|---|---|---|---|---|"]
    for k in M:
        if k not in have:
            out.append(f"| {k} | – | – | missing | – |"); continue
        a, d = orig[k].loc[fs].values, ded[k].loc[fs].values
        rep = np.abs(orig[k].loc[nodup].values - ded[k].loc[nodup].values).max() if nodup else float("nan")
        out.append(f"| {k} | {a.mean():.4f} | {d.mean():.4f} | {fmt(boot(d - a))} | {rep:.1e} |")
    for k in CPU:                                                         # CPU rerun vs the stored GPU values
        g = col(B / b / f"{T1B[k]}.csv")
        if orig[k] is not None and g is not None:
            c = sorted(set(orig[k].index) & set(g.index))
            dd = np.abs(orig[k].loc[c].values - g.loc[c].values)
            out.append(f"\n{k} CPU rerun vs stored {T1B[k]} (original protocol, {len(c)} files): max |diff| {dd.max():.1e}, "
                       f"mean {dd.mean():.1e}")
    out += ["", "| Difference | subset | original [95%] | deduplicated [95%] | verdict |", "|---|---|---|---|---|"]
    verdicts = []
    hi = [x for x in fs if f.set_index("file").share[x] > .2]
    if "ReGlean" in have:
        for other in ("OutFormer", "encoder alone", "kNN", "DTE-NP"):  # kNN, DTE-NP rows: reported, not in the verdict
            if other not in have:
                continue
            for name, sub in (("all", fs), ("share > 20%", hi)):
                if not sub:
                    continue
                r = [boot(t["ReGlean"].loc[sub].values - t[other].loc[sub].values) for t in (orig, ded)]
                sig = [x[1] > 0 or x[2] < 0 for x in r]
                same = np.sign(r[0][0]) == np.sign(r[1][0]) and sig[0] == sig[1]
                if other in ("OutFormer", "encoder alone") and name == "all":
                    verdicts.append(same)
                tag = "same sign and significance" if same else "CHANGED"
                if other in CPU or name != "all":
                    tag += " (reported only)"
                out.append(f"| ReGlean − {other} | {name} ({len(sub)}) | {fmt(r[0])} | {fmt(r[1])} | {tag} |")
    complete = all(k in have for k in ("ReGlean", "encoder alone", "OutFormer"))
    return out + [""], (all(verdicts) if complete else None)


def main():
    F = files()
    out = ["# OddBench and OvRBench with duplicated test normals removed", "",
           "Bench seed 0. Removal after the 20,000-row cap (REGLEAN_NPZ_DEDUP=1). kNN and DTE-NP: both protocols on CPU. "
           "Other methods: stored original rows. File-level paired bootstrap, 10,000 resamples.", ""]
    vs = []
    for b in ("oddbench", "ovrbench"):
        s, v = bench_section(b, F)
        out += s
        vs.append(v)
    verdict = "PENDING (GPU methods not finished)" if None in vs else ("KEEP" if all(vs) else "CHANGE")
    out += [f"**Leads on both benchmarks: {verdict}**"]
    p = ROOT / "paper" / "analysis" / "reports" / "copies_odd_ovr.md"
    p.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

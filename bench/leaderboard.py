"""Leaderboard from per-(file, seed) csvs, no GPU. Reads results/<bench>/<method>.csv (and --extra folders laid out the same
way, e.g. runs/bench from bench/run.py).

Units: a file's AUROC is the mean over its seeds. ADBench 57 = datasets (CV / NLP class files averaged), OddBench 690 and
OvRBench 755 = files. The 1,502 set = ADBench 57 + OddBench 690 + OvRBench 755, ranked within each dataset over the
ranking methods (metric definitions as OutFormer App. E.4):
  mean rank   AUROC rounded to 3 decimals, ties share the best rank (min), 1 = best; +- sd over datasets
  Winrate     share of pairwise comparisons won against the other methods (tie = 0.5), AUROC rounded to 3 decimals
  rAUC        (AUROC - worst) / (best - worst) within the dataset, mean over datasets where the methods differ
  C_delta     100 (1 - E*/E), E = 1 - AUROC, E* = the best E on that dataset (0 when E = E* = 0); lower is better
  All four use AUROC rounded to 3 decimals; the per-benchmark AUROC columns are the raw means.
Paired comparison: mean of the per-dataset difference with a 95% bootstrap interval (5,000 resamples) and wins.

    python -m bench.leaderboard                              # tables to stdout
    python -m bench.leaderboard --write                      # also results/LEADERBOARD.md
    python -m bench.leaderboard --compare reglean,reglean-encoder  # paired differences per benchmark
    python -m bench.leaderboard --extra runs/bench --compare my_run,reglean-encoder
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reglean.paths import RESULTS

RANKED = ("reglean", "reglean-encoder", "knn", "lof", "iforest", "fomo0d", "outformer")
NAMES = {"reglean": "ReGlean", "reglean-encoder": "ReGlean encoder", "knn": "kNN", "lof": "LOF",
         "iforest": "IForest", "fomo0d": "FoMo-0D", "outformer": "OutFormer"}
PARAMS = {"reglean-encoder": 533_460, "reglean": 533_538, "knn": 0, "lof": 0, "iforest": 0, "fomo0d": 4_886_786, "outformer": 45_190_658}
BENCHES = ("adbench", "oddbench", "ovrbench")


def load(dirs):
    """-> {bench: {method: per-run DataFrame}}; a later folder overrides an earlier one for the same method."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*/*.csv")):
            out.setdefault(f.parent.name, {})[f.stem] = pd.read_csv(f)
    return out


def units(raw, bench, subset=None):
    """per-run rows -> Series of AUROC per evaluation unit (ADBench: dataset, else file)."""
    d = raw if subset is None else raw[raw.subset == subset]
    f = d.groupby("file").agg(auroc=("auroc", "mean"), dataset=("dataset", "first"))
    return f.groupby("dataset").auroc.mean() if bench == "adbench" else f.auroc


def table(R, bench, methods, subset=None):
    return pd.DataFrame({m: units(R[bench][m], bench, subset) for m in methods if m in R.get(bench, {})})


def boot(d, n=5000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(0)
    b = d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    return d.mean(), *np.percentile(b, [2.5, 97.5]), int((d > 0).sum()), len(d)


def fmt_boot(t):
    m, lo, hi, w, n = t
    s = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}], {w}/{n}"
    return f"**{s}**" if lo > 0 or hi < 0 else s


def multi(A):
    """A: datasets x methods AUROC -> mean rank, sd, Winrate, rAUC, C_delta per method."""
    X = A.round(3)
    rank = X.rank(axis=1, ascending=False, method="min")
    win = {m: np.mean([((X[m] > X[o]) + 0.5 * (X[m] == X[o])).mean() for o in X if o != m]) for m in X}
    lo, hi = X.min(axis=1), X.max(axis=1)
    rauc = X.sub(lo, axis=0).div((hi - lo).replace(0, np.nan), axis=0).mean()        # all-tie datasets left out
    E = 1 - X
    ratio = E.rdiv(E.min(axis=1), axis=0).mask((E == 0), 1.0)                         # E* / E; E = 0 only when E* = 0
    cd = (100 * (1 - ratio)).mean()
    return pd.DataFrame({"rank": rank.mean(), "sd": rank.std(ddof=0), "win": pd.Series(win), "rauc": rauc, "cd": cd})


def md_row(cells):
    return "| " + " | ".join(cells) + " |"


def bold_best(col, higher=True, digits=3):
    """column -> strings, best bold, second underlined."""
    v = col.round(digits)
    order = sorted(v.dropna().unique(), reverse=higher)
    out = {}
    for k, x in v.items():
        s = "—" if pd.isna(x) else f"{x:.{digits}f}"
        if order and x == order[0]:
            s = f"**{s}**"
        elif len(order) > 1 and x == order[1]:
            s = f"<u>{s}</u>"
        out[k] = s
    return out


def headline(R, ranked):
    T = {b: table(R, b, ranked) for b in BENCHES}
    A = pd.concat([T[b].dropna() for b in BENCHES])
    n = {b: len(T[b].dropna()) for b in BENCHES}
    M = multi(A).sort_values("rank")
    mean = pd.DataFrame({b: T[b].dropna().mean() for b in BENCHES})
    cols = {"rank": bold_best(M["rank"], False, 2), "win": bold_best(M.win), "rauc": bold_best(M.rauc),
            "cd": bold_best(M.cd, False, 1), **{b: bold_best(mean[b]) for b in BENCHES}}
    lines = [f"1,502 datasets = ADBench {n['adbench']} + OddBench {n['oddbench']} + OvRBench {n['ovrbench']} "
             f"(total {len(A)}), {len(ranked)} methods. Sorted by mean rank. Best **bold**, second <u>underlined</u>.", "",
             md_row(["Method", "Params", "Mean rank ↓", "Winrate ↑", "rAUC ↑", "C∆ ↓", "ADBench 57", "OddBench 690", "OvRBench 755"]),
             md_row(["---"] + ["---:"] * 8)]
    for m in M.index:
        lines.append(md_row([NAMES.get(m, m), f"{PARAMS.get(m, float('nan')):,}", f"{cols['rank'][m]} ±{M.sd[m]:.2f}",
                             cols["win"][m], cols["rauc"][m], cols["cd"][m], *(cols[b][m] for b in BENCHES)]))
    return "\n".join(lines)


def per_bench(R, methods):
    cols = {"ADBench 57": table(R, "adbench", methods), "OddBench 100 (subset)": table(R, "oddbench", methods, "holdout100"),
            "OddBench 590 (rest)": table(R, "oddbench", methods, "rest590"), "OddBench 690": table(R, "oddbench", methods),
            "OvRBench 755": table(R, "ovrbench", methods)}
    mean = pd.DataFrame({k: v.mean() for k, v in cols.items()}).reindex(methods)
    full = {k: v.notna().sum() for k, v in cols.items()}
    lines = [md_row(["Method", *mean.columns]), md_row(["---"] + ["---:"] * len(mean.columns))]
    fmt = {c: bold_best(mean[c]) for c in mean.columns}
    for m in mean.index:
        cells = []
        for c in mean.columns:
            s = fmt[c][m]
            n_have, n_all = full[c].get(m, 0), len(cols[c])
            cells.append(s if n_have == n_all or s == "—" else f"{s} ({n_have}/{n_all})")
        lines.append(md_row([NAMES.get(m, m), *cells]))
    return "\n".join(lines)


def compare(R, a, b):
    rows = [md_row([f"{NAMES.get(a, a)} − {NAMES.get(b, b)}", "mean [95% bootstrap], wins/n"]), md_row(["---", "---"])]
    for label, bench, sub in (("ADBench 57", "adbench", None), ("OddBench 100", "oddbench", "holdout100"),
                              ("OddBench 590", "oddbench", "rest590"), ("OddBench 690", "oddbench", None), ("OvRBench 755", "ovrbench", None)):
        T = table(R, bench, [a, b], sub).dropna()
        if a in T and b in T and len(T):
            rows.append(md_row([f"{label} (n={len(T)})", fmt_boot(boot(T[a] - T[b]))]))
    return "\n".join(rows)


def synbench(R):
    T = table(R, "synbench", list(R.get("synbench", {}))).dropna()
    if T.empty:
        return ""
    M = multi(T).sort_values("rank")
    lines = [f"SynBench {len(T)} (same distribution as OutFormer's training prior; not part of the 1,502 table).", "",
             md_row(["Method", "Mean rank ↓", "Mean AUROC ↑"]), md_row(["---", "---:", "---:"])]
    for m in M.index:
        lines.append(md_row([NAMES.get(m, m), f"{M['rank'][m]:.2f}", f"{T[m].mean():.3f}"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", nargs="*", default=[], help="more result folders (<bench>/<method>.csv)")
    ap.add_argument("--ranked", default=",".join(RANKED), help="methods of the 1,502 ranking")
    ap.add_argument("--compare", default="", help="A,B: paired differences A - B per benchmark")
    ap.add_argument("--write", action="store_true", help="write results/LEADERBOARD.md")
    a = ap.parse_args()
    R = load([RESULTS, *a.extra])
    if a.compare:
        print(compare(R, *a.compare.split(",")))
        return
    ranked = a.ranked.split(",")
    allm = list(dict.fromkeys([*ranked, *sorted({m for b in BENCHES for m in R.get(b, {})})]))
    doc = ["# Leaderboard", "", "Generated by `python -m bench.leaderboard --write` from `results/<bench>/<method>.csv`.", "",
           "## 1,502 public datasets", "", headline(R, ranked), "",
           "## Mean AUROC per benchmark (all methods with results)", "", per_bench(R, allm), "",
           "## Paired differences", "", compare(R, "reglean", "reglean-encoder"), "", compare(R, "reglean", "outformer"), "", compare(R, "reglean-encoder", "outformer"), "",
           compare(R, "reglean-encoder", "knn"), "", "## SynBench (separate)", "", synbench(R), ""]
    text = "\n".join(doc)
    print(text)
    if a.write:
        (RESULTS / "LEADERBOARD.md").write_text(text)


if __name__ == "__main__":
    main()

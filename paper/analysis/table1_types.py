"""Table 1: detection of global / local / neither outliers under both typings, from the stored AUROC of each type (LOF typing:
runs/exp/fr3b; KDE typing: runs/exp/types_kde; written by typed_auroc.py; bench seed 0). No new scoring.

LOF typing, neither = subtypes marginal..unprobed. Its AUROC per file = outlier-count-weighted mean of the subtype AUROCs (same
test normals, so this equals the AUROC of the pooled neither outliers), over the subtypes scored (>= 5 outliers in the file);
the outliers of skipped subtypes are counted and reported. Files -> units: ADBench files averaged per dataset.
Differences: unit bootstrap 95% (10,000), on units where all nine methods have the type.

    PYTHONPATH=. python paper/analysis/table1_types.py    -> paper/analysis/reports/table1_types.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typed_auroc import ROOT, RUNS, TYPING, load_codes      # noqa: E402

M = {"reglean": "ReGlean", "reglean-encoder": "Encoder", "knn": "kNN", "lof": "LOF", "dte-np": "DTE-NP", "kde": "KDE",
     "tactic": "TACTIC", "outformer": "OutFormer", "fomo0d": "FoMo-0D"}
BASE = tuple(v for v in M.values() if v not in ("ReGlean", "Encoder"))
TYPES = ("global", "local", "neither")


def boot(x, n=10000, seed=0):
    m = np.random.default_rng(seed).choice(x, (n, len(x)), replace=True).mean(1)
    return f"{x.mean():+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]"


def table(typing):
    folder, names = TYPING[typing]
    d = pd.concat([pd.read_csv(p) for p in sorted((RUNS / "exp" / folder).glob("score_*.csv"))]).drop_duplicates(["bench", "file", "method", "sub"])
    d = d[d.method.isin(M)]
    C = load_codes(typing)
    tot = np.sum([np.bincount(c, minlength=len(names)) for c in C.values()], 0)
    share = {"all": 1.0, "global": tot[0] / tot.sum(), "local": tot[1] / tot.sum(), "neither": tot[2:].sum() / tot.sum()}
    note = ""
    if len(names) > 3:                                      # LOF typing: pool the subtypes of neither
        nb = d[d["sub"].isin(names[2:])].assign(w=lambda t: t.n * t.auroc)
        nb = nb.groupby(["bench", "file", "unit", "method"]).agg(w=("w", "sum"), n=("n", "sum")).reset_index()
        nb = nb[nb.n >= 5].assign(sub="neither", auroc=lambda t: t.w / t.n).drop(columns="w")
        skipped = 1 - nb[nb.method == "reglean"].n.sum() / tot[2:].sum()
        note = f" {100 * skipped:.1f}% of the neither outliers are in subtypes with < 5 outliers in their file and are left out of the neither AUROC."
        d = pd.concat([d[d["sub"].isin(("all", "global", "local"))], nb])
    u = d.groupby(["unit", "method", "sub"]).auroc.mean().unstack("method").rename(columns=M)[list(M.values())]
    out = ["", f"## {typing.upper()} typing", "", f"Types and scores: `runs/exp/{folder}`.{note}", "",
           "| Type | share | units | " + " | ".join(M.values()) + " | head gain (ReGlean − Encoder) | best baseline − ReGlean |",
           "|---|---:|---:|" + "---:|" * len(M) + "---|---|"]
    vs = {r: ["", f"| Type | " + " | ".join(f"{b} − {r}" for b in M.values() if b != r) + " |", "|---|" + "---|" * (len(M) - 1)] for r in ("ReGlean", "LOF")}
    for t in ("all", *TYPES):
        x = u.xs(t, level="sub").dropna()
        best = max(BASE, key=lambda b: x[b].mean())
        out.append(f"| {t} | {100 * share[t]:.1f}% | {len(x)} | " + " | ".join(f"{x[m].mean():.3f}" for m in M.values())
                   + f" | {boot((x.ReGlean - x.Encoder).values)} | {best} {boot((x[best] - x.ReGlean).values)} |")
        for r in vs:
            vs[r].append(f"| {t} | " + " | ".join(boot((x[b] - x[r]).values) for b in M.values() if b != r) + " |")
    return out + vs["ReGlean"] + vs["LOF"]


def overlap():
    k, l, x = load_codes("kde"), load_codes("lof"), np.zeros((3, 3), int)
    for f in k:
        np.add.at(x, (k[f], np.minimum(l[f], 2)), 1)
    return ["", "## KDE type (rows) against LOF type, outliers pooled over files", "", "| KDE type | n | LOF global | LOF local | LOF neither |", "|---|---:|---:|---:|---:|",
            *(f"| {TYPES[i]} | {x[i].sum()} | " + " | ".join(f"{v / x[i].sum():.1%}" for v in x[i]) + " |" for i in range(3))]


def main():
    out = ["# Table 1: detection by outlier type, bench seed 0", "",
           "From the stored per-type scores, no new scoring. AUROC of a type = outliers of that type against all test normals of the file "
           "(files with >= 5 such outliers), averaged per unit (ADBench files per dataset); only units where all nine methods have the "
           "type. Share = pooled share of all test outliers of the three public benchmarks. Intervals: unit bootstrap 95% (10,000).",
           *table("lof"), *table("kde"), *overlap()]
    (ROOT / "paper" / "analysis" / "reports" / "table1_types.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

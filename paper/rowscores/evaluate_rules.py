"""Score every fusion rule on the stored rows (no data, no GPU): AUROC, AUPRC and precision in the top 1% and 5% for each dataset.

    PYTHONPATH=. python paper/rowscores/evaluate_rules.py      -> runs/rowscores/rules.csv.gz, runs/rowscores/pairs.csv

scope: all rows; dedup = without the test normals that are identical to a training row; global / local / neither = the outliers of
that type (at least five) against all normals. Rules that end in "| reference C" score the test rows against the reference rows of
the calibration instead of all training rows."""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from rules import STORE, all_rules, coefficients, datasets, precision_at

AB, FITTED = coefficients()
TYPED = ("encoder", "learned term", "ReGlean", "three, max", "three, sum")


def reordered(y, s, r, cap=2000):
    """shares of (outlier, normal) pairs: misordered by s and corrected by r, spoiled by r, misordered by s"""
    s0, s1, r0, r1 = s[y == 0], s[y == 1], r[y == 0], r[y == 1]
    if len(s0) * len(s1) > cap ** 2:
        g = np.random.default_rng(0); i = g.choice(len(s0), min(len(s0), cap), replace=False); j = g.choice(len(s1), min(len(s1), cap), replace=False)
        s0, r0, s1, r1 = s0[i], r0[i], s1[j], r1[j]
    a, b = s1[:, None] > s0, r1[:, None] > r0
    return (~a & b).mean(), (a & ~b).mean(), (~a).mean()


def one(job):
    b, unit, name, d = job; y = d["y"]; rows = []
    R = all_rules(d, AB, FITTED)
    if not R:
        return [], None
    add = lambda rule, scope, m, v, short: rows.append((b, unit, name, rule, scope, roc_auc_score(y[m], v[m]), average_precision_score(y[m], v[m]),
                                                        *((precision_at(y, v), precision_at(y, v, .05)) if short else (np.nan, np.nan))))
    every = np.ones(len(y), bool); kept = ~(d["dup"] & (y == 0))
    for rule, v in R.items():
        add(rule, "all", every, v, True)
        if not kept.all() and len(set(y[kept])) == 2:
            add(rule, "dedup", kept, v, False)
        for t, scope in enumerate(("global", "local", "neither"), 1):
            if rule in TYPED and (d["type"] == t).sum() >= 5:
                add(rule, scope, (y == 0) | (d["type"] == t), v, False)
    for rule, v in all_rules(d, AB, FITTED, ref="c").items():
        if rule in ("ReGlean", "three, max", "three, sum"):
            add(rule + " | reference C", "all", every, v, False)
    return rows, (b, unit, name, *reordered(y, R["encoder"], R["ReGlean"]))


if __name__ == "__main__":
    with Pool() as p:
        out = list(p.imap(one, datasets(), 8))
    pd.DataFrame([r for rows, _ in out for r in rows], columns=["bench", "unit", "file", "rule", "scope", "auroc", "auprc", "p1", "p5"]).to_csv(
        STORE / "rules.csv.gz", index=False, float_format="%.8f", compression={"method": "gzip", "mtime": 0})
    pd.DataFrame([q for _, q in out if q], columns=["bench", "unit", "file", "corrected", "spoiled", "encoder_wrong"]).to_csv(STORE / "pairs.csv", index=False)
    print(sum(q is not None for _, q in out), "datasets")

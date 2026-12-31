"""Section 5.5: the stage-2 head refitted to each strong detector (bench <m>+h10f-rf) against the final head
attached as is (<m>+h10f) and against ReGlean. Units as in Table 2 (ADBench: datasets, OddBench and OvRBench: files,
'All' = the 1,502 units pooled), bench seeds 0-2, complete files only. (a) refit - fixed, (b) ReGlean - refit: mean
[95% bootstrap], one-sided sign-flip permutation p for (b) > 0, Holm over the detectors present.

    PYTHONPATH=. python paper/analysis/refitted_head.py   -> paper/analysis/reports/refitted_head.md
"""
from pathlib import Path

import numpy as np
import pandas as pd

from bench.leaderboard import boot
from paper.analysis.head_on_detectors import PUB, paired

ROOT = Path(__file__).resolve().parents[2]
DET = [("kNN", "knn"), ("DTE-NP", "dte-np"), ("TACTIC", "tactic"), ("OutFormer", "outformer")]
rng = np.random.default_rng(0)


def pooled(ma, mp):
    js = [paired(b, ma, mp) for b in PUB]
    return None if any(j is None for j in js) else (pd.concat(js), js)


def p_one(x, B=20000):                               # one-sided sign-flip permutation p for mean(x) > 0
    s = x.sum()
    return (1 + ((rng.choice([-1, 1], size=(B, len(x))) * x).sum(1) >= s).sum()) / (B + 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj


f = lambda d: (lambda m, lo, hi, *_: f"{'**' if lo > 0 or hi < 0 else ''}{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{'**' if lo > 0 or hi < 0 else ''}")(*boot(d))


def main():
    rows, ps = [], []
    for name, m in DET:
        a, b = pooled(f"{m}+h10f", f"{m}+h10f-rf"), pooled(f"{m}+h10f-rf", "reglean")
        if a is None or b is None:
            continue
        (ja, _), (jb, per) = a, b
        d = (jb.plus - jb.alone).values
        ps.append(p_one(d))
        rows.append([name, len(jb), f"{ja.alone.mean():.3f} / {ja.plus.mean():.3f}", f(ja.plus - ja.alone), f(d)]
                    + [f(j.plus - j.alone) for j in per])
    adj = holm(ps)
    out = ["# The stage-2 head refitted to each detector", "", __doc__.split("\n\n")[0], "",
           "| Detector | units | + fixed head / + refitted head | (a) refit − fixed | (b) ReGlean − refit | Holm p (b) | (b) ADBench | (b) OddBench | (b) OvRBench |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r, p in zip(rows, adj):
        out.append("| " + " | ".join(map(str, r[:5] + [f"{p:.4f}"] + r[5:])) + " |")
    (ROOT / "paper/analysis/reports/refitted_head.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

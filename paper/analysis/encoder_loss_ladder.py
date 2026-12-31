"""Which part of the shared loss lowers our encoder (Appendix D.5)? The encoder alone after continuing it on its own loss (m5_alone), + class
balance (m5l_bal), the calibrated term alone (m5c_gonly) and the shared loss with the head (m5_joint). Per file: AUROC averaged over bench
seeds 0-2, then over training seeds 0-2; step = difference of adjacent arms, paired bootstrap 95% over files. A step counts when its upper
bound is below 0 on at least two of the three public benchmarks.

    PYTHONPATH=. python paper/analysis/encoder_loss_ladder.py   -> paper/analysis/reports/encoder_loss_ladder.md
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ARMS = ("m5_alone", "m5l_bal", "m5c_gonly", "m5_joint")
STEPS = (("(c) +balanced", "m5l_bal", "m5_alone"), ("(b) +calibrated z", "m5c_gonly", "m5l_bal"), ("(a) +shared with head", "m5_joint", "m5c_gonly"))
BENCHES = ("adbench", "oddbench", "ovrbench", "densbench")


def arm(b, a):
    xs = []
    for k in (0, 1, 2):
        p = ROOT / "runs" / "bench" / b / f"m5e_{a}_s{k}.csv"
        if p.exists():
            x = pd.read_csv(p).drop_duplicates(["file", "seed"])
            x = x[x.seed.isin([0, 1, 2])]
            g = x.groupby("file")
            xs.append(g.auroc.mean()[g.seed.nunique() == 3].rename(k))
    return pd.concat(xs, axis=1).dropna() if xs else None


def main():
    from bench.leaderboard import boot
    out = ["# Loss ladder of our encoder, training seeds 0-2", "", __doc__.split("\n\n")[0], "",
           "| bench | files (seeds) | AUROC " + " / ".join(ARMS) + " | " + " | ".join(s[0] for s in STEPS) + " |", "|---|---|---|---|---|---|"]
    sign = {s[0]: [] for s in STEPS}
    for b in BENCHES:
        A = {a: arm(b, a) for a in ARMS}
        seeds = sorted(set.intersection(*(set(A[a].columns) for a in ARMS)))
        M = pd.concat({a: A[a][seeds].mean(1) for a in ARMS}, axis=1).dropna()
        cells = []
        for lab, hi_, lo_ in STEPS:
            m, lo, hi = boot((M[hi_] - M[lo_]).values)[:3]
            cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            if b != "densbench":
                sign[lab].append(-1 if hi < 0 else (1 if lo > 0 else 0))
        out.append(f"| {b} | {len(M)} ({','.join(map(str, seeds))}) | " + " / ".join(f"{M[a].mean():.3f}" for a in ARMS) + " | " + " | ".join(cells) + " |")
    out += ["", "Judgement (public 3; DensBench shown only):", ""]
    for lab, s in sign.items():
        v = "drop" if s.count(-1) >= 2 else ("rise" if s.count(1) >= 2 else "no effect")
        out.append(f"- {lab}: {v} ({s})")
    (ROOT / "paper" / "analysis" / "reports" / "encoder_loss_ladder.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

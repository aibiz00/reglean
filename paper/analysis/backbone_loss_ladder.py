"""Which part of the shared loss lowers a retrained backbone (Section 5.3, Appendix D.5)? The backbone alone (head off) after continuing it on
its own loss (iv_wo), + class balance (iv_wl), the calibrated term alone (iv_wg) and the shared loss with the head (iv_ws); bo = OutFormer-L4,
bb = FoMo-0D. Per file: AUROC averaged over training seeds 0-2 (bench seed 0); step = difference of adjacent arms, paired bootstrap 95% over
files. A step counts when its interval excludes 0 with the same sign on at least two of the three public benchmarks.

    PYTHONPATH=. python paper/analysis/backbone_loss_ladder.py bo|bb   -> paper/analysis/reports/backbone_loss_ladder_<bo|bb>.md
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ARMS = ("iv_wo", "iv_wl", "iv_wg", "iv_ws")
STEPS = (("(c) +balanced", "iv_wl", "iv_wo"), ("(b) +calibrated z", "iv_wg", "iv_wl"), ("(a) +shared with head", "iv_ws", "iv_wg"))
BENCHES = ("adbench", "oddbench", "ovrbench")


def arm(bb, b, a, seeds):
    xs = []
    for k in seeds:
        p = ROOT / "runs" / "bench" / b / f"{bb}_{a}{'' if k == 0 else f'_s{k}'}.csv"
        if p.exists():
            x = pd.read_csv(p)
            xs.append(x[x.seed == 0].groupby("file").auroc.mean().rename(k))
    return pd.concat(xs, axis=1) if xs else None


def main(bb):
    from bench.leaderboard import boot
    seeds = (0, 1, 2)
    out = [f"# Loss ladder of the retrained backbone {bb}, training seeds 0-2", "", __doc__.split("\n\n")[0], ""]
    hdr = "| bench | files | AUROC " + " / ".join(ARMS) + " | " + " | ".join(s for s, _, _ in STEPS) + " |"
    out += [hdr, "|---|---|---|" + "---|" * len(STEPS)]
    sign = {s: [] for s, _, _ in STEPS}
    for b in BENCHES:
        A = {a: arm(bb, b, a, seeds) for a in ARMS}
        common = set.intersection(*(set(v.columns) for v in A.values()))     # seeds present for every arm
        M = pd.concat({a: v[sorted(common)].mean(1) for a, v in A.items()}, axis=1).dropna()
        row = f"| {b} | {len(M)} (seeds {','.join(map(str, sorted(common)))}) | " + " / ".join(f"{M[a].mean():.3f}" for a in ARMS) + " |"
        for s, x, y in STEPS:
            m, lo, hi = boot((M[x] - M[y]).values)[:3]
            sign[s].append(1 if lo > 0 else -1 if hi < 0 else 0)
            row += f" {m:+.3f} [{lo:+.3f}, {hi:+.3f}] |"
        out.append(row)
    out += ["", "Judgement (>= 2 of 3 benches, same sign, interval excludes 0):", ""]
    for s, _, _ in STEPS:
        v = sign[s]
        verdict = "drop" if v.count(-1) >= 2 else "gain" if v.count(1) >= 2 else "no effect"
        out.append(f"- {s}: {verdict} ({v})")
    (ROOT / "paper" / "analysis" / "reports" / f"backbone_loss_ladder_{bb}.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])

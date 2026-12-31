"""What each arm of the joint-training controls trains, and what reaches the encoder (Appendix D.5). Encoder alone: AUROC of each file averaged
over bench seeds 0-2, difference to the encoder's own class-balanced loss (m5l_bal_s0), paired bootstrap 95% over files. Final model: mean
AUROC of the full pipeline, bench seeds 0-2. Missing results print as "pending".

    PYTHONPATH=. python paper/analysis/encoder_controls_table.py   -> paper/analysis/reports/encoder_controls_table.md
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PUB = ("adbench", "oddbench", "ovrbench")
N = {"adbench": 121, "oddbench": 690, "ovrbench": 755, "densbench": 352}
ALL = PUB + ("densbench",)
Y, X = "✓", "✗"
# label, backbone csv (m5e_*), final csv (joint-*), trained: backbone/global/local, objective into backbone: centering/division/head gradient
ROWS = [
    ("Own loss", "m5_alone_s0", None, (Y, X, X), (X, X, X)),
    ("Own loss + class balance (reference)", "m5l_bal_s0", None, (Y, X, X), (X, X, X)),
    ("+ calibrated global term (diagnostic)", "m5c_gonly_s0", None, (Y, Y, X), (Y, Y, Y)),
    ("  − scale division (diagnostic)", "m5m_noscale_s0", None, (Y, Y, X), (Y, X, Y)),
    ("  − median centering, division kept (diagnostic)", "m5m_centeronly_s0", None, (Y, Y, X), (X, Y, Y)),
    ("  − median centering and division (diagnostic)", "m5m_nocenter_s0", None, (Y, Y, X), (X, X, Y)),
    ("Joint, full head (J)", "m5_joint_s0", "joint-m5joint-s0", (Y, Y, Y), (Y, Y, Y)),
    ("Joint, head gradient stopped (S)", "m5m_split_s0", "joint-m5msplit-s0", (Y, Y, Y), (X, X, X)),
    ("Joint, no median centering or division (N)", "m5x_nocenter_s0", "joint-m5xnocenter-s0", (Y, Y, Y), (X, X, Y)),
    ("Staged, backbone frozen (F)", None, "joint-m5mfrozen-s0", (X, Y, Y), ("—", "—", "—")),
]


def per_file(m, b):
    p = ROOT / "runs" / "bench" / b / f"{m}.csv"
    p = p if p.exists() else ROOT / "results" / b / p.name                  # reglean / reglean-encoder: released in results/
    if not p.exists():
        return None
    x = pd.read_csv(p).drop_duplicates(["file", "seed"])
    x = x[x.seed.isin([0, 1, 2])]
    g = x.groupby("file")
    s = g.auroc.mean()[g.seed.nunique() == 3]
    return s if len(s) >= 0.95 * N[b] else None


def main():
    from bench.leaderboard import boot
    ref = {b: per_file("m5e_m5l_bal_s0", b) for b in PUB}
    out = ["# What each arm trains and what reaches the backbone (appendix)", "", __doc__.split("\n\n")[0], "",
           "| arm | backbone trained | global term trained | local term trained | centering¹ | division¹ | head gradient reaches backbone | "
           "backbone alone Δ ADBench | Δ OddBench | Δ OvRBench | final ADBench | final OddBench | final OvRBench |",
           "|---|:-:|:-:|:-:|:-:|:-:|:-:|---|---|---|---|---|---|"]
    for lab, e, f, tr, ob in ROWS:
        cells = []
        for b in PUB:
            if e is None:
                cells.append("—")
                continue
            a = per_file(f"m5e_{e}", b)
            if a is None or ref[b] is None:
                cells.append("pending")
            elif e == "m5l_bal_s0":
                cells.append(f"0 ({a.mean():.3f})")
            else:
                m, lo, hi = boot((a - ref[b]).dropna().values)[:3]
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for b in PUB:
            if f is None:
                cells.append("—")
                continue
            a = per_file(f, b)
            cells.append("pending" if a is None else f"{a.mean():.3f}")
        out.append(f"| {lab} | " + " | ".join(tr + ob) + " | " + " | ".join(cells) + " |")
    r = [per_file("reglean", b) for b in PUB]
    out.append("| ReGlean (final, 100% stage-2 tables) | ✗ | ✓ | ✓ | — | — | — | — | — | — | " + " | ".join("pending" if a is None else f"{a.mean():.3f}" for a in r) + " |")
    out += ["", "¹ in the loss whose gradient reaches the backbone. S: the head's own loss uses both, on detached backbone scores."]
    (ROOT / "paper" / "analysis" / "reports" / "encoder_controls_table.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def paper():
    """Compact appendix table: means only, bold = paired bootstrap 95% excludes 0; four benches incl. DensBench."""
    from bench.leaderboard import boot
    ref = {b: per_file("m5e_m5l_bal_s0", b) for b in ALL}
    out = ["| arm | trains | centering¹ | division¹ | gradient reaches backbone | Δ AD | Δ Odd | Δ OvR | Δ Dens | AD | Odd | OvR | Dens |",
           "|---|---|:-:|:-:|:-:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for lab, e, f, tr, ob in ROWS:
        if lab == "Own loss":
            continue
        cells = []
        for b in ALL:
            a = None if e is None else per_file(f"m5e_{e}", b)
            if e is None or a is None or ref[b] is None:
                cells.append("–")
            elif e == "m5l_bal_s0":
                cells.append("0")
            else:
                m, lo, hi = boot((a - ref[b]).dropna().values)[:3]
                s = (f"{m:+.4f}" if abs(m) < 0.0005 else f"{m:+.3f}").replace("-", "−")
                cells.append(f"**{s}**" if lo > 0 or hi < 0 else s)
        for b in ALL:
            a = None if f is None else per_file(f, b)
            cells.append("–" if a is None else f"{a.mean():.3f}")
        trains = "+".join(n for n, y in zip(("backbone", "global", "local"), tr) if y == Y)
        out.append(f"| {lab.strip()} | {trains} | " + " | ".join(ob) + " | " + " | ".join(cells) + " |")
    (ROOT / "paper" / "analysis" / "reports" / "encoder_controls_table_short.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    paper() if sys.argv[1:] == ["paper"] else main()

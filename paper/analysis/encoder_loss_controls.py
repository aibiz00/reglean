"""Controls on our encoder that start from one checkpoint (Table 3b, Appendix D.5). F: encoder frozen; J: shared loss on the calibrated
combination; S: encoder on its own loss, head on detached scores; N: shared loss without centering and scaling. Per file: AUROC averaged over
bench seeds 0-2 (files present in both arms), paired bootstrap 95% over files. A comparison is printed only when both arms have all three
public benchmarks; DensBench is shown, not used in a criterion.

    PYTHONPATH=. python paper/analysis/encoder_loss_controls.py   -> paper/analysis/reports/encoder_loss_controls.md
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PUB = ("adbench", "oddbench", "ovrbench")
N_FILES = {"adbench": 121, "oddbench": 690, "ovrbench": 755}
E = lambda r: f"m5e_{r}"                       # encoder-alone csv name
# (name, arm a, arm b, rule) ; rule(lo, hi) -> bool per bench ; verdict needs >= 2 of 3 public benches
RULES = [
    ("(b) noscale − +balanced ≥ −0.01", E("m5m_noscale_s0"), E("m5l_bal_s0"), lambda lo, hi: lo >= -0.01),
    ("(b) noscale − +calibrated z > 0", E("m5m_noscale_s0"), E("m5c_gonly_s0"), lambda lo, hi: lo > 0),
    ("(c) split − +balanced ≥ −0.005", E("m5m_split_s0"), E("m5l_bal_s0"), lambda lo, hi: lo >= -0.005),
    ("B nocenter − +balanced ≥ −0.01", E("m5m_nocenter_s0"), E("m5l_bal_s0"), lambda lo, hi: lo >= -0.01),
    ("B nocenter − noscale > 0", E("m5m_nocenter_s0"), E("m5m_noscale_s0"), lambda lo, hi: lo > 0),
    ("F − S > 0 (staged higher)", "joint-m5mfrozen-s0", "joint-m5msplit-s0", lambda lo, hi: lo > 0),
    ("F − S < 0 (split higher)", "joint-m5mfrozen-s0", "joint-m5msplit-s0", lambda lo, hi: hi < 0),
    ("F − J (extra)", "joint-m5mfrozen-s0", "joint-m5joint-s0", None),
    ("S − J (extra)", "joint-m5msplit-s0", "joint-m5joint-s0", None),
    ("F − ReGlean (extra)", "joint-m5mfrozen-s0", "reglean", None),
    ("F − N > 0 (staged higher)", "joint-m5mfrozen-s0", "joint-m5xnocenter-s0", lambda lo, hi: lo > 0),
    ("F − N < 0 (N higher)", "joint-m5mfrozen-s0", "joint-m5xnocenter-s0", lambda lo, hi: hi < 0),
    ("N − J (extra)", "joint-m5xnocenter-s0", "joint-m5joint-s0", None),
    ("N − S (extra)", "joint-m5xnocenter-s0", "joint-m5msplit-s0", None),
    ("N backbone − +balanced ≥ −0.01 (no loss)", E("m5x_nocenter_s0"), E("m5l_bal_s0"), lambda lo, hi: lo >= -0.01),
    ("N backbone − +balanced < −0.01 (lower)", E("m5x_nocenter_s0"), E("m5l_bal_s0"), lambda lo, hi: hi < -0.01),
    ("N backbone − J backbone (extra)", E("m5x_nocenter_s0"), E("m5_joint_s0"), None),
    ("centering-only − +balanced ≥ −0.01 (centering alone)", E("m5m_centeronly_s0"), E("m5l_bal_s0"), lambda lo, hi: lo >= -0.01),
    ("centering-only − +balanced < −0.01 (not alone)", E("m5m_centeronly_s0"), E("m5l_bal_s0"), lambda lo, hi: hi < -0.01),
    ("centering-only − +calibrated z (extra)", E("m5m_centeronly_s0"), E("m5c_gonly_s0"), None),
    ("seeds 0-2: F − S > 0 (staged higher)", "joint-m5mfrozen-s{k}", "joint-m5msplit-s{k}", lambda lo, hi: lo > 0),
    ("seeds 0-2: F − S < 0 (split higher)", "joint-m5mfrozen-s{k}", "joint-m5msplit-s{k}", lambda lo, hi: hi < 0),
    ("seeds 0-2: F − N > 0 (staged higher)", "joint-m5mfrozen-s{k}", "joint-m5xnocenter-s{k}", lambda lo, hi: lo > 0),
    ("seeds 0-2: F − N < 0 (N higher)", "joint-m5mfrozen-s{k}", "joint-m5xnocenter-s{k}", lambda lo, hi: hi < 0),
    ("seeds 0-2: S backbone − +balanced ≥ −0.005", E("m5m_split_s{k}"), E("m5l_bal_s{k}"), lambda lo, hi: lo >= -0.005),
    ("seeds 0-2: N backbone − +balanced ≥ −0.01", E("m5x_nocenter_s{k}"), E("m5l_bal_s{k}"), lambda lo, hi: lo >= -0.01),
    ("seeds 0-2: N backbone − +balanced < −0.01 (lower)", E("m5x_nocenter_s{k}"), E("m5l_bal_s{k}"), lambda lo, hi: hi < -0.01),
    ("seeds 0-2: F − J (extra; J seed 0 only)", "joint-m5mfrozen-s{k}", "joint-m5joint-s0", None),
    ("seeds 0-2: S − N (extra)", "joint-m5msplit-s{k}", "joint-m5xnocenter-s{k}", None),
]


def per_file(m, b):
    if "{k}" in m:
        s = [per_file(m.format(k=k), b) for k in (0, 1, 2)]
        return None if any(x is None for x in s) else pd.concat(s, axis=1).dropna().mean(1)
    p = ROOT / "runs" / "bench" / b / f"{m}.csv"
    p = p if p.exists() else ROOT / "results" / b / p.name                  # reglean: released in results/
    if not p.exists():
        return None
    x = pd.read_csv(p)
    x = x[x.seed.isin([0, 1, 2])]
    g = x.groupby("file")
    s = g.auroc.mean()[g.seed.nunique() == 3]          # only files with all three bench seeds
    return s if len(s) >= 0.95 * N_FILES.get(b, len(s)) or b == "densbench" else None   # incomplete bench -> not judged


def main():
    from bench.leaderboard import boot
    out = ["# Controls on our encoder from one checkpoint", "", __doc__.split("\n\n")[0], "",
           "| comparison | " + " | ".join(PUB) + " | densbench | verdict |", "|---|---|---|---|---|---|"]
    for name, a, b, rule in RULES:
        cells, ok = [], []
        for bn in (*PUB, "densbench"):
            A, B = per_file(a, bn), per_file(b, bn)
            if A is None or B is None:
                cells.append("—")
                continue
            d = (A - B).dropna()
            m, lo, hi = boot(d.values)[:3]
            cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {len(d)})")
            if bn in PUB and rule is not None:
                ok.append(rule(lo, hi))
        if rule is None:
            verdict = "(reported)"
        elif len(ok) < 3:
            verdict = "pending"
        else:
            verdict = f"{'MET' if sum(ok) >= 2 else 'not met'} ({sum(ok)}/3)"
        out.append(f"| {name} | " + " | ".join(cells) + f" | {verdict} |")
    (ROOT / "paper" / "analysis" / "reports" / "encoder_loss_controls.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

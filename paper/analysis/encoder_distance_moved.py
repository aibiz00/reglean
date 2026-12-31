"""How far does the encoder move in the arms of the shared-loss controls, and do simpler explanations account for its drop (Appendix D.5)?
No training. Encoders head off, scored as reglean-encoder (infer.score, 8 members, context 512), OddBench every 12th file,
bench seed 0.
  (i)   distance moved: ||theta - theta_0|| / ||theta_0|| from the released encoder over backbone parameters (ev_* head parameters left out);
  (ii)  member mean vs members: AUROC of the member mean and the mean of per-member AUROCs;
  (iii) per-member robust z (label-free: median / MAD of that member's test scores) before averaging -> AUROC.
        (A per-member shift alone cannot change the mean's ranking, so only the rescaling is tested.)
  (iv)  clamp proxy: share of test rows with |a*s + b| > 13.8 for the raw-logit arms, a, b = the run's learned ev_ab[0:2]
        (bench tables, not training tables).

    PYTHONPATH=. python paper/analysis/encoder_distance_moved.py run      -> runs/exp/m5r/checks.csv, params.csv
    PYTHONPATH=. python paper/analysis/encoder_distance_moved.py report   -> paper/analysis/reports/encoder_distance_moved.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "exp" / "m5r"
RUNS = ("m5l_bal_s0", "m5c_gonly_s0", "m5m_noscale_s0", "m5m_nocenter_s0", "m5m_centeronly_s0", "m5_joint_s0", "m5m_split_s0")
RAW = ("m5m_nocenter_s0",)                          # global logit not centered: clamp proxy applies
V11 = ROOT / "checkpoints" / "reglean_encoder"


def auroc(s, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def rz(s):
    m = np.median(s)
    return (s - m) / (1.4826 * np.median(np.abs(s - m)) + 1e-6)


def params():
    import torch
    sd0 = torch.load(V11 / "model.pt", map_location="cpu")
    rows = []
    for r in RUNS:
        p = ROOT / "runs" / "reglean" / r / "model.pt"
        if not p.exists():
            continue
        sd = torch.load(p, map_location="cpu")
        ks = [k for k in sd0 if k in sd and not k.startswith("ev_") and sd0[k].dtype.is_floating_point and sd0[k].shape == sd[k].shape]
        d = sum(float(((sd[k] - sd0[k]) ** 2).sum()) for k in ks) ** 0.5
        n = sum(float((sd0[k] ** 2).sum()) for k in ks) ** 0.5
        ab = sd["ev_ab"].flatten().tolist() if "ev_ab" in sd else []
        rows.append({"run": r, "rel_dist": d / n, "n_tensors": len(ks), "ev_ab": json.dumps([round(x, 4) for x in ab])})
    pd.DataFrame(rows).to_csv(OUT / "params.csv", index=False)
    return pd.DataFrame(rows)


def run():
    import torch
    import reglean.infer as inf
    from bench.datasets import BENCHES
    OUT.mkdir(parents=True, exist_ok=True)
    P = params().set_index("run")
    files, split, _, _ = BENCHES["oddbench"]
    fs = sorted(files())[::12]
    nets = {}
    for r in RUNS:
        if (ROOT / "runs" / "reglean" / r / "model.pt").exists():
            net, pmax = inf.load(ROOT / "runs" / "reglean" / r)
            net.evid = False
            nets[r] = (net, pmax)
    rows, t0 = [], time.time()
    prog = lambda i, note="": (OUT / "progress_m5r.json").write_text(json.dumps(
        {"cmd": "encoder_distance_moved.py run", "what": "encoder checks", "done": i, "total": len(fs), "note": note, "time": time.time() - t0}))
    for i, f in enumerate(fs):
        prog(i)
        Xtr, Xte, y = split(f, 0)
        Xtr, Xte, y = np.asarray(Xtr, float), np.asarray(Xte, float), np.asarray(y)
        if len(Xtr) < 40 or not 0 < y.sum() < len(y):
            continue
        for r, (net, pmax) in nets.items():
            S = inf.score(net, pmax, Xtr, Xte, np.random.default_rng(0))          # (members, n_test)
            row = {"file": f.stem, "run": r, "auc_mean": auroc(S.mean(0), y),
                   "auc_members": float(np.mean([auroc(s, y) for s in S])),
                   "auc_rz": auroc(np.mean([rz(s) for s in S], 0), y)}
            if r in RAW:
                a, b = json.loads(P.loc[r, "ev_ab"])[:2]
                row["clamp_share"] = float((np.abs(abs(a) * S + b) > 13.8).mean())
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "checks.csv", index=False)
    prog(len(fs), "done")


def report():
    from bench.leaderboard import boot
    d = pd.read_csv(OUT / "checks.csv")
    P = pd.read_csv(OUT / "params.csv")
    ci = lambda x: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*boot(x)[:3])
    out = ["# Distance moved and simpler explanations", "", __doc__.split("\n\n")[0], "",
           "## (i) distance moved from the released encoder (backbone parameters)", "", "| run | relative distance | ev_ab |", "|---|---|---|"]
    out += [f"| {r.run} | {r.rel_dist:.4f} | {r.ev_ab} |" for r in P.itertuples()]
    out += ["", "## (ii)-(iii) per file, OddBench every 12th file, bench seed 0", "",
            "| run | files | AUROC member mean | mean member AUROC | per-member robust z | rz − mean [95%] | mean − bal [95%] | rz − bal(rz) [95%] |",
            "|---|---|---|---|---|---|---|---|"]
    W = {k: d.pivot_table(index="file", columns="run", values=k) for k in ("auc_mean", "auc_members", "auc_rz")}
    for r in RUNS:
        if r not in W["auc_mean"]:
            continue
        m, mm, z = W["auc_mean"][r].dropna(), W["auc_members"][r].dropna(), W["auc_rz"][r].dropna()
        bm = (W["auc_mean"][r] - W["auc_mean"]["m5l_bal_s0"]).dropna().values
        bz = (W["auc_rz"][r] - W["auc_rz"]["m5l_bal_s0"]).dropna().values
        out.append(f"| {r} | {len(m)} | {m.mean():.3f} | {mm.mean():.3f} | {z.mean():.3f} | {ci((z - m).values)} | "
                   f"{ci(bm) if r != 'm5l_bal_s0' else '—'} | {ci(bz) if r != 'm5l_bal_s0' else '—'} |")
    if "clamp_share" in d:
        out += ["", "## (iv) clamp proxy (|a·s + b| > 13.8, test rows, all members)", ""]
        for r, g in d.dropna(subset=["clamp_share"]).groupby("run"):
            out.append(f"- {r}: mean {g.clamp_share.mean():.4f}, median {g.clamp_share.median():.4f}, max {g.clamp_share.max():.4f} ({len(g)} files)")
    (ROOT / "paper" / "analysis" / "reports" / "encoder_distance_moved.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else report()

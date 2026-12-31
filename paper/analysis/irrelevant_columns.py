"""Irrelevant columns (Section 5.6). Does ReGlean's gain over its encoder hold when irrelevant columns are
added? One change: m = round(r P) extra columns, r in {0, 0.5, 1, 2}. Each extra column copies the marginal of a real
column (source drawn with seed 1) by sampling its train values with replacement, independently for every train and test
row, so it carries no information about any row (normal or outlier). Released pipeline otherwise (training_rows.core).
Files: 100 public files (ADBench, OddBench, OvRBench of row_token_readout.files) with P <= 100, drawn with seed 0; test set
capped as in training_rows.py (seed 0: <= 1,000 outliers, <= 3,000 normals). Arms: encoder, ReGlean, local term alone.

The per-run rows of the paper's run are in runs/exp/nr/; `report` rebuilds the table from them.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python paper/analysis/irrelevant_columns.py work --worker k
    PYTHONPATH=. python paper/analysis/irrelevant_columns.py report   -> paper/analysis/reports/irrelevant_columns.md
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "exp" / "nr"
RS = (0.0, 0.5, 1.0, 2.0)


def pick():
    f = OUT / "files.json"
    if f.exists():
        return [tuple(x) for x in json.loads(f.read_text())]
    from bench.datasets import BENCHES
    from paper.analysis.row_token_readout import files
    c = []
    for b, p in files():
        if b == "densbench":
            continue
        Xtr, Xte, y = BENCHES[b][1](p, 0)
        if Xtr.shape[1] <= 100 and len(Xtr) >= 160 and y.sum() >= 5 and (y == 0).sum() >= 10:
            c.append((b, p.stem))
    c = [c[i] for i in sorted(np.random.default_rng(0).choice(len(c), min(100, len(c)), replace=False))]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(c))
    return c


def add_cols(Xtr, Xte, r):
    m = int(round(r * Xtr.shape[1]))
    if m == 0:
        return Xtr, Xte
    g = np.random.default_rng(1)
    src = g.choice(Xtr.shape[1], m)
    draw = lambda n, j: (lambda v: v[g.integers(len(v), size=n)] if len(v) else np.zeros(n))(Xtr[np.isfinite(Xtr[:, j]), j])
    return (np.c_[Xtr, np.stack([draw(len(Xtr), j) for j in src], 1)],
            np.c_[Xte, np.stack([draw(len(Xte), j) for j in src], 1)])


def work(wk):
    import reglean.infer as inf
    from bench.datasets import BENCHES
    from bench.run import HEADS
    from sklearn.metrics import roc_auc_score as au
    from paper.analysis.training_rows import core, comb, cap_test, _files
    (OUT / "claim").mkdir(parents=True, exist_ok=True)
    net, pmax = inf.load(ROOT / "checkpoints" / "reglean_encoder")
    head = dict(np.load(HEADS["reglean"] / "head.npz"))
    J = [(b, f, r) for b, f in pick() for r in RS]
    path = {(b, p.stem): p for b, p in _files()}
    for b, f, r in J:
        key = f"{b}_{f}_{r}"
        try:
            os.close(os.open(OUT / "claim" / key, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time()
        Xtr, Xte, y = BENCHES[b][1](path[(b, f)], 0)
        Xte, y = cap_test(Xte, y)
        Xtr, Xte = add_cols(Xtr, Xte, r)
        o = core(net, pmax, head, Xtr, Xte, np.random.default_rng(0))
        row = {"bench": b, "file": f, "r": r, "P": Xtr.shape[1], "enc": au(y, o["s"]), "staged": au(y, comb(o, head, "lT", "lR")),
               "local": au(y, inf._z(o["lT"], o["lR"])), "sec": time.time() - t0}
        csv = OUT / f"rows_w{wk}.csv"
        pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(key, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)


def report():
    from bench.leaderboard import boot, fmt_boot
    S = pd.concat([pd.read_csv(x) for x in sorted(OUT.glob("rows_w*.csv"))])
    S.to_csv(OUT / "report.csv", index=False)
    full = S.groupby("file").r.nunique() == len(RS)
    S = S[S.file.isin(full[full].index)].copy()
    S["gap"] = S.staged - S.enc
    L = ["# Irrelevant columns added (Section 5.6)", "", "Script paper/analysis/irrelevant_columns.py.",
         f"Files with all four r: {S.file.nunique()}. Mean AUROC; differences: file bootstrap 95% CI, files > 0 / files (bold: CI excludes 0).", "",
         "| r (extra columns / P) | encoder | ReGlean | local alone | ReGlean − encoder |", "|---|---|---|---|---|"]
    for r in RS:
        d = S[S.r == r]
        L.append(f"| {r} | {d.enc.mean():.3f} | {d.staged.mean():.3f} | {d.local.mean():.3f} | {fmt_boot(boot(d.gap))} |")
    sl = lambda c, d=S: d.groupby("file").apply(lambda x: np.polyfit(x.r, x[c], 1)[0])
    L += ["", "Per-file OLS slope against r, mean over files:", ""] + [f"- {n}: {fmt_boot(boot(sl(c)))}" for n, c in
          (("ReGlean − encoder", "gap"), ("encoder", "enc"), ("ReGlean", "staged"), ("local alone", "local"))]
    L += ["", "By bench (slope of ReGlean − encoder):", ""] + [f"- {b}: {fmt_boot(boot(sl('gap', S[S.bench == b])))}" for b in sorted(S.bench.unique())]
    m, lo, hi, _, _ = boot(sl("gap"))
    v = "gain shrinks with irrelevant columns" if hi < 0 else "gain grows" if lo > 0 else "gain holds"
    L += ["", "Rule: slope of ReGlean − encoder against r, CI < 0 → gain shrinks with irrelevant columns; CI includes 0 → gain holds; CI > 0 → gain grows.",
          "", f"**Summary: {v}**", ""]
    (ROOT / "paper/analysis/reports/irrelevant_columns.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["work", "report", "pick"])
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    {"work": lambda: work(a.worker), "report": report, "pick": lambda: print(len(pick()))}[a.cmd]()

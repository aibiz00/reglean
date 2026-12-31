"""Section 5.6: the gain over the encoder alone by the number of training rows. CPU, bench seed 0.

Files with >= 16,384 train rows and >= 5 test outliers among row_token_readout.files() (42 public files). Fixed test set per file
(seed 0: up to 1,000 outliers and 3,000 normals; AUROC does not depend on the ratio). Train subsample
n in {512, 2048, 8192, 16384}, reps 1, 2; the released pipeline on each subsample (R = min(2000, n / 2) as always).
Arms: encoder alone, ReGlean, local term alone. Also used by irrelevant_columns.py (core, comb, cap_test).

The per-run rows of the paper's run are in runs/exp/nt/; `report` rebuilds the table from them.

    PYTHONPATH=. python paper/analysis/training_rows.py prep                                  -> runs/exp/nt/ds_files.json
    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python paper/analysis/training_rows.py work --worker k  (jobs claimed dynamically)
    PYTHONPATH=. python paper/analysis/training_rows.py report     -> paper/analysis/reports/training_rows.md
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
OUT = ROOT / "runs" / "exp" / "nt"
NS = (512, 2048, 8192, 16384)
sp = lambda x: np.logaddexp(0, x)


def jobs():
    ds = json.loads((OUT / "ds_files.json").read_text())
    return [("S", b, s, n, r) for b, s in ds for r in (1, 2) for n in NS]


def core(net, pmax, head, Xtr, Xte, rng):
    """the released ReGlean pipeline step by step (= row_token_readout.run): -> dict of arrays."""
    import reglean.infer as inf
    from paper.analysis.row_token_readout import score_g
    loc = inf._stage2_local(head)
    ch, _ = score_g(net, pmax, Xtr, Xte, rng)
    s = ch.mean(0)
    p = rng.permutation(len(Xtr)); h_ = min(2000, len(Xtr) // 2)
    R, C = Xtr[p[:h_]], Xtr[p[h_:]]
    chR, _ = score_g(net, pmax, C, R, rng)
    lf = lambda A_, B_: inf.local_feats(A_, B_, rng, ens=1, ctx=inf.FULL_CTX)
    return {"s": s, "sr": chR.mean(0), "lT": loc(lf(Xtr, Xte)), "lR": loc(lf(C, R))}


def comb(o, head, T, Rk):
    """the released combination with local term (T on test, Rk on R)."""
    from reglean.infer import _z
    a = head["ab"]
    return sp(abs(a[0]) * _z(o["s"], o["sr"]) + a[1]) + sp(abs(a[2]) * _z(o[T], o[Rk]) + a[3])


def cap_test(Xte, y):
    r = np.random.default_rng(0)
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    i = np.sort(np.r_[r.choice(i1, min(len(i1), 1000), replace=False), r.choice(i0, min(len(i0), 3000), replace=False)])
    return Xte[i], y[i]


_F = None


def _files():
    global _F
    if _F is None:
        from paper.analysis.row_token_readout import files
        _F = files()
    return _F


def work(wk):
    import reglean.infer as inf
    from bench.datasets import BENCHES
    from bench.run import HEADS
    from sklearn.metrics import roc_auc_score as au
    (OUT / "claim").mkdir(parents=True, exist_ok=True)
    net, pmax = inf.load(ROOT / "checkpoints" / "reglean_encoder")
    head = dict(np.load(HEADS["reglean"] / "head.npz"))
    J = jobs()
    path = {(b, p.stem): p for b, p in _files()}
    for e, b, f, n, rep in J:
        key = f"{e}_{b}_{f}_{n}_{rep}"
        try:
            os.close(os.open(OUT / "claim" / key, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time()
        Xtr, Xte, y = BENCHES[b][1](path[(b, f)], 0)
        Xte, y = cap_test(Xte, y)
        Xs = Xtr[np.random.default_rng(1000 * rep + n).choice(len(Xtr), n, replace=False)]
        o = core(net, pmax, head, Xs, Xte, np.random.default_rng(0))
        r = {"bench": b, "file": f, "n": n, "rep": rep, "enc": au(y, o["s"]), "staged": au(y, comb(o, head, "lT", "lR")),
             "local": au(y, inf._z(o["lT"], o["lR"])), "sec": time.time() - t0}
        csv = OUT / f"s_w{wk}.csv"
        pd.DataFrame([r]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(key, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)


def prep():
    from bench.datasets import BENCHES
    ds = []
    for b, f in _files():
        Xtr, Xte, y = BENCHES[b][1](f, 0)
        if len(Xtr) >= max(NS) and y.sum() >= 5:
            ds.append((b, f.stem))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ds_files.json").write_text(json.dumps(ds))
    print(len(ds), "files")


def report():
    from bench.leaderboard import boot as bt, fmt_boot
    boot = lambda d: fmt_boot(bt(d, 5000))
    S = pd.concat([pd.read_csv(x) for x in sorted(OUT.glob("s_w*.csv"))])
    m = S.groupby(["bench", "file", "n"])[["enc", "staged", "local"]].mean().reset_index()
    m["gap"] = m.staged - m.enc
    full = m.groupby("file").n.nunique() == len(NS)
    m = m[m.file.isin(full[full].index)]
    L = ["# Gain over the encoder alone by the number of training rows (Section 5.6)", "",
         "Differences: mean over files, file bootstrap 95% CI, files with difference > 0 / files (bold: CI excludes 0).", "",
         f"Files: {m.file.nunique()}; rows per (file, n) averaged over the two subsamples.", "",
         "| n | encoder | ReGlean | local alone | ReGlean − encoder |", "|---|---|---|---|---|"]
    for n in NS:
        d = m[m.n == n]
        L.append(f"| {n} | {d.enc.mean():.3f} | {d.staged.mean():.3f} | {d.local.mean():.3f} | {boot(d.gap)} |")
    sl = lambda c: m.groupby("file").apply(lambda d: np.polyfit(np.log2(d.n), d[c], 1)[0])
    L += ["", "Per-file OLS slope against log2 n (AUROC per doubling), mean over files:", "",
          f"- ReGlean − encoder: {boot(sl('gap'))}", f"- encoder: {boot(sl('enc'))}", f"- ReGlean: {boot(sl('staged'))}", f"- local alone: {boot(sl('local'))}", ""]
    L += ["By bench (slope of ReGlean − encoder):", ""] + [f"- {b}: {boot(sl('gap')[m[m.bench == b].file.unique()])}" for b in sorted(m.bench.unique())]
    x = sl("gap").values
    c = np.percentile(np.random.default_rng(0).choice(x, (5000, len(x))).mean(1), [2.5, 97.5])
    v = "gap grows with n" if c[0] > 0 else "gap shrinks with n" if c[1] < 0 else "no trend"
    L += ["", "Rule: slope of ReGlean − encoder per doubling of n, CI > 0 → gap grows with n; CI < 0 → gap shrinks; else no trend.",
          "", f"**Summary: {v}**", ""]
    (ROOT / "paper/analysis/reports/training_rows.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["work", "report", "prep"])
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    {"work": lambda: work(a.worker), "report": report, "prep": prep}[a.cmd]()

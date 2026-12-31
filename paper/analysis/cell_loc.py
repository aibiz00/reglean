"""Cell localization on the injected tables (bench/inject.py): within each injected outlier row, is the changed cell
the one each method ranks first? (Used in Appendix D.2; other pretrained detectors return row scores only.)

PYTHONPATH=. python paper/analysis/cell_loc.py [--hosts N] [--kinds relation,shift5]   (GPU for ReGlean; writes paper/analysis/reports/cell_loc.md)

The changed cell is recovered by replaying bench.inject with its per-host seed (inject.py is not modified), and checked
against the saved injected file. Cell scores (larger = more anomalous), all from the train rows only:
  reglean-cell   ReGlean encoder cell head logit, mean over the 8 context members (bench protocol: StandardScaler on train)
  reglean-nll    ReGlean encoder masked-value Student-t NLL of the cell when that cell is hidden (2 members; reads the other
               cells of the row through the relation axis)
  abs-z        |x - median| / (IQR / 1.349) of the column (bench/inject.scale)
  lin-resid    |residual| / residual sd of a ridge regression of the column on all other columns (DDC-style)
Metric per host: top-1 = share of outlier rows whose changed cell has the highest score; unit = host.
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from bench.datasets import npz_files
from bench.inject import KINDS, OUT, inject, scale, seed_kind
from bench.leaderboard import boot, fmt_boot

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("reglean-cell", "reglean-nll", "abs-z", "lin-resid")


def changed_cells(f, kind):
    """-> (Xtr, Xa injected rows, j changed column per row) or None; replays bench.inject.main for host file f."""
    d = np.load(f, allow_pickle=False)
    Xtr, Xte, y = d["train"].astype(np.float64), d["test"].astype(np.float64), d["test_labels"].astype(int)
    seed = zlib.crc32(f"{f.stem}/{seed_kind(kind)}".encode())
    Xn = Xte[y == 0]
    r = inject(Xtr, Xn, kind, np.random.default_rng(seed))
    if r is None:
        return None
    A = r[0]
    n_an = len(A)
    orig = Xn[np.random.default_rng(seed).choice(len(Xn), n_an, replace=False)]   # inject's first draw = the picked rows
    diff = ~np.isclose(A, orig, equal_nan=True)
    saved = np.load(OUT / kind / f"{f.stem}.npz")["test"][-n_an:]
    assert np.allclose(saved, A, equal_nan=True), f"{f.stem}: replay differs from data/e2"
    ok = diff.sum(1) == 1                                         # rows whose new value equals the old one carry no signal
    return Xtr, A[ok], diff[ok].argmax(1)


def lin_resid(Xtr, Xa, lam=1e-3):
    med, s = scale(Xtr)
    s = np.where(s > 0, s, 1)
    with np.errstate(over="ignore", invalid="ignore"):                  # near-constant columns: huge z; clip so A'A stays finite
        Z, Q = (np.clip(np.nan_to_num((X - med) / s), -1e3, 1e3) for X in (Xtr, Xa))
    P = Z.shape[1]
    out = np.zeros(Q.shape)
    for j in range(P):
        o = np.delete(np.arange(P), j)
        A = Z[:, o]
        w = np.linalg.solve(A.T @ A + lam * len(Z) * np.eye(P - 1), A.T @ Z[:, j])
        sd = (Z[:, j] - A @ w).std() + 1e-9
        out[:, j] = np.abs(Q[:, j] - Q[:, o] @ w) / sd
    return out


def reglean_cells(net, pmax, Xtr, Xa, rng, ens=8, nll_members=2):
    from reglean.infer import groups, scorer
    P = Xtr.shape[1]
    cell, nll, cc, cn = np.zeros(Xa.shape), np.zeros(Xa.shape), np.zeros(P), np.zeros(P)
    for m, g in enumerate(groups(Xtr, pmax, rng, ens, "corr")):
        q = scorer(net, Xtr[rng.choice(len(Xtr), min(512, len(Xtr)), replace=False)][:, g], Xtr[:, g])
        o, _ = q(Xa[:, g])
        cell[:, g] += np.nan_to_num(o["cell"], nan=-1e9)
        cc[g] += 1
        if m < nll_members:
            for jj, j in enumerate(g):
                hide = np.zeros((len(Xa), len(g)), bool)
                hide[:, jj] = np.isfinite(Xa[:, j])
                o, z = q(Xa[:, g], hide)
                mu, lv = o["mu"][:, jj], o["logvar"][:, jj]
                v = 0.5 * lv + 2.5 * np.log1p((z[:, jj] - mu) ** 2 * np.exp(-lv) / 4)    # Student-t, nu = 4 (net.nll_t)
                nll[:, j] += np.where(np.isfinite(v), v, -1e9)
                cn[j] += 1
    return cell / np.maximum(cc, 1), nll / np.maximum(cn, 1)


def main(hosts, kinds, ckpt=None, tag="", off=""):
    from sklearn.preprocessing import StandardScaler

    from reglean.infer import load
    net, pmax = load(Path(ckpt) if ckpt else ROOT / "checkpoints" / "reglean_encoder")     # --ckpt: another stage 1 (stage-1 loss ablation)
    for part in filter(None, off.split(",")):                    # parts switched off at inference, as bench.run knockouts
        if part == "hist":
            net.hist = None
        else:
            for lyr in net.layers:
                lyr.off = lyr.off | {part}
    sfx = f"_{tag}" if tag else ""
    csv = ROOT / "paper" / "analysis" / "reports" / f"cell_loc{sfx}.csv"                     # one row per host, appended: a crash keeps the done hosts
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    seen = {(r["kind"], r["host"]) for r in rows}
    files = npz_files("oddbench")[:hosts]
    prog = ROOT / "runs" / "exp" / "cell_loc" / f"progress_cell_loc{sfx}.json"
    prog.parent.mkdir(parents=True, exist_ok=True)
    total, done = len(files) * len(kinds), 0
    for kind in kinds:
        for f in files:
            done += 1
            prog.write_text(json.dumps({"cmd": "paper/analysis/cell_loc.py" + (f" --ckpt {ckpt}" if ckpt else ""), "what": f"cell localization {kind}", "done": done,
                                        "total": total, "note": "backbone novelty B", "time": time.time()}))
            if (kind, f.stem) in seen:
                continue
            r = changed_cells(f, kind)
            if r is None or not len(r[1]):
                continue
            Xtr, Xa, j = r
            sc = StandardScaler().fit(Xtr)                         # bench protocol (bench.datasets.npz_split)
            Xtr, Xa = sc.transform(Xtr), sc.transform(Xa)
            S = dict(zip(("reglean-cell", "reglean-nll"), reglean_cells(net, pmax, Xtr, Xa, np.random.default_rng(0))))
            med, s = scale(Xtr)
            S["abs-z"] = np.nan_to_num(np.abs(Xa - med) / np.where(s > 0, s, 1), nan=-1)
            S["lin-resid"] = lin_resid(Xtr, Xa)
            rows.append({"kind": kind, "host": f.stem, "P": Xtr.shape[1], "rows": len(j), "chance": 1 / Xtr.shape[1],
                         **{m: float((S[m].argmax(1) == j).mean()) for m in METHODS}})
            pd.DataFrame(rows[-1:]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            print(kind, f.stem, Xtr.shape[1], len(j), " ".join(f"{m} {rows[-1][m]:.2f}" for m in METHODS), flush=True)
    D = pd.DataFrame(rows)
    out = ["# Cell localization on the injected tables (top-1, mean over hosts)", "",
           "Generated by `PYTHONPATH=. python paper/analysis/cell_loc.py`. Unit = host; within injected outlier rows only.", "",
           "| kind | hosts | chance | " + " | ".join(METHODS) + " | reglean-cell − lin-resid | reglean-nll − lin-resid | reglean-cell − abs-z |",
           "|---|---|---|" + "---|" * len(METHODS) + "---|---|---|"]
    for kind, d in D.groupby("kind", sort=False):
        out.append(f"| {kind} | {len(d)} | {d.chance.mean():.3f} | " + " | ".join(f"{d[m].mean():.3f}" for m in METHODS)
                   + f" | {fmt_boot(boot(d['reglean-cell'] - d['lin-resid']))} | {fmt_boot(boot(d['reglean-nll'] - d['lin-resid']))} | {fmt_boot(boot(d['reglean-cell'] - d['abs-z']))} |")
    (ROOT / "paper" / "analysis" / "reports" / f"cell_loc{sfx}.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", type=int, default=None)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--ckpt", default=None, help="stage-1 checkpoint folder (default checkpoints/reglean_encoder)")
    ap.add_argument("--tag", default="", help="suffix of the output files cell_loc_<tag>.csv / .md")
    ap.add_argument("--off", default="", help="comma list of rel,pop,chip,hist switched off at inference")
    a = ap.parse_args()
    main(a.hosts, a.kinds.split(","), a.ckpt, a.tag, a.off)

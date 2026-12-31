"""What does the encoder's row token carry? Readout of the neighbour head from the token, and the gain by outlier type; CPU, bench seed 0.
Its files() also defines the public files that training_rows.py and irrelevant_columns.py use.

A  Is the local evidence that the head reads from raw neighbour statistics recoverable from the frozen encoder's row token?
   Same pipeline as ReGlean (score_stage2 with the released stage-2 head and an all-row context), one change: the head's
   local term l = loc(local_feats) is replaced by a per-table linear readout of l from the encoder's row token g (mean over
   the 8 members). The readout is fitted on the held-out train normals R only (label-free; 2-fold cross-fit on R, so the
   calibration rows get out-of-fold values; test rows get the mean of the two fits). Everything else (encoder score,
   calibration, noisy-OR coefficients) is the released configuration.
B  Exact decomposition of an AUROC difference by outlier type: AUROC = sum over types of (share of outliers) x (AUROC of
   that type's outliers against all test normals). Types as types_public.types (global / local / neither, train normals
   as reference). Methods: encoder alone (reglean-encoder), prior enrichment (jxa_s0, Table 3), staged (ReGlean).

Files: ADBench Classical (47), OddBench 100 (select()), 100 OvRBench and 100 DensBench files drawn with seed 0.
The per-file rows of the paper's run are in runs/exp/rg/; `report` rebuilds the tables from them. `run` needs the
added-to-prior encoder (Table 3, trained with reglean/train.py; not shipped): set REGLEAN_ADDED_CKPT to its directory.

    REGLEAN_ADDED_CKPT=<dir> CUDA_VISIBLE_DEVICES= PYTHONPATH=. python paper/analysis/row_token_readout.py run --shard i/n   -> runs/exp/rg/rows_<i>of<n>.csv
    PYTHONPATH=. python paper/analysis/row_token_readout.py report                                                         -> paper/analysis/reports/row_token_readout.md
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
OUT = ROOT / "runs" / "exp" / "rg"
TYPES = ("global", "local", "neither")
STORED = {"enc": "reglean-encoder", "add": "jxa_s0", "staged": "reglean"}   # reglean*: results/, jxa_s0: runs/bench/


def files():
    from bench.datasets import BENCHES, adbench_files, select
    pick = lambda b: sorted(np.random.default_rng(0).choice(BENCHES[b][0](), 100, replace=False), key=lambda f: f.name)
    return ([("adbench", f) for f in adbench_files(("Classical",))] + [("oddbench", f) for f in select()]
            + [("ovrbench", f) for f in pick("ovrbench")] + [("densbench", f) for f in pick("densbench")])


def score_g(net, pmax, Xtr, Xte, rng, ens=8):
    """= reglean.infer.score (same random draws), also returning the row token: -> chip (members, n), g (n, 64) member mean."""
    import reglean.infer as inf
    n = len(Xtr)
    args = [(g, Xtr[rng.choice(n, min(inf.CTX_ROWS, n), replace=False)][:, g], Xtr[:, g]) for g in inf.groups(Xtr, pmax, rng, ens, "corr")]
    C, G = [], []
    net.return_g = True
    try:
        for g, ctx, hist in args:
            q = inf.scorer(net, ctx, hist)
            o = [q(Xte[i:i + inf.CHUNK][:, g])[0] for i in range(0, len(Xte), inf.CHUNK)]
            C.append(np.concatenate([x["chip"] for x in o])); G.append(np.concatenate([x["g"] for x in o]))
    finally:
        net.return_g = False
    return np.array(C), np.mean(G, 0)


def readout(gR, lR, gT, seed=1):
    """2-fold cross-fitted ridge g -> l on the calibration rows: -> out-of-fold l^ on R, mean prediction on the test rows."""
    from sklearn.linear_model import RidgeCV
    a = np.random.default_rng(seed).permutation(len(gR)) < len(gR) // 2
    hR, hT = np.zeros(len(gR)), 0
    for m in (a, ~a):
        r = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(gR[m], lR[m])
        hR[~m] = r.predict(gR[~m]); hT = hT + r.predict(gT) / 2
    return hR, hT


def by_type(s, y, t):
    from sklearn.metrics import roc_auc_score
    out = {"all": roc_auc_score(y, s)}
    for c, tp in enumerate(TYPES):
        m = (y == 0) | (t == c)
        out[tp] = roc_auc_score(y[m], s[m]) if ((y == 1) & (t == c)).any() else np.nan
    return out


def run(shard, sub=None, skip=()):
    import reglean.infer as inf
    from scipy.stats import spearmanr
    from bench.datasets import BENCHES
    from bench.run import HEADS, scorer
    from paper.analysis.types_public import types
    i, n = map(int, shard.split("/"))
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{i}of{n}" + (f"s{sub.replace('/', 'of')}" if sub else "")
    csv = out / f"rows_{tag}.csv"
    have = set().union(*(set(pd.read_csv(x).file) for x in out.glob(f"rows_{i}of{n}*.csv")))
    net, pmax = inf.load(ROOT / "checkpoints" / "reglean_encoder")
    head = dict(np.load(HEADS["reglean"] / "head.npz"))
    add = scorer("ckpt:" + os.environ["REGLEAN_ADDED_CKPT"])       # the encoder with the enriched prior (Table 3)
    loc, a = inf._stage2_local(head), head["ab"]
    sp = lambda x: np.logaddexp(0, x)
    jobs = files()[i::n]
    if sub:                                                             # helper: the shard's unfinished files (minus --skip, the
        k, m = map(int, sub.split("/"))                                 # file its main process is on) split m ways; rows_<i>of<n>s<k>of<m>.csv
        jobs = [x for x in jobs if x[1].stem not in have and x[1].stem not in skip][k::m]
    for j, (b, f) in enumerate(jobs):
        (out / f"progress_{tag}.json").write_text(json.dumps({"cmd": f"row_token_readout run --shard {shard}", "what": "row-token readout / type split (CPU)",
                                                                  "done": j, "total": len(jobs), "note": f"{b}/{f.stem}", "time": time.strftime("%H:%M:%S")}))
        if f.stem in have:
            continue
        Xtr, Xte, y = BENCHES[b][1](f, 0)
        if len(Xtr) < 160 or y.sum() == 0 or (y == 0).sum() < 10:
            continue
        t0 = time.time()
        rng = np.random.default_rng(0)                                  # = score_stage2 with bench seed 0, step by step
        ch, gT = score_g(net, pmax, Xtr, Xte, rng)
        s = ch.mean(0)                                                  # encoder alone (same draws as reglean-encoder)
        p = rng.permutation(len(Xtr)); h_ = min(2000, len(Xtr) // 2)
        R, C = Xtr[p[:h_]], Xtr[p[h_:]]
        chR, gR = score_g(net, pmax, C, R, rng)
        sr = chR.mean(0)
        lf = lambda A_, B_: inf.local_feats(A_, B_, rng, ens=1, ctx=inf.FULL_CTX)
        lT, lR = loc(lf(Xtr, Xte)), loc(lf(C, R))
        glob = sp(abs(a[0]) * inf._z(s, sr) + a[1])
        staged = glob + sp(abs(a[2]) * inf._z(lT, lR) + a[3])
        hR, hT = readout(gR, lR, gT)
        read = glob + sp(abs(a[2]) * inf._z(hT, hR) + a[3])
        sa = np.asarray(add(Xtr, Xte, 0), float)
        ty = types(Xtr, Xte, y, np.random.default_rng(0))
        r = {"bench": b, "file": f.stem, "n_an": int(y.sum()), **{f"n_{tp}": int(((y == 1) & (ty == c)).sum()) for c, tp in enumerate(TYPES)},
             "rho_readout_l": spearmanr(hT, lT).correlation, "rho_readout_l_R": spearmanr(hR, lR).correlation}
        for k, v in (("enc", s), ("add", sa), ("staged", staged), ("readout", read), ("local_l", lT), ("local_readout", hT)):
            r.update({f"{k}_{m}": x for m, x in by_type(v, y, ty).items()})
        r["sec"] = time.time() - t0
        pd.DataFrame([r]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(b, f.stem, f"enc {r['enc_all']:.4f} staged {r['staged_all']:.4f} readout {r['readout_all']:.4f} add {r.get('add_all', float('nan')):.4f} "
              f"rho {r['rho_readout_l']:.2f} ({r['sec']:.0f}s)", flush=True)
    (out / f"progress_{tag}.json").write_text(json.dumps({"cmd": f"row_token_readout run --shard {shard}", "what": "row-token readout / type split (CPU)",
                                                              "done": len(jobs), "total": len(jobs), "note": "done", "time": time.strftime("%H:%M:%S")}))


def report():
    from bench.leaderboard import boot
    d = pd.concat(pd.read_csv(p) for p in sorted(OUT.glob("rows_*of*.csv"))).drop_duplicates("file")
    fm = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    out = ["# Row-token readout (A) and type decomposition of adding vs staged (B): local evidence read from the encoder's row token (A) and type decomposition of adding vs staged (B)", "",
           __doc__.split("\n\n")[1], "", f"Files: {len(d)} ({', '.join(f'{b} {k}' for b, k in d.bench.value_counts().sort_index().items())}).", "",
           "## Reproduction (this pass vs stored bench csv, seed 0, max |diff|)", "", "| bench | encoder | added | staged |", "|---|---|---|---|"]
    for b, g in d.groupby("bench"):
        cells = []
        for k, m in STORED.items():
            s = pd.read_csv(ROOT / ("runs/bench" if m == "jxa_s0" else "results") / b / f"{m}.csv").query("seed == 0").drop_duplicates("file").set_index("file").auroc
            cells.append(f"{np.abs(s.reindex(g.file).values - g[f'{k}_all'].values).max():.1e}")
        out.append(f"| {b} | " + " | ".join(cells) + " |")
    out += ["", "## A. Readout of the local term from the row token", "",
            "| bench | files | ρ(readout, l) test rows | staged − encoder | readout − encoder | readout − staged | recovered share |", "|---|---|---|---|---|---|---|"]
    rec = {}
    for b, g in d.groupby("bench"):
        se, re_, rs = (boot((g[x] - g[y_]).values) for x, y_ in (("staged_all", "enc_all"), ("readout_all", "enc_all"), ("readout_all", "staged_all")))
        rec[b] = re_[0] / se[0] if se[0] > 0 else np.nan
        out.append(f"| {b} | {len(g)} | {g.rho_readout_l.median():.2f} (median) | {fm(se)} | {fm(re_)} | {fm(rs)} | {rec[b]:.2f} |")
    out += ["", "AUROC of the local term alone: raw-statistics l vs its row-token readout (mean): "
            + "; ".join(f"{b} {g.local_l_all.mean():.3f} vs {g.local_readout_all.mean():.3f}" for b, g in d.groupby("bench")), ""]
    pub = [b for b in ("adbench", "oddbench", "ovrbench") if b in rec]
    if pub:
        v = ("INFORMATION PRESENT" if all(rec[b] >= .5 for b in pub) else "INFORMATION LOST" if all(rec[b] <= .2 for b in pub) else "PARTIAL")
        out.append(f"**Summary A (public benchmarks): {v}** (recovered share = (readout − encoder) / (staged − encoder); "
                   f"≥ 0.5 on all three: present, ≤ 0.2 on all three: lost)")
    out += ["", "## B. Type decomposition (public benchmarks pooled over outliers)", "",
            "Per method and type: share-weighted contribution to the AUROC difference to the encoder alone, Σ_files n_type·(AUROC_type − AUROC_type,enc) / Σ_files n_an "
            "(exact: the per-file all-outlier AUROC is the outlier-weighted mean of the type AUROCs).", "",
            "| bench | share global / local / neither | method | Δ global | Δ local | Δ neither | Δ total (sum) | mean per-file Δ AUROC |", "|---|---|---|---|---|---|---|---|"]
    for b, g in d[d.bench != "densbench"].groupby("bench"):
        N = g.n_an.sum()
        sh = " / ".join(f"{g[f'n_{tp}'].sum() / N:.1%}" for tp in TYPES)
        for m in ("add", "staged"):
            c = {tp: np.nansum(g[f"n_{tp}"] * (g[f"{m}_{tp}"] - g[f"enc_{tp}"])) / N for tp in TYPES}
            out.append(f"| {b} | {sh} | {m} | {c['global']:+.4f} | {c['local']:+.4f} | {c['neither']:+.4f} | {sum(c.values()):+.4f} | "
                       f"{(g[f'{m}_all'] - g.enc_all).mean():+.4f} |")
    out += ["", "Mean type AUROC (files with ≥ 5 outliers of the type):", "", "| bench | type | files | encoder | added | staged | readout |", "|---|---|---|---|---|---|---|"]
    for b, g in d.groupby("bench"):
        for tp in TYPES:
            h = g[g[f"n_{tp}"] >= 5]
            if len(h):
                out.append(f"| {b} | {tp} | {len(h)} | " + " | ".join(f"{h[f'{m}_{tp}'].mean():.3f}" for m in ("enc", "add", "staged", "readout")) + " |")
    out += ["", "## Local outliers, adding vs staged (files with ≥ 5 local outliers; file bootstrap 95%)", "",
            "| bench | files | encoder | added | staged | added − encoder | staged − added |", "|---|---|---|---|---|---|---|"]
    for b in ("adbench", "oddbench", "ovrbench", "densbench"):
        h = d[(d.bench == b) & (d.n_local >= 5)]
        if len(h):
            out.append(f"| {b} | {len(h)} | {h.enc_local.mean():.3f} | {h.add_local.mean():.3f} | {h.staged_local.mean():.3f} | "
                       f"{fm(boot((h.add_local - h.enc_local).values))} | {fm(boot((h.staged_local - h.add_local).values))} |")
    (ROOT / "paper" / "analysis" / "reports" / "row_token_readout.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "report"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--sub", default=None)
    ap.add_argument("--skip", nargs="*", default=())
    x = ap.parse_args()
    run(x.shard, x.sub, x.skip) if x.step == "run" else report()

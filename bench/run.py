"""Score one method on one public benchmark -> one csv row per (file, seed). Rows already in the csv are skipped, so a
stopped run resumes; --shard i/n scores every n-th file from i (several processes can append to the same csv).

    python -m bench.run --method reglean-encoder --bench oddbench
    python -m bench.run --method ckpt:runs/reglean/my_run --bench ovrbench --shard 0/2      # your own checkpoint
    $PFN -m bench.run --method outformer --bench adbench                             # pfn environment (README)

Methods: see METHODS (ReGlean checkpoints in checkpoints/, baselines in bench/). Output: runs/bench/<bench>/<method>.csv
(--out to change). The released numbers in results/ were produced by this protocol; bench/leaderboard.py reads them.
"""

import argparse
import fcntl
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bench.datasets import BENCHES, SEEDS, select
from reglean.paths import CKPT, RUNS

ReGlean = {"reglean-encoder": "reglean_encoder"}                         # stage-1 encoder alone
BASELINES = ("knn", "lof", "iforest", "kde", "ecod", "copod", "fomo0d", "outformer")
OUTFORMER_BASELINES = ("knn-grid", "lof-grid", "iforest-grid", "dte-np-grid", "deepsvdd", "goad", "icl", "ddpm", "dte-c", "dte-np",
                       "tabpfn-od")                                        # bench/outformer_baselines.py, bench/tabpfn_od.py
LOCAL = {"reglean-encoder-local": "score_local",   # encoder + local evidence (reglean.infer), not used in the paper
         "reglean-encoder+lof": "score_plus_lof", "reglean-encoder+knn": "score_plus_knn",   # plain ensembles (Table 8)
         "reglean-encoder+knn+lof": "score_plus_knn_lof",                                # max of encoder, kNN, LOF (calibrated)
         "reglean-encoder+lf10d": "score_plus_lfd", "reglean-encoder+lf10r": "score_plus_lfr",   # unions at the head's k = 10
         "reglean-encoder+lf10dr": "score_plus_lfdr"}                                   # and space (local_feats, all rows), score_stage2 calibration
HEADS = {"reglean": CKPT / "reglean_stage2",       # ReGlean: frozen encoder + released stage-2 head
         "reglean-s1": RUNS / "reglean" / "reglean_s1", "reglean-s2": RUNS / "reglean" / "reglean_s2",   # stage-2 seeds 1, 2 (Table 8)
         "reglean-handmix": RUNS / "reglean" / "reglean_handmix", "reglean-nolocal": RUNS / "reglean" / "reglean_nolocal",   # stage2_settings.py
         "reglean-ctx512": RUNS / "reglean" / "reglean_ctx512"}   # head fitted and run on statistics of the encoder's 512-row contexts (Table 8)
# our encoder after joint or continued training (Tables 3 and 14): folder in runs/reglean with model.pt and head.npz
JOINT = {"joint-jx": "jx_s0", "joint-m5joint-s0": "m5_joint_s0",
         **{f"joint-{m}-s{k}": f"{d}_s{k}" for k in range(3) for m, d in (("rv1iii", "rv1_iii"), ("rv1iv", "rv1_iv"), ("rv1ivb", "rv1_ivb"),
                                                                       ("m5mfrozen", "m5m_frozen"), ("m5msplit", "m5m_split"), ("m5xnocenter", "m5x_nocenter"))}}
HEADS |= {m: RUNS / "reglean" / ("fair_jx" if d == "jx_s0" else d) for m, d in JOINT.items()}
CTX_OF = {m: 20000 for m in HEADS if m != "reglean-ctx512"}   # local-feature context (default 512 x 8)
METHODS = (*ReGlean, *HEADS, *LOCAL, *BASELINES, *OUTFORMER_BASELINES, "tactic", "zen", "ofa-tad")      # tactic: bench/tactic.py; zen: bench/zen.py; ofa-tad: bench/ofatad.py
_LAST_NET = [None]                                                          # the net the last ReGlean scorer loaded (knockouts)


def scorer(method, bench=None):
    """method -> fn(Xtr, Xte, seed) returning the raw anomaly score of Xte (larger = more anomalous), or a list of score
    vectors for a hyperparameter grid (AUROC / AUPRC are then averaged over the configs, as OutFormer reports them)."""
    knock = re.fullmatch(r"(.+?)((?:-no(?:rel|pop|chip|hist))+)", method)   # knockout: e.g. reglean-nopop = released model with
    if knock and knock.group(1) in (*ReGlean, *HEADS, *LOCAL):    # that axis skipped in the query pass of every layer (Layer.off);
        fn = scorer(knock.group(1), bench)                      # several may be chained (e.g. -nopop-nohist)
        for part in re.findall(r"-no(rel|pop|chip|hist)", knock.group(2)):
            if part == "hist":                                  # history evidence (rank / extremeness
                _LAST_NET[0].hist = None                        # within all training rows) removed from the cell tokens
                continue
            for lyr in _LAST_NET[0].layers:
                lyr.off = lyr.off | {part}
        return fn
    plug = (re.fullmatch(r"(outformer|fomo0d)\+(local|h10f)()", method)   # stage-2 head on a frozen scorer;
            or re.fullmatch(r"(knn|dte-np|tactic|outformer)\+(h10f)(-rf)", method)   # stage-2 head refitted on this detector (Section 5.5)
            or re.fullmatch(r"(knn|lof|iforest|kde|dte-np|deepsvdd|goad|dte-c|tactic)\+(h10f)()", method))   # +Head column of Table 2: any detector
    if plug:                                    # local: released head, context 512 x 8; h10f: released head and context
        import reglean.infer as inf
        g = scorer(plug.group(1), bench)
        if plug.group(3) == "-rf":              # head refitted on this detector's scores (train_stage2_alloc.py --base <detector>)
            head = dict(np.load(RUNS / "reglean" / f"hr_{plug.group(1)}" / "head.npz"))
        else:
            head = dict(np.load(HEADS["reglean"] / "head.npz"))
        ctx = CTX_OF["reglean"] if plug.group(2) == "h10f" else 512
        def fn(Xtr, Xte, s):                    # the detector's own score on (Xtr, Xte) is kept as its "alone" row
            def gw(A, B):
                out = g(A, B, s)
                if A is Xtr and B is Xte:
                    PLUG_ALONE[0] = out
                return out
            return inf.score_plug(gw, Xtr, Xte, np.random.default_rng(s), head, ctx)
        return fn
    if method.startswith("rank:"):            # rank average of two methods,
        from scipy.stats import rankdata       # e.g. rank:reglean-encoder+lof, same scorers as their own result rows
        a, b = (scorer(m, bench) for m in method[5:].split("+"))
        return lambda Xtr, Xte, s: rankdata(a(Xtr, Xte, s)) + rankdata(b(Xtr, Xte, s))
    if method.startswith("ab-"):              # ablations (Figure 5): a variant head in runs/reglean/<name>
        from paper.analysis.stage2_ablations import score_ab
        net, fn = score_ab(method[3:])
        _LAST_NET[0] = net
        return fn
    if method.startswith("lc-"):              # a head trained on a subsample of the final stage-2 tables (runs/reglean/<name>)
        import reglean.infer as inf
        net, pmax = inf.load(CKPT / ReGlean["reglean-encoder"])
        _LAST_NET[0] = net
        head = dict(np.load(RUNS / "reglean" / method[3:] / "head.npz"))
        return lambda Xtr, Xte, s: inf.score_stage2(net, pmax, Xtr, Xte, np.random.default_rng(s), head, 20000)
    lo = re.fullmatch(r"(.+)-localonly", method)   # the local evidence of a HEADS head alone (no encoder pass), e.g. reglean-localonly
    if lo and lo.group(1) in HEADS:
        import reglean.infer as inf
        head = dict(np.load(HEADS[lo.group(1)] / "head.npz"))
        ctx = CTX_OF.get(lo.group(1), 512)
        return lambda Xtr, Xte, s: inf.score_stage2_local(None, None, Xtr, Xte, np.random.default_rng(s), head, ctx)
    if method in HEADS:                       # frozen encoder + stage-2 head
        import reglean.infer as inf
        net, pmax = inf.load(RUNS / "reglean" / JOINT[method] if method in JOINT else CKPT / ReGlean["reglean-encoder"])
        net.evid = net.evid and method not in JOINT          # a jointly trained net gives its global logit; its head is applied outside
        _LAST_NET[0] = net
        head = dict(np.load(HEADS[method] / "head.npz"))
        ctx = CTX_OF.get(method, 512)
        return lambda Xtr, Xte, s: inf.score_stage2(net, pmax, Xtr, Xte, np.random.default_rng(s), head, ctx)
    if method in LOCAL:
        import reglean.infer as inf
        net, pmax = inf.load(CKPT / ReGlean["reglean-encoder"])
        _LAST_NET[0] = net
        fn = getattr(inf, LOCAL[method])
        return lambda Xtr, Xte, s: fn(net, pmax, Xtr, Xte, np.random.default_rng(s))
    if method.startswith("rep:"):                                               # stage 2: two readouts of one checkpoint
        from reglean.infer import load, score_rep
        net, pmax = load(Path(method[4:]))
        return lambda Xtr, Xte, s: score_rep(net, pmax, Xtr, Xte, np.random.default_rng(s))
    if method in ReGlean or method.startswith("ckpt:"):
        path = CKPT / ReGlean[method] if method in ReGlean else Path(method[5:])
        from reglean.infer import load, score
        net, pmax = load(path)
        _LAST_NET[0] = net
        return lambda Xtr, Xte, s: score(net, pmax, Xtr, Xte, np.random.default_rng(s)).mean(0)
    if bench == "adbench" and method in ("lof", "iforest"):                  # released ADBench LOF / IForest: PyOD defaults on
        from pyod.models.iforest import IForest                              # the standardised train rows, as the ADBench paper
        from pyod.models.lof import LOF
        mk = {"lof": lambda s: LOF(), "iforest": lambda s: IForest(random_state=s)}[method]
        return lambda Xtr, Xte, s: mk(s).fit(Xtr).decision_function(Xte)
    if method == "zen":
        from bench.zen import scorer as zen
        return zen
    if method == "tactic":
        from bench.tactic import scorer as tactic
        return tactic
    if method == "ofa-tad":
        from bench.ofatad import scorer_for
        return scorer_for(bench)
    if method == "tabpfn-od":
        from bench.tabpfn_od import scorer as tabpfn_od
        return tabpfn_od
    if method in OUTFORMER_BASELINES:
        from bench.outformer_baselines import scorer as ob
        return ob(method)
    if method in ("knn", "lof", "iforest", "kde", "ecod", "copod"):
        from bench import baselines
        cls = {"knn": baselines.KNN, "lof": baselines.LOF, "iforest": baselines.IForest, "kde": baselines.KDE,
               "ecod": baselines.ECOD, "copod": baselines.COPOD}[method]
    elif method == "fomo0d":
        from bench.fomo import Scorer as cls
    elif method == "outformer":
        from bench.outformer import Scorer as cls
    else:
        raise SystemExit(f"unknown method {method}; one of {', '.join(METHODS)} or ckpt:<folder>")

    def fn(Xtr, Xte, s):
        sc = cls()
        sc.n_ref = None                                                       # all train normals (paper protocol)
        return sc.fit(Xtr, Xtr, Xtr[:2], seed=s).raw(Xte)
    return fn


PLUG_ALONE = [None]                           # alone score of the last <detector>+h10f call


def run(method, bench, shard="0/1", only="", out=None):
    files, split, family, n_expected = BENCHES[bench]
    fs = files()
    if len(fs) != n_expected:
        print(f"warning: {bench} has {len(fs)} files, expected {n_expected} (scripts/download_data.sh)")
    hold = {f.stem for f in select()} if bench == "oddbench" else set()
    tag = (method if not method.startswith(("ckpt:", "rep:")) else
           Path(method.split(":", 1)[1]).name + ("_rep" if method.startswith("rep:") else ""))
    dest = Path(out) if out else RUNS / "bench" / bench / f"{tag}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = set(map(tuple, pd.read_csv(dest)[["file", "seed"]].values)) if dest.exists() else set()
    fn = scorer(method, bench)
    i, n = map(int, shard.split("/"))
    for f in fs[i::n]:
        if f.stem in getattr(fn, "exclude", ()):                          # ofa-tad: its source tables are not scored
            continue
        if only and f.stem not in only.split(","):
            continue
        for s in SEEDS:
            if (f.stem, s) in have:
                continue
            Xtr, Xte, yte = split(f, s)
            t = time.time()
            raw = fn(Xtr, Xte, s)
            raws = raw if isinstance(raw, list) else [raw]                     # grid: one score vector per config
            r = {"dir": f.parent.name, "file": f.stem, "dataset": family(f), "seed": s, "P": Xtr.shape[1],
                 "auroc": float(np.mean([roc_auc_score(yte, x) for x in raws])),
                 "auprc": float(np.mean([average_precision_score(yte, x) for x in raws])), "sec": time.time() - t}
            if bench == "oddbench":
                r["subset"] = "holdout100" if f.stem in hold else "rest590"
            with open(dest, "a") as fh:                       # shards append to one file: lock, header only if empty
                fcntl.flock(fh, fcntl.LOCK_EX)                 # (exists() then append let two shards both write it)
                pd.DataFrame([r]).to_csv(fh, header=os.fstat(fh.fileno()).st_size == 0, index=False)
            if PLUG_ALONE[0] is not None and method.endswith("+h10f") and not out:   # same run, detector alone
                ra = {**r, "auroc": float(roc_auc_score(yte, PLUG_ALONE[0])), "auprc": float(average_precision_score(yte, PLUG_ALONE[0]))}
                with open(RUNS / "bench" / bench / f"{method[:-5]}@t1b.csv", "a") as fh:
                    fcntl.flock(fh, fcntl.LOCK_EX)
                    pd.DataFrame([ra]).to_csv(fh, header=os.fstat(fh.fileno()).st_size == 0, index=False)
                PLUG_ALONE[0] = None
            print(f"{f.stem:28s} seed {s} P {r['P']:4d} auroc {r['auroc']:.4f} ({r['sec']:.1f}s)", flush=True)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help=f"{', '.join(METHODS)} or ckpt:<checkpoint folder>")
    ap.add_argument("--bench", required=True, choices=list(BENCHES))
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th file from i")
    ap.add_argument("--only", default="", help="comma list of file stems")
    ap.add_argument("--out", default=None, help="csv path (default runs/bench/<bench>/<method>.csv)")
    a = ap.parse_args()
    run(a.method, a.bench, a.shard, a.only, a.out)

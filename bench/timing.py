"""Inference time split into table setup and query scoring.

Table setup = everything that depends only on the training rows and can be computed once per table and cached;
query scoring = the work per test row, reported per 1,000 test rows. The same split applies to every method:
  reglean  setup: context encodings of the 8 members, held-out calibration scores (encoder on R from C) and the local
               head on R, the local-graph context of the test rows. query: member query passes, local features of the
               test rows against the cached context, the head, the noisy-OR. Scored as bench/run.py does
               (inf.score_stage2 with checkpoints/reglean_stage2/head.npz and ctx 20,000: one context of all training rows
               up to 20,000).
  reglean-encoder   setup: context encodings. query: member query passes.
  knn / lof / iforest / fomo0d / outformer: setup = Scorer.fit, query = Scorer.raw (bench/baselines.py, bench/fomo.py,
               bench/outformer.py; fomo0d / outformer read their context inside every forward pass, so it is query time).
Run alone on the GPU (timings are wall clock). fomo0d / outformer need the PFN python (scripts/run_bench.sh: $PFN).
    python -m bench.timing --method reglean [--n 100] [--benches adbench,oddbench,ovrbench]
      -> runs/bench/timing/<method>.csv  (bench, file, P, n_train, n_test, setup_s, query_s_per_1k, auroc)
    python -m bench.timing --check [--method reglean]   (CPU ok: the split scorer gives the same AUROC as
      reglean.infer.score_stage2 with the method's head and context, within 0.01)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from bench.datasets import BENCHES
from reglean.paths import CKPT, RUNS

ENS = 8


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class ReGlean:
    """reglean.infer.score (encoder) and score_stage2 (stage 2) cut into setup(Xtr) and query(Xte); same math, cached state."""

    def __init__(self, stage2=True, head=None, ctx=512):
        import reglean.infer as inf
        self.inf = inf
        self.net, self.pmax = inf.load(CKPT / "reglean_encoder")
        self.stage2, self.ctx, self.ens = stage2, ctx, 8 if ctx <= 512 else 1          # as inf.score_stage2: ctx > 512 = one draw
        self.h = (head or dict(inf._stage2_head())) if stage2 else None
        self.head = inf._stage2_local(self.h) if stage2 else None

    def _local_ctx(self, A, rng):
        from reglean.graph import chip_graph
        inf, out = self.inf, []
        for _ in range(self.ens):
            C = A[rng.choice(len(A), min(self.ctx, len(A)), replace=False)]
            med, sd, _ = inf.context_norm_v2(C)
            zc = inf.to_z(C, med, sd)
            zc, mc = inf.f(np.nan_to_num(zc)), inf.f(np.isfinite(zc), torch.bool)
            out.append((med, sd, zc, mc, chip_graph(zc, mc, zc, mc)[2]))
        return out

    def _local_q(self, ctxs, B):
        from reglean.graph import chip_graph
        inf, F = self.inf, 0
        for med, sd, zc, mc, kd in ctxs:
            zq = inf.to_z(B, med, sd)
            F = F + torch.cat([chip_graph(inf.f(np.nan_to_num(zq[i:i + 4096])), inf.f(np.isfinite(zq[i:i + 4096]), torch.bool),
                                          zc, mc, kdist=kd)[1] for i in range(0, len(B), 4096)]).cpu().numpy() / self.ens
        return self.head(F)

    @torch.no_grad()
    def setup(self, Xtr, rng):
        inf, n = self.inf, len(Xtr)
        args = [(g, Xtr[rng.choice(n, min(512, n), replace=False)][:, g]) for g in inf.groups(Xtr, self.pmax, rng, ENS, "corr")]
        self.members = inf.pmap(lambda a: (a[0], inf.scorer(self.net, a[1], Xtr[:, a[0]])), args)
        self.cal = None
        if self.stage2 and n >= 40:
            R, C, sr = inf._held_out(self.net, self.pmax, Xtr, rng)
            self.cal = (sr, self.head(inf.local_feats(C, R, rng, ens=self.ens, ctx=self.ctx)), self._local_ctx(Xtr, rng))

    @torch.no_grad()
    def query(self, Xte):
        inf = self.inf
        s = np.mean(inf.pmap(lambda m: np.concatenate([m[1](Xte[i:i + inf.CHUNK][:, m[0]])[0]["chip"]
                                                       for i in range(0, len(Xte), inf.CHUNK)]), self.members), 0)
        if self.cal is None:
            return s
        sr, lr, ctxs = self.cal
        h = self.h["ab"]
        sp = lambda x: np.logaddexp(0, x)
        return sp(abs(h[0]) * inf._z(s, sr) + h[1]) + sp(abs(h[2]) * inf._z(self._local_q(ctxs, Xte), lr) + h[3])


class Baseline:
    def __init__(self, method):
        self.fn = None
        if method in ("dte-np", "tactic"):                                 # one call fits and scores
            from bench import outformer_baselines, tactic
            self.fn = tactic.scorer if method == "tactic" else outformer_baselines.scorer("dte-np")
            return
        if method in ("knn", "lof", "iforest"):
            from bench import baselines
            self.cls = {"knn": baselines.KNN, "lof": baselines.LOF, "iforest": baselines.IForest}[method]
        elif method == "fomo0d":
            from bench.fomo import Scorer as cls
            self.cls = cls
        else:
            from bench.outformer import Scorer as cls
            self.cls = cls

    def setup(self, Xtr, rng):
        if self.fn is not None:
            self.Xtr = Xtr
            return
        self.sc = self.cls()
        self.sc.n_ref = None
        self.sc.fit(Xtr, Xtr, Xtr[:2], seed=0)

    def query(self, Xte):
        return self.fn(self.Xtr, Xte, 0) if self.fn is not None else self.sc.raw(Xte)


def model(method):
    if method in ("reglean", "reglean-rt"):        # -rt: re-timed under the same load; final configuration (bench/run.py HEADS, CTX_OF)
        return ReGlean(True, dict(np.load(CKPT / "reglean_stage2" / "head.npz")), 20000)
    return ReGlean(False) if method == "reglean-encoder" else Baseline(method)


def tables(benches, n, seed=0):
    out = []
    for b in benches:
        fs = BENCHES[b][0]()
        out += [(b, fs[i]) for i in sorted(np.random.default_rng(seed).choice(len(fs), min(n, len(fs)), replace=False))]
    return out


def main(method, n, benches):
    m = model(method)
    dest = RUNS / "bench" / "timing" / f"{method}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = set(pd.read_csv(dest).file) if dest.exists() else set()
    todo = [t for t in tables(benches, n) if t[1].stem not in have]
    prog = RUNS / "exp" / "t1" / f"progress_{method}.json"                   # progress file
    prog.parent.mkdir(parents=True, exist_ok=True)
    for k, (b, f) in enumerate(todo):
        Xtr, Xte, y = BENCHES[b][1](f, 0)
        rng = np.random.default_rng(0)
        sync(); t0 = time.perf_counter()
        m.setup(Xtr, rng)
        sync(); t1 = time.perf_counter()
        s = m.query(Xte)
        sync(); t2 = time.perf_counter()
        r = {"bench": b, "file": f.stem, "P": Xtr.shape[1], "n_train": len(Xtr), "n_test": len(Xte), "setup_s": t1 - t0,
             "query_s_per_1k": (t2 - t1) / len(Xte) * 1000, "auroc": roc_auc_score(y, s)}
        pd.DataFrame([r]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
        prog.write_text(json.dumps({"cmd": f"python -m bench.timing --method {method}", "what": f"timing split · {method}",
                                    "done": k + 1, "total": len(todo), "note": f"{b} {f.stem}", "time": time.strftime("%H:%M:%S")}))
        print(f"{b:9s} {f.stem:28s} setup {r['setup_s']:.2f}s  query {r['query_s_per_1k']:.3f}s/1k  auroc {r['auroc']:.4f}", flush=True)


def _check(method="reglean"):
    """the split scorer must score like reglean.infer.score_stage2 with the method's head and context (same math; the random
    contexts differ, so AUROC within 0.01)."""
    import reglean.infer as inf
    m = model(method)
    for f in [x for x in BENCHES["densbench"][0]() if x.stem in ("grad_P8_0", "between_P16_0")]:
        Xtr, Xte, y = BENCHES["densbench"][1](f, 0)
        m.setup(Xtr, np.random.default_rng(0))
        a = roc_auc_score(y, m.query(Xte))
        b = roc_auc_score(y, inf.score_stage2(m.net, m.pmax, Xtr, Xte, np.random.default_rng(0), m.h, m.ctx))
        csv = RUNS / "bench" / "densbench" / f"{method}.csv"                 # the bench result, when there is one
        c = pd.read_csv(csv) if csv.exists() else None
        c = c[(c.file == f.stem) & (c.seed == 0)].auroc.mean() if c is not None else float("nan")
        print(f.stem, "split", round(a, 4), "score_stage2", round(b, 4), "bench csv (seed 0)", round(c, 4))
        assert abs(a - b) < 0.01
    print("timing split ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="reglean")
    ap.add_argument("--n", type=int, default=100, help="tables per bench (random, seed 0)")
    ap.add_argument("--benches", default="adbench,oddbench,ovrbench")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    _check(a.method) if a.check else main(a.method, a.n, a.benches.split(","))

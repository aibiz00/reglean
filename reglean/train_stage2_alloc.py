"""Residual curriculum for stage 2: the stage-2 tables are allocated to the
priors in proportion to what the frozen stage 1 misses on them, instead of a hand-chosen mix (train_stage2.dump).

Principle (Section 4.1): the local term learns only from outliers the frozen global part
misses, so stage 2 should be fed the priors where stage 1 leaves outliers unexplained. This is the reweighting step of
boosting, done at the level of data-generating priors.

    probe     every prior of the library: 24 tables, scored by the frozen stage 1 with the per-table calibration of
              ReGlean (held-out train rows R); residual = share of outliers below the 95 % quantile of the scores of R
              (missed at 5 % false-positive rate), also the AUROC  -> <out>/probe.json
    allocate  budget 1,080 tables, n_p proportional to residual_p (floor 1 % per prior)  -> <out>/allocation.json
    dump      the allocated tables (seeds 80,000,000 + i), scored as in train_stage2.dump  -> <out>/synth
    then      python -m reglean.train_stage2 head --out <out>    (the released head code, unchanged)
    reweight  second pass, not used by the final configuration: a missed outlier helps stage 2 only if the local statistic ranks it.
              learnability_p = AUROC of the trained head's local term, missed outliers vs normals, on <src>'s tables;
              weight_p = residual_p * max(learnability_p - 0.5, 0) (floor 1 %); the largest subset of <src>/synth with
              these shares is linked into <out>/synth (no new tables)  -> <out>/allocation.json

Library (19 priors): the 11 stage-1 generators of the encoder, the 6 weak-cue density generators (gen.WEAK_SOURCES), and 2
generators no released model was trained on (rare_combo, gmm_class). Left out on purpose: gen.DENSITY_SUITE (diffuse,
ring, grad, between), whose shapes mirror DensBench kinds, so that DensBench stays an evaluation set.

    PYTHONPATH=. python -m reglean.train_stage2_alloc probe --out runs/reglean/reglean_s2
    PYTHONPATH=. python -m reglean.train_stage2_alloc allocate --out runs/reglean/reglean_s2
    PYTHONPATH=. python -m reglean.train_stage2_alloc dump --out runs/reglean/reglean_s2 --shard 0/3
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import reglean.infer as inf
from reglean import gen
from reglean.paths import CKPT, RUNS
from reglean.train_stage2 import N_TABLES, split
from reglean.train_stage2_ablation import feats_k, progress

LIBRARIES = {
    # h9: the encoder's sources, the density and weak-cue sources, and rare_combo / gmm_class
    "h9": gen.SOURCES + gen.DENSITY_SOURCES + gen.WEAK_SOURCES + ("rare_combo", "gmm_class"),
    # existing: only generators an earlier stage already trained on: the 11 of encoder stage 1, and the released stage 2's
    # dens_diffuse (train_stage2.GLOBAL) and wgrad / wclust (gen.WEAK_SOURCES = the same code, r split into 3 bins of 0.2-2)
    "existing": gen.SOURCES + gen.DENSITY_SOURCES + ("dens_diffuse",) + gen.WEAK_SOURCES,
    # stage1: only the 11 stage-1 generators of the encoder
    "stage1": gen.SOURCES + gen.DENSITY_SOURCES,
    # zb: the 8 generators of gen.ZB_SOURCES; use with --base <stage-1 checkpoint trained on them>
    "zb": gen.ZB_SOURCES,
    # su: the 17 generators a stage 1 trained on uniformly (the encoder's 11 + gen.WEAK_SOURCES); one
    # library for both stages
    "su": gen.SOURCES + gen.DENSITY_SOURCES + gen.WEAK_SOURCES,
}
LIBRARY = LIBRARIES["h9"]
N_PROBE, FLOOR = 24, 0.01
WEAK_PMIN = {"h9": 4, "existing": 8, "stage1": 8, "zb": 4, "su": 4}            # released stage 2 draws wgrad / wclust tables with P 8-64 (train_stage2.dump)
LIB = "h9"
PROBE_SEED = 0                                  # --probe-seed k: probe tables 70,000,000 + 10^6 k + 1000 n + i
SEED = 0                                        # --seed s: stage-2 tables use seeds 80,000,000 + 10^6 s + i (s = 0: as before)
GATE = False                                    # --gate: allocate by missed local outliers (Mindermann et al. 2022 style)
FK = {}                                         # feats_k options; --ctx full: {"ctx": inf.FULL_CTX, "ens": 1} (neighbour statistics over all training rows, up to 20,000)


CONTAM = False


def make(src, i, base):
    """table i of prior src (seed base + i): dict Xtr, Xte, y, R, C, P or None."""
    rng = np.random.default_rng(base + i)
    lo = 32 if src in ("synth_mode", "synth_twohop") else WEAK_PMIN[LIB] if src in gen.WEAK_SOURCES else 4
    P = int(round(np.exp(rng.uniform(np.log(lo), np.log(64)))))
    # --contam: stage-1 context contamination also in stage 2 -- with probability 0.5, 2-10 % of the
    # 1,000 training rows replaced by unlabeled anomalies of the same generator (drawn after P, so P is unchanged; tables
    # without contamination are identical to the default). Off by default (CONTAM = False reproduces the final configuration).
    n_cont = int(round(1000 * rng.uniform(0.02, 0.10))) if CONTAM and rng.random() < 0.5 else 0
    t = gen.table(src, P, 1500, 100 + n_cont, base + i)
    X, A = t["X_in"], t["X_an"]
    if len(A) < 20 + n_cont or len(X) < 1500:
        return None
    X, A = X.copy(), A.copy()
    if n_cont:
        slots = rng.choice(1000, n_cont, replace=False)
        X[slots], A = A[100:100 + n_cont], A[:100]
    ss = StandardScaler().fit(X[:1000])
    Xtr, Xte = ss.transform(X[:1000]), ss.transform(np.r_[X[1000:], A])
    R, C = split(1000)
    return {"Xtr": Xtr, "Xte": Xte, "y": np.r_[np.zeros(len(X) - 1000, int), np.ones(len(A), int)], "R": R, "C": C, "P": P}


def scorer(base):
    if str(base) in ("fomo0d", "outformer", "knn", "dte-np", "tactic"):   # retrained backbones / a frozen detector (Section 5.5): a frozen external scorer through the one the final
        import bench.run as br                  # scoring uses (checkpoint by FOMO_CKPT, or OUTFORMER_CKPT + OUTFORMER_NLAYERS)
        g = br.scorer(str(base))
        return lambda A, B: g(A, B, 0)
    net, pmax = inf.load(base)
    return lambda A, B: inf.score(net, pmax, A, B, np.random.default_rng(0)).mean(0)


def probe(out, base):
    sc = scorer(base)
    res = {}
    for n, src in enumerate(LIBRARY):
        progress(out, "probe", n, len(LIBRARY))
        miss, auc, mloc = [], [], []
        for i in range(N_PROBE):
            t = make(src, 1000 * n + i, 70_000_000 + 1_000_000 * PROBE_SEED)
            if t is None:
                continue
            s, sr = sc(t["Xtr"], t["Xte"]), sc(t["Xtr"][t["C"]], t["Xtr"][t["R"]])
            m = s[t["y"] == 1] < np.quantile(sr, 0.95)
            miss.append(float(m.mean()))
            auc.append(float(roc_auc_score(t["y"], s)))
            if GATE:                                   # missed AND local by the kNN / LOF typing (types_public.types)
                from paper.analysis.types_public import types
                tp = types(t["Xtr"], t["Xte"], t["y"], np.random.default_rng(0))[t["y"] == 1]
                mloc.append(float((m & (tp == 1)).mean()))
        res[src] = {"tables": len(miss), "residual": float(np.mean(miss)) if miss else None, "auroc": float(np.mean(auc)) if auc else None}
        if GATE:
            res[src]["missed_local"] = float(np.mean(mloc)) if mloc else None
        print(src, res[src], flush=True)
    (out / "probe.json").write_text(json.dumps({"base": str(base), "n_probe": N_PROBE, "seeds": "70,000,000 + 1000 n + i",
                                                "residual": "share of outliers below q95 of held-out normal scores", "priors": res}, indent=1))


def allocate(out, budget=N_TABLES):
    pr = json.loads((out / "probe.json").read_text())["priors"]
    key = "missed_local" if GATE else "residual"      # gate: share of outliers missed by stage 1 AND local (kNN / LOF typing)
    r = {k: v[key] for k, v in pr.items() if v.get(key) is not None}
    w = {k: max(v / sum(r.values()), FLOOR) for k, v in r.items()}
    w = {k: v / sum(w.values()) for k, v in w.items()}
    n = {k: int(round(budget * v)) for k, v in w.items()}
    (out / "allocation.json").write_text(json.dumps({"budget": budget, "floor": FLOOR, "by": key, "weights": w, "tables": n}, indent=1))
    for k in sorted(n, key=lambda k: -n[k]):
        print(f"{k:16s} residual {r[k]:.3f}  tables {n[k]}", flush=True)


def reweight(out, src):
    import torch
    from reglean.train_stage2 import Head, load, z
    net, h = Head(), np.load(src / "head.npz")
    for k in ("w1", "b1", "w2", "rk", "ab"):
        getattr(net, k).data = torch.tensor(h[k])
    T, auc = load(src / "synth"), {}
    with torch.no_grad():
        for t in T:
            zl, y = z(net.local(t["F"]), net.local(t["Fr"])).numpy(), t["y"]
            miss = (y == 1) & (t["s"].numpy() < np.quantile(t["sr"].numpy(), 0.95))
            if miss.sum() >= 3:
                m = (y == 0) | miss
                auc.setdefault(t["source"], []).append(roc_auc_score(miss[m], zl[m]))
    res = {k: v["residual"] for k, v in json.loads((src / "probe.json").read_text())["priors"].items()}
    learn = {k: float(np.mean(auc[k])) if k in auc else 0.5 for k in res}
    w = {k: res[k] * max(learn[k] - 0.5, 0) for k in res}
    w = {k: max(v / sum(w.values()), FLOOR) for k, v in w.items()}
    w = {k: v / sum(w.values()) for k, v in w.items()}
    files = {}
    for t in T:
        files.setdefault(t["source"], []).append(t["file"])
    total = min(len(files.get(k, [])) / w[k] for k in w)                 # largest budget the dumped tables can fill
    n = {k: int(total * w[k]) for k in w}
    (out / "synth").mkdir(parents=True, exist_ok=True)
    for k, fs in files.items():
        for f in sorted(fs)[:n[k]]:
            (out / "synth" / f"{f}.npz").symlink_to((src / "synth" / f"{f}.npz").resolve())
    (out / "allocation.json").write_text(json.dumps({"src": str(src), "rule": "residual * max(learnability - 0.5, 0), floor 1%",
                                                     "learnability": learn, "weights": w, "tables": n}, indent=1))
    for k in sorted(n, key=lambda k: -n[k]):
        print(f"{k:16s} residual {res[k]:.3f}  learnability {learn[k]:.3f}  tables {n[k]}", flush=True)


def dump(out, shard, base):
    i0, n0 = map(int, shard.split("/"))
    alloc = json.loads((out / "allocation.json").read_text())["tables"]
    plan = [src for src, k in sorted(alloc.items()) for _ in range(k)]
    plan = [plan[j] for j in np.random.default_rng(0).permutation(len(plan))]   # interleave priors across shards
    sc = scorer(base)
    (out / "synth").mkdir(parents=True, exist_ok=True)
    todo = list(range(i0, len(plan), n0))
    for n, i in enumerate(todo):
        progress(out, f"dump_{i0}of{n0}", n, len(todo))
        o = out / "synth" / f"{i:04d}.npz"
        if o.exists():
            continue
        try:
            t = make(plan[i], i, 80_000_000 + 1_000_000 * SEED)
            if t is None:
                continue
            Xtr, Xte, R, C, y = t["Xtr"], t["Xte"], t["R"], t["C"], t["y"]
            s, sr = sc(Xtr, Xte), sc(Xtr[C], Xtr[R])
            # row gate: w = 0 for outliers stage 1 misses (below q95 of sr)
            # that neither density statistic separates (kNN / LOF type 'neither'); 1 for every other row
            from paper.analysis.types_public import types
            w = np.where((y == 1) & (s < np.quantile(sr, 0.95)) & (types(Xtr, Xte, y, np.random.default_rng(0)) == 2), 0, 1)
            np.savez(o, y=y, source=plan[i], P=t["P"], r=float("nan"), s=s, sr=sr, w=w.astype(np.int8),
                     F=feats_k(Xtr, Xte, np.random.default_rng(0), **FK), Fr=feats_k(Xtr[C], Xtr[R], np.random.default_rng(0), **FK))
            print(i, plan[i], t["P"], flush=True)
        except Exception as e:
            print(i, plan[i], "skipped:", repr(e)[:80], flush=True)
    progress(out, f"dump_{i0}of{n0}", len(todo), len(todo))           # the loop writes n before each table: mark the end


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("probe", "allocate", "dump", "reweight"))
    ap.add_argument("--out", default=str(RUNS / "reglean" / "reglean_s2"))
    ap.add_argument("--base", default=str(CKPT / "reglean_encoder"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--library", choices=tuple(LIBRARIES), default="h9")
    ap.add_argument("--probe-seed", type=int, default=0, help="probe: table seed offset (0 = released)")
    ap.add_argument("--n-probe", type=int, default=24, help="probe: tables per prior")
    ap.add_argument("--seed", type=int, default=0, help="dump: table seed offset")
    ap.add_argument("--gate", action="store_true", help="probe also records missed-and-local share; allocate by it")
    ap.add_argument("--k", type=int, default=10, help="dump: neighbours per row in the local features (Figure 5)")
    ap.add_argument("--ctx", choices=("512", "full"), default="512", help="local features: 512-row context x 8 draws, or all rows once")
    ap.add_argument("--src", default=str(RUNS / "reglean" / "reglean_s2"))
    ap.add_argument("--contam", action="store_true", help="stage-1 context contamination in the stage-2 tables")
    a = ap.parse_args()
    CONTAM = a.contam
    LIB, LIBRARY = a.library, LIBRARIES[a.library]
    FK = {"ctx": inf.FULL_CTX, "ens": 1} if a.ctx == "full" else {}
    if a.k != 10:
        FK["k"] = a.k                                # Figure 5: neighbours per row
    GATE, SEED, PROBE_SEED, N_PROBE = a.gate, a.seed, a.probe_seed, a.n_probe
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"probe": lambda: probe(out, Path(a.base)), "allocate": lambda: allocate(out),
     "dump": lambda: dump(out, a.shard, Path(a.base)), "reweight": lambda: reweight(out, Path(a.src))}[a.step]()

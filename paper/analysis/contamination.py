"""Context contamination (Appendix D.6, Figure 7): TaskBridge protocol, OddBench, CPU.

Per dataset (split_cap, seed 0): a fixed pool of ceil(0.10 * n_context) test anomalies (kept only if the pool is at most
half of the test anomalies); rate r in RATES replaces round(r * n_context) random context rows by the first pool rows
(nested); the test set drops the pool and downsamples normals to the original anomaly ratio (same for every r).
Scores: ReGlean = score_stage2 with the final head and ctx 20,000, computed step by step so that its global and local
components come out of the same pass (same rng order as score_stage2); kNN / LOF averaged over their grids. Masking: share of
test anomalies whose nearest context row is a contaminant.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python paper/analysis/contamination.py run --shard 0/6
    PYTHONPATH=. python paper/analysis/contamination.py report        -> paper/analysis/reports/contamination.md
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "exp" / "cr"
RATES = (0.0, 0.03, 0.05, 0.07, 0.10)
HEAD = ROOT / "checkpoints" / "reglean_stage2" / "head.npz"


def datasets():
    from bench.datasets import BENCHES
    files, split, _, _ = BENCHES["oddbench"]
    keep = []
    for f in files():
        Xtr, Xte, y = split(f, 0)
        pool = math.ceil(0.10 * len(Xtr))
        if 1 <= pool <= 0.5 * y.sum() and len(Xtr) >= 40:
            keep.append(f)
    return keep, split


def cells(Xtr, Xte, y, rng):
    a, n = np.where(y == 1)[0], np.where(y == 0)[0]
    pool = rng.permutation(a)[:math.ceil(0.10 * len(Xtr))]
    rest_a = np.setdiff1d(a, pool)
    ratio = len(a) / len(y)
    n_norm = min(len(n), round(len(rest_a) * (1 - ratio) / ratio))
    test = np.sort(np.r_[rest_a, rng.choice(n, n_norm, replace=False)])
    slots = rng.permutation(len(Xtr))
    for r in RATES:
        c = round(r * len(Xtr))
        Xc = Xtr.copy()
        Xc[slots[:c]] = Xte[pool[:c]]
        is_cont = np.zeros(len(Xtr), bool); is_cont[slots[:c]] = True
        yield r, Xc, is_cont, Xte[test], y[test]


def reglean_parts(net, pmax, head, Xtr, Xte, rng, k=10, lam=None):
    import reglean.infer as inf
    sp = lambda x: np.logaddexp(0, x)
    s = inf.score(net, pmax, Xtr, Xte, rng).mean(0)
    loc = inf._stage2_local(head)
    R, C, sr = inf._held_out(net, pmax, Xtr, rng)
    a = head["ab"]
    lf = (lambda A_, B_: inf.local_feats(A_, B_, rng, ens=1, k=k, ctx=20000)) if lam is None else \
         (lambda A_, B_: local_feats_trust(A_, B_, rng, k=k, ctx=20000, lam=lam))
    zg, zl = inf._z(s, sr), inf._z(loc(lf(Xtr, Xte)), loc(lf(C, R)))
    return {"reglean": sp(abs(a[0]) * zg + a[1]) + sp(abs(a[2]) * zl + a[3]), "global": zg, "local": zl}


def local_feats_trust(A, B, rng, k=10, ctx=20000, lam=0.5):
    """A2: reglean.infer.local_feats (ens = 1) with ZEN's soft cleaning (external/zen/adtabpfn/methods/readout.py
    soft_knn_score): context row j gets w_j = clip(exp(-lam z_j), 1e-3, 1e3), z_j = its leave-one-out mean k-NN distance
    (kdist = our kn) standardised over the context; neighbours are picked by the raw distance and each neighbour distance
    becomes d / w_j, i.e. log d and log(d / kn) both gain lam z_j. Same rng use as local_feats."""
    import torch
    import reglean.infer as inf
    from reglean.graph import chip_graph
    C = A[rng.choice(len(A), min(ctx, len(A)), replace=False)]
    med, sd = inf._med_scale(C)
    zc = inf.to_z(C, med, sd)
    zc, mc = inf.f(np.nan_to_num(zc)), inf.f(np.isfinite(zc), torch.bool)
    kd = chip_graph(zc, mc, zc, mc, k=k)[2]
    lw = (lam * (kd - kd.mean()) / (kd.std(unbiased=False) + 1e-12)).clamp(-math.log(1e3), math.log(1e3))
    out = []
    for i in range(0, len(B), 4096):
        zq = inf.to_z(B[i:i + 4096], med, sd)
        idx, F = chip_graph(inf.f(np.nan_to_num(zq)), inf.f(np.isfinite(zq), torch.bool), zc, mc, kdist=kd, k=k)
        F = F.clone(); F[..., 0] += lw[idx]; F[..., 2] += lw[idx]
        out.append(F)
    F = torch.cat(out)
    if F.shape[1] < k:
        F = torch.cat([F, F[:, -1:].expand(-1, k - F.shape[1], -1)], 1)
    return F.cpu().numpy()


def reglean_sources(net, pmax, head, X0, Xc, Xte, rng, src, k=10):
    """A1: contamination in one source only (src = enc: encoder context; loc: local neighbours; cal: held-out rows R),
    the clean context X0 (same rows, contaminated slots restored) everywhere else. Same R / C indices and rng order as
    reglean_parts, so src covering every source reproduces it."""
    import reglean.infer as inf
    sp = lambda x: np.logaddexp(0, x)
    E, L, Q = (Xc if src in (t, "all") else X0 for t in ("enc", "loc", "cal"))
    s = inf.score(net, pmax, E, Xte, rng).mean(0)
    loc = inf._stage2_local(head)
    p = rng.permutation(len(X0))
    h = min(2000, len(X0) // 2)
    R = Q[p[:h]]
    sr = inf.score(net, pmax, E[p[h:]], R, rng).mean(0)
    a = head["ab"]
    lf = lambda A_, B_: inf.local_feats(A_, B_, rng, ens=1, k=k, ctx=20000)
    zg, zl = inf._z(s, sr), inf._z(loc(lf(L, Xte)), loc(lf(L[p[h:]], R)))
    return {"reglean": sp(abs(a[0]) * zg + a[1]) + sp(abs(a[2]) * zl + a[3]), "global": zg, "local": zl}


def trust_z(Xc, head):
    """V1: each context row's local score from the other half of the context (two-fold cross-scoring, own rng so the
    ReGlean rng order is untouched), standardised by the median / MAD over the context (as the per-table calibration)."""
    import reglean.infer as inf
    rng = np.random.default_rng(1)
    loc, n = inf._stage2_local(head), len(Xc)
    p = rng.permutation(n)
    A, B = p[:n // 2], p[n // 2:]
    lf = lambda P, Q: loc(inf.local_feats(Xc[P], Xc[Q], rng, ens=1, ctx=20000))
    s = np.empty(n)
    s[B], s[A] = lf(A, B), lf(B, A)
    return inf._z(s, s)


def gpu_gate(min_free_gb=16):
    """between tables: release cached GPU blocks and wait until at least min_free_gb is free (shared GPU; no effect on
    results). No-op on the CPU."""
    import torch
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    while torch.cuda.mem_get_info()[0] < min_free_gb * 2 ** 30:
        time.sleep(30)


TAU = 3.0
LAM = 0.5          # A2: ZEN's contaminated-regime lambda (external/zen/configs/focus_contaminated.json), not tuned
# variants evaluated with the ReGlean parts only: name -> (stage-2 head folder, neighbours k); their results are in runs/exp/cr
# (training: reglean.train_stage2_alloc --contam and paper/analysis/stage2_ablations.py head)
VARIANTS = {"v2": (ROOT / "runs" / "reglean" / "s2_contaminated", 10),        # stage-2 contamination
            "k20": (ROOT / "runs" / "reglean" / "ab_k20", 20),                      # head with k = 20 (clean tables)
            "k20c": (ROOT / "runs" / "reglean" / "s2_contaminated_k20", 20)}   # k = 20 + stage-2 contamination


def run_other(shard, method):
    """Another detector under the same protocol (same datasets, cells and rng), scored by
    bench.run.scorer(method) with seed 0 (grid methods: AUROC averaged over the configs).
    Output runs/exp/cr/cr_pfn_<method>_<i>of<k>.csv."""
    from bench.run import scorer
    i, k = map(int, shard.split("/"))
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"cr_pfn_{method}_{i}of{k}.csv"
    done = set(map(tuple, pd.read_csv(dest)[["file", "rate"]].values)) if dest.exists() else set()
    fs, split = datasets()
    fs = fs[i::k]
    fn = scorer(method)
    t0 = time.time()
    for j, f in enumerate(fs):
        gpu_gate(30)
        Xtr, Xte, y = split(f, 0)
        for r, Xc, cont, Xt, yt in cells(Xtr, Xte, y, np.random.default_rng(0)):
            if (f.stem, r) in done:
                continue
            v = fn(Xc, Xt, 0)
            auc = float(np.mean([roc_auc_score(yt, np.nan_to_num(x)) for x in (v if isinstance(v, list) else [v])]))
            pd.DataFrame([{"file": f.stem, "rate": r, method: auc}]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
        (OUT / f"progress_pfn_{method}_{i}of{k}.json").write_text(json.dumps({
            "cmd": f"paper/analysis/contamination.py run --variant pfn --method {method} --shard {shard}",
            "what": f"context contamination {method} {shard}", "done": j + 1, "total": len(fs),
            "note": f"{(time.time() - t0) / (j + 1):.0f}s/dataset", "time": time.strftime("%H:%M:%S")}))


def run(shard, variant="final"):
    import reglean.infer as inf
    from bench.outformer_baselines import scorer
    i, k = map(int, shard.split("/"))
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / (f"cr_{i}of{k}.csv" if variant == "final" else f"cr_{variant}_{i}of{k}.csv")
    done = set(map(tuple, pd.read_csv(dest)[["file", "rate"]].values)) if dest.exists() else set()
    fs, split = datasets()
    fs = fs[i::k]
    net, pmax = inf.load(ROOT / "checkpoints" / "reglean_encoder")
    hdir, kk = VARIANTS.get(variant, (HEAD.parent, 10))
    head = dict(np.load(hdir / "head.npz"))
    grids = {m: scorer(m) for m in ("knn-grid", "lof-grid")}
    t0 = time.time()
    for j, f in enumerate(fs):
        gpu_gate()
        Xtr, Xte, y = split(f, 0)
        for r, Xc, cont, Xt, yt in cells(Xtr, Xte, y, np.random.default_rng(0)):
            if (f.stem, r) in done:
                continue
            row = {"file": f.stem, "rate": r, "n_ctx": len(Xc), "n_cont": int(cont.sum()), "n_test": len(yt), "n_anom": int(yt.sum())}
            if variant == "a1":                                # contamination in one source only (rate 0 = final)
                if r == 0.0:
                    continue
                X0 = next(cells(Xtr, Xte, y, np.random.default_rng(0)))[1]
                for src in ("enc", "loc", "cal"):
                    for m, v in reglean_sources(net, pmax, head, X0, Xc, Xt, np.random.default_rng(0), src).items():
                        row[f"{m}_{src}"] = roc_auc_score(yt, v)
                pd.DataFrame([row]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
                continue
            if variant == "trust":                             # A2: ZEN-style trust weights on neighbour distances
                for m, v in reglean_parts(net, pmax, head, Xc, Xt, np.random.default_rng(0), lam=LAM).items():
                    row[m] = roc_auc_score(yt, v)
                pd.DataFrame([row]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
                continue
            if variant in VARIANTS:                            # another stage-2 head (and k), same protocol
                for m, v in reglean_parts(net, pmax, head, Xc, Xt, np.random.default_rng(0), k=kk).items():
                    row[m] = roc_auc_score(yt, v)
                pd.DataFrame([row]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
                continue
            if variant == "v1":                                # drop context rows with cross-scored local z > TAU
                keep = trust_z(Xc, head) <= TAU
                if keep.sum() < 40:
                    keep[:] = True
                row.update(dropped=int((~keep).sum()), dropped_cont=int((~keep & cont).sum()))
                for m, v in reglean_parts(net, pmax, head, Xc[keep], Xt, np.random.default_rng(0)).items():
                    row[m] = roc_auc_score(yt, v)
                pd.DataFrame([row]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
                continue
            for m, v in reglean_parts(net, pmax, head, Xc, Xt, np.random.default_rng(0)).items():
                row[m] = roc_auc_score(yt, v)
            for m, fn in grids.items():
                v = fn(Xc, Xt, 0)
                row[m] = float(np.mean([roc_auc_score(yt, x) for x in (v if isinstance(v, list) else [v])]))
            nn = NearestNeighbors(n_neighbors=1).fit(Xc)
            row["masked"] = float(cont[nn.kneighbors(Xt[yt == 1], return_distance=False)[:, 0]].mean()) if cont.any() else 0.0
            pd.DataFrame([row]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
        (OUT / f"progress_{variant}_{i}of{k}.json").write_text(json.dumps({
            "cmd": f"paper/analysis/contamination.py run --shard {shard}" + ("" if variant == "final" else f" --variant {variant}"),
            "what": f"context contamination {variant} {shard}", "done": j + 1, "total": len(fs),
            "note": f"{(time.time() - t0) / (j + 1):.0f}s/dataset", "time": time.strftime("%H:%M:%S")}))


def report():
    d = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("cr_[0-9]of*.csv"))])
    full = d.groupby("file").rate.nunique() == len(RATES)
    d = d[d.file.isin(full[full].index)]
    W = d.pivot_table(index="file", columns="rate", values=["reglean", "global", "local", "knn-grid", "lof-grid", "masked"])
    rng = np.random.default_rng(0)
    def ci(v):
        v = np.asarray(v, float)
        b = v[rng.integers(len(v), size=(5000, len(v)))].mean(1)
        return f"{v.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]"
    out = ["# Context contamination (OddBench, TaskBridge protocol, seed 0)", "",
           f"Generated by `paper/analysis/contamination.py report`. {len(W)} datasets with all rates.", "",
           "## Mean AUROC by contamination rate", "", "| method | " + " | ".join(f"{100 * r:.0f}%" for r in RATES) + " |",
           "|---|" + "---:|" * len(RATES)]
    for m in ("reglean", "global", "local", "knn-grid", "lof-grid"):
        out.append(f"| {m} | " + " | ".join(f"{W[m][r].mean():.4f}" for r in RATES) + " |")
    out += ["", f"Masking (share of test anomalies whose nearest context row is a contaminant): " +
            ", ".join(f"{100 * r:.0f}% {W['masked'][r].mean():.3f}" for r in RATES), "",
            "## Drop from 0% [95%]", "", "| method | " + " | ".join(f"{100 * r:.0f}%" for r in RATES[1:]) + " |", "|---|" + "---:|" * (len(RATES) - 1)]
    for m in ("reglean", "global", "local", "knn-grid", "lof-grid"):
        out.append(f"| {m} | " + " | ".join(ci(W[m][r] - W[m][0.0]) for r in RATES[1:]) + " |")
    out += ["", "## Comparisons (difference of drops) [95%]", "", "| comparison | " + " | ".join(f"{100 * r:.0f}%" for r in RATES[1:]) + " |",
            "|---|" + "---:|" * (len(RATES) - 1)]
    drop = lambda m, r: W[m][r] - W[m][0.0]
    for name, a, b in (("ReGlean − kNN (>0: ReGlean drops less)", "reglean", "knn-grid"), ("ReGlean − LOF", "reglean", "lof-grid"),
                       ("local − global (<0: local drops more)", "local", "global")):
        out.append(f"| {name} | " + " | ".join(ci(drop(a, r) - drop(b, r)) for r in RATES[1:]) + " |")
    for name, desc in (("v2", "V2: stage-2 head retrained with stage-1 contamination"), ("k20", "k = 20 neighbours (D.4 head, clean tables)"),
                       ("k20c", "k = 20 neighbours + stage-2 contamination"),
                       ("trust", f"A2: ZEN-style trust weights on neighbour distances (lambda {LAM})")):
        fs_ = sorted(OUT.glob(f"cr_{name}_*of*.csv"))
        if not fs_:
            continue
        v = pd.concat([pd.read_csv(p) for p in fs_])
        V = v.pivot_table(index="file", columns="rate", values=["reglean", "global", "local"])
        common = V.index.intersection(W.index)
        common = [c for c in common if V.loc[c, "reglean"].notna().all()]
        out += ["", f"## {desc} against the final configuration, {len(common)} datasets", "",
                "| | " + " | ".join(f"{100 * r:.0f}%" for r in RATES) + " |", "|---|" + "---:|" * len(RATES)]
        for m in ("reglean", "local"):
            out.append(f"| {name} − final, {m} | " + " | ".join(ci(V[m][r][common] - W[m][r][common]) for r in RATES) + " |")
        out.append(f"| {name} reglean mean | " + " | ".join(f"{V['reglean'][r][common].mean():.4f}" for r in RATES) + " |")
        out.append(f"| {name} − kNN grid | " + " | ".join(ci(V['reglean'][r][common] - W['knn-grid'][r][common]) for r in RATES) + " |")
    a1 = sorted(OUT.glob("cr_a1_*of*.csv"))
    if a1:
        v = pd.concat([pd.read_csv(p) for p in a1]).set_index(["file", "rate"])
        common = sorted(set(v.index.get_level_values(0)) & set(W.index))
        out += ["", f"## A1: contamination in one source only, {len(common)} datasets (drop from the final configuration at 0%)", "",
                "enc = encoder context, loc = local neighbours, cal = held-out calibration rows R; all = the final configuration.", "",
                "| score · source | " + " | ".join(f"{100 * r:.0f}%" for r in RATES[1:]) + " |", "|---|" + "---:|" * (len(RATES) - 1)]
        for m in ("reglean", "global", "local"):
            out.append(f"| {m} · all | " + " | ".join(ci(W[m][r][common] - W[m][0.0][common]) for r in RATES[1:]) + " |")
            for src in ("enc", "loc", "cal"):
                out.append(f"| {m} · {src} | " + " | ".join(
                    ci(v[f"{m}_{src}"].xs(r, level="rate").reindex(common) - W[m][0.0][common]) for r in RATES[1:]) + " |")
    vs = sorted(OUT.glob("cr_v1_*of*.csv"))
    if vs:
        v = pd.concat([pd.read_csv(p) for p in vs])
        V = v.pivot_table(index="file", columns="rate", values=["reglean", "global", "local", "dropped", "dropped_cont", "n_cont"])
        common = V.index.intersection(W.index)
        out += ["", f"## V1 (drop context rows with cross-scored local z > {TAU}) against the final configuration, {len(common)} datasets", "",
                "| | " + " | ".join(f"{100 * r:.0f}%" for r in RATES) + " |", "|---|" + "---:|" * len(RATES)]
        for m in ("reglean", "global", "local"):
            out.append(f"| V1 − final, {m} | " + " | ".join(ci(V[m][r][common] - W[m][r][common]) for r in RATES) + " |")
        out.append("| V1 reglean mean | " + " | ".join(f"{V['reglean'][r][common].mean():.4f}" for r in RATES) + " |")
        out.append("| rows dropped (mean) | " + " | ".join(f"{V['dropped'][r][common].mean():.1f}" for r in RATES) + " |")
        out.append("| contaminants caught | " + " | ".join(
            f"{V['dropped_cont'][r][common].sum() / max(V['n_cont'][r][common].sum(), 1):.2f}" for r in RATES) + " |")
    pf = {}                                            # other detectors, same datasets / cells
    for q in sorted(OUT.glob("cr_pfn_*of*.csv")):
        m = q.stem[len("cr_pfn_"):].rsplit("_", 1)[0]
        pf.setdefault(m, []).append(pd.read_csv(q))
    if pf:
        out += ["", "## Other pretrained detectors", "",
                "Same 240 datasets, cells and draws; seed 0. Mean AUROC by rate, and drop at 10% minus ReGlean's drop "
                "(> 0: the detector drops less than ReGlean) [95%].", "",
                "| method | n | " + " | ".join(f"{100 * r:.0f}%" for r in RATES) + " | drop at 10% | drop − ReGlean drop |",
                "|---|---|" + "---:|" * len(RATES) + "---|---|"]
        for m, parts in pf.items():
            v = pd.concat(parts).drop_duplicates(["file", "rate"]).pivot_table(index="file", columns="rate", values=m)
            v = v.dropna().loc[lambda x: x.index.isin(W.index)]
            if len(v) < len(W):
                out.append(f"| {m} | {len(v)} (incomplete) |" + " |" * (len(RATES) + 2)); continue
            dm, dr = v[0.10] - v[0.0], W["reglean"][0.10] - W["reglean"][0.0]
            out.append(f"| {m} | {len(v)} | " + " | ".join(f"{v[r].mean():.4f}" for r in RATES) + f" | {dm.mean():+.4f} | {ci(dm - dr[v.index])} |")
    (ROOT / "paper" / "analysis" / "reports" / "contamination.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "report", "count"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--variant", default="final", choices=("final", "v1", "v2", "k20", "k20c", "a1", "trust", "pfn"))
    ap.add_argument("--method", default="outformer", help="--variant pfn: a bench.run method (outformer, fomo0d, tabpfn-od, tactic)")
    a = ap.parse_args()
    if a.step == "run" and a.variant == "pfn":
        run_other(a.shard, a.method)
    elif a.step == "run":
        run(a.shard, a.variant)
    elif a.step == "report":
        report()
    else:
        print(len(datasets()[0]))

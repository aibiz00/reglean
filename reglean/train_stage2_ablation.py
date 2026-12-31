"""Variants of stage 2.
reglean/train_stage2.py (the released head) is not changed; this file reuses its pieces.

same data: is the stage-2 data (4/9 stage-1-type + 5/9 weak-cue density tables, train_stage2.dump) needed, or does a
    head trained on tables from the 11 stage-1 (encoder) generators only do as well?
      dump_v11   1,080 tables, generator i % 11 of the encoder's set, seeds 60,000,000 + i (no overlap with the released dump),
                 P log-uniform [4, 64] ([32, 64] for synth_mode / synth_twohop), scored by the frozen encoder -> <out>/synth
      then       python -m reglean.train_stage2 head --out <out>   (the released head code, unchanged)
      crossval   both heads on the validation tables of both dumps (mean per-table AUROC, by family)
multi-stage: does a third (fourth, ...) local stage on top of stage 2 add anything?
      altfeats   local features of an existing dump with another context seed and/or another neighbour count k
                 (tables regenerated exactly as the dump made them; --check: k=10, seed 0 must equal the stored F)
      stage      fit one more local stage (monotone head + its own a, b) with everything before it frozen:
                 S = softplus(a_g z_g + b_g) + softplus(a_l z_l + b_l) [first stage-2 head] + sum of earlier extra stages
                 + softplus(a z + b) [new]. Same split and optimiser as train_stage2.head.
    PYTHONPATH=. python -m reglean.train_stage2_ablation dump_v11 --out runs/reglean/samedata --shard 0/3
    PYTHONPATH=. python -m reglean.train_stage2_ablation altfeats --kind poc --src <train_stage2 dump folder> --k 10 --seed 1
    PYTHONPATH=. python -m reglean.train_stage2_ablation stage --prev "" --feats runs/reglean/feats/k10_s1 --out runs/reglean/stage3_s1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import reglean.infer as inf
from reglean import gen
from reglean.graph import chip_graph
from reglean.paths import CKPT, RUNS
from reglean.train_stage2 import GLOBAL, N_TABLES, DEV, Head, load, loss_fn, split, wclust, wgrad, z

V11 = gen.SOURCES + gen.DENSITY_SOURCES                      # the 11 stage-1 generators of the encoder
REL = CKPT / "reglean_stage2"                                # released stage-2 head (base of the multi-stage runs)


def make_table(i, kind):
    """kind 'poc': table i of the first stage-2 dump (train_stage2.dump, same RNG order); 'v11': table i of dump_v11.
    -> dict(src, P, r, Xtr, Xte, y, R, C) or None (generator gave too few rows)."""
    if kind == "poc":
        rng = np.random.default_rng(50_000_000 + i)
        fam = ("global", "global", "global", "global", "wgrad", "wgrad", "wgrad", "wclust", "wclust")[i % 9]
        P = int(round(np.exp(rng.uniform(np.log(4 if fam == "global" else 8), np.log(64)))))
        r = float(np.exp(rng.uniform(np.log(0.2), np.log(2))))
        if fam == "global":
            src = GLOBAL[(i // 9) % len(GLOBAL)]
            t = gen.table(src, P, 1500, 100, 50_000_000 + i); X, A = t["X_in"], t["X_an"]
        else:
            src = fam
            X, A = (wgrad if fam == "wgrad" else wclust)(P, 1500, 100, r, rng)
    else:
        rng = np.random.default_rng(60_000_000 + i)
        src = V11[i % len(V11)]
        lo = 32 if src in ("synth_mode", "synth_twohop") else 4
        P = int(round(np.exp(rng.uniform(np.log(lo), np.log(64)))))
        r = float("nan")
        t = gen.table(src, P, 1500, 100, 60_000_000 + i); X, A = t["X_in"], t["X_an"]
    if len(A) < 20 or len(X) < 1500:
        return None
    ss = StandardScaler().fit(X[:1000])
    Xtr, Xte = ss.transform(X[:1000]), ss.transform(np.r_[X[1000:], A])
    y = np.r_[np.zeros(len(X) - 1000, int), np.ones(len(A), int)]
    R, C = split(1000)
    return {"src": src, "P": P, "r": r, "Xtr": Xtr, "Xte": Xte, "y": y, "R": R, "C": C}


def feats_k(A, B, rng, k=10, ens=8, ctx=512):
    """train_stage2.feats with the neighbour count k passed to the chip graph (k = 10 gives train_stage2.feats); ctx = context
    rows per draw (all training rows up to 20,000, one draw)."""
    out = 0
    for _ in range(ens):
        C = A[rng.choice(len(A), min(ctx, len(A)), replace=False)]
        med, sd, _ = inf.context_norm_v2(C)
        zc = inf.f(np.nan_to_num(inf.to_z(C, med, sd))); mc = torch.ones_like(zc, dtype=torch.bool)
        kd = chip_graph(zc, mc, zc, mc, k=k)[2]
        fs = []
        for i in range(0, len(B), 4096):
            zq = inf.f(np.nan_to_num(inf.to_z(B[i:i + 4096], med, sd)))
            fs.append(chip_graph(zq, torch.ones_like(zq, dtype=torch.bool), zc, mc, kdist=kd, k=k)[1])
        f = torch.cat(fs)
        if f.shape[1] < k:
            f = torch.cat([f, f[:, -1:].expand(-1, k - f.shape[1], -1)], 1)
        out = out + f.cpu().numpy() / ens
    return out.astype(np.float16)


def progress(out, what, done, total):
    """written next to the outputs and mirrored to runs/exp/stage2/<run>/ (progress
    files; cmd = '--out <out>' matches the running process's arguments."""
    cmd = f"--out {out.relative_to(RUNS.parent) if out.is_relative_to(RUNS.parent) else out}"
    if what.startswith("dump_") and "of" in what:                       # dump shards: one process each
        cmd += " --shard {}/{}".format(*what[5:].split("of"))
    d = json.dumps({"cmd": cmd,
                    "what": f"stage 2 {out.name}: {what}", "done": done, "total": total, "note": out.name, "time": time.strftime("%H:%M:%S")})
    (out / f"progress_{what}.json").write_text(d)
    (m := RUNS / "exp" / "stage2" / out.name).mkdir(parents=True, exist_ok=True)
    (m / f"progress_{what}.json").write_text(d)


def dump_v11(out, shard):
    i0, n0 = map(int, shard.split("/"))
    net, pmax = inf.load(CKPT / "reglean_encoder")
    sc = lambda A, B: inf.score(net, pmax, A, B, np.random.default_rng(0)).mean(0)
    (out / "synth").mkdir(parents=True, exist_ok=True)
    todo = list(range(i0, N_TABLES, n0))
    for n, i in enumerate(todo):
        o = out / "synth" / f"{i:04d}.npz"
        progress(out, f"dump_v11_{i0}of{n0}", n, len(todo))
        if o.exists():
            continue
        try:
            t = make_table(i, "v11")
            if t is None:
                continue
            Xtr, Xte, R, C = t["Xtr"], t["Xte"], t["R"], t["C"]
            np.savez(o, y=t["y"], source=t["src"], P=t["P"], r=t["r"], s=sc(Xtr, Xte), sr=sc(Xtr[C], Xtr[R]),
                     F=feats_k(Xtr, Xte, np.random.default_rng(0)), Fr=feats_k(Xtr[C], Xtr[R], np.random.default_rng(0)))
            print(i, t["src"], t["P"], flush=True)
        except Exception as e:
            print(i, "skipped:", repr(e)[:80], flush=True)


def altfeats(kind, src, out, k, seed, shard, check):
    i0, n0 = map(int, shard.split("/"))
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((src / "synth").glob("*.npz"))[i0::n0]
    for n, f in enumerate(files[:3] if check else files):
        o = out / f.name
        progress(out, f"altfeats_{i0}of{n0}", n, len(files))
        if o.exists() and not check:
            continue
        t = make_table(int(f.stem), kind)
        Xtr, Xte, R, C = t["Xtr"], t["Xte"], t["R"], t["C"]
        F, Fr = feats_k(Xtr, Xte, np.random.default_rng(seed), k), feats_k(Xtr[C], Xtr[R], np.random.default_rng(seed), k)
        if check:
            d = np.load(f)
            print(f.stem, "max |F - stored F|", float(np.abs(F.astype(np.float32) - d["F"].astype(np.float32)).max()),
                  "y equal", bool((d["y"] == t["y"]).all()), flush=True)
        else:
            np.savez(o, F=F, Fr=Fr)


class StageHead(nn.Module):
    """one extra local stage: the monotone head of train_stage2.Head with k neighbour ranks and its own (a, b)."""
    def __init__(self, k):
        super().__init__()
        self.w1, self.b1 = nn.Parameter(torch.randn(16, 2) * 0.5 - 1), nn.Parameter(torch.zeros(16))
        self.w2, self.rk = nn.Parameter(torch.randn(16) * 0.5 - 1), nn.Parameter(torch.zeros(k))
        self.ab = nn.Parameter(torch.tensor([1.0, -3.0]))

    def local(self, F):
        h = torch.tanh(F[..., [2, 0]] @ Fn.softplus(self.w1).T + self.b1) @ Fn.softplus(self.w2)
        return (h * torch.softmax(self.rk, 0)).sum(1)

    def term(self, F, Fr):
        return Fn.softplus(self.ab[0].abs() * z(self.local(F), self.local(Fr)) + self.ab[1])


def released_head():
    h = Head().to(DEV)
    sd = np.load(REL / "head.npz")
    with torch.no_grad():
        for k in ("w1", "b1", "w2", "rk", "ab"):
            getattr(h, k).copy_(torch.tensor(sd[k]))
    return h.eval()


def stage_head(d):
    sd, cfg = np.load(d / "head.npz"), json.loads((d / "config.json").read_text())
    h = StageHead(cfg["k"]).to(DEV)
    with torch.no_grad():
        for k in ("w1", "b1", "w2", "rk", "ab"):
            getattr(h, k).copy_(torch.tensor(sd[k]))
    return h.eval(), Path(cfg["feats"])


def tables(base, feat_dirs):
    """stored dump tables + the extra features of each listed feature folder (keys F1, Fr1, F2, ...)."""
    T = load(base / "synth")
    for j, d in enumerate(feat_dirs, 1):
        keep = []
        for t in T:
            f = d / f"{t['file']}.npz"
            if f.exists():
                e = np.load(f)
                t[f"F{j}"], t[f"Fr{j}"] = torch.tensor(e["F"].astype(np.float32)), torch.tensor(e["Fr"].astype(np.float32))
                keep.append(t)
        T = keep
    return T


def base_score(t, h2, prev):
    with torch.no_grad():
        S = h2({k: t[k] for k in ("s", "sr", "F", "Fr")})
        for j, h in enumerate(prev, 1):
            S = S + h.term(t[f"F{j}"].to(DEV), t[f"Fr{j}"].to(DEV))
    return S


def stage(base, prev_dirs, feats, out, k, seed=0, epochs=30):
    out.mkdir(parents=True, exist_ok=True)
    h2 = released_head()
    prev = [stage_head(d) for d in prev_dirs]
    feat_dirs = [p[1] for p in prev] + [feats]
    T = tables(base, feat_dirs)
    j = len(feat_dirs)
    for t in T:
        t["S0"] = base_score(t, h2, [p[0] for p in prev])
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = rng.permutation(len(T)); nv = int(0.15 * len(T))
    val, tr = [T[i] for i in idx[:nv]], [T[i] for i in idx[nv:]]
    net = StageHead(k).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    fam = lambda t: "global" if t["source"] not in ("wgrad", "wclust") else t["source"]
    S_new = lambda t: t["S0"] + net.term(t[f"F{j}"].to(DEV), t[f"Fr{j}"].to(DEV))

    def evaluate():
        with torch.no_grad():
            r = {"all": [], "global": [], "wgrad": [], "wclust": []}
            for t in val:
                a0, a1 = roc_auc_score(t["y"], t["S0"].cpu().numpy()), roc_auc_score(t["y"], S_new(t).cpu().numpy())
                r["all"].append(a1 - a0); r[fam(t)].append(a1 - a0)
            base_auc = np.mean([roc_auc_score(t["y"], t["S0"].cpu().numpy()) for t in val])
        return base_auc, {k_: (float(np.mean(v)) if v else None) for k_, v in r.items()}
    for ep in range(epochs):
        net.train()
        for n, i in enumerate(rng.permutation(len(tr))):
            loss_fn(S_new(tr[i]), tr[i]["y"]).backward()
            if n % 16 == 15:
                opt.step(); opt.zero_grad()
        net.eval()
        b0, d = evaluate()
        progress(out, "stage", ep + 1, epochs)
        print(f"epoch {ep + 1} val AUROC before {b0:.4f}, gain {d['all']:+.4f} (global {d['global']}, wgrad {d['wgrad']}, wclust {d['wclust']})  a b {net.ab.detach().cpu().numpy().round(2)}", flush=True)
    sd = net.state_dict()
    np.savez(out / "head.npz", **{k_: sd[k_].cpu().numpy() for k_ in ("w1", "b1", "w2", "rk", "ab")})
    (out / "config.json").write_text(json.dumps({"base": str(base), "prev": [str(p) for p in prev_dirs], "feats": str(feats), "k": k,
                                                 "val_auroc_before": round(float(b0), 4), "val_gain": d,
                                                 "ab": net.ab.detach().cpu().numpy().round(3).tolist()}, indent=1))
    print("wrote", out / "head.npz", flush=True)


def crossval(dirs):
    """mean per-table AUROC of each head (stage-2 form, with its own coefficients) on the validation tables of each dump."""
    def head_from(d):
        h = Head().to(DEV)
        sd = np.load(d / "head.npz")
        with torch.no_grad():
            for k in ("w1", "b1", "w2", "rk", "ab"):
                getattr(h, k).copy_(torch.tensor(sd[k]))
        return h.eval()
    heads = {d.name: head_from(d) for d in dirs}
    for dd in dirs:
        T = load(dd / "synth")
        rng = np.random.default_rng(0); idx = rng.permutation(len(T)); val = [T[i] for i in idx[:int(0.15 * len(T))]]
        for name, h in heads.items():
            with torch.no_grad():
                by = {}
                for t in val:
                    f = "global" if t["source"] not in ("wgrad", "wclust") else t["source"]
                    by.setdefault(f, []).append(roc_auc_score(t["y"], h(t).cpu().numpy()))
                    by.setdefault("encoder alone", []).append(roc_auc_score(t["y"], t["s"].numpy()))
            print(f"val of {dd.name} ({len(val)} tables) | head {name}: " + ", ".join(f"{k} {np.mean(v):.4f}" for k, v in by.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("dump_v11", "altfeats", "stage", "crossval"))
    ap.add_argument("--out", default=str(RUNS / "reglean" / "samedata"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--kind", default="poc")
    ap.add_argument("--src", default=str(REL))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--prev", default="", help="stage: comma-separated earlier extra stage folders")
    ap.add_argument("--feats", default="")
    ap.add_argument("--dirs", default="", help="crossval: comma-separated head folders (each with head.npz and synth/)")
    a = ap.parse_args()
    out = Path(a.out)
    if a.step == "dump_v11":
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({"base": str(CKPT / "reglean_encoder"), "tables": N_TABLES, "sources": list(V11),
                                                     "seeds": "60,000,000 + i", "stage2": "python -m reglean.train_stage2_ablation dump_v11"}, indent=1))
        dump_v11(out, a.shard)
    elif a.step == "altfeats":
        altfeats(a.kind, Path(a.src), out, a.k, a.seed, a.shard, a.check)
    elif a.step == "stage":
        stage(REL, [Path(p) for p in a.prev.split(",") if p], Path(a.feats), out, a.k)
    else:
        crossval([Path(p) for p in a.dirs.split(",")])

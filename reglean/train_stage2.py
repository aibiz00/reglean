"""ReGlean stage 2: the local evidence head on top of the frozen encoder.

Stage 1 is the encoder itself (python -m reglean.train, README "Training"; released as checkpoints/reglean_encoder). Stage 2 reads it
frozen (--base) and never changes its weights. Two steps (the README runs both):
  dump    1,080 synthetic tables (4/9 encoder sources, 3/9 wgrad, 2/9 wclust; P 4-64), each scored by the encoder:
          s / sr = encoder chip logit of the test rows / of held-out train normals R scored from the other train rows C,
          F / Fr = chip-graph edge features of the same rows (context 512, mean over 8 contexts)  -> <out>/synth/*.npz
  head    the monotone local head (74 parameters) + noisy-OR coefficients (4), trained on 85% of the tables (30 epochs,
          class-balanced BCE per table)  -> <out>/head.npz, read by reglean.infer.score_stage2
Re-running this code gives the same head to 7e-7 (2 of the 1,080 tables get an encoder logit up to 0.003 apart), and the same
benchmark AUROC to 1e-5 except on tables whose normal rows nearly all tie (MAD ~ 0: the 1e-6 floor of score_stage2's
standardisation magnifies 1e-7 differences; 16 of 2,286 OvRBench rows, up to 0.01). Default output: runs/reglean/stage2, so a
re-run never overwrites the released head.
    python -m reglean.train_stage2 dump --shard 0/6 [--base checkpoints/reglean_encoder] [--out runs/reglean/stage2]   (shards 0-5)
    python -m reglean.train_stage2 head [--out runs/reglean/stage2]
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

GLOBAL = ("structure_scm", "measure_scm", "prob_copula", "dep_copula", "gmm", "synth_group", "dens_mix", "dens_local", "dens_rel", "dens_diffuse")
N_TABLES, DEV = 1080, "cuda"


# ---- dump  ----

def feats(A, B, rng, ens=8, k=10):
    out = 0
    for _ in range(ens):
        C = A[rng.choice(len(A), min(512, len(A)), replace=False)]
        med, sd, _ = inf.context_norm_v2(C)
        zc = inf.f(np.nan_to_num(inf.to_z(C, med, sd))); mc = torch.ones_like(zc, dtype=torch.bool)
        kd = chip_graph(zc, mc, zc, mc)[2]
        fs = []
        for i in range(0, len(B), 4096):
            zq = inf.f(np.nan_to_num(inf.to_z(B[i:i + 4096], med, sd)))
            fs.append(chip_graph(zq, torch.ones_like(zq, dtype=torch.bool), zc, mc, kdist=kd)[1])
        f = torch.cat(fs)
        if f.shape[1] < k:                                           # tiny context: repeat the farthest neighbour
            f = torch.cat([f, f[:, -1:].expand(-1, k - f.shape[1], -1)], 1)
        out = out + f.cpu().numpy() / ens
    return out.astype(np.float16)


def split(n, seed=0):
    p = np.random.default_rng(seed).permutation(n); h = min(2000, n // 2)
    return p[:h], p[h:]


def wgrad(P, n_in, n_an, r, rng):
    W, ph, fr = rng.normal(size=(3, P)), rng.uniform(0, 2 * np.pi, (3, 1)), rng.uniform(0.3, 1.5, (3, 1))
    cen = lambda t: r / np.sqrt(3) * (np.sin(2 * np.pi * fr * t[None] + ph).T @ W)
    kn = rng.uniform(np.log(0.05), 0, 5)
    sd = lambda t: np.exp(np.interp(t, np.linspace(0, 1, 5), kn))
    t = rng.uniform(0, 1, n_in)
    X = cen(t) + sd(t)[:, None] * rng.normal(size=(n_in, P))
    g = np.linspace(0, 1, 2001)
    ta = rng.choice(g[sd(g) <= np.quantile(sd(g), 0.3)], n_an)
    sa = np.minimum(sd(ta) * rng.uniform(3, 6, n_an), sd(g).max())
    return X, cen(ta) + sa[:, None] * rng.normal(size=(n_an, P))


def wclust(P, n_in, n_an, r, rng):
    K = int(rng.integers(3, 7))
    c, sd = rng.normal(0, r, (K, P)), np.exp(rng.uniform(np.log(0.05), 0, K))
    j = rng.integers(K, size=n_in)
    X = c[j] + sd[j, None] * rng.normal(size=(n_in, P))
    a = rng.choice(np.argsort(sd)[:max(1, K // 2)], n_an)
    s = np.minimum(sd[a] * rng.uniform(3, 6, n_an), sd.max())
    return X, c[a] + s[:, None] * rng.normal(size=(n_an, P))


def dump(out, shard, base):
    i0, n0 = map(int, shard.split("/"))
    if str(base) in ("outformer", "fomo0d"):        # stage-2 head on a frozen scorer: an external global scorer instead
        from bench.run import scorer                 # of the encoder (run with the PFN python)
        g = scorer(str(base))
        sc = lambda A, B: g(A, B, 0)
    else:
        net, pmax = inf.load(base)
        sc = lambda A, B: inf.score(net, pmax, A, B, np.random.default_rng(0)).mean(0)
    (out / "synth").mkdir(parents=True, exist_ok=True)
    for i in range(i0, N_TABLES, n0):
        o = out / "synth" / f"{i:04d}.npz"
        if o.exists():
            continue
        rng = np.random.default_rng(50_000_000 + i)
        fam = ("global", "global", "global", "global", "wgrad", "wgrad", "wgrad", "wclust", "wclust")[i % 9]
        P = int(round(np.exp(rng.uniform(np.log(4 if fam == "global" else 8), np.log(64)))))
        r = float(np.exp(rng.uniform(np.log(0.2), np.log(2))))
        try:
            if fam == "global":
                src = GLOBAL[(i // 9) % len(GLOBAL)]
                t = gen.table(src, P, 1500, 100, 50_000_000 + i); X, A = t["X_in"], t["X_an"]
            else:
                src = fam
                X, A = (wgrad if fam == "wgrad" else wclust)(P, 1500, 100, r, rng)
            if len(A) < 20 or len(X) < 1500:
                continue
            ss = StandardScaler().fit(X[:1000])
            Xtr, Xte = ss.transform(X[:1000]), ss.transform(np.r_[X[1000:], A])
            y = np.r_[np.zeros(len(X) - 1000, int), np.ones(len(A), int)]
            R, C = split(1000)
            np.savez(o, y=y, source=src, P=P, r=r,
                     s=sc(Xtr, Xte), sr=sc(Xtr[C], Xtr[R]),
                     F=feats(Xtr, Xte, np.random.default_rng(0)), Fr=feats(Xtr[C], Xtr[R], np.random.default_rng(0)))
            print(i, src, P, round(r, 2), flush=True)
        except Exception as e:
            print(i, fam, P, "skipped:", repr(e)[:80], flush=True)


# ---- head (variant mono, seed 0) ----

def load(d):
    T = []
    for f in sorted(d.glob("*.npz")):
        d_ = np.load(f)
        if len(d_["sr"]) < 20:
            continue
        T.append({"file": f.stem, "source": str(d_["source"]), "P": int(d_["P"]), "r": float(d_["r"]), "y": d_["y"],
                  "w": d_["w"] if "w" in d_ else np.ones(len(d_["y"]), np.int8),
                  **{k: torch.tensor(d_[k].astype(np.float32)) for k in ("s", "sr", "F", "Fr")}})
    return T


def z(x, ref):
    med = ref.median()
    return (x - med) / (1.4826 * (ref - med).abs().median() + 1e-6)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        # phi / rho are unused by the monotone head; created anyway so the torch RNG (and so w1, w2) matches the original stage-2 code
        self.phi = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 32))
        self.rho = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.ab = nn.Parameter(torch.tensor([1.0, -3.0, 1.0, -3.0]))               # a_g, b_g, a_l, b_l
        self.w1, self.b1 = nn.Parameter(torch.randn(16, 2) * 0.5 - 1), nn.Parameter(torch.zeros(16))
        self.w2, self.rk = nn.Parameter(torch.randn(16) * 0.5 - 1), nn.Parameter(torch.zeros(10))

    def local(self, F):                                     # softplus(raw) >= 0 weights, tanh units: increasing in both inputs
        h = torch.tanh(F[..., [2, 0]] @ Fn.softplus(self.w1).T + self.b1) @ Fn.softplus(self.w2)      # (n, 10)
        return (h * torch.softmax(self.rk, 0)).sum(1)

    def forward(self, t):
        """-> score = -log(1 - p) (n_test,)"""
        l, lr = self.local(t["F"].to(DEV)), self.local(t["Fr"].to(DEV))
        zl, zg = z(l, lr), z(t["s"].to(DEV), t["sr"].to(DEV))
        a = self.ab.abs()                                                            # the slopes a_g, a_l stay positive
        return Fn.softplus(a[0] * zg + self.ab[1]) + Fn.softplus(a[2] * zl + self.ab[3])


def loss_fn(score, y, w=None):
    """class-balanced BCE per table; w (row gate): outliers with w = 0 are left out of the
    positive mean (stage 1 missed them and no density statistic separates them)."""
    p = (1 - torch.exp(-score)).clamp(1e-6, 1 - 1e-6)
    pos = torch.tensor((y == 1) & (w != 0) if w is not None else y == 1, device=DEV)
    y = torch.tensor(y, device=DEV, dtype=torch.float32)
    b = Fn.binary_cross_entropy(p, y, reduction="none")
    return 0.5 * ((b[pos].mean() if pos.any() else 0 * b.sum()) + b[y == 0].mean())


def head(out, seed=0, epochs=30, rowgate=False):
    def progress(done, note):                                        # progress files under runs/exp/stage2/<run>/
        d = json.dumps({"cmd": f"--out {out.relative_to(RUNS.parent) if out.is_relative_to(RUNS.parent) else out}",
                        "what": f"stage 2 {out.name}: local head", "done": done, "total": epochs, "note": note, "time": time.strftime("%H:%M:%S")})
        (out / "progress_head.json").write_text(d)
        (m := RUNS / "exp" / "stage2" / out.name).mkdir(parents=True, exist_ok=True)
        (m / "progress_head.json").write_text(d)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    S = load(out / "synth")
    idx = rng.permutation(len(S)); nv = int(0.15 * len(S))
    val, tr = [S[i] for i in idx[:nv]], [S[i] for i in idx[nv:]]
    net = Head().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    steps = 0
    for ep in range(epochs):
        net.train()
        for k, i in enumerate(rng.permutation(len(tr))):
            loss_fn(net(tr[i]), tr[i]["y"], tr[i]["w"] if rowgate else None).backward()
            if k % 16 == 15:                                         # one optimiser step per 16 tables
                opt.step(); opt.zero_grad(); steps += 1
        net.eval()
        with torch.no_grad():
            a = np.mean([roc_auc_score(t["y"], net(t).cpu().numpy()) for t in val])
        print(f"epoch {ep + 1} val AUROC {a:.4f}  a_g b_g a_l b_l {net.ab.detach().cpu().numpy().round(2)}", flush=True)
        progress(ep + 1, f"epoch {ep + 1}/{epochs}, validation AUROC {a:.4f}")
    sd = net.state_dict()
    np.savez(out / "head.npz", **{k: sd[k].cpu().numpy() for k in ("w1", "b1", "w2", "rk", "ab")})
    cfg = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    (out / "config.json").write_text(json.dumps({**cfg, "head_seed": seed, "rowgate": rowgate, "epochs": epochs, "steps": steps, "val_auroc": round(float(a), 4)}, indent=1))
    print("wrote", out / "head.npz", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("dump", "head"))
    ap.add_argument("--out", default=str(RUNS / "reglean" / "stage2"))
    ap.add_argument("--base", default=str(CKPT / "reglean_encoder"), help="dump: stage-1 checkpoint folder (frozen), or outformer / fomo0d (stage-2 head on a frozen scorer)")
    ap.add_argument("--shard", default="0/1", help="dump: i/n, every n-th table from i")
    ap.add_argument("--seed", type=int, default=0, help="head: torch / split seed")
    ap.add_argument("--rowgate", action="store_true", help="head: leave gated outliers (w = 0) out of the positive loss")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.step == "dump":
        (out / "config.json").write_text(json.dumps({"base": a.base, "tables": N_TABLES, "stage2": "python -m reglean.train_stage2"}, indent=1))
        dump(out, a.shard, Path(a.base))
    else:
        head(out, seed=a.seed, rowgate=a.rowgate)

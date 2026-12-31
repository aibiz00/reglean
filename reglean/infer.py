"""ReGlean encoder inference on a real table (one code path for every benchmark).

A table is scored by an ensemble of 8 members. Each member reads a column group of at most pmax columns (the checkpoint's
config) and its own context of min(512, n_train) random train normals; the score is the mean chip logit over members.
  P <= pmax   8 members, all columns, different contexts (row bagging)
  P >  pmax   k = ceil(P / pmax) groups per round, rounds = ceil(8 / k): columns ordered by average-linkage clustering of
              1 - |Spearman| on the train normals and cut into k contiguous blocks with a random offset per round, so
              strongly related columns share a group.
Encoders with config hist > 0 (the released one included) also read history evidence: each cell's rank among all train normals of its column (hist_feat).

    net, pmax = load("checkpoints/reglean_encoder")
    s = score(net, pmax, Xtr, Xte, np.random.default_rng(seed)).mean(0)      # larger = more anomalous
"""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from reglean.graph import build, chip_graph
from reglean.net import Net

CHUNK = 2048
THREADS = int(os.environ.get("REGLEAN_THREADS", 1))               # members scored concurrently (same scores). 1 is fastest on a
_POOL = ThreadPoolExecutor(THREADS) if THREADS > 1 else None     # free GPU: 2 took 1.35 times as long; try 2 on a busy GPU


def pmap(fn, items):
    """map in the member pool (no_grad in every worker: grad mode is per thread) or serially."""
    def run(a):
        with torch.no_grad():
            return fn(a)
    return list(_POOL.map(run, items)) if _POOL is not None else [run(a) for a in items]
CTX_ROWS = 512                                                   # encoder context rows per member (default 512)
ZCLIP = 10.0                                                     # z clip of every model input
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def context_norm(C: np.ndarray):
    """C (K,P) raw context with NaN -> (med, scale, stats (P, n_stat)) from the context only."""
    full = not np.isnan(C).any()                                 # no missing cell: plain numpy, same values, faster
    med = np.median(C, 0) if full else np.nanmedian(C, 0)
    q = (np.quantile if full else np.nanquantile)(C, [0.01, 0.05, 0.25, 0.75, 0.95, 0.99], 0)
    s = (q[3] - q[2]) / 1.349
    sd = np.std(C, 0) if full else np.nanstd(C, 0)
    s = np.where(s > 1e-12, s, np.where(sd > 1e-12, sd, 1.0))
    zq = (q - med) / s
    n_obs = np.isfinite(C).sum(0)
    if full:
        uniq = (1 + (np.diff(np.sort(C, 0), axis=0) != 0).sum(0)) / np.maximum(n_obs, 1)
    else:
        uniq = np.array([len(np.unique(c[np.isfinite(c)])) for c in C.T]) / np.maximum(n_obs, 1)
    stats = np.stack([*np.clip(zq, -ZCLIP, ZCLIP) / 3, 1 - n_obs / len(C), uniq,
                      np.sign(med) * np.log10(1 + np.abs(med)) / 3, np.log10(s) / 3], 1)
    return med, s, np.nan_to_num(stats).astype(np.float32)


def _med_scale(C):
    """(med, scale) exactly as context_norm computes them, without its card statistics (local_feats needs only these two;
    the unused quantiles, sort and unique counts took about half of local_feats' time)."""
    full = not np.isnan(C).any()
    med = np.median(C, 0) if full else np.nanmedian(C, 0)
    q = (np.quantile if full else np.nanquantile)(C, [0.01, 0.05, 0.25, 0.75, 0.95, 0.99], 0)
    s = (q[3] - q[2]) / 1.349
    sd = np.std(C, 0) if full else np.nanstd(C, 0)
    return med, np.where(s > 1e-12, s, np.where(sd > 1e-12, sd, 1.0))


def to_z(X, med, s):
    return np.clip((X - med) / s, -ZCLIP, ZCLIP)


def hist_sorted(Zh, dev=None):
    """the sorted measured history values of each column; hist_feat takes this in place of Zh, so a context that
    scores many query chunks sorts its history once. dev=None: a list of numpy arrays (training data workers);
    dev given: (P, Nh) float64 tensor on dev with unmeasured values as +inf at the end, and the counts (P,) -- hist_feat
    then finds the positions there (exact comparisons, same ranks) and does the arithmetic in numpy as before."""
    if dev is None:
        return [np.sort(c[np.isfinite(c)]) for c in Zh.T]
    t = torch.as_tensor(np.ascontiguousarray(Zh.T), dtype=torch.float64, device=dev)
    fin = torch.isfinite(t)
    return torch.sort(torch.where(fin, t, torch.inf), 1).values, fin.sum(1).cpu().numpy()


def _hist_feat_dev(Z, s, n):
    ok = np.isfinite(Z)
    x = torch.as_tensor(np.ascontiguousarray(np.where(ok, Z, 0.0).T), dtype=torch.float64, device=s.device)
    lo = torch.searchsorted(s, x).cpu().numpy().T
    hi = torch.searchsorted(s, x, right=True).cpu().numpy().T
    out = np.zeros(Z.shape + (2,), np.float32)
    for j in np.flatnonzero(n > 0):                                  # same per-column arithmetic as the numpy path
        o, nj = ok[:, j], n[j]
        r = lo[o, j] + (hi[o, j] - lo[o, j]) / 2
        out[o, j, 0] = 2 * r / nj - 1
        out[o, j, 1] = -np.log((np.minimum(r, nj - r) + 0.5) / (nj + 1)) / np.log(nj + 1)
    return out


def hist_feat(Z, Zh):
    """History evidence: z values Z (R, P) against a long history Zh (Nh, P) of the
    same table, per column -> (R, P, 2) float32: 2u - 1 with u the mid-rank position among the measured history values, and
    extremeness -log((min(rank, n - rank) + 0.5) / (n + 1)) / log(n + 1) (0 in the middle, ~1 beyond every history value).
    Unmeasured cells and columns without history get 0. Zh may be hist_sorted(Zh)."""
    if isinstance(Zh, tuple):
        return _hist_feat_dev(Z, *Zh)
    Hs = Zh if isinstance(Zh, list) else hist_sorted(Zh)
    out = np.zeros(Z.shape + (2,), np.float32)
    for j in range(Z.shape[1]):
        h = Hs[j]
        n, x = len(h), Z[:, j]
        ok = np.isfinite(x)
        if n == 0 or not ok.any():
            continue
        lo, hi = np.searchsorted(h, x[ok]), np.searchsorted(h, x[ok], side="right")
        r = lo + (hi - lo) / 2
        out[ok, j, 0] = 2 * r / n - 1
        out[ok, j, 1] = -np.log((np.minimum(r, n - r) + 0.5) / (n + 1)) / np.log(n + 1)
    return out

def context_norm_v2(C, norm="iqr"):
    """context_norm; norm "deg": columns whose IQR is 0 (one value holds the middle half) get scale
    0.1 sd, so their minority values reach large z instead of ~3 and the value itself says "rare"."""
    med, s, stats = context_norm(C)
    if norm == "deg":
        q = np.nanquantile(C, [0.25, 0.75], 0)
        sd = np.nanstd(C, 0)
        s = np.where((q[1] - q[0] < 1e-12) & (sd > 1e-12), 0.1 * sd, s)
    return med, s, stats


def load(path, ckpt="model.pt"):
    """checkpoint folder (config.json + model.pt) -> (net in eval mode, pmax)."""
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    net = Net(d=cfg["d"], layers=cfg["layers"], chip_graph=cfg.get("chip_graph", False),
              rank=cfg.get("rank", False), pop_summary=cfg.get("pop_summary", False),
              pop_dens=cfg.get("pop_dens", False),
              qgate=[int(l) for l in filter(None, cfg.get("qgate", "").split(","))],
              pop_marg=cfg.get("pop_marg", False), pop_nbr=cfg.get("pop_nbr", False),
              chip_prepop=cfg.get("chip_prepop", False), hist=cfg.get("hist", 0) > 0, evid=cfg.get("evid", False), evid_rep=cfg.get("evid_rep", False)).to(DEV).eval()
    net.load_state_dict(torch.load(path / ckpt, map_location=DEV))
    net.norm = cfg.get("norm", "iqr")
    net.evid_norm = cfg.get("evid_norm", False)
    for l in filter(None, cfg.get("qoff_pop", "").split(",")):
        net.layers[int(l)].off = {"pop"}
    for lyr in net.layers:                                                       # paper A1-A3: trained without these axes
        lyr.drop = set(filter(None, cfg.get("axis_off", "").split(",")))
    return net, cfg["pmax"]


f = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=DEV)


@torch.no_grad()
def scorer(net, ctx, hist=None, cal=None):
    """context -> query(X, hide=None) returning the net outputs as numpy, z of X. hist: long history rows of the same table
    for a history-evidence model (train.hist_feat); None = the context itself. cal: stage-2 calibration rows (normals of
    the table that are not in the context); without them a net with the evidence head returns its global logit alone."""
    med, sd, stats = context_norm_v2(ctx, getattr(net, "norm", "iqr"))
    idx, feat = build(ctx, M=8, R=4, rng=np.random.default_rng(0))
    zc = to_z(ctx, med, sd)
    zh = to_z(ctx if hist is None else hist, med, sd) if net.hist is not None else None
    hs = hist_sorted(zh, DEV) if zh is not None else None
    ev = lambda z: f(hist_feat(z, hs)) if hs is not None else None
    c = net.encode(f(np.nan_to_num(zc)), f(np.isfinite(zc), torch.bool), f(stats), f(idx, torch.long), f(feat), evc=ev(zc))
    if cal is not None and getattr(net, "evid", False):
        zk = to_z(cal, med, sd)
        net.calibrate(c, f(np.nan_to_num(zk)), f(np.isfinite(zk), torch.bool), ev(zk))

    def q(X, hide=None):
        z = to_z(X, med, sd)
        vis = f(np.isfinite(z), torch.bool)
        o = net.query(f(np.nan_to_num(z)), vis, f(hide, torch.bool) if hide is not None else torch.zeros_like(vis), c, evq=ev(z))
        o = {k: v.detach().cpu().numpy() for k, v in o.items()}
        o["cell"] = np.where(np.isfinite(z), o["cell"], np.nan)
        return o, z
    return q


def corr_order(X, rng):
    """column order from average-linkage clustering of 1 - |Spearman| (at most 2,000 rows); constant columns last."""
    X = X[rng.permutation(len(X))[:2000]]
    live = X.std(0) > 1e-12
    o = np.flatnonzero(live)
    if live.sum() > 2:
        R = np.nan_to_num(spearmanr(X[:, live]).correlation)
        D = 1 - np.abs(R)
        np.fill_diagonal(D, 0)
        o = o[leaves_list(linkage(squareform(np.clip((D + D.T) / 2, 0, None), checks=False), "average"))]
    return np.r_[o, np.flatnonzero(~live)]


def groups(Xtr, pmax, rng, ens, cols):
    P = Xtr.shape[1]
    if P <= pmax:
        return [np.arange(P)] * ens
    k = math.ceil(P / pmax)
    order = corr_order(Xtr, rng) if cols == "corr" else None
    out = []
    for _ in range(math.ceil(ens / k)):
        perm = rng.permutation(P) if cols == "random" else np.roll(order, int(rng.integers(P)))
        out += [np.sort(g) for g in np.array_split(perm, k)]
    return out


@torch.no_grad()
def score(net, pmax, Xtr, Xte, rng, ens=8, cols="corr"):
    """-> member logits (members, n_test)."""
    n = len(Xtr)
    ncal = min(256, n // 4) if getattr(net, "evid", False) and n >= 40 else 0     # stage 2: calibration rows, kept out of the context
    args = []
    for g in groups(Xtr, pmax, rng, ens, cols):                      # all random draws here, in the original order
        if ncal:
            p = rng.permutation(n)
            args.append((g, Xtr[p[ncal:ncal + min(CTX_ROWS, n - ncal)]][:, g], Xtr[p[ncal:]][:, g], Xtr[p[:ncal]][:, g]))
        else:
            args.append((g, Xtr[rng.choice(n, min(CTX_ROWS, n), replace=False)][:, g], Xtr[:, g], None))   # history = all train normals

    def member(a):
        g, ctx, hist, cal = a
        q = scorer(net, ctx, hist, cal=cal)
        return np.concatenate([q(Xte[i:i + CHUNK][:, g])[0]["chip"] for i in range(0, len(Xte), CHUNK)])
    return np.array(pmap(member, args))


def _rep_ratio(Q, R=None):
    """mean over the 10 nearest rows of R of log(d / kn) in representation space (graph.chip_graph, every dimension
    measured; kn = the neighbour's own 10-NN mean distance within R). R None: the rows of Q against each other, self
    excluded (the calibration rows' own scores)."""
    if R is None:
        m = torch.ones_like(Q, dtype=torch.bool)
        return chip_graph(Q, m, Q, m)[1][..., 2].mean(1)
    mq, mr = torch.ones_like(Q, dtype=torch.bool), torch.ones_like(R, dtype=torch.bool)
    return chip_graph(Q, mq, R, mr, kdist=chip_graph(R, mr, R, mr)[2])[1][..., 2].mean(1)


@torch.no_grad()
def score_rep(net, pmax, Xtr, Xte, rng, ens=8, ab=(1.0, -3.0, 1.0, -3.0), s0=0.3, ncal=256):
    """Stage 2, 'one representation, two readouts': per member, the
    calibration rows (train normals kept out of the context, min(ncal, n / 4)) go through the same query pass as the test
    rows. Global evidence = the chip logit; local evidence = how sparse the row's last-layer chip representation g sits
    among the calibration rows' g (_rep_ratio, no parameters). Both standardised on the calibration rows (median, MAD with
    floor s0), combined by the fixed noisy-OR of Net.combine. Any checkpoint (no evidence head needed). -> (n_test,)"""
    n = len(Xtr)
    nc = min(ncal, n // 4) if n >= 40 else 0
    if not nc:
        return score(net, pmax, Xtr, Xte, rng, ens).mean(0)
    net.return_g = True
    sp = lambda x: np.logaddexp(0, x)
    zs = lambda x, r: (x - np.median(r)) / np.sqrt((1.4826 * np.median(np.abs(r - np.median(r)))) ** 2 + s0 ** 2)
    S = []
    try:
        for g in groups(Xtr, pmax, rng, ens, "corr"):
            p = rng.permutation(n)
            q = scorer(net, Xtr[p[nc:nc + min(512, n - nc)]][:, g], Xtr[p[nc:]][:, g])
            run = lambda X: [q(X[i:i + CHUNK][:, g])[0] for i in range(0, len(X), CHUNK)]
            oc, ot = run(Xtr[p[:nc]]), run(Xte)
            gc = f(np.concatenate([o["g"] for o in oc]))
            gt = f(np.concatenate([o["g"] for o in ot]))
            lc, lt = _rep_ratio(gc).cpu().numpy(), _rep_ratio(gt, gc).cpu().numpy()
            cc, ct = np.concatenate([o["chip"] for o in oc]), np.concatenate([o["chip"] for o in ot])
            S.append(sp(ab[0] * zs(ct, cc) + ab[1]) + sp(ab[2] * zs(lt, lc) + ab[3]))
    finally:
        net.return_g = False
    return np.mean(S, 0)


FULL_CTX = 20000   # neighbour statistics over all training rows (up to 20,000): context = all train rows up to this cap, one draw (as the kNN union's cap)


def _self_kdist(zc, mc, k, B=1024):
    """chip_graph(zc, mc, zc, mc, k)[2] computed in row blocks (CPU memory)."""
    from reglean.graph import chip_d2
    out = []
    kk = min(k, zc.shape[0] - 1)
    for i in range(0, len(zc), B):
        d2, share = chip_d2(zc[i:i + B], mc[i:i + B], zc, mc)
        d2 = torch.where(share > 0, d2, torch.full_like(d2, 1e6))
        r = torch.arange(d2.shape[0]); d2[r, r + i] = float("inf")
        out.append(torch.topk(d2, kk, 1, largest=False)[0].sqrt().mean(1))
    return torch.cat(out)


def local_feats(A, B, rng, ens=8, k=10, ctx=512):
    """the model's own chip-graph input for the rows of B, no network: (len(B), k, 5) = log d, log kn, log(d / kn), rank,
    co-measured share of the k nearest context rows in distance order (graph.chip_graph; d = distance to the neighbour,
    kn = that neighbour's own mean k-NN distance). Context = min(512, len(A)) random rows of A, mean over `ens` contexts;
    all columns."""
    out = 0
    for _ in range(ens):
        C = A[rng.choice(len(A), min(ctx, len(A)), replace=False)]
        med, sd = _med_scale(C)                                          # = context_norm_v2(C)[:2] (norm iqr)
        zc = to_z(C, med, sd)
        zc, mc = f(np.nan_to_num(zc)), f(np.isfinite(zc), torch.bool)          # missing cells are left out of the distances
        kd = _self_kdist(zc, mc, k)                                      # chunked (memory), same values as chip_graph(...)[2]
        F = torch.cat([chip_graph(f(np.nan_to_num(zq)), f(np.isfinite(zq), torch.bool), zc, mc, kdist=kd, k=k)[1]
                       for zq in (to_z(B[i:i + 1024], med, sd) for i in range(0, len(B), 1024))])
        if F.shape[1] < k:                                           # tiny context: repeat the farthest neighbour
            F = torch.cat([F, F[:, -1:].expand(-1, k - F.shape[1], -1)], 1)
        out = out + F.cpu().numpy() / ens
    return out


def local_ratio(A, B, rng, ens=8):
    """local_feats reduced to one number per row: the mean over the 10 neighbours of log(d / kn)."""
    return local_feats(A, B, rng, ens)[..., 2].mean(1)


def _held_out(net, pmax, Xtr, rng):
    """R = min(2000, n / 2) random train rows and the other rows C; -> R, C, encoder score of R from C"""
    p = rng.permutation(len(Xtr))
    h = min(2000, len(Xtr) // 2)
    R, C = Xtr[p[:h]], Xtr[p[h:]]
    return R, C, score(net, pmax, C, R, rng).mean(0)


_z = lambda x, ref: (x - np.median(ref)) / (np.median(np.abs(ref - np.median(ref))) * 1.4826 + 1e-6)


def score_local(net, pmax, Xtr, Xte, rng):
    """Encoder score combined with local_ratio: max(z_global, z_local), 'unusual for the whole table or unusual for its
    neighbours'. Each evidence is standardised (median,
    MAD) on held-out train normals. Fewer than 40 train rows: the plain score. -> (n_test,)"""
    s = score(net, pmax, Xtr, Xte, rng).mean(0)
    if len(Xtr) < 40:
        return s
    R, C, sr = _held_out(net, pmax, Xtr, rng)
    return np.maximum(_z(s, sr), _z(local_ratio(Xtr, Xte, rng), local_ratio(C, R, rng)))


def _stage2_head():
    return np.load(Path(__file__).parents[1] / "checkpoints" / "reglean_stage2" / "head.npz")


def _stage2_local(h):
    """the stage-2 local head as a function of local_feats F (n, k, 5) -> l (n,)"""
    sp = lambda x: np.logaddexp(0, x)
    rk = np.exp(h["rk"] - h["rk"].max())
    return lambda F: (np.tanh(F[..., [2, 0]] @ sp(h["w1"]).T + h["b1"]) @ sp(h["w2"]) * (rk / rk.sum())).sum(1)


def score_stage2_local(net, pmax, Xtr, Xte, rng, head=None, ctx=512):
    """The stage-2 local evidence alone, standardised on held-out train normals as in score_stage2
    (no encoder pass, no combination). net / pmax are unused (same signature as the other scorers). -> (n_test,)"""
    loc = _stage2_local(head or _stage2_head())
    lf = lambda A_, B_: local_feats(A_, B_, rng, ens=8 if ctx <= 512 else 1, ctx=ctx)   # as in score_stage2
    if len(Xtr) < 40:
        return loc(lf(Xtr, Xte))
    p = rng.permutation(len(Xtr))
    h_ = min(2000, len(Xtr) // 2)
    R, C = Xtr[p[:h_]], Xtr[p[h_:]]
    return _z(loc(lf(Xtr, Xte)), loc(lf(C, R)))


def union_plug(glob, Xtr, Xte, rng, cols=(0, 2)):
    """The untrained union of score_plus_lfdr on top of any frozen global scorer glob(context rows,
    query rows): k = 10 neighbour statistics of local_feats over all train rows (cap 20,000), log d and log(d / kappa) averaged
    over the neighbours, each standardised on the held-out rows R, max with the backbone's z on R; same R / C split as
    score_plug."""
    s = glob(Xtr, Xte)
    if len(Xtr) < 40:
        return s
    p = rng.permutation(len(Xtr))
    k = min(2000, len(Xtr) // 2)
    R, C = Xtr[p[:k]], Xtr[p[k:]]
    lf = lambda A_, B_: local_feats(A_, B_, rng, ens=1, ctx=FULL_CTX)
    F, Fr = lf(Xtr, Xte), lf(C, R)
    return np.maximum.reduce([_z(s, glob(C, R)), *(_z(F[..., c].mean(1), Fr[..., c].mean(1)) for c in cols)])


def score_plug(glob, Xtr, Xte, rng, head, ctx):     # no defaults: pass the head and context explicitly (final configuration:
    # bench/run.py HEADS['reglean'] and CTX_OF['reglean'])
    """Stage-2 head on a frozen scorer: the stage-2 local evidence, per-table calibration and noisy-OR on top of any frozen global
    scorer glob(context rows, query rows) -> scores (e.g. OutFormer). head: a stage-2 head fitted on encoder scores
    or one refitted on glob's scores (python -m reglean.train_stage2 dump --base outformer). ctx as in score_stage2 (> 512: one
    draw of all train rows, the final configuration). -> -log(1 - p) (n_test,)"""
    s = glob(Xtr, Xte)
    if len(Xtr) < 40:
        return s
    h = head or _stage2_head()
    sp = lambda x: np.logaddexp(0, x)
    loc = _stage2_local(h)
    p = rng.permutation(len(Xtr))
    k = min(2000, len(Xtr) // 2)
    R, C = Xtr[p[:k]], Xtr[p[k:]]
    a = h["ab"]
    return (sp(abs(a[0]) * _z(s, glob(C, R)) + a[1])
            + sp(abs(a[2]) * _z(loc(local_feats(Xtr, Xte, rng, ens=8 if ctx <= 512 else 1, ctx=ctx)),
                                loc(local_feats(C, R, rng, ens=8 if ctx <= 512 else 1, ctx=ctx))) + a[3]))


def score_stage2(net, pmax, Xtr, Xte, rng, head=None, ctx=512):
    """Stage 2: frozen encoder score + a learned local head on local_feats, each
    standardised on held-out train normals, combined by noisy-OR. The default head (78 parameters, checkpoints/reglean_stage2/head.npz = the released stage-2 head, python -m reglean.train_stage2 head) is
    monotone in log(d / kn) and log d: tanh units with non-negative weights, then a weighted sum over the neighbour ranks.
    -> -log(1 - p) (n_test,). Fewer than 40 train rows: the plain encoder score."""
    s = score(net, pmax, Xtr, Xte, rng).mean(0)
    if len(Xtr) < 40:
        return s
    h = head or _stage2_head()
    sp = lambda x: np.logaddexp(0, x)
    loc = _stage2_local(h)
    R, C, sr = _held_out(net, pmax, Xtr, rng)
    a = h["ab"]
    lf = lambda A_, B_: local_feats(A_, B_, rng, ens=8 if ctx <= 512 else 1, ctx=ctx)   # ctx > 512: one draw of all rows
    g = s if "g_raw" in h and h["g_raw"] else _z(s, sr)   # a head trained on the raw (uncentred) global logit
    return (sp(abs(a[0]) * g + a[1])
            + sp(abs(a[2]) * _z(loc(lf(Xtr, Xte)), loc(lf(C, R))) + a[3]))


def _score_plus(net, pmax, Xtr, Xte, rng, *dets):
    """review baseline: encoder score and an off-the-shelf detector `det(train) -> scorer`,
    each standardised on the same held-out train normals as score_stage2, combined by max. Shows what a plain ensemble with
    LOF / kNN gives, to compare with the learned head. Detector train rows capped at 20,000."""
    s = score(net, pmax, Xtr, Xte, rng).mean(0)
    if len(Xtr) < 40:
        return s
    R, C, sr = _held_out(net, pmax, Xtr, rng)
    cap = lambda A: A[rng.choice(len(A), min(len(A), 20000), replace=False)]
    zs = [_z(det(cap(Xtr))(Xte), det(cap(C))(R)) for det in dets]
    return np.maximum.reduce([_z(s, sr), *zs])


def score_plus_lof(net, pmax, Xtr, Xte, rng):
    from sklearn.neighbors import LocalOutlierFactor
    return _score_plus(net, pmax, Xtr, Xte, rng, lambda A: (lambda m: lambda B: -m.score_samples(B))(
        LocalOutlierFactor(n_neighbors=min(20, len(A) - 1), novelty=True).fit(A)))


def _lof(A):
    from sklearn.neighbors import LocalOutlierFactor
    m = LocalOutlierFactor(n_neighbors=min(20, len(A) - 1), novelty=True).fit(A)
    return lambda B: -m.score_samples(B)


def _knn(A):
    from sklearn.neighbors import NearestNeighbors
    m = NearestNeighbors(n_neighbors=min(5, len(A) - 1)).fit(A)
    return lambda B: m.kneighbors(B)[0].mean(1)


def score_plus_knn_lof(net, pmax, Xtr, Xte, rng):
    """Untrained union of the encoder, kNN and LOF, each calibrated on held-out normals, max."""
    return _score_plus(net, pmax, Xtr, Xte, rng, _knn, _lof)


def score_plus_knn(net, pmax, Xtr, Xte, rng):
    from sklearn.neighbors import NearestNeighbors
    return _score_plus(net, pmax, Xtr, Xte, rng, lambda A: (lambda m: lambda B: m.kneighbors(B)[0].mean(1))(
        NearestNeighbors(n_neighbors=min(5, len(A) - 1)).fit(A)))


def _score_plus_lf(net, pmax, Xtr, Xte, rng, cols):
    """Untrained union in the local head's own space. k = 10 neighbour statistics of local_feats
    over all train rows (cap 20,000), each calibrated on the held-out normals exactly as score_stage2 (same R, C, same rng
    order: encoder score, held-out split, test features, calibration features), combined with the encoder z by max.
    cols: 0 = log d, 2 = log(d / kappa), each averaged over the 10 neighbours."""
    s = score(net, pmax, Xtr, Xte, rng).mean(0)
    if len(Xtr) < 40:
        return s
    R, C, sr = _held_out(net, pmax, Xtr, rng)
    lf = lambda A_, B_: local_feats(A_, B_, rng, ens=1, ctx=FULL_CTX)
    zg = _z(s, sr)
    F, Fr = lf(Xtr, Xte), lf(C, R)
    return np.maximum.reduce([zg, *(_z(F[..., c].mean(1), Fr[..., c].mean(1)) for c in cols)])


def score_plus_lfd(net, pmax, Xtr, Xte, rng):
    return _score_plus_lf(net, pmax, Xtr, Xte, rng, (0,))


def score_plus_lfr(net, pmax, Xtr, Xte, rng):
    return _score_plus_lf(net, pmax, Xtr, Xte, rng, (2,))


def score_plus_lfdr(net, pmax, Xtr, Xte, rng):
    return _score_plus_lf(net, pmax, Xtr, Xte, rng, (0, 2))

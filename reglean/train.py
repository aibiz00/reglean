"""ReGlean pretraining. One fresh synthetic table per task, made by CPU
workers; the GPU trains on tasks one table at a time with gradient accumulation.

Task (4.2): a table from a random source (gen.SOURCES) with P log-uniform in [P_MIN, --pmax]; context N in [64, 512]
normal chips, with probability 0.5 a share in [2%, 10%] of them replaced by unlabeled anomalies; query A = 32 normal
chips with 15% of their measured cells hidden (NLL); query B = 32 normal + 32 anomalous chips (chip label, cell mask
where cell_ok). With probability 0.5 a missing rate in [0, 20%] on every chip. z from the context (context_norm).
Loss = lam_nll NLL(A hidden cells) + lam_chip BCE(B chips) + lam_cell BCE(B cells of normal chips and cell_ok anomalous
chips); weights 1 / 1 / 1 unless given.
Curriculum (OutFormer SEC; off by default, then the task stream and the losses
are unchanged): --pace root keeps, in each step, the query B chips with the lowest chip BCE (share g(t) = b + (1 - b)
(t / aT)^0.5, capped) for the chip and cell losses; --bandit var draws the task category (source x P bin) from
softmax(Q / tau), Q an EMA of the within-category variance of the chip BCE (OutFormer eq. 1), updated every
--bandit_every steps and logged to <run>/curriculum.tsv. --bandit relvar: the same Q divided by its mean
over the categories before the softmax, p = (1 - eps) softmax + eps / K, and uniform for the last --anneal share of steps.

python -m reglean.train --run my_run ...        (exact flags of every released model: README, Training)
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from reglean import gen
from reglean.graph import build
from reglean.paths import RUNS
from reglean.infer import context_norm, context_norm_v2, hist_feat, to_z
from reglean.net import Net, nll_t

OUT = RUNS / "reglean"
P_MIN, NQ, HIDE = 4, 32, 0.15
NEED32 = ("synth_mode", "synth_twohop")



def categories(sources, pmax):
    """curriculum categories (source, P lo, P hi exclusive): P bins [4, 8), [8, 16), ... with the last one up to pmax;
    synth_mode / synth_twohop only in the bin that holds P = 32."""
    e = [P_MIN]
    while e[-1] * 2 < pmax:
        e.append(e[-1] * 2)
    e.append(pmax + 1)
    return [(s, lo, hi) for s in sources for lo, hi in zip(e[:-1], e[1:]) if s not in NEED32 or lo <= 32 < hi]


def task(rng, pmax, sources=gen.SOURCES, shuffle=False, aug=False, hide_max=HIDE, cats=None, probs=None, dup=0.0, norm="iqr", augz=False, clean=False, patch=0.0,
         hist=0, spec=0.0, n_cal=0, weak_share=0.0, s2=None, local_final=False):
    """one training table -> dict of numpy arrays. Table seeds are drawn from [1e8, 2^31): the held-out evaluation
    tables use seeds below 1e8).
    shuffle: chip labels permuted within query B (label-shuffle control).
    aug: with probability 0.5 the table's marginals are mapped to real-table shapes (gen.marginal_aug).
    hide_max: query A hides a per-table share U(HIDE, hide_max) of its cells; = HIDE keeps 15% fixed
    and draws nothing extra, so the default task stream is unchanged.
    cats / probs: draw the category from probs over cats (categories()), P log-uniform in its bin (curriculum).
    dup: with this probability the normal chips (context and queries) are drawn with replacement from a pool of
    U(0.2, 0.9) of them, so exact duplicate rows and zero chip distances occur, as in discrete or repeated measurements
    and in small upsampled tables. 0 draws nothing extra."""
    k = -1
    if cats is None:
        pool = sources
        if weak_share > 0:                                                  # stage-2 P2: gen.WEAK_SOURCES drawn with this share
            weak = rng.random() < weak_share
            pool = [s for s in sources if (s in gen.WEAK_SOURCES) == weak]
        src = pool[rng.integers(len(pool))]
        s2fmt = s2 is not None and rng.random() < s2[0]
        if s2fmt:                                                           # joint training: a stage-2 table, drawn by the final
            src = s2[1][int(rng.choice(len(s2[1]), p=s2[2]))]                # allocation weights (checkpoints/reglean_stage2/allocation.json),
            lo = 32 if src in ("synth_mode", "synth_twohop") else 8 if src in gen.WEAK_SOURCES else 4   # in the stage-2 table
            P = int(round(math.exp(rng.uniform(math.log(lo), math.log(64)))))  # format (train_stage2_alloc.make, library existing)
        else:
            P = int(round(math.exp(rng.uniform(math.log(P_MIN), math.log(pmax)))))
    else:
        k = int(rng.choice(len(cats), p=probs))
        src, lo, hi = cats[k]
        P = int(round(math.exp(rng.uniform(math.log(lo), math.log(hi - 1)))))
        s2fmt = False
    if src in NEED32 and P < 32:
        P = 32
    if src == "dens_between" and P > 16:                                 # density.py: interpolation is not low-density above P=16
        src = "dens_diffuse"
    N = int(rng.integers(64, 513))
    n_cont = int(round(N * rng.uniform(0.02, 0.10))) if rng.random() < 0.5 else 0
    if clean:                                                               # clean context, no missing cells
        n_cont = 0
    n_spec = NQ if spec > 0 else 0                                          # E1b: extra normals for spec anomalies
    if local_final and n_cal:                   # joint training: calibration rows R = n / 2 of the training rows (score_stage2 / train_stage2 rule):
        if s2fmt:                               # stage-2 table: 1,000 training rows = 500 (context pool) + 500 (R)
            N = min(N - n_cont, 500) + n_cont
            n_cal = 500
        else:                                   # stage-1 table: R as many as the context normals
            n_cal = N - n_cont
    n_pool = max(0, 1000 - (N - n_cont) - n_cal) if s2fmt else 0           # joint training: stage-2 tables have 1,000 training rows
    t = gen.table(src, P, N - n_cont + 2 * NQ + hist + n_spec + n_cal + n_pool, NQ + n_cont, int(rng.integers(10 ** 8, 2 ** 31)))
    if augz and rng.random() < 0.9:                                         # IQR-0 share near real tables
        t = gen.marginal_aug(t, rng, frac=(0.3, 1.0), kinds_p=gen.AUGZ_P, skew=0.8)
    elif aug and not augz and rng.random() < 0.5:
        t = gen.marginal_aug(t, rng)
    Xin, Xan, Man, ok = t["X_in"], t["X_an"], t["M_an"], t["cell_ok"]
    Xp = Xin[:0]
    if n_pool:
        Xp, Xin = Xin[len(Xin) - n_pool:], Xin[:len(Xin) - n_pool]
    if n_cal:                                                               # stage 2: unlabelled normals for the in-table calibration
        Xk, Xin = Xin[len(Xin) - n_cal:], Xin[:len(Xin) - n_cal]
    if n_spec:
        Xs, Xin = Xin[len(Xin) - n_spec:], Xin[:len(Xin) - n_spec]
    if hist:                                                                # a long clean history of the same table
        Xh, Xin = Xin[N - n_cont + 2 * NQ:], Xin[:N - n_cont + 2 * NQ]
    if dup > 0 and rng.random() < dup:
        m = max(8, int(len(Xin) * rng.uniform(0.2, 0.9)))
        Xin = Xin[:m][rng.integers(m, size=len(Xin))]
    n0 = N - n_cont                                                         # normals were drawn for this split
    n_cont = min(n_cont, max(len(Xan) - NQ, 0))                             # too few anomalies: smaller context, same normals
    Xc = np.r_[Xin[:n0], Xan[NQ:NQ + n_cont]]
    XA = Xin[n0:n0 + NQ]
    XB = np.r_[Xin[n0 + NQ:n0 + 2 * NQ], Xan[:NQ]]
    nb = len(XB) - NQ
    y = np.r_[np.zeros(NQ), np.ones(nb)]
    if shuffle:
        y = rng.permutation(y)
    MB = np.r_[np.zeros((NQ, P), bool), Man[:nb]]
    okB = np.r_[np.ones(NQ, bool), ok[:nb]]                                     # normal chips: every cell is a negative
    keep_spec = []
    if n_spec and nb > 0 and rng.random() < spec:                           # E1b: one item out of its normal range
        ref = Xh if hist else Xin[:n0]
        lo, hi = np.nanmin(ref, 0), np.nanmax(ref, 0)
        sd = np.nanstd(ref, 0)
        cols = np.flatnonzero(np.isfinite(sd) & (sd > 0))
        if len(cols):
            XB[NQ:], MB[NQ:], okB[NQ:] = Xs[:nb], False, True
            for i in range(nb):
                j = cols[rng.integers(len(cols))]
                gap = rng.uniform(0.5, 4.0) * sd[j]
                XB[NQ + i, j] = hi[j] + gap if rng.random() < 0.5 else lo[j] - gap
                MB[NQ + i, j] = True
                keep_spec.append((NQ + i, j, XB[NQ + i, j]))
    if patch > 0 and nb > 0 and rng.random() < patch:                       # POP_ROUTING 9: anomalies stitched from context
        XB[NQ:] = gen.patchwork(Xin[:n0], nb, rng)                          # normals; no single cell is the cause
        MB[NQ:], okB[NQ:] = False, False
    if rng.random() < 0.5 and not clean:
        rate = rng.uniform(0, 0.2)
        Xc, XA, XB = (gen.missing(X, rng, rate) for X in (Xc, XA, XB))
        if hist:
            Xh = gen.missing(Xh, rng, rate)
        if n_cal:
            Xk = gen.missing(Xk, rng, rate)
        if n_pool:
            Xp = gen.missing(Xp, rng, rate)
        for i, j, v in keep_spec:                                           # the spec item itself stays measured
            XB[i, j] = v
    med, s, stats = context_norm_v2(Xc, norm)
    idx, feat = build(Xc, M=8, R=4, rng=rng)
    z = lambda X: to_z(X, med, s)
    visA = np.isfinite(XA)
    hide = visA & (rng.random(XA.shape) < (rng.uniform(HIDE, hide_max) if hide_max > HIDE else HIDE))
    out = {"src": src, "s2fmt": s2fmt, "weak": src in gen.WEAK_SOURCES, "cat": k, "P": P, "zc": z(Xc), "za": z(XA), "hide": hide, "zb": z(XB), "y": y, "mb": MB & np.isfinite(XB),
           "okb": okB, "stats": stats, "idx": idx.numpy(), "feat": feat.numpy()}
    if n_cal:
        out["zk"] = z(Xk)
    if local_final:                                                         # joint training: local features as the final scoring computes
        import reglean.infer as inf                                           # them (infer.local_feats, all training rows):
        T = np.r_[Xc, Xp]                                                   # test rows against all training rows, calibration
        lf = lambda A, B_: inf.local_feats(A, B_, rng, ens=1, ctx=20000).astype(np.float32)   # rows against the others
        out["lb"] = lf(np.r_[T, Xk] if n_cal else T, XB)
        if n_cal:
            out["lk"] = lf(T, Xk)
    if hist:
        zh = z(Xh)
        out.update(ec=hist_feat(out["zc"], zh), ea=hist_feat(out["za"], zh), eb=hist_feat(out["zb"], zh))
        if n_cal:
            out["ek"] = hist_feat(out["zk"], zh)
    return out


class Tasks(torch.utils.data.IterableDataset):
    def __init__(self, seed, pmax, sources=gen.SOURCES, shuffle=False, aug=False, hide_max=HIDE, cats=None, probs=None, dup=0.0,
                 norm="iqr", augz=False, clean=False, patch=0.0, hist=0, spec=0.0, n_cal=0, weak_share=0.0, s2=None, local_final=False):
        self.s2, self.local_final = s2, local_final
        self.augz, self.clean, self.patch, self.hist, self.spec, self.n_cal = augz, clean, patch, hist, spec, n_cal
        self.weak_share = weak_share
        self.seed, self.pmax, self.sources, self.shuffle, self.aug, self.hide_max = seed, pmax, sources, shuffle, aug, hide_max
        self.cats, self.probs, self.dup, self.norm = cats, probs, dup, norm   # probs: shared tensor the main process updates

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, w.id if w else 0])
        while True:
            try:
                p = None
                if self.cats is not None:
                    p = self.probs.numpy().astype(np.float64)
                    p /= p.sum()
                yield task(rng, self.pmax, self.sources, self.shuffle, self.aug, self.hide_max, self.cats, p, self.dup, self.norm, self.augz, self.clean, self.patch,
                           self.hist, self.spec, self.n_cal, self.weak_share, self.s2, self.local_final)
            except Exception as e:                                               # a degenerate draw (e.g. singular copula)
                print("task skipped:", type(e).__name__, e, flush=True)


def _init(_):
    torch.set_num_threads(1)
    import reglean.infer as inf                                               # joint training: local_feats in the workers on the CPU
    inf.DEV = "cpu"


def tensors(t, dev):
    f = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    nan = lambda a: f(np.nan_to_num(a))
    return {"zc": nan(t["zc"]), "visc": f(np.isfinite(t["zc"]), torch.bool), "za": nan(t["za"]),
            "visa": f(np.isfinite(t["za"]), torch.bool), "hide": f(t["hide"], torch.bool), "zb": nan(t["zb"]),
            "visb": f(np.isfinite(t["zb"]), torch.bool), "y": f(t["y"]), "mb": f(t["mb"]), "okb": f(t["okb"], torch.bool),
            "stats": f(t["stats"]), "idx": f(t["idx"], torch.long), "feat": f(t["feat"])}


def collate(ts, dev):
    """tasks -> one padded batch. Parameters are padded to max P + 1: the extra column is unmeasured
    everywhere and the padded neighbour slots of small tables point to it, so they are masked out of the relation axis
    (repeating a real neighbour would change the softmax). Padded context chips and query rows have no measured cell."""
    B = len(ts)
    Pm = max(t["P"] for t in ts) + 1
    Nm = max(len(t["zc"]) for t in ts)
    QA, QB = max(len(t["za"]) for t in ts), max(len(t["zb"]) for t in ts)
    K = max(t["idx"].shape[1] for t in ts)
    F = ts[0]["feat"].shape[-1]
    z = lambda R: np.zeros((B, R, Pm), np.float32)
    zc, za, zb = z(Nm), z(QA), z(QB)
    vc, va, vb, hd = (np.zeros((B, R, Pm), bool) for R in (Nm, QA, QB, QA))
    mb, okb = np.zeros((B, QB, Pm), np.float32), np.zeros((B, QB), bool)
    y, rowb = np.zeros((B, QB), np.float32), np.zeros((B, QB), bool)
    rowc, colc = np.zeros((B, Nm), bool), np.zeros((B, Pm), bool)
    st = np.zeros((B, Pm, ts[0]["stats"].shape[1]), np.float32)
    idx, feat = np.full((B, Pm, K), Pm - 1, np.int64), np.zeros((B, Pm, K, F), np.float32)
    for i, t in enumerate(ts):
        P, n, qb, k = t["P"], len(t["zc"]), len(t["zb"]), t["idx"].shape[1]
        zc[i, :n, :P], vc[i, :n, :P] = np.nan_to_num(t["zc"]), np.isfinite(t["zc"])
        za[i, :len(t["za"]), :P], va[i, :len(t["za"]), :P], hd[i, :len(t["za"]), :P] = np.nan_to_num(t["za"]), np.isfinite(t["za"]), t["hide"]
        zb[i, :qb, :P], vb[i, :qb, :P] = np.nan_to_num(t["zb"]), np.isfinite(t["zb"])
        mb[i, :qb, :P], okb[i, :qb], y[i, :qb], rowb[i, :qb] = t["mb"], t["okb"], t["y"], True
        rowc[i, :n], colc[i, :P], st[i, :P] = True, True, t["stats"]
        idx[i, :P, :k], feat[i, :P, :k] = t["idx"], t["feat"]
    f = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    ev = {}
    if "zk" in ts[0]:                                                       # stage-2 calibration rows (joint training: per-table count, padded)
        Km = max(len(t["zk"]) for t in ts)
        zk, vk, rk = np.zeros((B, Km, Pm), np.float32), np.zeros((B, Km, Pm), bool), np.zeros((B, Km), bool)
        for i, t in enumerate(ts):
            n_ = len(t["zk"])
            zk[i, :n_, :t["P"]], vk[i, :n_, :t["P"]], rk[i, :n_] = np.nan_to_num(t["zk"]), np.isfinite(t["zk"]), True
        ev.update(zk=f(zk), visk=f(vk, torch.bool), rowk=f(rk, torch.bool))
        if "lk" in ts[0]:
            lk = np.zeros((B, Km) + ts[0]["lk"].shape[1:], np.float32)
            for i, t in enumerate(ts):
                lk[i, :len(t["lk"])] = t["lk"]
            ev["lk"] = f(lk)
        if "ek" in ts[0]:
            e = np.zeros((B, zk.shape[1], Pm, 2), np.float32)
            for i, t in enumerate(ts):
                e[i, :len(t["ek"]), :t["P"]] = t["ek"]
            ev["ek"] = f(e)
    if "lb" in ts[0]:                                                       # joint training: precomputed local features (rows, k, 5)
        k_, nf = ts[0]["lb"].shape[1:]
        lb = np.zeros((B, QB, k_, nf), np.float32)
        for i, t in enumerate(ts):
            lb[i, :len(t["lb"])] = t["lb"]
        ev["lb"] = f(lb)
    if "ec" in ts[0]:                                                       # history evidence, padded with 0
        for key, R in (("ec", Nm), ("ea", QA), ("eb", QB)):
            e = np.zeros((B, R, Pm, 2), np.float32)
            for i, t in enumerate(ts):
                e[i, :len(t[key]), :t["P"]] = t[key]
            ev[key] = f(e)
    return {**ev, "zc": f(zc), "visc": f(vc, torch.bool), "za": f(za), "visa": f(va, torch.bool), "hide": f(hd, torch.bool),
            "zb": f(zb), "visb": f(vb, torch.bool), "y": f(y), "mb": f(mb), "okb": f(okb, torch.bool), "rowb": f(rowb, torch.bool),
            "rowc": f(rowc, torch.bool), "colc": f(colc, torch.bool), "stats": f(st), "idx": f(idx, torch.long), "feat": f(feat),
            "weak": f(np.array([t.get("weak", False) for t in ts]), torch.bool)}


def losses_b(net, b, keep=None, out=None):
    """batched losses: each term is averaged within a table (as losses) and then over the tables.
    keep: pace share; only the query B chips with the lowest chip BCE (this share of the batch's chips) enter the chip
    and cell losses. out: dict that receives the detached per-chip BCE (B, QB) for the curriculum reward."""
    c = net.encode(b["zc"], b["visc"], b["stats"], b["idx"], b["feat"], b["rowc"], b["colc"], evc=b.get("ec"))
    if "zk" in b and getattr(net, "evid", False):                           # stage 2: the chip logit below is the calibrated combination
        net.calibrate(c, b["zk"], b["visk"], b.get("ek"), lf=b.get("lk"), rowk=b.get("rowk"))
    oa = net.query(b["za"], b["visa"], b["hide"], c, evq=b.get("ea"))
    per = lambda v, m: (v * m).sum(tuple(range(1, v.dim()))) / m.sum(tuple(range(1, m.dim()))).clamp_min(1)
    h = b["hide"].float()
    # stage-2 P2 (--weak_local_only): weak-cue tables train the local head only; every backbone loss skips them
    wa = (~b["weak"]).float() if getattr(net, "weak_local_only", False) else torch.ones_like(b["weak"], dtype=torch.float)
    wmean = lambda v: (v * wa).sum() / wa.sum().clamp_min(1)
    l_nll = wmean(per(torch.where(b["hide"], nll_t(oa["mu"], oa["logvar"], b["za"]), 0.0), h))
    ob = net.query(b["zb"], b["visb"], torch.zeros_like(b["visb"]), c, evq=b.get("eb"), lf=b.get("lb"))
    bce = lambda x: F.binary_cross_entropy_with_logits(x, b["y"], reduction="none")
    if "zk" in b and getattr(net, "evid_split", False):
        # --evid_split: each evidence has its own loss, so the global part
        # trains as the single-head run and the local head on its own errors. The combination only gets a loss when its
        # coefficients are learned (not --evid_fixab), and then on detached evidences: it cannot reshape either head.
        cal = c["cal"]
        if getattr(net, "evid_resid", False):    # local head trained on the combination over the detached global logit:
            cg = {k: (v.detach() if k in ("mg", "sg") else v) for k, v in cal.items()}      # it learns what the global misses
            lloc = bce(net.combine(ob["chip_g"].detach(), ob["loc"], cg, a=net.ev_ab.detach()))
        else:                                    # local head on its own 
            lloc = bce(net.combine(None, ob["loc"], cal, use=(False, True), a=net.ev_ab.detach()))
        lc = bce(ob["chip_g"]) * wa[:, None] + lloc
        if net.ev_ab.requires_grad:
            lc = lc + bce(net.combine(ob["chip_g"].detach(), ob["loc"].detach(), {k: v.detach() for k, v in cal.items()}))
    elif "zk" in b and getattr(net, "evid_gonly", False):   # control: the shared run's calibrated global term alone
        lc = bce(net.combine(ob["chip_g"], None, c["cal"], use=(True, False)))   # (same z, coefficients, stream; no local head)
    else:
        lc = bce(ob["chip"])
    rb = b["rowb"]
    if out is not None:
        out["chip_l"] = lc.detach()
    if keep is not None and keep < 1:
        v = lc.detach()[rb]
        rb = rb & (lc.detach() <= v.kthvalue(max(1, math.ceil(keep * len(v)))).values)
    r = rb.float()
    l_chip = per(lc * r, r).mean()
    if getattr(net, "cal_final", False) or getattr(net, "bal", False):     # joint training: class-balanced per table, as the stage-2 loss (train_stage2.loss_fn); --bal: same weighting without --evid
        pos, neg = r * (b["y"] == 1), r * (b["y"] == 0)
        l_chip = (0.5 * (per(lc * pos, pos) + per(lc * neg, neg))).mean()
    cm = (b["visb"] & b["okb"][..., None] & rb[..., None]).float()
    l_cell = wmean(per(F.binary_cross_entropy_with_logits(ob["cell"], b["mb"], reduction="none") * cm, cm))
    return l_nll, l_chip, l_cell


def losses(net, b):
    c = net.encode(b["zc"], b["visc"], b["stats"], b["idx"], b["feat"])
    oa = net.query(b["za"], b["visa"], b["hide"], c)
    l_nll = nll_t(oa["mu"], oa["logvar"], b["za"])[b["hide"]].mean() if b["hide"].any() else torch.zeros((), device=b["zc"].device)
    ob = net.query(b["zb"], b["visb"], torch.zeros_like(b["visb"]), c)
    l_chip = F.binary_cross_entropy_with_logits(ob["chip"], b["y"])
    cm = b["visb"] & b["okb"][:, None]
    l_cell = F.binary_cross_entropy_with_logits(ob["cell"][cm], b["mb"][cm]) if cm.any() else torch.zeros_like(l_chip)
    return l_nll, l_chip, l_cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--pmax", type=int, default=32)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_head", type=float, default=0.0, help="learning rate of the ev_ (head) parameters; 0 = --lr (default)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--init", default="")
    ap.add_argument("--lam", default="1,1,1", help="nll,chip,cell loss weights")
    ap.add_argument("--exclude", default="", help="comma list of gen.SOURCES left out of training")
    ap.add_argument("--extra", default="", help="comma list of extra sources, e.g. gen.DENSITY_SOURCES")
    ap.add_argument("--chip_graph", action="store_true", help="chip axis on the chip kNN graph")
    ap.add_argument("--rank", action="store_true", help="embed rank and tie share in the context column")
    ap.add_argument("--pop_summary", action="store_true", help="query population axis reads the context summary (CTX_DROP_PLAN 5)")
    ap.add_argument("--clean", action="store_true", help="no context contamination, no missing cells")
    ap.add_argument("--augz", action="store_true", help="stronger skewed marginal augmentation")
    ap.add_argument("--norm", default="iqr", choices=("iqr", "deg"), help="z scale rule")
    ap.add_argument("--pop_dens", action="store_true", help="query population axis also reads its softmax normaliser")
    ap.add_argument("--qgate", default="", help="layers (e.g. 0) whose query population axis update gets a learned per-cell gate (POP_ROUTING_PLAN R4)")
    ap.add_argument("--qgate_b0", type=float, default=4.0, help="initial gate bias (1: sigmoid 0.73, responsive)")
    ap.add_argument("--pop_marg", action="store_true", help="query population axis matches on value embeddings only (POP_ROUTING 8)")
    ap.add_argument("--pop_drop", type=float, default=0.0, help="training: skip the query population axis per table and layer (POP_ROUTING 8)")
    ap.add_argument("--pop_nbr", action="store_true", help="query population axis reads only chip-graph neighbours (POP_ROUTING 9)")
    ap.add_argument("--chip_prepop", action="store_true", help="query chip pooling reads the cells before the pop axis (POP_ROUTING 12)")
    ap.add_argument("--hist", type=int, default=0, help="history rows per training table; cells get history evidence (hist_feat)")
    ap.add_argument("--spec", type=float, default=0.0, help="E1b: share of tables whose anomalies are one item outside its normal range")
    ap.add_argument("--patch", type=float, default=0.0, help="share of tables whose anomalies are patchwork of context normals (POP_ROUTING 9)")
    ap.add_argument("--axis_off", default="", help="comma list of rel,pop,chip removed from every layer, context and query pass, training and inference (paper A1-A3)")
    ap.add_argument("--qoff_pop", default="", help="layers (e.g. 0) whose query pass skips the population axis")
    ap.add_argument("--shuffle_labels", action="store_true", help="label-shuffle control; use with --lam 1,1,0")
    ap.add_argument("--evid", action="store_true", help="evidence head: local evidence + in-table calibration + noisy-OR ")
    ap.add_argument("--n_cal", type=int, default=64, help="calibration normals per training table")
    ap.add_argument("--same_stream", action="store_true", help="added to the prior: draw the joint-training table stream (calibration rows, local features) without the local head")
    ap.add_argument("--local_final", action="store_true", help="joint training: local head reads infer.local_feats on all training rows")
    ap.add_argument("--cal_final", action="store_true", help="joint training: in-table calibration by the final rule (MAD + 1e-6, no floor)")
    ap.add_argument("--s2_share", type=float, default=0.0, help="joint training: share of tables drawn from the stage-2 allocation")
    ap.add_argument("--s2_alloc", default="", help="joint training: allocation.json of the stage-2 run (weights per source)")
    ap.add_argument("--evid_noscale", action="store_true", help="control: with --evid, the global logit is centred by its per-table median but not divided by its MAD")
    ap.add_argument("--evid_nocenter", action="store_true", help="control: with --evid, the global logit is not centred by its per-table median")
    ap.add_argument("--bal", action="store_true", help="control: class-balanced chip loss per table (as --evid --cal_final) without --evid")
    ap.add_argument("--evid_gonly", action="store_true", help="control: with --evid, the loss is the calibrated global term alone (local head unused)")
    ap.add_argument("--evid_split", action="store_true", help="separate losses for the global logit and the local evidence")
    ap.add_argument("--evid_fixab", action="store_true", help="combination coefficients and scale floors fixed at their init (1, -3, 1, -3)")
    ap.add_argument("--evid_rep", action="store_true", help="E12: local evidence on the last-layer chip representations ")
    ap.add_argument("--evid_resid", action="store_true", help="with --evid_split, the local head's loss is the combination over the detached global logit")
    ap.add_argument("--evid_norm", action="store_true", help="local evidence in the head's own response units, local scale floor 0.05 (net.S0_LOCAL)")
    ap.add_argument("--weak_share", type=float, default=0.0, help="P2: share of training tables drawn from gen.WEAK_SOURCES (0: uniform over all sources)")
    ap.add_argument("--weak_local_only", action="store_true", help="P2: weak-cue tables train the local head only (no backbone loss)")
    ap.add_argument("--evid_only", action="store_true", help="train only the ev_ parameters (backbone from --init frozen)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", action="store_true", help="marginal augmentation")
    ap.add_argument("--hide_max", type=float, default=HIDE, help="query A hides U(0.15, hide_max) of its cells")
    ap.add_argument("--batch", type=int, default=8, help="tables per forward; 1 = one at a time")
    ap.add_argument("--dup", type=float, default=0.0, help="share of tables with duplicated normal rows")
    ap.add_argument("--pace", default="none", choices=("none", "root"), help="SEC pace filter")
    ap.add_argument("--pace_a", type=float, default=0.8)
    ap.add_argument("--pace_b", type=float, default=0.2)
    ap.add_argument("--pace_max", type=float, default=0.95)
    ap.add_argument("--bandit", default="none", choices=("none", "var", "relvar"), help="SEC category bandit")
    ap.add_argument("--eps", type=float, default=0.3, help="relvar: uniform floor share")
    ap.add_argument("--anneal", type=float, default=0.2, help="relvar: last share of steps with uniform sampling")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.9, help="EMA weight of the new reward")
    ap.add_argument("--bandit_every", type=int, default=100)
    a = ap.parse_args()
    dev = os.environ.get("REGLEAN_DEV", "cuda")                                # cpu: smoke runs only
    out = OUT / a.run
    out.mkdir(parents=True, exist_ok=True)
    lam = [float(x) for x in a.lam.split(",")]
    cfg = {**vars(a), "HIDE": HIDE, "NQ": NQ, "P_MIN": P_MIN}
    nf = OUT / "run_notes.json"                                               # optional {run: {what, why, diff}}, copied into config
    cfg["note"] = json.loads(nf.read_text()).get(a.run) if nf.exists() else None
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.manual_seed(a.seed)                                                 # init and data differ per seed
    net = Net(d=a.d, layers=a.layers, chip_graph=a.chip_graph, rank=a.rank,
              pop_summary=a.pop_summary, pop_dens=a.pop_dens, qgate=[int(l) for l in filter(None, a.qgate.split(","))],
              qgate_b0=a.qgate_b0, pop_marg=a.pop_marg, pop_drop=a.pop_drop,
              pop_nbr=a.pop_nbr, chip_prepop=a.chip_prepop, hist=a.hist > 0, evid=a.evid, evid_rep=a.evid_rep).to(dev)
    for l in filter(None, a.qoff_pop.split(",")):
        net.layers[int(l)].off = {"pop"}
    for lyr in net.layers:
        lyr.drop = set(filter(None, a.axis_off.split(",")))
    if a.init:
        r = net.load_state_dict(torch.load(OUT / a.init / "model.pt", map_location=dev), strict=False)
        assert not r.unexpected_keys and all("qgate" in k or k.startswith(("hist.", "ev_")) or ".dens." in k for k in r.missing_keys), r  # new gates open; hist / dens start at 0
    net.evid_split = a.evid and a.evid_split
    net.evid_gonly = a.evid and a.evid_gonly
    net.bal = a.bal
    net.evid_noscale = a.evid and a.evid_noscale
    net.evid_nocenter = a.evid and a.evid_nocenter
    net.evid_resid = net.evid_split and a.evid_resid
    net.weak_local_only = a.weak_local_only
    net.evid_norm = a.evid and a.evid_norm
    net.cal_final = a.evid and a.cal_final
    if a.evid and a.evid_fixab:
        net.ev_ab.requires_grad_(False)
        net.ev_s0.requires_grad_(False)
    if a.evid_only:                                                           # quick stage-2 checks: backbone from --init, frozen
        for k, p in net.named_parameters():
            p.requires_grad_(k.startswith("ev_") and p.requires_grad)
    if a.lr_head:                                                             # head at its own learning rate (Table 14)
        ev = [p for k, p in net.named_parameters() if k.startswith("ev_")]
        opt = torch.optim.AdamW([{"params": [p for k, p in net.named_parameters() if not k.startswith("ev_")]},
                                 {"params": ev, "lr": a.lr_head}], lr=a.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1))))
    sources = tuple(x for x in gen.SOURCES if x not in a.exclude.split(",")) + tuple(x for x in a.extra.split(",") if x)
    cats = categories(sources, a.pmax) if a.bandit != "none" else None
    Q = np.full(len(cats), 1 / len(cats)) if cats else None
    probs = torch.full((len(cats),), 1 / len(cats), dtype=torch.float64).share_memory_() if cats else None
    buf = [[] for _ in cats] if cats else None
    cur = open(out / "curriculum.tsv", "a") if (cats or a.pace != "none") else None
    if cur and cats:
        cur.write("step\tkeep\t" + "\t".join(f"{s}:{lo}-{hi - 1}" for s, lo, hi in cats) + "\n")
    s2 = None
    if a.s2_share > 0:                                                        # joint training: stage-2 sources and their final-configuration weights
        w = json.load(open(a.s2_alloc))["weights"]
        s2 = (a.s2_share, tuple(w), np.array(list(w.values())) / sum(w.values()))
    dl = torch.utils.data.DataLoader(Tasks(a.seed, a.pmax, sources, a.shuffle_labels, a.aug, a.hide_max, cats, probs, a.dup, a.norm, a.augz, a.clean, a.patch, a.hist, a.spec, a.n_cal if (a.evid or a.same_stream) else 0, a.weak_share, s2, a.local_final), batch_size=None, num_workers=a.workers, worker_init_fn=_init,
                                     prefetch_factor=4, persistent_workers=True)
    it, log, t0 = iter(dl), open(out / "log.tsv", "a"), time.time()
    acc = np.zeros(3)
    for step in range(a.steps):
        opt.zero_grad()
        keep = min(a.pace_max, a.pace_b + (1 - a.pace_b) * math.sqrt(step / (a.pace_a * a.steps))) if a.pace == "root" else None
        ts = sorted((next(it) for _ in range(a.accum)), key=lambda t: t["P"])           # similar P share a chunk
        for c0 in range(0, a.accum, a.batch):
            ch = ts[c0:c0 + a.batch]
            b, o = collate(ch, dev), {}
            l = losses_b(net, b, keep, o)
            (sum(w * x for w, x in zip(lam, l)) * len(ch) / a.accum).backward()
            acc += [x.item() * len(ch) for x in l]
            if cats:
                cl, rw = o["chip_l"].cpu().numpy(), b["rowb"].cpu().numpy()
                for i, t in enumerate(ch):
                    buf[t["cat"]].append(cl[i][rw[i]])
        if cats and (step + 1) % a.bandit_every == 0:                    # OutFormer eq. 1 and Algorithm 1 lines 13-17
            for k, v in enumerate(buf):
                if v:
                    v = np.concatenate(v)
                    Q[k] = a.gamma * np.mean((v - v.mean()) ** 2) + (1 - a.gamma) * Q[k]
            if a.bandit == "var":
                p = np.exp((Q - Q.max()) / a.tau)
                p /= p.sum()
            elif step + 1 >= (1 - a.anneal) * a.steps:
                p = np.full(len(Q), 1 / len(Q))
            else:
                r = Q / Q.mean()
                p = np.exp((r - r.max()) / a.tau)
                p = (1 - a.eps) * p / p.sum() + a.eps / len(Q)
            probs.copy_(torch.as_tensor(p))
            n = [sum(len(x) for x in v) for v in buf]
            cur.write(f"{step + 1}\t{keep if keep is not None else 1:.3f}\t" +
                      "\t".join(f"{q:.4f}/{pk:.4f}/{nk}" for q, pk, nk in zip(Q, probs.numpy(), n)) + "\n")
            cur.flush()
            buf = [[] for _ in cats]
        elif cur and not cats and (step + 1) % 100 == 0:
            cur.write(f"{step + 1}\t{keep:.3f}\n")
            cur.flush()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0:
            m = acc / (100 * a.accum)
            line = f"{step + 1}\t{m[0]:.4f}\t{m[1]:.4f}\t{m[2]:.4f}\t{time.time() - t0:.0f}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            acc[:] = 0
        if (step + 1) % 2000 == 0 or step + 1 == a.steps:
            torch.save(net.state_dict(), out / "model.pt")
        if (step + 1) % 5000 == 0:
            torch.save(net.state_dict(), out / f"model_{step + 1}.pt")


if __name__ == "__main__":
    main()

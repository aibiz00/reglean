"""Synthetic variable-parameter chips with known structure.

Every parameter j has a latent standardised value u_j (chip-level) and raw value x_j = loc_j + scale_j * u_j
(units and scales differ per parameter, as in real test programs). Structures:
  group    correlated group of 2-20 parameters on one latent factor:  u = a f + e eps, corr 0.8-0.98
  chain    (A, B, C): A = f1, B = (f1 + f2)/sqrt2, C = f2. corr(A,B) = corr(B,C) = 0.7, corr(A,C) = 0:
           C is predictable only from B and A together (B - A), A is never a top context neighbour of C
  mode     blocks of 10 parameters with an offset per chip mode m in {0,1,2} (equipment / lot state)
  single   independent parameter with shape normal / heavy tail (t3) / bimodal / discrete code (3-5 values)
20% of the parameters are new (never in training). A test program is a subset (default P = 1000, 20% new).
Injections return the hosts with the true anomalous cells (program column indices):
  shift     one cell +-8 s (context scale)
  relation  one cell of a correlated group (context |corr| >= 0.9) set to the context q01 / q99 (in range)
  group     a whole correlated group moves by 6 factor sd
  mode      half of a mode block takes another mode's offset (each value is normal for some mode)
  twohop    C of a chain set to +-2.3 sd against B - A (A and B normal, marginal in range)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("normal", "heavy", "bimodal", "discrete")


@dataclass
class World:
    P: int
    kind: np.ndarray        # (P,) "group" | "chainA/B/C" | "mode" | shape name
    unit: np.ndarray        # (P,) group id / chain id / mode block id (-1 for single)
    a: np.ndarray           # (P,) loading (group)
    e: np.ndarray           # (P,) noise sd (group, chain, mode)
    off: np.ndarray         # (P, 3) mode offsets
    codes: list             # (P,) discrete code values / probabilities
    loc: np.ndarray
    scale: np.ndarray
    new: np.ndarray         # (P,) bool, never seen in training
    n_group: int
    n_chain: int
    n_block: int


def make_world(seed=0, P=1250, new_frac=0.2, group_share=0.45, n_chain=40, mode_share=0.1):
    rng = np.random.default_rng(seed)
    kind, unit = [], []
    g = 0
    while len(kind) < group_share * P:
        n = int(rng.integers(2, 21))
        kind += ["group"] * n
        unit += [g] * n
        g += 1
    for c in range(n_chain):
        kind += ["chainA", "chainB", "chainC"]
        unit += [c] * 3
    nb = int(mode_share * P) // 10
    for b in range(nb):
        kind += ["mode"] * 10
        unit += [b] * 10
    while len(kind) < P:
        kind.append(SHAPES[rng.integers(len(SHAPES))])
        unit.append(-1)
    kind, unit = np.array(kind[:P], object), np.array(unit[:P])
    a = rng.uniform(0.8, 1.0, P) * rng.choice([-1, 1], P)
    e = rng.uniform(0.15, 0.5, P)
    e[np.char.startswith(kind.astype(str), "chain")] = 0.1
    off = np.zeros((P, 3))
    md = kind == "mode"
    off[md, 1] = rng.uniform(2.0, 3.5, md.sum()) * rng.choice([-1, 1], md.sum())
    off[md, 2] = -off[md, 1] * rng.uniform(0.7, 1.3, md.sum())
    e[md] = 1.0
    codes = [None] * P
    for j in np.where(kind == "discrete")[0]:
        k = int(rng.integers(3, 6))
        codes[j] = (np.sort(rng.normal(0, 1.5, k)), rng.dirichlet(np.full(k, 2.0)))
    loc = rng.uniform(-100, 100, P)
    scale = 10 ** rng.uniform(-3, 2, P)
    new = np.zeros(P, bool)
    new[rng.choice(P, int(new_frac * P), replace=False)] = True
    return World(P, kind, unit, a, e, off, codes, loc, scale, new, g, n_chain, nb)


def latent(W: World, n, rng, mode=None):
    """-> u (n, P) latent standardised values, mode (n,)."""
    mode = rng.integers(0, 3, n) if mode is None else mode
    u = np.empty((n, W.P))
    F = rng.normal(size=(n, W.n_group))
    k = W.kind
    gi = np.where(k == "group")[0]
    u[:, gi] = (W.a[gi] * F[:, W.unit[gi]] + W.e[gi] * rng.normal(size=(n, len(gi)))) / np.sqrt(W.a[gi] ** 2 + W.e[gi] ** 2)
    f1, f2 = rng.normal(size=(n, W.n_chain)), rng.normal(size=(n, W.n_chain))
    for nm, v in (("chainA", f1), ("chainB", (f1 + f2) / np.sqrt(2)), ("chainC", f2)):
        j = np.where(k == nm)[0]
        u[:, j] = v[:, W.unit[j]] + W.e[j] * rng.normal(size=(n, len(j)))
    mj = np.where(k == "mode")[0]
    u[:, mj] = W.off[mj][:, mode].T + rng.normal(size=(n, len(mj)))
    for nm in SHAPES:
        j = np.where(k == nm)[0]
        if nm == "normal":
            u[:, j] = rng.normal(size=(n, len(j)))
        elif nm == "heavy":
            u[:, j] = rng.standard_t(3, (n, len(j))) / np.sqrt(3)
        elif nm == "bimodal":
            u[:, j] = rng.choice([-1.5, 1.5], (n, len(j))) + 0.5 * rng.normal(size=(n, len(j)))
        else:
            for jj in j:
                v, p = W.codes[jj]
                u[:, jj] = rng.choice(v, n, p=p)
    return u, mode


def to_raw(W, u, cols=slice(None)):
    return W.loc[cols] + W.scale[cols] * u


def sample(W, n, rng, cols, miss=0.01):
    """n chips measured on program columns cols -> X (n, len(cols)) raw (NaN = missing), u, mode."""
    u, mode = latent(W, n, rng)
    X = to_raw(W, u[:, cols], cols)
    if miss:
        X[rng.random(X.shape) < miss] = np.nan
    return X, u[:, cols], mode


def program(W, rng, P=1000, new_share=0.2, pool=None):
    """test program: P columns (new_share of them new), random order (order = test order, for aborted tests)."""
    seen, new = np.where(~W.new)[0], np.where(W.new)[0]
    nn = min(int(round(P * new_share)), len(new))
    return rng.permutation(np.r_[rng.choice(seen, P - nn, replace=False), rng.choice(new, nn, replace=False)])


def inject(W, cols, X, u, mode, kind, rng, Xc):
    """inject one anomaly per host. X raw (n, P') and u latent of the hosts on program cols; Xc raw context.
    -> X' (n, P'), truth (list of column-index arrays), target_new (n,) bool, keep (n,) bool (host got an anomaly)."""
    n = len(X)
    Xi = X.copy()
    med = np.nanmedian(Xc, 0)
    q1, q3 = np.nanquantile(Xc, [0.25, 0.75], 0)
    s = np.where(q3 - q1 > 0, (q3 - q1) / 1.349, np.nanstd(Xc, 0))
    k, un, nw = W.kind[cols], W.unit[cols], W.new[cols]
    truth, tnew, keep = [np.zeros(0, int)] * n, np.zeros(n, bool), np.ones(n, bool)
    meas = np.isfinite(X)
    if kind in ("shift", "relation"):
        ok = (np.nanstd(Xc, 0) > 0) & (np.isfinite(Xc).mean(0) > 0.9)
        if kind == "relation":
            Zc = np.nan_to_num((Xc - med) / s)
            C = np.nan_to_num(np.corrcoef(Zc, rowvar=False))
            np.fill_diagonal(C, 0)
            ok &= np.abs(C).max(1) >= 0.9
            qlo, qhi = np.nanquantile(Xc, [0.01, 0.99], 0)
        want_new = np.arange(n) % 2 == 0                                  # half the hosts: a new parameter
        for i in range(n):
            pool = np.where(ok & meas[i] & (nw == want_new[i]))[0]
            if not len(pool):
                keep[i] = False
                continue
            j = rng.choice(pool)
            sg = rng.choice([-1.0, 1.0])
            Xi[i, j] = med[j] + sg * 8 * s[j] if kind == "shift" else (qhi[j] if sg > 0 else qlo[j])
            truth[i], tnew[i] = np.array([j]), nw[j]
        return Xi, truth, tnew, keep
    if kind == "group":
        units = [g for g in np.unique(un[k == "group"]) if ((k == "group") & (un == g)).sum() >= 3]
        if not units:                                                          # small program: structure absent
            return Xi, truth, tnew, np.zeros(n, bool)
        for i in range(n):
            g = rng.choice(units)
            j = np.where((k == "group") & (un == g) & meas[i])[0]
            c = cols[j]
            du = W.a[c] * 6 * rng.choice([-1, 1]) / np.sqrt(W.a[c] ** 2 + W.e[c] ** 2)
            Xi[i, j] = to_raw(W, u[i, j] + du, c)
            truth[i], tnew[i] = j, nw[j].any()
        return Xi, truth, tnew, keep
    if kind == "mode":
        units = [b for b in np.unique(un[k == "mode"]) if ((k == "mode") & (un == b)).sum() >= 6]
        if not units:                                                          # small program: structure absent
            return Xi, truth, tnew, np.zeros(n, bool)
        for i in range(n):
            b = rng.choice(units)
            j = np.where((k == "mode") & (un == b))[0]
            j = j[len(j) // 2:]
            j = j[meas[i, j]]
            c = cols[j]
            m2 = rng.choice([x for x in range(3) if x != mode[i]])
            Xi[i, j] = to_raw(W, u[i, j] - W.off[c, mode[i]] + W.off[c, m2], c)
            truth[i], tnew[i] = j, nw[j].any()
        return Xi, truth, tnew, keep
    if kind == "twohop":
        full = [c for c in range(W.n_chain) if all(((k == nm) & (un == c)).any() for nm in ("chainA", "chainB", "chainC"))]
        if not full:                                                          # small program: structure absent
            return Xi, truth, tnew, np.zeros(n, bool)
        for i in range(n):
            c = rng.choice(full)
            ja, jb, jc = (int(np.where((k == nm) & (un == c))[0][0]) for nm in ("chainA", "chainB", "chainC"))
            if not meas[i, [ja, jb, jc]].all():
                keep[i] = False
                continue
            implied = np.sqrt(2) * u[i, jb] - u[i, ja]                       # = f2 = expected C
            Xi[i, jc] = to_raw(W, -np.sign(implied + 1e-9) * 2.3, cols[jc])
            truth[i], tnew[i] = np.array([jc]), nw[jc]
        return Xi, truth, tnew, keep
    raise ValueError(kind)


def abort_masks(cols_n, rng, n_pat=4, lo=0.2, hi=0.6, rand=0.3):
    """missing patterns: n_pat aborted tests (trailing block of lo..hi of the program missing) + n_pat random
    (rand share missing). Few distinct patterns keep the missing-pattern calibration cheap."""
    pats = []
    for _ in range(n_pat):
        m = np.zeros(cols_n, bool)
        m[int(cols_n * (1 - rng.uniform(lo, hi))):] = True
        pats.append(m)
    for _ in range(n_pat):
        pats.append(rng.random(cols_n) < rng.uniform(0.1, rand))
    return np.array(pats)


if __name__ == "__main__":                                                  # self-check of the known structure
    W = make_world(0)
    rng = np.random.default_rng(0)
    u, mode = latent(W, 20000, rng)
    C = np.corrcoef(u, rowvar=False)
    ja, jb, jc = (np.where((W.kind == nm) & (W.unit == 0))[0][0] for nm in ("chainA", "chainB", "chainC"))
    assert abs(C[ja, jb] - 0.7) < 0.05 and abs(C[jb, jc] - 0.7) < 0.05 and abs(C[ja, jc]) < 0.05
    g = np.where((W.kind == "group") & (W.unit == 0))[0]
    assert np.abs(C[np.ix_(g, g)][~np.eye(len(g), dtype=bool)]).min() > 0.6
    cols = program(W, rng)
    X, uu, md = sample(W, 400, rng, cols)
    Xc = sample(W, 256, rng, cols)[0]
    for kd in ("shift", "relation", "group", "mode", "twohop"):
        Xi, tr, tn, kp = inject(W, cols, X, uu, md, kd, rng, Xc)
        assert kp.mean() > 0.5 and all(len(t) for t, k_ in zip(tr, kp) if k_), kd
        print(kd, "kept", kp.mean(), "new-target share", tn[kp].mean(), "cells/host", np.mean([len(t) for t in tr]))
    print("ok")

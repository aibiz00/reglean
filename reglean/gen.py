"""ReGlean table generator: one synthetic table per call, with the
anomalous chips' cause cells.

Sources: the five OutFormer priors (called from third_party/outformer/data_priors, unchanged) and reglean/synth.py structures.
Cause-cell masks:
  structure_scm                counterfactual: the same SCM noise run without the perturbation; cells that moved by more
                               than TOL x the column sd
  measure_scm                  root cells: observed nodes whose noise was scaled up and that moved by more than TOL sd
                               (a row qualifies as anomalous when any cell moved by more than TOL sd)
  prob_copula                  counterfactual: the same latent draw before its uniforms were pushed; the pushed columns
                               (latent change > 1e-3; the cdf -> icdf round trip leaves ~1e-7 on the others)
  dep_copula                   cells whose standardised conditional residual under the true latent precision exceeds 3
  gmm                          inflated dimensions whose deviation from the nearest component exceeds the chi2_1 95%
                               quantile (else the largest one)
  synth_group / _mode / _twohop   the columns synth.inject reports
Density sources (DENSITY_SOURCES, added to training with train.py --extra). dens_mix / dens_local: every cell in range, only the
chip is rare, so there are no cause cells (chip label only). They differ from the held-out density suite (density.py):
  dens_mix     OutFormer gmm normals; anomaly = cells of two normals from different components, crossed at a random
               30-70% of the cells, kept when outside every component (min squared Mahalanobis > chi2_P 95%)
  dens_local   2-4 isotropic clusters, scales log-uniform in [0.05, 1], centres N(0, 4^2); anomaly = the tightest centre
               + a random direction of length U(3, 6) x scale x sqrt(P), kept when outside every cluster's chi2_P 95%
  dens_rel     Gaussian / Student-t mixture with anisotropic, rotated, tight-subspace components; anomaly = a proposal
               (own tail, a few dimensions moved by conditional sd, padded box) kept when its true density is below
               the normals' 0.5% quantile (_dens_rel). The moved dimensions are its cause cells.
Anomalous rows with an empty mask are dropped. cell_ok marks the rows whose mask is local (<= LOCAL of the cells):
only those train the cell head; spread anomalies (a replaced block covariance, a changed SCM structure) give the chip
label only. synth.py relation / shift are not used: they follow the ADBench evaluation
injection rule (ablation/inject_bench.py).

python -m reglean.gen      (self-check)
"""

import random
import sys
import types
from pathlib import Path

import numpy as np
import torch

from reglean.paths import THIRD_PARTY

REPO = THIRD_PARTY / "outformer"                                # data_priors/ of OutFormer (vendored, commit 9ae83ca)
sys.path[:0] = [str(REPO)]
for _m in ("seaborn", "matplotlib", "matplotlib.pyplot"):        # imported by copula.py for plots only
    sys.modules.setdefault(_m, types.ModuleType(_m))
from data_priors.copula import CopulaGenerator  # noqa: E402
from data_priors.gmm import make_NdMclusterGMM  # noqa: E402
from data_priors.scm import create_weight_mask, make_measureSCM, make_structureSCM, random_noise_scales_per_sample  # noqa: E402
from reglean.synth import inject, make_world, program, sample  # noqa: E402
for _m in ("seaborn", "matplotlib.pyplot", "matplotlib"):       # drop the stubs so later imports (DTE) get the real package
    if not hasattr(sys.modules.get(_m), "__file__"):
        sys.modules.pop(_m, None)

SOURCES = ("structure_scm", "measure_scm", "prob_copula", "dep_copula", "gmm", "synth_group", "synth_mode", "synth_twohop")
DENSITY_SOURCES = ("dens_mix", "dens_local", "dens_rel")
# density.py held-out shapes, added for a larger encoder. between at P>16 is not a low-density anomaly (density.py); train remaps it.
DENSITY_SUITE = ("dens_diffuse", "dens_ring", "dens_grad", "dens_between")
# stage 2: relative-density tables whose local scale is set by a location cue of strength r. One source per family and
# difficulty bin (r0: 0.2-0.43 weak, r1: 0.43-0.93, r2: 0.93-2 strong; log-uniform inside), so a curriculum can weigh the
# bins. Not the DensBench generators (bench/densbench.py), which stay held out.
WEAK_R = {"r0": (0.2, 0.43), "r1": (0.43, 0.93), "r2": (0.93, 2.0)}
WEAK_SOURCES = tuple(f"dens_{k}_{b}" for k in ("wgrad", "wclust") for b in WEAK_R)
# ZB_SOURCES: one generator per construction, strength r over the
# bins r1 + r2 = 0.43-2 (in r0 most anomalies are not separable by density). dens_wclust_r12 is the
# multi-density-cluster local outlier of the LOF definition (Breunig et al. 2000), = lof_local at r = 1.
ZB_R = {"r12": (0.43, 2.0)}
ZB_LOCAL = ("dens_wgrad_r12", "dens_wclust_r12")
ZB_SOURCES = ("structure_scm", "measure_scm", "prob_copula", "dep_copula", "gmm", "dens_mix") + ZB_LOCAL
CLASS_SOURCES = ("rare_combo", "gmm_class")
TOL = 0.5
LOCAL = 0.3
CHI2_95 = 3.841


def _seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _np(t):
    return t.detach().cpu().numpy().astype(np.float64)


def _scm(kind, P, n_in, n_an, s):
    lo = max(int(np.sqrt(P)) - 3, 2)
    h_lo = max(P // lo + 2, 2)
    make = make_structureSCM if kind == "structure_scm" else make_measureSCM
    # max layers >= lo: at P >= 81 the OutFormer bounds (lo > 5 layers) can never give l x h >= P and the redraw loop
    # in StructuralCausalModel never ends (P <= 128 pretraining); unchanged for P < 81
    m = make(P, lo, max(5, lo), h_lo, max(h_lo, min(h_lo + 7, 40)), 1.5, 4.0, device="cpu")
    X = _np(m.sample_inliers(n_in))
    n = 2 * n_an
    x = torch.ones((n, m.h))
    if kind == "structure_scm":
        wm = create_weight_mask(n, m.mlp.layers, m.chosen_nodes, perturb_prob=max(0.03, 0.2 * 50 / (P + 50)))
        run = lambda pert: m.mlp.forward_with_weight_masks(x, weight_masks=wm if pert else None)
    else:
        ns = random_noise_scales_per_sample(n, [l.out_features for l in m.mlp.layers], m.chosen_nodes, high_noise=5.0,
                                            high_noise_prob=0.2 if P < 50 else max(0.01, 0.2 * 50 / (P + 50)))
        run = lambda pert: m.mlp.forward_with_noise_scales(x, noise_scales=ns if pert else None)
    torch.manual_seed(s + 1)
    A = _np(run(True)[:, m.chosen_nodes])
    torch.manual_seed(s + 1)
    B = _np(run(False)[:, m.chosen_nodes])
    moved = np.abs(A - B) > TOL * np.maximum(X.std(0), 1e-9)
    if kind == "structure_scm":
        return X, A, moved, B, moved.any(1)
    root = _np(torch.cat(ns, 1)[:, m.chosen_nodes]) > 1
    return X, A, root & moved, B, moved.any(1)


def _copula(kind, P, n_in, n_an, s):
    g = CopulaGenerator(num_dims=P, device="cpu")
    X = _np(g._transform(g.sample_inliers(n_in)))
    n = 2 * n_an
    if kind == "prob_copula":
        torch.manual_seed(s + 1)
        base = torch.randn(n, P) @ g.chol_base.T
        torch.manual_seed(s + 1)
        lat = g.sample_outliers(n, method="probablistic", strength=random.uniform(0.2, 0.4))
        M = _np((lat - base).abs()) > 1e-3
        return X, _np(g._transform(lat)), M, _np(g._transform(base)), M.any(1)
    lat = g.sample_outliers(n, method="dependence", strength=random.uniform(0.97, 0.99))
    L = np.linalg.inv(_np(g.chol_base @ g.chol_base.T))
    r = _np(lat) @ L / np.sqrt(np.diag(L))
    M = np.abs(r) > 3
    return X, _np(g._transform(lat)), M, None, M.any(1)


def _gmm(P, n_in, n_an, s):
    k = np.random.randint(2, 6)
    m = make_NdMclusterGMM(dim=P, num_cluster=k, weights=torch.full((k,), 1 / k), max_mean=np.random.randint(2, 6),
                           max_var=np.random.randint(2, 6), inflate_full=False, device="cpu", percentile=0.9, delta=0.05)
    X, A = _np(m.draw_inliers(n_in)), m.draw_local_anomalies(n_an)
    near = m.get_squared_batched_dist(A).argmin(1)
    dev = _np((A - m.means[near]) ** 2 / torch.diagonal(m.covariances, dim1=-2, dim2=-1)[near])
    sub = np.zeros(P, bool)
    sub[_np(m.sub_dims).astype(int)] = True
    dev = np.where(sub, dev, 0.0)
    M = dev > CHI2_95
    M[np.arange(len(M)), dev.argmax(1)] = True
    return X, _np(A), M, None, M.any(1)


def _gmm_class(P, n_in, n_an, s):
    """POP_ROUTING_PLAN 7: anomalies labelled by origin, not density. k normal clusters (low-rank + diagonal covariance); the
    anomalies come from one extra cluster whose mean is a normal cluster's mean shifted by 0.5~2 (raw units) on a random
    30~100% of the columns, with its own covariance, so many sit where normals are dense. table() then applies the strong
    skewed marginal map (gen.AUGZ_P), the condition under which the layer-0 population axis hurt (syn_class.py: 50% of tables)."""
    rng = np.random.default_rng(s)
    k, r = int(rng.integers(2, 6)), max(1, P // 4)
    mu = rng.uniform(-3, 3, (k + 1, P))
    L = [rng.normal(size=(P, r)) / np.sqrt(r) for _ in range(k + 1)]
    dg = rng.uniform(0.2, 1.0, (k + 1, P))
    cols = rng.random(P) < rng.uniform(0.3, 1.0)
    cols[rng.integers(P)] = True
    mu[k] = mu[int(rng.integers(k))] + np.where(cols, rng.choice([-1, 1], P) * rng.uniform(0.5, 2.0), 0.0)
    draw = lambda c, n: mu[c] + rng.normal(size=(n, r)) @ L[c].T + rng.normal(size=(n, P)) * np.sqrt(dg[c])
    comp = rng.integers(k, size=n_in)
    X = np.concatenate([draw(c, (comp == c).sum()) for c in range(k)])[rng.permutation(n_in)]
    A = draw(k, n_an)
    return X, A, np.broadcast_to(cols, A.shape).copy(), None, np.ones(n_an, bool)


def patchwork(Xc, n, rng, bmin=2, bmax=8):
    """POP_ROUTING 9: n anomalies stitched from context normals. Columns ordered by average-linkage clustering of 1 - |corr|
    and cut into contiguous blocks of 2~8; each block of an anomaly is copied from a different random context row. Every local
    pattern (a column with its correlated neighbours) exists in the context; the combination across blocks is new."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    P = Xc.shape[1]
    order = np.arange(P)
    if P > 2:
        Z = np.nan_to_num((Xc - np.nanmean(Xc, 0)) / (np.nanstd(Xc, 0) + 1e-9))
        D = 1 - np.abs(np.nan_to_num(np.corrcoef(Z, rowvar=False)))
        np.fill_diagonal(D, 0)
        order = leaves_list(linkage(squareform(np.clip((D + D.T) / 2, 0, None), checks=False), "average"))
    cuts, i = [], 0
    while i < P:
        w = int(rng.integers(bmin, bmax + 1)) if P >= 2 * bmin else 1
        cuts.append(order[i:i + w]); i += w
    out = np.empty((n, P), Xc.dtype)
    for r in range(n):
        rows = rng.choice(len(Xc), len(cuts), replace=len(cuts) > len(Xc))
        for b, j in zip(cuts, rows):
            out[r, b] = Xc[j, b]
    return out


def _synth(kind, P, n_in, n_an, s):
    Pw = P + P // 4
    for r in range(10):                                                     # the program can miss the structure: redraw
        rng = np.random.default_rng(s + 7919 * r)
        W = make_world(seed=s + 7919 * r, P=Pw, n_chain=max(1, P // 25), mode_share=max(0.1, 10.5 / Pw),  # 10 / 77 * 77 < 10: P 62 had no mode block
                       group_share=0.2 if Pw < 100 else 0.45)               # small world: room for a chain and a mode block
        cols = program(W, rng, P=P)
        X, u, mode = sample(W, n_in + n_an, rng, cols, miss=0)
        A, truth, _, keep = inject(W, cols, X[n_in:], u[n_in:], mode[n_in:], kind.split("_")[1], rng, X[:256])
        if keep.any():
            break
    M = np.zeros(A.shape, bool)
    for i, t in enumerate(truth):
        M[i, t] = True
    return X[:n_in], A[keep], M[keep], None, M[keep].any(1)


def _dens(kind, P, n_in, n_an, s):
    from scipy.stats import chi2
    rng = np.random.default_rng(s)
    thr = chi2.ppf(0.95, P)
    if kind == "dens_mix":
        k = np.random.randint(2, 6)
        m = make_NdMclusterGMM(dim=P, num_cluster=k, weights=torch.full((k,), 1 / k), max_mean=np.random.randint(2, 6),
                               max_var=np.random.randint(2, 6), inflate_full=False, device="cpu", percentile=0.9, delta=0.05)
        X = _np(m.draw_inliers(n_in + 20 * n_an))
        mu, var = _np(m.means), _np(torch.diagonal(m.covariances, dim1=-2, dim2=-1))
        d2 = lambda Y: (((Y[:, None] - mu[None]) ** 2) / var[None]).sum(-1)
        comp = d2(X).argmin(1)
        a, b = rng.integers(len(X), size=(2, 40 * n_an))
        a, b = a[comp[a] != comp[b]], b[comp[a] != comp[b]]
        S = rng.random((len(a), P)) < rng.uniform(0.3, 0.7, (len(a), 1))
        A = np.where(S, X[b], X[a])
        A = A[d2(A).min(1) > thr][:n_an]
        X = X[:n_in]
    else:
        K = int(rng.integers(2, 5))
        c = rng.normal(0, 4, (K, P))
        sc = np.exp(rng.uniform(np.log(0.05), 0, K))
        comp = rng.integers(K, size=n_in)
        X = c[comp] + sc[comp, None] * rng.normal(size=(n_in, P))
        t = sc.argmin()
        u = rng.normal(size=(4 * n_an, P))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        A = c[t] + u * rng.uniform(3, 6, (len(u), 1)) * sc[t] * np.sqrt(P)
        A = A[(((A[:, None] - c[None]) ** 2).sum(-1) / sc[None] ** 2 > thr).all(1)][:n_an]
    return X, A, np.zeros(A.shape, bool), None, np.ones(len(A), bool)


def _dens_rel(P, n_in, n_an, s):
    """relative-density mixture labelled by the true density. 1-5 components, Gaussian or Student-t
    (nu 3-10), scales log-uniform over a 20x range, per-dimension anisotropy, at probability 0.3 a tight subspace, axes
    rotated at probability 0.5. Proposals: a component's own tail (whitened radius past its chi2_P 99.9-99.999%),
    a few dimensions moved by 2-6 conditional sd (those are the cause cells), or a uniform draw from the padded box.
    An anomaly is kept when its true log density is below the 0.5% quantile of the normals'."""
    from scipy.special import gammaln, logsumexp
    from scipy.stats import chi2
    rng = np.random.default_rng(s)
    K = int(rng.integers(1, 6))
    w = rng.dirichlet(np.full(K, 2.0))
    mu = rng.normal(0, 4, (K, P))
    base = np.exp(rng.uniform(np.log(0.05), 0, K))
    nu = np.where(rng.random(K) < 0.5, np.inf, rng.uniform(3, 10, K))
    L, Lam, logdet = [], [], []
    for k in range(K):
        sd = base[k] * np.exp(rng.uniform(-1, 1, P))
        if rng.random() < 0.3:
            sub = rng.random(P) < rng.uniform(0.2, 0.6)
            sd[sub] *= rng.uniform(0.05, 0.3)
        Q = np.linalg.qr(rng.normal(size=(P, P)))[0] if rng.random() < 0.5 else np.eye(P)
        S = (Q * sd ** 2) @ Q.T
        L.append(Q * sd)
        Lam.append(np.linalg.inv(S))
        logdet.append(2 * np.log(sd).sum())

    def logp(Y):
        out = []
        for k in range(K):
            D = Y - mu[k]
            m = np.einsum("ij,jk,ik->i", D, Lam[k], D)
            if np.isinf(nu[k]):
                lp = -0.5 * (m + logdet[k] + P * np.log(2 * np.pi))
            else:
                v = nu[k]
                lp = gammaln((v + P) / 2) - gammaln(v / 2) - 0.5 * P * np.log(v * np.pi) - 0.5 * logdet[k] \
                    - (v + P) / 2 * np.log1p(m / v)
            out.append(np.log(w[k]) + lp)
        return logsumexp(np.stack(out, 1), 1)

    def draw(k, n):
        z = rng.normal(size=(n, P))
        if not np.isinf(nu[k]):
            z /= np.sqrt(rng.chisquare(nu[k], (n, 1)) / nu[k])
        return mu[k] + z @ L[k].T

    comp = rng.choice(K, n_in, p=w)
    X = np.concatenate([draw(k, (comp == k).sum()) for k in range(K)])
    X = X[rng.permutation(n_in)]
    thr = np.quantile(logp(X), 0.005)
    A, M = [], []
    for _ in range(6):
        n = 4 * n_an
        kind = rng.choice(3, n, p=(0.4, 0.4, 0.2))
        k = rng.choice(K, n, p=w)
        Y, Mk = np.empty((n, P)), np.zeros((n, P), bool)
        for i in range(n):
            if kind[i] == 0:
                u = rng.normal(size=P)
                Y[i] = mu[k[i]] + L[k[i]] @ (u / np.linalg.norm(u)) * np.sqrt(chi2.ppf(rng.uniform(0.999, 0.99999), P))
            elif kind[i] == 1:
                x = draw(k[i], 1)[0]
                d = rng.choice(P, int(rng.integers(1, max(2, P // 2 + 1))), replace=False)
                csd = 1 / np.sqrt(np.diag(Lam[k[i]])[d])
                Y[i] = x
                Y[i, d] += rng.choice((-1, 1), len(d)) * rng.uniform(2, 6, len(d)) * csd
                Mk[i, d] = True
            else:
                lo, hi = X.min(0), X.max(0)
                Y[i] = rng.uniform(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        keep = logp(Y) < thr
        A.append(Y[keep])
        M.append(Mk[keep])
        if sum(len(a) for a in A) >= n_an:
            break
    A, M = np.concatenate(A)[:n_an], np.concatenate(M)[:n_an]
    return X, A, M, None, np.ones(len(A), bool)


def _rare_combo(P, n_in, n_an, s):
    """class-type anomaly as a rare joint pattern. Columns form blocks of
    3-8; each block has 3-8 latent states with a value pattern (binary, 3-6 level discrete or continuous columns; binary /
    discrete values flip with probability eps, continuous add noise). 1-3 blocks get one extra rare state whose value in
    every column is taken from a state drawn by the state probabilities (2 to half the block columns differ from the
    nearest common state), so each value is common and only the combination is rare. Normals take the rare state with
    probability rho (log-uniform 0.05%-1%, or 0 with probability 0.3): absent from most 128-chip contexts, present in most
    2048-chip ones. Binary and discrete columns only (V0 2nd version); binary state bits are 1 with probability 0.2, so
    most binary columns have one value over the middle half (IQR 0) as in real tables. Anomalies take the rare state in a non-empty subset of those blocks and are
    kept when their true log density is below the normals' 1% quantile. Cause cells: the columns of those blocks."""
    rng = np.random.default_rng(s)
    cuts, j = [], 0
    while j < P:
        w = int(rng.integers(3, 9))
        cuts.append((j, min(P, j + w)))
        j += w
    if len(cuts) > 1 and cuts[-1][1] - cuts[-1][0] < 3:                        # merge a short tail into the previous block
        last = cuts.pop()
        cuts[-1] = (cuts[-1][0], last[1])
    assert cuts[0][0] == 0 and cuts[-1][1] == P and all(a[1] == b[0] for a, b in zip(cuts, cuts[1:])), cuts
    kind = rng.choice(3, P, p=(0.75, 0.25, 0.0))                               # 0 binary, 1 discrete (2 continuous: off, V0 1)
    lev = rng.integers(3, 7, P)
    eps = rng.uniform(0.01, 0.08, P)
    sd = rng.uniform(0.2, 0.6, P)
    blocks = []
    for lo, hi in cuts:
        M = int(rng.integers(3, 9))
        pat = np.stack([np.where(kind[lo:hi] == 0, (rng.random(hi - lo) < 0.2).astype(int),   # skewed: IQR 0 (11.20)
                                 np.where(kind[lo:hi] == 1, rng.integers(0, lev[lo:hi]), rng.normal(0, 2, hi - lo)))
                        for _ in range(M)]).astype(float)
        blocks.append({"lo": lo, "hi": hi, "pat": pat, "pi": rng.dirichlet(np.full(M, 0.7))})
    rare = rng.choice(len(blocks), int(rng.integers(1, min(3, len(blocks)) + 1)), replace=False)
    rho = 0.0 if rng.random() < 0.3 else float(np.exp(rng.uniform(np.log(0.0005), np.log(0.01))))
    for r in rare:
        B = blocks[r]
        w = B["hi"] - B["lo"]
        for _ in range(200):                     # values from states drawn by their probability: each value common
            new = B["pat"][rng.choice(len(B["pat"]), size=w, p=B["pi"]), np.arange(w)]
            if 2 <= (np.abs(B["pat"] - new) > 1e-9).sum(1).min() <= max(2, w // 2):
                break
        B["pat"] = np.r_[B["pat"], new[None]]
        B["pi"] = np.r_[B["pi"] * (1 - rho), rho]

    def emit(B, st):
        lo, hi = B["lo"], B["hi"]
        V = B["pat"][st].copy()
        k, f = kind[lo:hi], rng.random(V.shape) < eps[lo:hi]
        V = np.where((k == 0) & f, 1 - V, V)
        V = np.where((k == 1) & f, rng.integers(0, lev[lo:hi], V.shape), V)
        return np.where(k == 2, V + rng.normal(size=V.shape) * sd[lo:hi], V)

    def logp(X):
        out = np.zeros(len(X))
        for B in blocks:
            lo, hi = B["lo"], B["hi"]
            x, k = X[:, None, lo:hi], kind[lo:hi]
            eq = np.abs(x - B["pat"][None]) < 1e-9
            l = np.where(k == 0, np.where(eq, np.log(1 - eps[lo:hi]), np.log(eps[lo:hi])),
                         np.where(k == 1, np.log(np.where(eq, 1 - eps[lo:hi], 0) + eps[lo:hi] / lev[lo:hi]),
                                  -0.5 * ((x - B["pat"][None]) / sd[lo:hi]) ** 2 - np.log(sd[lo:hi])))
            out += np.logaddexp.reduce(np.log(np.maximum(B["pi"], 1e-300))[None] + l.sum(-1), 1)
        return out

    def draw(n, force):
        X, Mk = np.empty((n, P)), np.zeros((n, P), bool)
        for bi, B in enumerate(blocks):
            st = rng.choice(len(B["pi"]), n, p=B["pi"])
            if force is not None and bi in rare:
                on = force[:, list(rare).index(bi)]
                st = np.where(on, len(B["pi"]) - 1, st)
                Mk[on, B["lo"]:B["hi"]] = True
            X[:, B["lo"]:B["hi"]] = emit(B, st)
        return X, Mk

    X, _ = draw(n_in, None)
    thr = np.quantile(logp(X), 0.01)
    A, M = [], []
    for _ in range(8):
        f = rng.random((6 * n_an, len(rare))) < 0.5
        f[~f.any(1), rng.integers(len(rare), size=(~f.any(1)).sum())] = True
        a, m = draw(6 * n_an, f)
        keep = logp(a) < thr
        A.append(a[keep]), M.append(m[keep])
        if sum(len(x) for x in A) >= n_an:
            break
    A, M = np.concatenate(A)[:n_an], np.concatenate(M)[:n_an]
    _rare_combo.logp = logp                                     # true density of the last table, for a check only
    return X, A, M, None, np.ones(len(A), bool)


def _dens_suite(kind, P, n_in, n_an, s):
    """density.py shapes as training tables: every anomaly cell stays in range, the chip is rare, no cause cells.
    between at P>16 is replaced with diffuse (averaging two normals is not low-density there)."""
    from scipy.stats import chi2
    rng = np.random.default_rng(s)
    if kind == "between" and P > 16:
        kind = "diffuse"
    if kind == "diffuse":
        C = np.corrcoef(rng.normal(size=(P, 2 * P)))
        L = np.linalg.cholesky(C + 1e-6 * np.eye(P))
        X = rng.normal(size=(n_in + n_an, P)) @ L.T
        u = rng.normal(size=(n_an, P))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        c = np.sqrt(max(chi2.ppf(0.999, P) - P, 1.0))
        return X[:n_in], X[n_in:] + c * u @ L.T
    if kind in ("ring", "grad"):
        Q = np.linalg.qr(rng.normal(size=(P, P)))[0]
        if kind == "ring":
            def draw(n, r):
                th = rng.uniform(0, 2 * np.pi, n)
                Y = 0.15 * rng.normal(size=(n, P))
                Y[:, 0] += r * np.cos(th)
                Y[:, 1] += r * np.sin(th)
                return Y
            return draw(n_in, 3.0) @ Q.T, draw(n_an, rng.uniform(0, 1.2, n_an)) @ Q.T
        def draw(t, k):
            Y = (0.05 + 0.95 * t)[:, None] * rng.normal(size=(len(t), P))
            Y[:, 1:] *= k[:, None]
            Y[:, 0] = 4 * t
            return Y
        return draw(rng.uniform(0, 1, n_in), np.ones(n_in)) @ Q.T, draw(rng.uniform(0, 0.15, n_an), np.full(n_an, 5.0)) @ Q.T
    if kind != "between":
        raise ValueError(kind)
    A = np.zeros((0, P))
    X = None
    for attempt in range(8):
        k = int(rng.integers(2, 6))
        m = make_NdMclusterGMM(dim=P, num_cluster=k, weights=torch.full((k,), 1 / k), max_mean=int(rng.integers(2, 6)),
                               max_var=int(rng.integers(2, 6)), inflate_full=False, device="cpu", percentile=0.9, delta=0.05)
        pool = _np(m.draw_inliers(n_in + 20 * n_an))
        mu, var = _np(m.means), _np(torch.diagonal(m.covariances, dim1=-2, dim2=-1))
        comp = (((pool[:, None] - mu[None]) ** 2) / var[None]).sum(-1).argmin(1)
        a, b = rng.integers(len(pool), size=(2, 40 * n_an))
        a, b = a[comp[a] != comp[b]], b[comp[a] != comp[b]]
        lam = rng.uniform(0.3, 0.7, (len(a), 1))
        Y = lam * pool[a] + (1 - lam) * pool[b]
        d2 = (((Y[:, None] - mu[None]) ** 2) / var[None]).sum(-1).min(1)
        A = np.concatenate([A, Y[d2 > chi2.ppf(0.95, P)]])
        X = pool[:n_in]
        if len(A) >= n_an:
            break
    return X, A[:n_an]


def _dens_weak(kind, P, n_in, n_an, s):
    """wgrad: latent t ~ U(0, 1); centre = random 3-harmonic curve scaled so that (curve extent) / (largest noise norm) ~ r;
    noise sd(t) = exp(linear interpolation of 5 knots in [log 0.05, 0]), not monotone. Anomaly: t where sd(t) is in its
    lowest 30%, noise 3-6x sd(t), capped at the largest sd.
    wclust: 3-6 Gaussian clusters, sd log-uniform 0.05-1, centres N(0, r^2) per dimension (they overlap at small r);
    anomaly = a point of one of the tighter clusters redrawn with 3-6x its sd, capped at the widest sd.
    Every anomalous cell is in range, the chip is sparse only relative to its own neighbourhood: no cause cells."""
    rng = np.random.default_rng(s)
    kind, rb = kind.split("_")
    r = float(np.exp(rng.uniform(*np.log({**WEAK_R, **ZB_R}[rb]))))
    if kind == "wgrad":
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
    K = int(rng.integers(3, 7))
    c, sd = rng.normal(0, r, (K, P)), np.exp(rng.uniform(np.log(0.05), 0, K))
    j = rng.integers(K, size=n_in)
    X = c[j] + sd[j, None] * rng.normal(size=(n_in, P))
    a = rng.choice(np.argsort(sd)[:max(1, K // 2)], n_an)
    sa = np.minimum(sd[a] * rng.uniform(3, 6, n_an), sd.max())
    return X, c[a] + sa[:, None] * rng.normal(size=(n_an, P))


LOCAL_SOURCES = ("adb_local", "lof_local")    # local-anomaly generators


def _adb_local(P, n_in, n_an, s):
    """ADBench 'local' anomalies (Han et al., NeurIPS 2022 D&B, sec. 3.3.2; adbench/datasets/data_generator.py
    generate_realistic_synthetic, mode 'local') on the inherited OutFormer prior: the normals are exactly gen 'gmm'
    (make_NdMclusterGMM, draw_inliers); the anomalies are drawn from the same mixture with every covariance scaled by
    alpha = 5 (ADBench default) and, as in ADBench, no outside-every-component filter (that filter is what makes the
    OutFormer 'local anomalies' of gen 'gmm' 79 % global, paper/analysis/reports/generator_types.md). Some anomalies fall
    inside the normal mass (label noise, kept as in ADBench)."""
    k = np.random.randint(2, 6)
    m = make_NdMclusterGMM(dim=P, num_cluster=k, weights=torch.full((k,), 1 / k), max_mean=np.random.randint(2, 6),
                           max_var=np.random.randint(2, 6), inflate_full=False, device="cpu", percentile=0.9, delta=0.05)
    X = _np(m.draw_inliers(n_in))
    rng = np.random.default_rng(s)
    mu, var = _np(m.means), _np(torch.diagonal(m.covariances, dim1=-2, dim2=-1))
    c = rng.choice(k, n_an, p=_np(m.weights) / _np(m.weights).sum())
    A = mu[c] + np.sqrt(5.0 * var[c]) * rng.normal(size=(n_an, P))
    return X, A, np.zeros(A.shape, bool), None, np.ones(n_an, bool)


def _lof_local(P, n_in, n_an, s):
    """The local outlier of the LOF definition (Breunig et al., SIGMOD 2000, Fig. 1: a dense cluster C2 next to a
    sparse cluster C1; o2, close to C2 but far relative to C2's own density, is a local outlier, though nearer to C2 than
    C1's points are to each other). K = 2-5 Gaussian clusters, sd log-uniform 0.05-1 (20x range), centres N(0, 1)
    per dimension so the clusters overlap column by column (no per-column shortcut); anomaly = a point of one of the
    tighter half of the clusters redrawn with 3-6x its sd, capped at the widest sd. Same construction as the weak-cue
    wclust generator at r = 1 (gen._dens_weak); this one is derived from the LOF
    definition and the kNN / LOF typing of the inherited generators; that overlap is disclosed."""
    rng = np.random.default_rng(s)
    K = int(rng.integers(2, 6))
    c, sd = rng.normal(0, 1, (K, P)), np.exp(rng.uniform(np.log(0.05), 0, K))
    j = rng.integers(K, size=n_in)
    X = c[j] + sd[j, None] * rng.normal(size=(n_in, P))
    a = rng.choice(np.argsort(sd)[:max(1, K // 2)], n_an)
    sa = np.minimum(sd[a] * rng.uniform(3, 6, n_an), sd.max())
    A = c[a] + sa[:, None] * rng.normal(size=(n_an, P))
    return X, A, np.zeros(A.shape, bool), None, np.ones(n_an, bool)


def table(source, P, n_in, n_an, seed):
    """-> dict X_in (n_in, P) normals, X_an (<= n_an, P) anomalies, M_an cause cells, cell_ok (local mask, trains the
    cell head), X_cf counterfactuals (or None). synth_mode / synth_twohop need P >= 32 (room for the structure)."""
    _seed(seed)
    if source.endswith("scm"):
        X, A, M, B, anom = _scm(source, P, n_in, n_an, seed)
    elif source.endswith("copula"):
        X, A, M, B, anom = _copula(source, P, n_in, n_an, seed)
    elif source == "gmm":
        X, A, M, B, anom = _gmm(P, n_in, n_an, seed)
    elif source == "dens_rel":
        X, A, M, B, anom = _dens_rel(P, n_in, n_an, seed)
    elif source == "gmm_class":
        X, A, M, B, anom = _gmm_class(P, n_in, n_an, seed)
    elif source == "adb_local":
        X, A, M, B, anom = _adb_local(P, n_in, n_an, seed)
    elif source == "lof_local":
        X, A, M, B, anom = _lof_local(P, n_in, n_an, seed)
    elif source == "rare_combo":
        X, A, M, B, anom = _rare_combo(P, n_in, n_an, seed)
    elif source in WEAK_SOURCES + ZB_LOCAL:
        X, A = _dens_weak(source[len("dens_"):], P, n_in, n_an, seed)
        M, B, anom = np.zeros(A.shape, bool), None, np.ones(len(A), bool)
    elif source in DENSITY_SUITE:
        kind = source[len("dens_"):]
        X, A = _dens_suite(kind, P, n_in, n_an, seed)
        M, B, anom = np.zeros(A.shape, bool), None, np.ones(len(A), bool)
    elif source.startswith("dens_"):
        X, A, M, B, anom = _dens(source, P, n_in, n_an, seed)
    else:
        X, A, M, B, anom = _synth(source, P, n_in, n_an, seed)
    ok = anom & np.isfinite(A).all(1)
    A, M = A[ok][:n_an], M[ok][:n_an]
    cell_ok = M.any(1) & (M.mean(1) <= LOCAL)
    t = {"X_in": X, "X_an": A, "M_an": M, "cell_ok": cell_ok, "X_cf": None if B is None else B[ok][:n_an],
         "source": source, "P": P}
    if source == "gmm_class":
        t = marginal_aug(t, np.random.default_rng(seed + 1), frac=(0.3, 1.0), kinds_p=AUGZ_P, skew=0.8)
    return t


AUG_KINDS = ("heavy", "lognormal", "discrete", "censor", "binary")
AUG_P = (0.15, 0.15, 0.2, 0.3, 0.2)                                    # mass-making maps weighted up
AUGZ_P = (0.1, 0.1, 0.15, 0.3, 0.35)                                   # --augz: more skewed binary / censor


def marginal_aug(t, rng, frac=(0.2, 1.0), kinds_p=AUG_P, skew=0.0):
    """real-table marginals: a monotone map on a uniform 20-100% of the columns (kinds drawn with
    AUG_P), the same map for normals,
    anomalies and counterfactuals. heavy sign(z)|z|^a (a 1.5-4), lognormal exp(s z) (s 0.5-2.5), discrete 2-20
    equal-width bins over the normals' 1-99% range, censor (values below the normals' q-quantile, q in [0.3, 0.99], set to
    it), binary (above a normals' quantile in [0.2, 0.99]); z by the normals' median / IQR. A cause cell whose mapped value equals its mapped
    counterfactual is dropped from the mask; anomalous rows whose cause cells were all erased are dropped (sources with
    counterfactuals). kinds_p / skew (--augz): kind weights, and the share of binary / censor maps whose
    quantile is drawn from [0.75, 0.99], so one value holds the middle half (IQR 0) as in most real discrete columns.
    -> new table dict (input untouched)."""
    X, A, M, cf = t["X_in"].copy(), t["X_an"].copy(), t["M_an"].copy(), None if t["X_cf"] is None else t["X_cf"].copy()
    P = X.shape[1]
    cols = rng.choice(P, int(round(P * rng.uniform(*frac))), replace=False)
    for j in cols:
        x = X[:, j]
        med = np.median(x)
        iqr = max(np.subtract(*np.percentile(x, [75, 25])), 1e-9)
        kind = AUG_KINDS[rng.choice(len(AUG_KINDS), p=kinds_p)]
        qlo = 0.75 if skew and rng.random() < skew else None             # skew 0 draws nothing: default stream unchanged
        if kind == "heavy":
            a = rng.uniform(1.5, 4.0)
            f = lambda v: np.sign((v - med) / iqr) * np.abs((v - med) / iqr) ** a
        elif kind == "lognormal":
            sg = rng.uniform(0.5, 2.5)
            f = lambda v: np.exp(np.clip(sg * (v - med) / iqr, -30, 30))
        elif kind == "discrete":
            lo, hi = np.percentile(x, [1, 99])
            k = int(rng.integers(2, 21))
            f = lambda v: np.clip(np.floor((v - lo) / max(hi - lo, 1e-9) * k), 0, k - 1)
        elif kind == "censor":
            q = np.quantile(x, rng.uniform(qlo or 0.3, 0.99))
            f = lambda v: np.maximum(v, q)
        else:
            q = np.quantile(x, rng.uniform(qlo or 0.2, 0.99))
            f = lambda v: (v > q).astype(float)
        X[:, j], A[:, j] = f(X[:, j]), f(A[:, j])
        if cf is not None:
            cf[:, j] = f(cf[:, j])
    keep = np.ones(len(A), bool)
    if cf is not None:
        M &= A != cf
        keep = M.any(1) | ~t["M_an"].any(1)                            # rows that had cause cells keep at least one
        keep &= (A != cf).any(1)
    ok = M.any(1) & (M.mean(1) <= LOCAL)
    return {**t, "X_in": X, "X_an": A[keep], "M_an": M[keep], "cell_ok": (t["cell_ok"] & ok)[keep],
            "X_cf": None if cf is None else cf[keep], "aug": True}


def missing(X, rng, rate):
    """random missing cells (NaN) at the given rate."""
    return np.where(rng.random(X.shape) < rate, np.nan, X)


def _check():
    """V0: per source and P, anomaly yield, mask size, counterfactual = normal (kNN AUROC ~ 0.5), the mask
    cells deviate more than the others (robust z and linear conditional residual vs the normals), chip difficulty."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors

    def knn(ref, X):
        mu, sd = ref.mean(0), ref.std(0) + 1e-9
        return NearestNeighbors(n_neighbors=5).fit((ref - mu) / sd).kneighbors((X - mu) / sd)[0].mean(1)

    def auc(p, n):
        return roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])

    rows = []
    for src in SOURCES:
        for P in ((32, 64) if src in ("synth_mode", "synth_twohop") else (8, 32)):
            for s in range(3):
                t = table(src, P, 1300, 300, 1000 * s + P)
                X, A, M, ok = t["X_in"], t["X_an"], t["M_an"], t["cell_ok"]
                ref, held = X[:1000], X[1000:]
                med = np.median(ref, 0)
                iqr = np.subtract(*np.percentile(ref, [75, 25], 0)) / 1.349 + 1e-9
                Z = np.abs((A - med) / iqr)
                Zr = (ref - ref.mean(0)) / (ref.std(0) + 1e-9)
                Lp = np.linalg.inv(np.cov(Zr, rowvar=False) + 0.1 * np.eye(P))
                R = np.abs(((A - ref.mean(0)) / (ref.std(0) + 1e-9)) @ Lp) / np.sqrt(np.diag(Lp))
                cell = np.maximum(Z, R)
                Ml, cl = M[ok], cell[ok]
                r = {"source": src, "P": P, "seed": s, "yield": len(A) / 300, "mask_cells": M.sum(1).mean(),
                     "local_share": ok.mean(), "local_mask_cells": Ml.sum(1).mean() if ok.any() else np.nan,
                     "hit1": Ml[np.arange(len(Ml)), cl.argmax(1)].mean() if ok.any() else np.nan,
                     "chance": Ml.mean() if ok.any() else np.nan,
                     "dev_in": cl[Ml].mean() if ok.any() else np.nan, "dev_out": cl[~Ml].mean() if ok.any() else np.nan,
                     "chip_knn_auc": auc(knn(ref, A), knn(ref, held)),
                     "cf_vs_normal_auc": auc(knn(ref, t["X_cf"]), knn(ref, held)) if t["X_cf"] is not None else np.nan}
                rows.append(r)
    d = pd.DataFrame(rows)
    from reglean.paths import RUNS
    out = RUNS / "reglean"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "gen_check.csv", index=False)
    g = d.groupby(["source", "P"]).mean(numeric_only=True).drop(columns="seed")
    print(g.round(3).to_string())
    assert (g["yield"] > 0.5).all(), "anomaly yield"
    h = g.dropna(subset=["hit1"])
    assert (h.hit1 > h.chance).all(), "mask cells not more deviant than chance"
    cf = g.cf_vs_normal_auc.dropna()
    assert ((cf > 0.4) & (cf < 0.6)).all(), "counterfactual is not a normal draw"


if __name__ == "__main__":
    _check()

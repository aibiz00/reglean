"""ReGlean graphs from the context. No learning.

Parameter graph (build):
Per parameter j: the M others with the largest |Spearman rho| over chips where both are measured (at least
max(10, 20% of the context) such chips), plus R random others (redrawn every training step, fixed seed at inference).
Edge features: Pearson r, Spearman rho, co-measured share, slope of j on k (clipped to +-5), random-edge flag.

Chip graph (chip_graph, 3.3b): each chip's K_CHIP nearest context chips by the mean squared z difference over the cells
both measured (v8's chip distance). Context chips exclude themselves. Edge features: log distance, log of the
neighbour's own mean distance to its K_CHIP context neighbours (its local spread), their log ratio (the LOF ingredient),
rank / K_CHIP, co-measured share.

python -m reglean.graph      (self-check)
"""

import numpy as np
import torch

N_EDGE_FEAT = 5
N_CHIP_FEAT = 5
K_CHIP = 10


def _rank(X):
    """per-column average ranks of the measured cells (NaN stays NaN), scaled to [0, 1]."""
    R = np.full(X.shape, np.nan)
    for j in range(X.shape[1]):
        m = np.isfinite(X[:, j])
        if m.sum() > 1:
            v = X[m, j]
            o = np.argsort(v, kind="stable")
            r = np.empty(len(v))
            r[o] = np.arange(len(v))
            _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)        # ties -> average rank
            r = (np.bincount(inv, r) / cnt)[inv]
            R[m, j] = r / (len(v) - 1)
    return R


def pair_stats(X, dev="cpu"):
    """pairwise-complete (P, P) correlation, slope of row-variable on column-variable, and co-measured count."""
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
    M = t(np.isfinite(X))
    X0 = t(np.nan_to_num(X)) * M
    n = M.T @ M
    sx, sxx = X0.T @ M, (X0 ** 2).T @ M                                        # sx[i, j] = sum of x_i where j measured
    sxy = X0.T @ X0
    vx = n * sxx - sx ** 2
    cov = n * sxy - sx * sx.T
    r = cov / torch.sqrt((vx * vx.T).clamp_min(1e-24))
    slope = cov / vx.T.clamp_min(1e-24)                                         # x_i on x_j
    ok = (vx > 1e-12) & (vx.T > 1e-12)
    return torch.where(ok, r, 0.0), torch.where(ok, slope, 0.0), n


def build(Xc, M=8, R=4, rng=None, dev="cpu"):
    """raw context (N, P) with NaN -> idx (P, K) long, feat (P, K, N_EDGE_FEAT) float32; K = min(M + R, P - 1)."""
    N, P = Xc.shape
    rng = rng if rng is not None else np.random.default_rng(0)
    K = min(M + R, P - 1)
    if K <= 0:
        return torch.zeros((P, 0), dtype=torch.long), torch.zeros((P, 0, N_EDGE_FEAT))
    r, slope, n = pair_stats(Xc, dev)
    rho, _, _ = pair_stats(_rank(Xc), dev)
    enough = n >= max(10, 0.2 * N)
    score = torch.where(enough, rho.abs(), -1.0)
    score.fill_diagonal_(-2.0)
    m = min(M, K)
    top = torch.topk(score, m, 1).indices.cpu().numpy()
    idx = np.empty((P, K), int)
    rand = np.zeros((P, K), bool)
    for j in range(P):
        rest = np.setdiff1d(np.arange(P), np.r_[top[j], j])
        idx[j] = np.r_[top[j], rng.choice(rest, K - m, replace=False)]
        rand[j, m:] = True
    it = torch.as_tensor(idx, device=r.device)
    g = lambda A: torch.gather(A, 1, it).float().cpu()
    feat = torch.stack([g(r), g(rho), g(n) / N, g(slope).clamp(-5, 5), torch.as_tensor(rand, dtype=torch.float32)], -1)
    return torch.as_tensor(idx), feat


def chip_d2(za, ma, zb, mb, P=None):
    """mean squared difference over co-measured cells (A, B) and the co-measured share of the P parameters (P: the
    table's real parameter count when the columns are padded); torch, any device."""
    ma, mb = ma.to(za.dtype), mb.to(za.dtype)
    za, zb = za * ma, zb * mb
    n = ma @ mb.T
    d2 = ((za ** 2) @ mb.T - 2 * za @ zb.T + ma @ (zb ** 2).T) / n.clamp_min(1)
    return d2.clamp_min(0), n / (P or za.shape[1])


def chip_graph(zq, mq, zc, mc, kdist=None, k=K_CHIP, P=None):
    """query chips (Q, P) against context chips (N, P) -> idx (Q, k), feat (Q, k, N_CHIP_FEAT), and for the context
    itself (kdist None, zq is zc) also kdist (N,), the context chips' own mean distance to their k neighbours."""
    self_graph = kdist is None
    d2, share = chip_d2(zq, mq, zc, mc, P)
    d2 = torch.where(share > 0, d2, torch.full_like(d2, 1e6))
    if self_graph:
        d2.fill_diagonal_(float("inf"))
    k = min(k, zc.shape[0] - int(self_graph))
    dk, idx = torch.topk(d2, k, 1, largest=False)
    d = dk.sqrt()
    if self_graph:
        kdist = d.mean(1)
    kn = kdist[idx]
    eps = 1e-3
    feat = torch.stack([torch.log(d + eps), torch.log(kn + eps), torch.log((d + eps) / (kn + eps)),
                        torch.arange(k, device=d.device, dtype=d.dtype).expand_as(d) / max(k, 1),
                        torch.gather(share, 1, idx)], -1)
    return (idx, feat, kdist) if self_graph else (idx, feat)


def _check():
    import pandas as pd
    rng = np.random.default_rng(0)
    N, P = 300, 12
    Z = rng.normal(size=(N, P))
    Z[:, 1] = 0.9 * Z[:, 0] + 0.3 * rng.normal(size=N)                         # linear partner of 0
    Z[:, 2] = np.exp(Z[:, 0])                                                   # monotone, nonlinear
    X = Z.copy()
    X[rng.random(X.shape) < 0.1] = np.nan
    r, slope, n = pair_stats(X)
    ref = pd.DataFrame(X).corr().values
    assert np.allclose(r.numpy()[~np.eye(P, dtype=bool)], ref[~np.eye(P, dtype=bool)], atol=1e-8), "pearson"
    rho, _, _ = pair_stats(_rank(X))
    ref_s = pd.DataFrame(X).corr(method="spearman").values
    print("spearman max abs diff vs pandas (ranks over each column, pandas re-ranks per pair):",
          float(np.abs(rho.numpy() - ref_s)[~np.eye(P, dtype=bool)].max()))
    idx, feat = build(X, M=3, R=2, rng=rng)
    assert idx.shape == (P, 5) and feat.shape == (P, 5, N_EDGE_FEAT)
    assert set(idx[0, :2].tolist()) == {1, 2}, idx[0]                          # strongest partners of 0 come first
    assert (feat[:, 3:, 4] == 1).all() and (feat[:, :3, 4] == 0).all()
    assert not (idx == torch.arange(P)[:, None]).any(), "self edge"
    assert all(len(set(row.tolist())) == 5 for row in idx), "duplicate edge"
    i2, _ = build(X[:, :3], M=8, R=4)
    assert i2.shape == (3, 2)
    print("graph ok", idx[0].tolist(), feat[0, :, :2].numpy().round(2).tolist())
    # chip graph: a point just outside a tight cluster has a large distance ratio to its neighbours' spread
    Zc = torch.tensor(np.r_[rng.normal(0, 0.1, (100, 4)), 6 + rng.normal(0, 1, (100, 4))], dtype=torch.float32)
    Mc = torch.ones_like(Zc, dtype=torch.bool)
    ci, cf, kd = chip_graph(Zc, Mc, Zc, Mc)
    assert not (ci == torch.arange(200)[:, None]).any(), "chip self edge"
    zq = torch.tensor([[0.0, 0, 0, 0], [0.5, 0.5, 0, 0], [6.0, 6, 6, 6]])
    qi, qf = chip_graph(zq, torch.ones_like(zq, dtype=torch.bool), Zc, Mc, kd)
    ratio = qf[:, :, 2].mean(1)
    assert ratio[1] > ratio[0] + 1 and ratio[1] > ratio[2] + 1, ratio            # local outlier stands out by the ratio
    mq = torch.ones_like(zq, dtype=torch.bool)
    mq[1, 0] = False
    z2 = zq.clone(); z2[1, 0] = 100.0                                            # unmeasured cell must not move distances
    assert torch.allclose(chip_graph(z2, mq, Zc, Mc, kd)[1], chip_graph(zq, mq, Zc, Mc, kd)[1]), "chip graph leak"
    print("chip graph ok, log ratio (in tight, local outlier, in wide):", ratio.numpy().round(2).tolist())


if __name__ == "__main__":
    _check()

"""ReGlean network: cell tokens + chip tokens, three attention axes per layer,
three heads. The context never reads the query: its per-layer states are computed once per table (encode) and every
query chip is scored against that cache independently (query).

Batched: every tensor carries a leading table axis B.
Tables of different size are padded: padded parameters are unmeasured in every chip, padded context chips have no
measured cell and are masked out of every attention (rowc). Unbatched inputs (no table axis) work as before and give
the same numbers as one table of a batch. Parameter names are unchanged, so earlier checkpoints load.

Shapes (per table): context z (N, P), query z (Q, P); vis = measured; hide = query cells whose value is replaced by
[MASK] (NLL targets). Parameter graph idx (P, K), feat (P, K, N_EDGE_FEAT) from graph.build.
chip_graph=True: the chip axis attends over the chip kNN graph (graph.chip_graph) with the edge
features (distance, neighbour spread, their ratio) as attention bias and value; hidden query cells are left out of the
distances. chip_graph=False is the first design (dense attention over context chip tokens).
Layer.off (set of "rel", "pop", "chip"): skip that axis in the query pass.
Layer.drop (same names): skip that axis in the context and the query pass, in training too (train --axis_off:
the model is trained without the axis).
pop_dens=True: the query population axis also reads its softmax normaliser (Attn dens), a kernel
density of the query cell's state among the context cells of its column, independent of the context size.
pop_summary=True: the query population axis reads the
column's inducing-point summary of the context (the n_ind outputs of pop_sum) instead of the N context cells, so it
compares a query value with the context distribution rather than retrieving matching context cells.
rank=True: each measured cell also embeds its rank and tie share among the context values of its column
(rank_feat); attention can see whether a value occurs in the context but not count how often.

python -m reglean.net      (self-check: shapes, query independence, no leak from hidden or missing cells,
                             parameter-permutation equivariance, context-order invariance, batched = one table at a time)
"""

import math

import torch
import torch.nn as nn

from reglean.graph import K_CHIP, N_CHIP_FEAT, N_EDGE_FEAT, chip_graph


def mmean(x, m, dim):
    m = m.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(dim) / m.sum(dim).clamp_min(1.0)


class Attn(nn.Module):
    """multi-head attention with a learned null key (a query whose keys are all masked reads the null).
    dens=True: also adds, per head, logsumexp of the scores over the usable keys minus log(their count) (the softmax
    normaliser, a kernel density of the query among the keys that softmax throws away) through a Linear(heads, d)."""

    def __init__(self, d, heads, dens=False):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.null = nn.Parameter(torch.zeros(2, d))
        self.ln = nn.LayerNorm(d)
        self.dens = nn.Linear(heads, d) if dens else None
        if dens:                                    # starts as a no-op
            nn.init.zeros_(self.dens.weight)
            nn.init.zeros_(self.dens.bias)

    def forward(self, x, kv, mask=None, qx=None, kx=None):
        """x (..., Lq, d), kv (..., Lk, d), mask (..., Lk) True = usable -> x + attention, normed.
        qx / kx: other inputs for the query / key projections (default x / kv); values always come from kv."""
        B = kv.shape[:-2]
        nk = self.null[0].expand(*B, 1, -1)
        nv = self.null[1].expand(*B, 1, -1)
        k = torch.cat([self.k(kv if kx is None else kx), nk], -2)
        v = torch.cat([self.v(kv), nv], -2)
        if mask is None:
            mask = torch.ones(kv.shape[:-1], dtype=torch.bool, device=kv.device)
        mask = torch.cat([mask, torch.ones(*B, 1, dtype=torch.bool, device=kv.device)], -1)
        split = lambda t: t.unflatten(-1, (self.h, self.dh)).transpose(-3, -2)          # (..., h, L, dh)
        q, k, v = split(self.q(x if qx is None else qx)), split(k), split(v)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        s = s.masked_fill(~mask[..., None, None, :], float("-inf"))
        out = self.o((torch.softmax(s, -1) @ v).transpose(-3, -2).flatten(-2))
        if self.dens is not None:
            n = mask[..., :-1].sum(-1)                                                   # usable keys, null excluded
            lse = torch.logsumexp(s[..., :-1], -1) - torch.log(n.clamp_min(1).to(s.dtype))[..., None, None]
            lse = torch.where((n > 0)[..., None, None], lse, torch.zeros_like(lse))      # (..., h, Lq)
            out = out + self.dens(lse.transpose(-1, -2))
        return self.ln(x + out)


def _gather_cols(x, idx):
    """x (B, R, P, ...) and idx (B, P, K) -> x[b, r, idx[b, p, k]] as (B, R, P, K, ...)."""
    B, R, P = x.shape[:3]
    K = idx.shape[-1]
    flat = idx.reshape(B, 1, P * K).expand(B, R, P * K)
    rest = x.shape[3:]
    flat = flat.reshape(B, R, P * K, *([1] * len(rest))).expand(B, R, P * K, *rest)
    return torch.gather(x, 2, flat).reshape(B, R, P, K, *rest)


class RelAttn(nn.Module):
    """relation axis: cell (i, j) attends to the measured graph neighbours (i, k) of its own chip and to its chip token."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.e = nn.Sequential(nn.Linear(N_EDGE_FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.ln = nn.LayerNorm(d)

    def forward(self, h, g, vis, idx, feat):
        """h (B, R, P, d), g (B, R, d), vis (B, R, P), idx (B, P, K), feat (B, P, K, F)."""
        B, R, P, d = h.shape
        kv = torch.cat([_gather_cols(h, idx) + self.e(feat)[:, None], g[:, :, None, None].expand(B, R, P, 1, d)], 3)
        m = torch.cat([_gather_cols(vis, idx), torch.ones(B, R, P, 1, dtype=torch.bool, device=h.device)], 3)
        q = self.q(h).view(B, R, P, self.h, 1, self.dh)
        k = self.k(kv).view(B, R, P, -1, self.h, self.dh).transpose(3, 4)             # (B, R, P, h, K+1, dh)
        v = self.v(kv).view(B, R, P, -1, self.h, self.dh).transpose(3, 4)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)                               # (B, R, P, h, 1, K+1)
        s = s.masked_fill(~m[:, :, :, None, None, :], float("-inf"))
        out = (torch.softmax(s, -1) @ v).reshape(B, R, P, d)
        return self.ln(h + self.o(out))


class ChipAttn(nn.Module):
    """chip axis on the chip kNN graph: chip r attends to its K context neighbours; edge features enter as value and as
    a per-head attention bias, so the attention can weigh neighbours by distance and local spread."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.e = nn.Sequential(nn.Linear(N_CHIP_FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.b = nn.Linear(N_CHIP_FEAT, heads)
        self.ln = nn.LayerNorm(d)

    def forward(self, g, G, idx, feat):
        """g (B, R, d), G (B, N, d), idx (B, R, K) into G, feat (B, R, K, F)."""
        B, R, K = idx.shape
        d = g.shape[-1]
        Gk = torch.gather(G, 1, idx.reshape(B, R * K, 1).expand(B, R * K, d)).view(B, R, K, d)
        kv = Gk + self.e(feat)
        q = self.q(g).view(B, R, self.h, 1, self.dh)
        k = self.k(kv).view(B, R, K, self.h, self.dh).transpose(2, 3)                    # (B, R, h, K, dh)
        v = self.v(kv).view(B, R, K, self.h, self.dh).transpose(2, 3)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + self.b(feat).permute(0, 1, 3, 2)[:, :, :, None]
        w = torch.softmax(s, -1)
        if getattr(self, "record", False):                                              # inspect.py reads it
            self.w = w[:, :, :, 0].mean(2).detach()                                        # (B, R, K), mean over heads
        out = (w @ v).reshape(B, R, -1)
        return self.ln(g + self.o(out))


def ffn(d):
    return nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))


class Layer(nn.Module):
    def __init__(self, d, heads, n_ind, chip_graph=False, pop_summary=False, pop_dens=False, qgate=False, qgate_b0=4.0,
                 pop_marg=False, pop_drop=0.0, pop_nbr=False):
        super().__init__()
        self.rel = RelAttn(d, heads)
        self.ind = nn.Parameter(torch.randn(n_ind, d) * 0.02)
        self.pop_sum, self.pop_ctx, self.pop_q = Attn(d, heads), Attn(d, heads), Attn(d, heads, dens=pop_dens)
        self.chip_own = Attn(d, heads)
        self.chip_graph = chip_graph
        self.chip_ctx, self.chip_q = (ChipAttn(d, heads), ChipAttn(d, heads)) if chip_graph else (Attn(d, heads), Attn(d, heads))
        self.fh, self.fg = ffn(d), ffn(d)
        self.nh, self.ng = nn.LayerNorm(d), nn.LayerNorm(d)
        self.off = set()
        self.drop = set()                           # axis_off: removed from both passes (A1-A3)
        self.pop_summary = pop_summary
        self.pop_marg = pop_marg                    # POP_ROUTING 8: query pop axis matches on the cell's own value embedding only
        self.pop_drop = pop_drop                    # POP_ROUTING 8: training skips the query pop axis per table with this share
        self.pop_nbr = pop_nbr                      # POP_ROUTING 9: query pop axis reads only the chip's K nearest context chips
        self.qgate = nn.Linear(3 * d, 1) if qgate else None                    # POP_ROUTING_PLAN R4: per query cell
        if qgate:                                                               # weight of the population axis update;
            nn.init.zeros_(self.qgate.weight)                                   # starts at sigmoid(qgate_b0) (4: 0.98)
            nn.init.constant_(self.qgate.bias, qgate_b0)

    def ctx(self, h, g, vis, idx, feat, rowc, cg=None):
        """context rows only, h (B, N, P, d), g (B, N, d). (1) relation, (2) population via inducing points, (3) chip.
        rowc (B, N): real (not padded) context chips. cg = (idx, feat) of the context chip graph when chip_graph."""
        if "rel" not in self.drop:
            h = self.rel(h, g, vis, idx, feat)
        S = None
        if "pop" not in self.drop:
            hT, vT = h.transpose(1, 2), vis.transpose(1, 2)                                 # (B, P, N, d)
            S = self.pop_sum(self.ind.expand(*hT.shape[:2], -1, -1), hT, vT)               # (B, P, n_ind, d)
            h = self.pop_ctx(hT, S).transpose(1, 2)
        g = self.chip_own(g[:, :, None], h, vis)[:, :, 0]
        if "chip" not in self.drop:
            g = self.chip_ctx(g, g, *cg) if self.chip_graph else self.chip_ctx(g, g, rowc)
        return self.nh(h + self.fh(h)), self.ng(g + self.fg(g)), S

    def query(self, h, g, vis, idx, feat, hc, gc, visc, rowc, qg=None, Sc=None, h0=None, h0c=None):
        """query rows against this layer's context output (hc, gc); query rows never see each other.
        qg = (idx, feat) of the query chips' context neighbours when chip_graph. self.off skips axes (knockout)."""
        off = self.off | self.drop
        if "rel" not in off:
            h = self.rel(h, g, vis, idx, feat)
        hpre = h                                        # off "prepop": chip pooling reads the cells before the pop axis
        if "pop" not in off:
            if self.pop_summary:                                                     # (B, P, n_ind, d), all usable
                hp = self.pop_q(h.transpose(1, 2), Sc).transpose(1, 2)
            elif self.pop_nbr:                          # same column, but only in the query chip's chip-graph neighbours
                ix = qg[0]                                                           # (B, Q, K) context rows
                B, Q, K = ix.shape
                N, P, d = hc.shape[1:]
                hn = torch.gather(hc, 1, ix.reshape(B, Q * K, 1, 1).expand(B, Q * K, P, d)).view(B, Q, K, P, d)
                vn = torch.gather(visc, 1, ix.reshape(B, Q * K, 1).expand(B, Q * K, P)).view(B, Q, K, P)
                qx = kx = None
                if self.pop_marg:                       # POP_ROUTING 10: + match on value embedding only (pnbr_marg)
                    kx = torch.gather(h0c, 1, ix.reshape(B, Q * K, 1, 1).expand(B, Q * K, P, d)).view(B, Q, K, P, d)
                    qx, kx = h0[:, :, :, None], kx.permute(0, 1, 3, 2, 4)
                hp = self.pop_q(h[:, :, :, None], hn.permute(0, 1, 3, 2, 4), vn.permute(0, 1, 3, 2), qx=qx, kx=kx)[:, :, :, 0]
            elif self.pop_marg:                         # keys / queries: value + column card only, no other column mixed in
                hp = self.pop_q(h.transpose(1, 2), hc.transpose(1, 2), visc.transpose(1, 2),
                                qx=h0.transpose(1, 2), kx=h0c.transpose(1, 2)).transpose(1, 2)
            else:
                hp = self.pop_q(h.transpose(1, 2), hc.transpose(1, 2), visc.transpose(1, 2)).transpose(1, 2)
            if self.qgate is not None:                  # g = 1: axis as trained, g = 0: axis skipped (knockout)
                cs = mmean(hc, visc, 1)                                              # (B, P, d) column summary
                ts = mmean(cs, visc.any(1), 1)                                       # (B, d) table summary
                x = torch.cat([h, cs[:, None].expand_as(h), ts[:, None, None].expand_as(h)], -1)
                gate = torch.sigmoid(self.qgate(x))
                self.last_gate = gate[..., 0].detach()
                hp = h + gate * (hp - h)
            if self.training and self.pop_drop > 0:
                keep = torch.rand(h.shape[0], device=h.device) >= self.pop_drop
                hp = torch.where(keep[:, None, None, None], hp, h)
            h = hp
        g = self.chip_own(g[:, :, None], hpre if "prepop" in off else h, vis)[:, :, 0]
        if "chip" not in off:
            if self.chip_graph:
                g = self.chip_q(g, gc, *qg)
            else:
                Q = g.shape[1]
                g = self.chip_q(g[:, :, None], gc[:, None].expand(-1, Q, -1, -1), rowc[:, None].expand(-1, Q, -1))[:, :, 0]
        return self.nh(h + self.fh(h)), self.ng(g + self.fg(g))


def _chip_graphs(zq, mq, zc, mc, rowc, colc, kdist=None):
    """per table chip graphs, padded to a common K: idx (B, R, K), feat (B, R, K, F) [, kdist (B, N)].
    colc (B, P): real parameters (the co-measured share is over the table's own P)."""
    B, N = rowc.shape
    out_i, out_f, out_k = [], [], []
    for b in range(B):
        n, P = int(rowc[b].sum()), int(colc[b].sum())
        if kdist is None:
            i, f, k = chip_graph(zc[b, :n], mc[b, :n], zc[b, :n], mc[b, :n], P=P)
            R = N
            out_k.append(torch.nn.functional.pad(k, (0, N - n)))
            rows = n
        else:
            i, f = chip_graph(zq[b], mq[b], zc[b, :n], mc[b, :n], kdist[b, :n], P=P)
            R, rows = zq.shape[1], zq.shape[1]
        ii = torch.zeros(R, K_CHIP, dtype=torch.long, device=zc.device)
        ff = torch.zeros(R, K_CHIP, N_CHIP_FEAT, dtype=zc.dtype, device=zc.device)
        ii[:rows, :i.shape[1]], ff[:rows, :i.shape[1]] = i, f
        if i.shape[1] < K_CHIP:                                                            # fewer than K context chips:
            ii[:rows, i.shape[1]:] = i[:, :1]                                              # repeat the nearest
            ff[:rows, i.shape[1]:] = f[:, :1]
        out_i.append(ii)
        out_f.append(ff)
    r = (torch.stack(out_i), torch.stack(out_f))
    return r + (torch.stack(out_k),) if kdist is None else r


def rank_feat(zq, zc, visc, loo=False):
    """per cell, against the measured context values of its column: 2u - 1 with u the mid-rank ECDF
    position (below + equal / 2) / n, and the share of equal values equal / n. zq (B, R, P), zc / visc (B, N, P) ->
    (B, R, P, 2). loo: zq is zc and each context cell leaves itself out, so context and query cells get the same law."""
    s = zc.masked_fill(~visc, float("inf")).transpose(1, 2).sort(-1).values                # (B, P, N), unmeasured last
    x = zq.transpose(1, 2).contiguous()                                                    # (B, P, R)
    lo = torch.searchsorted(s, x).to(zq.dtype)
    eq = torch.searchsorted(s, x, right=True).to(zq.dtype) - lo
    n = visc.sum(1, keepdim=True).transpose(1, 2).to(zq.dtype)                            # (B, P, 1)
    if loo:
        eq, n = (eq - 1).clamp_min(0), n - 1
    n = n.clamp_min(1)
    return torch.stack([2 * (lo + eq / 2) / n - 1, eq / n], -1).transpose(1, 2)


S0_LOCAL = 0.05                                 # evid_norm: scale floor of the unit-normalised local evidence


class Net(nn.Module):
    def __init__(self, d=64, layers=3, heads=4, n_ind=16, n_stat=10, n_freq=6, lv_min=-6.0, chip_graph=False, rank=False,
                 pop_summary=False, pop_dens=False, qgate=(), qgate_b0=4.0, pop_marg=False, pop_drop=0.0,
                 pop_nbr=False, chip_prepop=False, hist=False, evid=False, evid_rep=False):
        super().__init__()
        self.lv_min, self.chip_graph = lv_min, chip_graph
        self.evid = evid                            # stage 2: two evidences for the chip score (evidence head, below)
        self.evid_rep = evid_rep                    # E12: local evidence on chip representations, not input cells
        if evid:
            assert chip_graph, "the local evidence reads the chip graph"
            self.ev_w1, self.ev_b1 = nn.Parameter(torch.randn(16, 2) * 0.5 - 1), nn.Parameter(torch.zeros(16))
            self.ev_w2, self.ev_rk = nn.Parameter(torch.randn(16) * 0.5 - 1), nn.Parameter(torch.zeros(K_CHIP))
            self.ev_ab = nn.Parameter(torch.tensor([1.0, -3.0, 1.0, -3.0]))                # a_g, b_g, a_l, b_l
            self.ev_s0 = nn.Parameter(torch.full((2,), -1.05))                             # scale floors (softplus: 0.3), global / local
        self.register_buffer("freq", 2.0 ** torch.arange(n_freq) * math.pi / 16)
        self.val = nn.Sequential(nn.Linear(1 + 2 * n_freq, d), nn.GELU(), nn.Linear(d, d))
        self.rank = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d)) if rank else None
        self.hist = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d)) if hist else None   # history evidence
        if hist:                                    # starts as a no-op, so a fine-tune from an earlier encoder begins at that run's outputs
            nn.init.zeros_(self.hist[2].weight)
            nn.init.zeros_(self.hist[2].bias)
        self.stat = nn.Sequential(nn.Linear(n_stat, d), nn.GELU(), nn.Linear(d, d))
        self.ds = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.mask_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.chip0 = nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Layer(d, heads, n_ind, chip_graph, pop_summary, pop_dens, i in qgate, qgate_b0, pop_marg, pop_drop, pop_nbr)
                                    for i in range(layers))
        if chip_prepop:                                 # POP_ROUTING 12: every query chip pooling reads the cells before the pop axis
            for lyr in self.layers:
                lyr.off = lyr.off | {"prepop"}
        self.head_nll = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        self.head_cell = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.head_chip = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def local(self, feat):
        """Stage-2 local evidence from the chip-graph edge features (..., K, N_CHIP_FEAT) -> (...): tanh units on
        log(d / kn) and log d with non-negative weights (softplus), summed over the neighbours with rank weights. Monotone:
        a chip farther from its neighbours, relative to their own spacing or in absolute terms, never scores lower."""
        def raw(f):
            h = torch.tanh(f[..., [2, 0]] @ nn.functional.softplus(self.ev_w1).T + self.ev_b1) @ nn.functional.softplus(self.ev_w2)
            return (h * torch.softmax(self.ev_rk[:h.shape[-1]], 0)).sum(-1)
        if not getattr(self, "evid_norm", False):
            return raw(feat)
        # evid_norm: the output in units of the head's own response to log(d / kn)
        # going 0 -> 1 at log d = 0. A head that shrinks its output no longer shrinks its standardised evidence against
        # the scale floor (an output MAD of 0.18 under the floor 0.3 is an effective coefficient of about 0.5).
        ref = feat.new_zeros(2, feat.shape[-2], feat.shape[-1])
        ref[1, :, 2] = 1
        r = raw(ref)
        return raw(feat) / (r[1] - r[0]).clamp_min(1e-6)

    def _rep_graph(self, g, cache):
        """E12 (E12): the chip-graph edge features computed on the last layer's chip
        representations instead of the input cells. Query chips g (B, Q, d) against the context chips' last-layer
        representations; distances are mean squared differences over the d dimensions, as chip_d2 over cells."""
        gc = cache["layers"][-1][1]
        if "rep_kd" not in cache:
            on = torch.ones(gc.shape[:2] + (gc.shape[-1],), dtype=torch.bool, device=gc.device)
            cache["rep_kd"] = _chip_graphs(gc, on, gc, on, cache["rowc"], on[:, 0])[2]
        on = torch.ones(gc.shape[:2] + (gc.shape[-1],), dtype=torch.bool, device=gc.device)
        oq = torch.ones(g.shape, dtype=torch.bool, device=g.device)
        return _chip_graphs(g, oq, gc, on, cache["rowc"], on[:, 0], cache["rep_kd"])[1]

    def combine(self, g, l, cal, use=(True, True), a=None):
        """noisy-OR of the calibrated global logit g and local evidence l -> logit. use: which evidences enter; a: the
        coefficients (default ev_ab). Training with --evid_split also scores the local evidence alone."""
        a = self.ev_ab if a is None else a
        sc = sum(nn.functional.softplus(a[2 * i].abs() * (x - cal["m" + k]) / cal["s" + k] + a[2 * i + 1])
                 for i, (k, x, u) in enumerate((("g", g, use[0]), ("l", l, use[1]))) if u).clamp_min(1e-6)
        lim = 13.8155 if getattr(self, "cal_final", False) else 15.0   # joint training: p in [1e-6, 1 - 1e-6] as train_stage2
        return (sc + torch.log(-torch.expm1(-sc))).clamp(-lim, lim)                     # -log(1 - p) -> log(p / (1 - p))

    def calibrate(self, cache, z, vis, ev=None, lf=None, rowk=None):
        """Stage-2 in-table calibration: score unlabelled normal rows of the same table (not in the context) through the query
        pass and keep the median and MAD of their global logit and local evidence in the cache. Later queries are
        standardised against them. z (B, R, P) or (R, P) as the cache.
        Scale = sqrt(MAD^2 + s0^2) with a learned floor s0 per evidence: on tables whose normal rows tie (few distinct
        values, duplicated rows) the MAD is 0 and a bare MAD would turn any difference into an unbounded z (the first stage-2
        runs diverged on P 4-7 tables this way, chip BCE in the thousands)."""
        c = {k: v for k, v in cache.items() if k != "cal"}
        final = getattr(self, "cal_final", False)
        if final:                                   # joint training: as stage 2, the global statistics are constants (no gradient);
            with torch.no_grad():                   # the local ones carry the head's gradient (train_stage2 z(l, lr))
                o = self.query(z, vis, torch.zeros_like(vis), c, evq=ev, lf=lf)
            o = {"chip_g": o["chip_g"], "loc": self.local(lf)}
        else:
            o = self.query(z, vis, torch.zeros_like(vis), c, evq=ev, lf=lf)
        st = {}
        s0 = nn.functional.softplus(self.ev_s0)
        if getattr(self, "evid_norm", False):       # local floor in the head's own units (0.05 of one log(d / kn) unit)
            s0 = torch.stack([s0[0], s0.new_tensor(S0_LOCAL)])
        for i, (k, x) in enumerate((("g", o["chip_g"]), ("l", o["loc"]))):
            x = x[None] if cache["single"] else x
            if final and rowk is not None:          # joint training: per-table calibration count, padded rows left out
                x = torch.where(rowk, x, torch.full_like(x, float("nan")))
                med = x.nanmedian(-1, keepdim=True).values
                mad = 1.4826 * (x - med).abs().nanmedian(-1, keepdim=True).values
            else:
                med = x.median(-1, keepdim=True).values
                mad = 1.4826 * (x - med).abs().median(-1, keepdim=True).values
            st["m" + k] = torch.zeros_like(med) if getattr(self, "evid_nocenter", False) and k == "g" else med   # control: not centred
            if getattr(self, "evid_noscale", False) and k == "g":   # control: global term centred only, not divided by its MAD
                st["s" + k] = torch.ones_like(mad)
            elif getattr(self, "cal_final", False):   # joint training: the final rule (score_stage2, train_stage2): MAD + 1e-6, no floor
                st["s" + k] = mad + 1e-6
            else:
                st["s" + k] = torch.sqrt(mad ** 2 + s0[i] ** 2)
        cache["cal"] = st
        return cache

    def embed(self, z):
        z = z[..., None] / 3
        return self.val(torch.cat([z, torch.sin(z * self.freq), torch.cos(z * self.freq)], -1))

    def encode(self, zc, visc, stats, idx, feat, rowc=None, colc=None, evc=None):
        """context pass, once per table -> cache. Batched: zc (B, N, P), stats (B, P, S), idx (B, P, K), feat (B, P, K, F),
        rowc (B, N) real context chips, colc (B, P) real parameters (defaults: all). Unbatched: the same without B."""
        single = zc.dim() == 2
        if single:
            zc, visc, stats, idx, feat = zc[None], visc[None], stats[None], idx[None], feat[None]
            evc = evc[None] if evc is not None else None
        if rowc is None:
            rowc = torch.ones(zc.shape[:2], dtype=torch.bool, device=zc.device)
        if colc is None:
            colc = torch.ones((zc.shape[0], zc.shape[2]), dtype=torch.bool, device=zc.device)
        ec = self.embed(zc)
        if self.rank is not None:
            ec = ec + self.rank(rank_feat(zc, zc, visc, loo=True))
        if self.hist is not None and evc is not None:                       # (B, N, P, 2) history evidence (train.hist_feat)
            ec = ec + self.hist(evc)
        ec = ec * visc[..., None]
        card = self.stat(stats) + self.ds(mmean(ec, visc, 1))
        h, g = ec + card[:, None], self.chip0.expand(*zc.shape[:2], -1)
        cg, kdist = None, None
        if self.chip_graph:
            ci, cf, kdist = _chip_graphs(zc, visc, zc, visc, rowc, colc)
            cg = (ci, cf)
        cache = []
        for lyr in self.layers:
            h, g, S = lyr.ctx(h, g, visc, idx, feat, rowc, cg)
            cache.append((h, g, S))
        return {"card": card, "h0": ec + card[:, None], "layers": cache, "visc": visc, "idx": idx, "feat": feat, "zc": zc, "kdist": kdist,
                "rowc": rowc, "colc": colc, "single": single}

    def query(self, zq, visq, hide, cache, evq=None, lf=None):
        """-> dict mu, logvar (Q, P) (meaningful where hide), cell (Q, P) logits, chip (Q,) logits; with a leading B
        when the cache is batched."""
        if cache["single"]:
            zq, visq, hide = zq[None], visq[None], hide[None]
            evq = evq[None] if evq is not None else None
        e = self.embed(zq)
        if self.hist is not None and evq is not None:                       # hidden cells are replaced by [MASK] below
            e = e + self.hist(evq)
        if self.rank is not None:
            e = e + self.rank(rank_feat(zq, cache["zc"], cache["visc"]))
        e = torch.where(hide[..., None], self.mask_emb, e)
        h = (e + cache["card"][:, None]) * visq[..., None]
        g = self.chip0.expand(*zq.shape[:2], -1)
        qg = (_chip_graphs(zq, visq & ~hide, cache["zc"], cache["visc"], cache["rowc"], cache["colc"], cache["kdist"])
              if self.chip_graph else None)
        h0 = h
        for lyr, (hc, gc, Sc) in zip(self.layers, cache["layers"]):
            h, g = lyr.query(h, g, visq, cache["idx"], cache["feat"], hc, gc, cache["visc"], cache["rowc"], qg, Sc, h0, cache["h0"])
        o = self.head_nll(h)
        out = {"mu": o[..., 0], "logvar": o[..., 1].clamp(self.lv_min, 6.0),
               "cell": self.head_cell(h)[..., 0], "chip": self.head_chip(g)[..., 0]}
        if self.evid:                               # stage 2: global logit and local evidence, combined once calibrated
            loc_in = lf if lf is not None else (self._rep_graph(g, cache) if self.evid_rep else qg[1])   # joint training: external features
            out["chip_g"], out["loc"] = out["chip"], self.local(loc_in)
            cal = cache.get("cal")
            if cal is not None:                     # noisy-OR of the two standardised evidences, returned as its logit
                out["chip"] = self.combine(out["chip_g"], out["loc"], cal)
        if getattr(self, "return_g", False):                                 # encoder member aggregator (agg.py) reads the chip token
            out["g"] = g
        return {k: v[0] for k, v in out.items()} if cache["single"] else out


def nll_t(mu, logvar, z, nu=4.0):
    """Student-t NLL (as the legacy ReGlean nll_t)."""
    return 0.5 * logvar + 0.5 * (nu + 1) * torch.log1p((z - mu) ** 2 * torch.exp(-logvar) / nu)


def _check():
    import numpy as np

    from reglean.graph import build
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    N, Q, P = 40, 5, 7
    Xc = rng.normal(size=(N, P))
    Xc[rng.random(Xc.shape) < 0.1] = np.nan
    idx, feat = build(Xc, M=3, R=0)
    zc, visc = torch.tensor(np.nan_to_num(Xc), dtype=torch.float32), torch.tensor(np.isfinite(Xc))
    stats = torch.randn(P, 10)
    for cgr in (False, True):
        _check_one(cgr, Xc, idx, feat, zc, visc, stats, P, Q)
        _check_batch(cgr)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, rank=True)
    _check_batch(True, rank=True)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, pop_summary=True)
    _check_batch(True, pop_summary=True)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, pop_dens=True)
    _check_batch(True, pop_dens=True)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, qgate=(0,))
    _check_batch(True, qgate=(0,))
    _check_gate(zc, visc, stats, idx, feat, P, Q)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, pop_marg=True)
    _check_batch(True, pop_marg=True)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, pop_drop=0.5)                 # eval mode: no drop
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, pop_nbr=True)
    _check_batch(True, pop_nbr=True)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, pop_nbr=True, pop_marg=True)
    _check_batch(True, pop_nbr=True, pop_marg=True)
    _check_one(True, Xc, idx, feat, zc, visc, stats, P, Q, chip_prepop=True)
    _check_batch(True, chip_prepop=True)
    zc1 = torch.tensor([[1.0], [2.0], [2.0], [3.0], [9.0]])[None]                          # last value unmeasured
    vc1 = torch.tensor([[True], [True], [True], [True], [False]])[None]
    q = rank_feat(torch.tensor([[[2.0]], [[0.0]]]).view(1, 2, 1), zc1, vc1)[0, :, 0]
    assert torch.allclose(q, torch.tensor([[0.0, 0.5], [-1.0, 0.0]])), q                  # 2: mid-rank 0.5, ties 2/4
    c = rank_feat(zc1, zc1, vc1, loo=True)[0, :4, 0]
    assert torch.allclose(c, torch.tensor([[-1.0, 0.0], [0.0, 1 / 3], [0.0, 1 / 3], [1.0, 0.0]])), c
    print("rank_feat ok")
    print("net ok", sum(p.numel() for p in Net(chip_graph=True).parameters()), "parameters at d=64, 3 layers, chip graph")


def _check_gate(zc, visc, stats, idx, feat, P, Q):
    """gate fully open = the plain network, fully closed = population axis knocked out (Layer.off)."""
    torch.manual_seed(3)
    a, b = Net(d=32, layers=2, chip_graph=True, qgate=(0,)).eval(), Net(d=32, layers=2, chip_graph=True).eval()
    b.load_state_dict({k: v for k, v in a.state_dict().items() if "qgate" not in k})
    zq, visq = torch.randn(Q, P), torch.ones(Q, P, dtype=torch.bool)
    hide = torch.zeros(Q, P, dtype=torch.bool)
    with torch.no_grad():
        for bias, off in ((60.0, set()), (-60.0, {"pop"})):
            a.layers[0].qgate.bias.fill_(bias)
            b.layers[0].off = off
            oa, ob = (n.query(zq, visq, hide, n.encode(zc, visc, stats, idx, feat))["chip"] for n in (a, b))
            assert torch.allclose(oa, ob, atol=1e-5), (bias, oa, ob)
    print("gate ok")


def _check_one(cgr, Xc, idx, feat, zc, visc, stats, P, Q, **kw):
    from reglean.graph import build
    torch.manual_seed(1)
    net = Net(d=32, layers=2, chip_graph=cgr, **kw).eval()
    zq = torch.randn(Q, P)
    visq = torch.rand(Q, P) > 0.1
    hide = (torch.rand(Q, P) < 0.3) & visq
    with torch.no_grad():
        c = net.encode(zc, visc, stats, idx, feat)
        o = net.query(zq, visq, hide, c)
        assert o["mu"].shape == (Q, P) and o["chip"].shape == (Q,), "shapes"
        z2 = zq.clone()
        z2[1:] += 5                                                                      # other queries change
        assert torch.allclose(net.query(z2, visq, hide, c)["chip"][0], o["chip"][0], atol=1e-6), "query independence"
        i, j = torch.nonzero(hide)[0]
        z3 = zq.clone()
        z3[i, j] += 100                                                                  # hidden value must not leak
        o3 = net.query(z3, visq, hide, c)
        assert all(torch.allclose(o3[k], o[k], atol=1e-6) for k in o), "hidden cell leaks"
        i, j = torch.nonzero(~visq)[0]
        z4 = zq.clone()
        z4[i, j] += 100                                                                  # missing value must not matter
        o4 = net.query(z4, visq, hide, c)
        assert all(torch.allclose(o4[k], o[k], atol=1e-6) for k in o), "missing cell leaks"
        perm = torch.randperm(P)                                                         # parameter order carries no meaning
        ip, fp = build(Xc[:, perm.numpy()], M=3, R=0)
        cp = net.encode(zc[:, perm], visc[:, perm], stats[perm], ip, fp)
        op = net.query(zq[:, perm], visq[:, perm], hide[:, perm], cp)
        assert torch.allclose(op["chip"], o["chip"], atol=1e-5), "chip not permutation invariant"
        assert torch.allclose(op["cell"], o["cell"][:, perm], atol=1e-5), "cells not permutation equivariant"
        rp = torch.randperm(len(zc))                                                      # context is a set of chips
        orr = net.query(zq, visq, hide, net.encode(zc[rp], visc[rp], stats, idx, feat))
        assert torch.allclose(orr["chip"], o["chip"], atol=1e-4), "context order matters"
    print("checks pass, chip_graph =", cgr, kw)


def _check_batch(cgr, **kw):
    """tables of different N, P padded into one batch give the same outputs as each table alone."""
    import numpy as np

    from reglean.graph import build
    torch.manual_seed(2)
    rng = np.random.default_rng(1)
    net = Net(d=32, layers=2, chip_graph=cgr, **kw).eval()
    tabs = []
    for N, P in ((30, 5), (45, 9), (20, 3)):
        Xc = rng.normal(size=(N, P))
        Xc[rng.random(Xc.shape) < 0.1] = np.nan
        i, f = build(Xc, M=3, R=1, rng=rng)
        zq = torch.randn(6, P)
        vq = torch.rand(6, P) > 0.1
        tabs.append((torch.tensor(np.nan_to_num(Xc), dtype=torch.float32), torch.tensor(np.isfinite(Xc)),
                     torch.randn(P, 10), i, f, zq, vq, (torch.rand(6, P) < 0.3) & vq))
    Nm, Pm, Km = max(t[0].shape[0] for t in tabs), max(t[0].shape[1] for t in tabs), max(t[3].shape[1] for t in tabs)
    B = len(tabs)
    zc, vc, st = torch.zeros(B, Nm, Pm), torch.zeros(B, Nm, Pm, dtype=torch.bool), torch.zeros(B, Pm, 10)
    ib, fb = torch.zeros(B, Pm, Km, dtype=torch.long), torch.zeros(B, Pm, Km, N_EDGE_FEAT)
    zq, vq, hd = torch.zeros(B, 6, Pm), torch.zeros(B, 6, Pm, dtype=torch.bool), torch.zeros(B, 6, Pm, dtype=torch.bool)
    rowc, colc = torch.zeros(B, Nm, dtype=torch.bool), torch.zeros(B, Pm, dtype=torch.bool)
    for b, (z, v, s, i, f, q, w, h) in enumerate(tabs):
        n, p = z.shape
        zc[b, :n, :p], vc[b, :n, :p], st[b, :p], rowc[b, :n], colc[b, :p] = z, v, s, True, True
        k = i.shape[1]
        ib[b, :p, :k], fb[b, :p, :k] = i, f
        ib[b, :p, k:] = i[:, :1]                                                         # pad neighbour slots: repeat
        fb[b, :p, k:] = f[:, :1]                                                         # (only for this test; K equal in training)
        zq[b, :, :p], vq[b, :, :p], hd[b, :, :p] = q, w, h
    with torch.no_grad():
        ob = net.query(zq, vq, hd, net.encode(zc, vc, st, ib, fb, rowc, colc))
        worst = {}
        for b, (z, v, s, i, f, q, w, h) in enumerate(tabs):
            p = z.shape[1]
            if i.shape[1] < Km:                                                          # repeated slots change the softmax:
                continue                                                                 # compare only tables with full K
            o = net.query(q, w, h, net.encode(z, v, s, i, f))
            for k in o:
                a, c = ob[k][b], o[k]
                a = a[:, :p] if a.dim() == 2 else a
                ok = torch.isfinite(c)
                err = float((a[ok] - c[ok]).abs().max())
                worst[k] = max(worst.get(k, 0.0), err)
                assert err < 1e-4, (k, b, err)                                         # float32 sum order only
    print("batched = one table at a time, chip_graph =", cgr, kw, "max abs diff", {k: f"{v:.1e}" for k, v in worst.items()})


if __name__ == "__main__":
    _check()

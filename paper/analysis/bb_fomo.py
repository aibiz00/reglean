"""Retraining of FoMo-0D, one of the three backbones of the training comparison (Section 5.3, Appendix D.5: Table 3a, Table 14,
Figure 1b). bo_outformer.py does the same for a 4-layer OutFormer and imports the shared parts from here.

Conditions (--cond), with the names of the stored results runs/bench/<benchmark>/bb_<cond>[_s1|_s2].csv:
  i      the backbone from scratch on its own Gaussian-mixture prior
  ii_x   prior enrichment: as i, each step with probability 0.35 on stage-2 tables, own loss, no head
  iv_x   joint training from scratch on the tables of ii_x: backbone and neighbour head on the shared loss
  iii_r  frozen attachment: i with a stage-2 head fitted for it (reglean.train_stage2_alloc --base fomo0d); evaluation only
  v_u    untrained union on i; evaluation only
continued from the converged i of the same training seed, with the head at 1e-3 and the backbone at its own learning rate:
  iii_ws backbone frozen / iv_ws shared loss, on own-prior and stage-2 tables (0.35);  iii_w / iv_w: stage-2 tables only
  iv_wo  own loss;  iv_wl own loss balanced over classes;  iv_wg the calibrated backbone term alone (no head)
  iv_wsh evaluation of iv_ws with its head (iv_ws itself, iv_wo, iv_wl and iv_wg are evaluated as the backbone alone)

    bash scripts/retrain_backbones.sh bb 0                                  # every step of one training seed, in order
    $PFN paper/analysis/bb_fomo.py train --cond i --steps 61500 --out runs/bb/i
    $PFN paper/analysis/bb_fomo.py eval --cond i --ckpt runs/bb/i --bench oddbench
Training seed k > 0: BB_SEED=k BB_TAG=_s<k>. Needs the pfn environment, third_party/fomo0d and third_party/outformer.

Recipe of FoMo-0D's ReadMe and pretrain_parallel_torch.py (gen1tr1, 100 features, R 500, emb 256, hid 512, 4 heads, 4 layers,
8 datasets a step, 5,000 context + query rows, context size uniform in [500, 5000), AdamW 1e-3 without weight decay, cosine
schedule with 25% warm-up, 2-class cross-entropy). Differences: 61,500 steps, about 31% of the published budget; a plain
training loop instead of pytorch-lightning; the schedule moves with every step; tables are drawn at each step.
The mixture tables are not bit-reproducible between runs, so a rerun gives slightly different weights.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reglean import gen                                    # noqa: E402,F401  (puts the OutFormer priors on the path)
from reglean.paths import RUNS, THIRD_PARTY                # noqa: E402

FOMO = THIRD_PARTY / "fomo0d"
D, SEQ, R, BS = 100, 5000, 500, 8
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = int(os.environ.get("BB_SEED", "0"))      # training seed
TAG = os.environ.get("BB_TAG", "")              # suffix of a seed run, e.g. _s1
OFF = SEED * 10 ** 9                             # table-seed offset of a seed run (0 for seed 0)
_key = lambda *a: list(a) if SEED == 0 else [*a, SEED]
S2_SHARE, S2_BASE = 0.35, 90_000_000          # share of steps on stage-2 tables; table seeds disjoint from probe (70M) and dump (80M)
STAGED = os.environ.get("BX2_STAGED", f"bx2_staged_bb{TAG}")      # runs/reglean/<name>: stage-2 allocation and head fitted for i
CONT = ("iii_w", "iv_w", "iii_ws", "iv_ws", "iv_wo", "iv_wl", "iv_wg")      # continued from i
HEADED = ("iv_x", "iii_w", "iv_w", "iii_ws", "iv_ws", "iv_wg")               # loss on the calibrated scores
ALONE = ("i", "ii_x", "iv_ws", "iv_wo", "iv_wl", "iv_wg", "iv_wn")          # evaluated as the backbone alone
WITH_HEAD = ("iii_r", "iv_x", "iii_w", "iv_w", "iii_ws", "iv_wsh")           # evaluated with a head


def fomo_model():
    sys.path.insert(0, str(FOMO))
    from pfns import encoders, positional_encodings
    from pfns.transformer import TransformerModel
    return TransformerModel(
        encoder=encoders.get_normalized_uniform_encoder(encoders.Linear)(D, 256), nhead=4, ninp=256, nhid=512, nlayers=4,
        dropout=0.0, style_encoder=None, y_encoder=encoders.Linear(1, 256), input_normalization=False,
        pos_encoder=positional_encodings.NoPositionalEncoding(256, SEQ * 2), decoder_dict={"standard": (None, 2)},
        decoder_once_dict={}, init_method=None, efficient_eval_masking=True, num_global_att_tokens=0,
        model_para_dict={"num_R": R, "last_layer_no_R": False})


def s2_tables(alloc, step, n):
    """n stage-2-format tables (train_stage2_alloc.make, library existing) drawn by the backbone's own stage-2 allocation."""
    import reglean.train_stage2_alloc as Cu
    Cu.LIB, Cu.LIBRARY = "existing", Cu.LIBRARIES["existing"]
    names = sorted(alloc)
    p = np.array([alloc[k] for k in names], float); p /= p.sum()
    rng, out, i = np.random.default_rng(_key(9, step)), [], 0
    while len(out) < n:
        t = Cu.make(names[int(rng.choice(len(names), p=p))], (step * n + i) * 4, S2_BASE + OFF)
        i += 1
        if t is not None:
            out.append(t)
    return out


def _rows(arr, dim, nrow):
    """(rows, dim) -> (nrow, D): zero rows to nrow, feature scale and padding as batch()."""
    a = arr.to(DEV, torch.float32) if torch.is_tensor(arr) else torch.as_tensor(np.asarray(arr), dtype=torch.float32, device=DEV)
    a = torch.cat([a, a.new_zeros(nrow - len(a), a.shape[1])])
    return nn.functional.pad(a / (dim / D), (0, D - dim))


def x_batch_s2(ts):
    """stage-2 tables: context C (500), test rows Q (500 normals + outliers, padded), calibration R (500) -> x, sep, raws"""
    nq = max(len(t["Xte"]) for t in ts)
    xs, raws = [], []
    for t in ts:
        C, Rr, Q = t["Xtr"][t["C"]], t["Xtr"][t["R"]], t["Xte"]
        xs.append(torch.cat([_rows(C, t["P"], len(C)), _rows(Q, t["P"], nq), _rows(Rr, t["P"], len(Rr))]))
        raws.append((C, Q, Rr, t["y"]))
    return torch.stack(xs, 1), len(ts[0]["C"]), raws


def x_batch_native(ds, sep, gen_):
    """the backbone's own prior: context C = sep inliers, queries as batch(), calibration R = sep more inliers
    (R = n / 2 of the training rows C + R, the final rule) -> x, sep, raws"""
    n_test, xs, raws = SEQ - sep, [], []
    for inl, la, dim in ds:
        inl = inl[torch.randperm(len(inl), generator=gen_, device="cpu").to(DEV)]
        la = la[torch.randperm(len(la), generator=gen_, device="cpu").to(DEV)]
        C, Rr, rest = inl[:sep], inl[sep:2 * sep], inl[2 * sep:]
        tx, ty = torch.cat([rest[:n_test], la[:n_test]]), np.r_[np.zeros(n_test), np.ones(n_test)]
        pick = torch.randperm(2 * n_test, generator=gen_, device="cpu")[:n_test]
        Q = tx[pick.to(DEV)]
        xs.append(torch.cat([_rows(C, dim, sep), _rows(Q, dim, n_test), _rows(Rr, dim, sep)]))
        raws.append((C.cpu().numpy(), Q.cpu().numpy(), Rr.cpu().numpy(), ty[pick.numpy()].astype(int)))
    return torch.stack(xs, 1), sep, raws


def x_loss(o, head, raws, rng, gonly=False, raw=False):
    """train_stage2's stage-2 loss on every table: z of the backbone logit against its R rows (constants), z of the local
    head against its R rows (gradient), noisy-OR, class-balanced BCE; local features as the final scoring (local_feats).
    gonly (iv_wg): the same loss on the calibrated backbone term alone, softplus(|a_g| z_g + b_g); the local features are
    still computed so that the RNG use stays that of iv_ws. raw (iv_wn): gonly with the raw logit s in place of z."""
    import reglean.infer as inf
    import reglean.train_stage2 as Tv
    s, ls = o[..., 1] - o[..., 0], []
    for b, (C, Q, Rr, y) in enumerate(raws):
        nr = len(Rr)
        F = inf.local_feats(np.r_[C, Rr], Q, rng, ens=1, ctx=20000)
        Fr = inf.local_feats(C, Rr, rng, ens=1, ctx=20000)
        t = {"F": torch.tensor(F, dtype=torch.float32), "Fr": torch.tensor(Fr, dtype=torch.float32),
             "s": s[:len(Q), b], "sr": s[s.shape[0] - nr:, b].detach()}
        sc = (nn.functional.softplus(head.ab[0].abs() * (t["s"].to(Tv.DEV) if raw else Tv.z(t["s"].to(Tv.DEV), t["sr"].to(Tv.DEV))) + head.ab[1]) if gonly
              else head(t))
        ls.append(Tv.loss_fn(sc, y))
    return torch.stack(ls).mean()


def x_ce(o, raws, rng, bal=False):
    """ii_x: the backbone's own 2-class CE on the real query rows (no head, no calibration); the local features are
    computed and dropped so that the RNG use stays that of iv_x. bal (iv_wl): the same logit difference
    with train_stage2's class-balanced BCE per table (2-class CE = BCE on o1 - o0), averaged over tables."""
    import reglean.infer as inf
    lg, ys = [], []
    for b, (C, Q, Rr, y) in enumerate(raws):
        inf.local_feats(np.r_[C, Rr], Q, rng, ens=1, ctx=20000); inf.local_feats(C, Rr, rng, ens=1, ctx=20000)
        lg.append(o[:len(Q), b]); ys.append(torch.as_tensor(y, device=o.device).long())
    if bal:
        out = []
        for lo, yy in zip(lg, ys):
            bce = nn.functional.binary_cross_entropy_with_logits(lo[:, 1] - lo[:, 0], yy.float(), reduction="none")
            pos = yy == 1
            out.append(0.5 * ((bce[pos].mean() if pos.any() else 0 * bce.sum()) + bce[~pos].mean()))
        return torch.stack(out).mean()
    return nn.functional.cross_entropy(torch.cat(lg), torch.cat(ys))


def x_next(ds_fn, cond, step, sep, alloc, rng_x, gen_, n):
    """one batch, identical for ii_x and iv_x (same RNG use): stage-2 tables with probability S2_SHARE, else the
    backbone's own prior with calibration rows -> x, sep, raws"""
    if rng_x.random() < S2_SHARE:
        return x_batch_s2(s2_tables(alloc, step, n))
    return x_batch_native(ds_fn(cond, step), sep, gen_)


def datasets(cond, step):
    """8 datasets (inliers, anomalies, dim) for one step; seeds >= 1e8 (evaluation tables use seeds below 1e8)."""
    sys.path.insert(0, str(FOMO))
    from data_prior.GMM_torch import make_NdMclusterGMM
    rng = np.random.default_rng(_key(10 ** 8, step))
    out = []
    for j in range(BS):
        seed = 10 ** 8 + OFF + BS * step + j
        dim = int(rng.integers(2, D + 1))
        torch.manual_seed(seed)
        nc, mm, mv = int(rng.integers(2, 6)), int(rng.integers(2, 6)), int(rng.integers(2, 6))
        g = make_NdMclusterGMM(dim=dim, num_cluster=nc, weights=torch.full((nc,), 1 / nc, device=DEV), max_mean=mm,
                               max_var=mv, inflate_full=False, sub_dims=None, percentile=0.9, delta=0.05, device=DEV)
        n_in = SEQ if cond == "i" else 2 * SEQ                        # room for the calibration rows
        i_, a_ = g.draw_batched_data(num_inliners=n_in, num_local_anomalies=SEQ)
        out.append((i_[:n_in].float(), a_[:SEQ].float(), dim))
    return out


def batch(ds, sep, gen_):
    """FoMo get_batch_for_NdMclusterGaussian: context = sep inliers, queries = n_test of (rest inliers + anomalies)."""
    n_test, xs, ys = SEQ - sep, [], []
    for inl, la, dim in ds:
        inl = inl[torch.randperm(len(inl), generator=gen_, device="cpu").to(DEV)]
        la = la[torch.randperm(len(la), generator=gen_, device="cpu").to(DEV)]
        tx = torch.cat([inl[sep:], la[:n_test]])
        ty = torch.cat([torch.zeros(n_test), torch.ones(n_test)]).to(DEV)
        pick = torch.randperm(2 * n_test, generator=gen_, device="cpu")[:n_test].to(DEV)
        x = torch.cat([inl[:sep], tx[pick]])
        xs.append(nn.functional.pad(x / (dim / D), (0, D - dim)))             # FeatureTransform.feature_scale + padding
        ys.append(ty[pick])
    return torch.stack(xs, 1), torch.stack(ys, 1)


def init(net, cond, folder, tag_alloc):
    """continue from the converged i of this seed; build the stage-2 head (also where the loss does not use it, so that every
    condition draws the same random numbers) -> head or None, allocation weights"""
    global S2_SHARE
    import reglean.train_stage2 as Tv
    if cond in CONT + ("iv_wn",):
        sd = torch.load(RUNS / folder / f"i{TAG}" / "best.ckpt", map_location="cpu")["state_dict"]
        net.load_state_dict({k[6:]: v for k, v in sd.items()})
        if cond in ("iii_w", "iv_w"):
            S2_SHARE = 1.0
    torch.manual_seed(SEED); h = Tv.Head().to(DEV)
    alloc = json.loads((RUNS / "reglean" / tag_alloc / "allocation.json").read_text())["weights"]
    return (h if cond in HEADED + ("iv_wn",) else None), alloc


def optimiser(net, head, cond, lr):
    if cond in CONT + ("iv_wn",):
        frozen = cond in ("iii_w", "iii_ws")
        net.requires_grad_(not frozen)
        groups = ([{"params": list(head.parameters()), "lr": 1e-3}] if head else []) + ([] if frozen else [{"params": list(net.parameters())}])
    else:
        groups = [{"params": list(net.parameters()) + (list(head.parameters()) if head else [])}]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.0), [p for g in groups for p in g["params"]]


def forward(net, x, sep):
    o = net((None, x, None), single_eval_pos=sep)
    return o["standard"] if isinstance(o, dict) else o                       # (rows, tables, 2)


def fit(net, cond, steps, out, lr, warm, floor, folder, tag_alloc, ds_fn, n_ds, rng_id, clip=None):
    """the training loop of both backbones -> out/best.ckpt (and head.npz), log.tsv: step, loss, s/step, a_g, b_g, a_l, b_l"""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    head, alloc = init(net, cond, folder, tag_alloc) if cond != "i" else (None, None)
    rng_x, rng_f = np.random.default_rng(_key(11, rng_id)), np.random.default_rng(_key(12, rng_id))
    opt, params = optimiser(net, head, cond, lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warm) if s < warm else
                                              max(floor, floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))))
    ce, gen_ = nn.CrossEntropyLoss(), torch.Generator().manual_seed(SEED)
    log, t0, acc, rng = open(out / "log.tsv", "a"), time.time(), [], np.random.default_rng(_key(7, rng_id))
    for step in range(steps):
        sep = int(rng.integers(0, SEQ - R)) + R
        if cond == "i":
            x, y = batch(ds_fn(cond, step), sep, gen_)
            loss = ce(forward(net, x, sep).reshape(-1, 2), y.long().reshape(-1))
        else:
            x, sep, raws = x_next(ds_fn, cond, step, sep, alloc, rng_x, gen_, n_ds)
            o = forward(net, x, sep)
            loss = (x_loss(o, head, raws, rng_f, gonly=cond in ("iv_wg", "iv_wn"), raw=cond == "iv_wn") if head
                    else x_ce(o, raws, rng_f, bal=cond == "iv_wl"))
        opt.zero_grad(); loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step(); sched.step()
        acc.append(loss.item())
        if (step + 1) % 50 == 0 or step + 1 == steps:
            extra = "\t" + "\t".join(f"{v:.4f}" for v in head.ab.detach().cpu().tolist()) if head else ""
            line = f"{step + 1}\t{np.mean(acc):.4f}\t{(time.time() - t0) / (step + 1):.3f}{extra}"
            print(line, flush=True); log.write(line + "\n"); log.flush(); acc = []
    torch.save({"state_dict": {"model." + k: v.cpu() for k, v in net.state_dict().items()}}, out / "best.ckpt")
    if head:
        np.savez(out / "head.npz", **{k: v.detach().cpu().numpy() for k, v in head.state_dict().items()})


def train(cond, steps, out):
    torch.manual_seed(SEED); np.random.seed(SEED)
    fit(fomo_model().to(DEV), cond, steps, out, 1e-3, steps // 4, 0.0, "bb", STAGED, datasets, BS, 0)


def scorer(cond, ckpt, method="fomo0d", staged=STAGED):
    """fn(Xtr, Xte, seed) for bench.run; the protocol of ReGlean with this backbone in place of the encoder"""
    import bench.run as br
    import reglean.infer as inf
    g = br.scorer(method)
    if cond in ALONE:
        return g
    if cond == "v_u":
        return lambda Xtr, Xte, s: inf.union_plug(lambda A, B: g(A, B, s), Xtr, Xte, np.random.default_rng(s))
    head = dict(np.load((RUNS / "reglean" / staged if cond == "iii_r" else Path(ckpt)) / "head.npz"))
    return lambda Xtr, Xte, s: inf.score_plug(lambda A, B: g(A, B, s), Xtr, Xte, np.random.default_rng(s), head, br.CTX_OF["reglean"])


def evaluate(name, fn, shard, bench):
    import bench.run as br
    br.scorer = lambda m, b=None: fn
    br.run(name, bench, shard)


def main(doc, conds, train_fn, eval_fn):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("train", "eval"))
    ap.add_argument("--cond", required=True, choices=conds)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", help="train: run folder")
    ap.add_argument("--ckpt", help="eval: folder with best.ckpt (and head.npz)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--bench", default="densbench")
    a = ap.parse_args()
    if a.cmd == "eval":
        return eval_fn(a.cond, a.ckpt, a.shard, a.bench)
    if a.cond in ("iii_r", "v_u", "iv_wsh"):
        ap.error(f"{a.cond} is evaluation only")
    train_fn(a.cond, a.steps, a.out)


CONDS = ("i", "ii_x", "iv_x", "iii_r", "v_u", *CONT, "iv_wsh")


def eval_bb(cond, ckpt, shard, bench):
    os.environ["FOMO_CKPT"] = str(Path(ckpt) / "best.ckpt")                  # read by bench/fomo.py on import
    evaluate(f"bb_{cond}{TAG}", scorer(cond, ckpt), shard, bench)


if __name__ == "__main__":
    main(__doc__, CONDS, train, eval_bb)

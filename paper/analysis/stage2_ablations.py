"""Ablations of the stage-2 components: Figure 5 and Section 5.6.

A head run lives in runs/reglean/<name>/ with synth/ (stage-2 tables), config.json {"variant": {...}, "base": ckpt} and
head.npz. The variant changes one component of the final configuration:
  inputs  both | d | ratio          local-head inputs: log d and log(d / kappa), or one of them
  mono    1 | 0                     softplus-constrained (monotone) weights, or unconstrained
  rank    learned | uniform         softmax rank weights over the k neighbours, or a plain mean
  cal     mad | std | none          per-table calibration on held-out normals: median / MAD, mean / sd, none
  comb    noisyor | linear | max    softplus(u_g) + softplus(u_l); sigma(a_g z_g + a_l z_l + b); sigma(max(u_g, u_l))
Training = reglean.train_stage2.head (seed 0, 85 / 15 split, 30 epochs = 1,710 steps of 16 tables, Adam 1e-3, class-balanced
BCE per table); the default variant reproduces the released stage-2 head. Inference = reglean.infer.score_stage2 with ctx 20,000.

  PYTHONPATH=. python paper/analysis/stage2_ablations.py head --out runs/reglean/ab_in_d --tables <stage-2 run folder> \
      --variant inputs=d [--base checkpoints/reglean_encoder]
  PYTHONPATH=. python paper/analysis/stage2_ablations.py check     (default variant against the released stage-2 head)
  python -m bench.run --method ab-ab_in_d --bench adbench           (scores a variant on a benchmark)
  PYTHONPATH=. python paper/analysis/stage2_ablations.py           (summary -> paper/analysis/reports/ablations_stage2.md)

The variant heads are in runs/reglean/ab_*, their scores in runs/bench/<benchmark>/ab-ab_*.csv. The summary also writes the numbers
that Figure 5 draws (the ablation part of paper/figures/ablation_contamination.json).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = {"inputs": "both", "mono": 1, "rank": "learned", "cal": "mad", "comb": "noisyor", "k": 10}
COLS = {"both": [2, 0], "d": [0], "ratio": [2]}                   # feature columns: 0 log d, 2 log(d / kappa)


# ---- shared numpy forward (inference) ----

def _sp(x):
    return np.logaddexp(0, x)


def local_np(h, v):
    w1, w2 = (_sp(h["w1"]), _sp(h["w2"])) if v["mono"] else (h["w1"], h["w2"])
    rk = np.exp(h["rk"] - h["rk"].max()) if v["rank"] == "learned" else np.ones_like(h["rk"])
    return lambda F: (np.tanh(F[..., COLS[v["inputs"]]] @ w1.T + h["b1"]) @ w2 * (rk / rk.sum())).sum(1)


def cal_np(v):
    if v["cal"] == "mad":
        return lambda x, r: (x - np.median(r)) / (1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6)
    if v["cal"] == "std":
        return lambda x, r: (x - r.mean()) / (r.std() + 1e-6)
    return lambda x, r: x


def comb_np(a, zg, zl, v):
    if v["comb"] == "noisyor":
        return _sp(abs(a[0]) * zg + a[1]) + _sp(abs(a[2]) * zl + a[3])
    if v["comb"] == "linear":
        return abs(a[0]) * zg + abs(a[2]) * zl + a[1]
    return np.maximum(abs(a[0]) * zg + a[1], abs(a[2]) * zl + a[3])


def score_ab(name):
    """bench scorer for runs/reglean/<name>: frozen stage 1 (config "base") + the variant head, local features over all
    train rows (cap 20,000), as score_stage2 with ctx 20,000 for the default variant."""
    import reglean.infer as inf
    run = ROOT / "runs" / "reglean" / name
    cfg = json.loads((run / "config.json").read_text())
    v = {**DEFAULT, **cfg.get("variant", {})}
    h = dict(np.load(run / "head.npz"))
    net, pmax = inf.load(Path(cfg.get("base", ROOT / "checkpoints" / "reglean_encoder")))
    loc, cal = local_np(h, v), cal_np(v)
    lf = lambda A, B, rng: inf.local_feats(A, B, rng, ens=1, k=v["k"], ctx=inf.FULL_CTX)

    base_tag = str(cfg.get("base", "reglean_encoder"))
    cache = ROOT / "runs" / "cache" / "ab_encoder"        # encoder outputs are the same for every head variant

    def encoder(Xtr, Xte, s_, rng):
        """s, R, C, sr exactly as score_stage2 computes them; cached with the rng state so later draws are unchanged."""
        import hashlib
        key = hashlib.sha1(base_tag.encode() + Xtr.tobytes() + Xte.tobytes() + str(s_).encode()).hexdigest()
        f = cache / f"{key}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            rng.bit_generator.state = z["state"].item()
            p = z["perm"]
            if p.size == 0:
                return z["s"], None, None, None
            h_ = min(2000, len(Xtr) // 2)
            return z["s"], Xtr[p[:h_]], Xtr[p[h_:]], z["sr"]
        s = inf.score(net, pmax, Xtr, Xte, rng).mean(0)
        R = C = sr = None
        p = np.array([], dtype=int)
        if len(Xtr) >= 40:
            st = rng.bit_generator.state
            p = rng.permutation(len(Xtr))                           # the permutation inf._held_out will draw
            rng.bit_generator.state = st                            # replay inf._held_out exactly
            R, C, sr = inf._held_out(net, pmax, Xtr, rng)
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(f, s=s, sr=np.array([]) if sr is None else sr, perm=p,
                 state=np.array(rng.bit_generator.state, dtype=object))
        return s, R, C, sr

    def fn(Xtr, Xte, s_):
        rng = np.random.default_rng(s_)
        s, R, C, sr = encoder(Xtr, Xte, s_, rng)
        if len(Xtr) < 40:
            return s
        zg = cal(s, sr)
        zl = cal(loc(lf(Xtr, Xte, rng)), loc(lf(C, R, rng)))
        return comb_np(h["ab"], zg, zl, v)
    return net, fn


# ---- training (torch), same loop as reglean.train_stage2.head ----

def head(out, tables, variant, base, seed=0, epochs=30):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from sklearn.metrics import roc_auc_score
    from reglean.train_stage2 import Head, load
    v = {**DEFAULT, **variant}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "synth").exists():
        (out / "synth").symlink_to(Path(tables).resolve() / "synth")

    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    S = load(out / "synth")
    idx = rng.permutation(len(S)); nv = int(0.15 * len(S))
    val, tr = [S[i] for i in idx[:nv]], [S[i] for i in idx[nv:]]
    net = Head()
    nin, k = len(COLS[v["inputs"]]), S[0]["F"].shape[1]
    if nin != 2:
        net.w1 = nn.Parameter(torch.randn(16, nin) * 0.5 - 1)
    if k != 10:
        net.rk = nn.Parameter(torch.zeros(k))
    if v["rank"] == "uniform":
        net.rk.requires_grad_(False)
    net = net.to(dev)

    def zt(x, r):
        if v["cal"] == "mad":
            m = r.median(); return (x - m) / (1.4826 * (r - m).abs().median() + 1e-6)
        if v["cal"] == "std":
            return (x - r.mean()) / (r.std(unbiased=False) + 1e-6)
        return x

    def local(F):
        w1, w2 = (Fn.softplus(net.w1), Fn.softplus(net.w2)) if v["mono"] else (net.w1, net.w2)
        hh = torch.tanh(F[..., COLS[v["inputs"]]] @ w1.T + net.b1) @ w2
        rk = torch.softmax(net.rk, 0) if v["rank"] == "learned" else torch.full_like(net.rk, 1 / len(net.rk))
        return (hh * rk).sum(1)

    def prob(t):
        zl = zt(local(t["F"].to(dev)), local(t["Fr"].to(dev)))
        zg = zt(t["s"].to(dev), t["sr"].to(dev))
        a = net.ab.abs()
        if v["comb"] == "noisyor":
            sc = Fn.softplus(a[0] * zg + net.ab[1]) + Fn.softplus(a[2] * zl + net.ab[3])
            return sc, (1 - torch.exp(-sc)).clamp(1e-6, 1 - 1e-6)
        u = a[0] * zg + a[2] * zl + net.ab[1] if v["comb"] == "linear" else torch.maximum(a[0] * zg + net.ab[1], a[2] * zl + net.ab[3])
        return u, torch.sigmoid(u).clamp(1e-6, 1 - 1e-6)

    def loss(t):
        _, p = prob(t)
        y = torch.tensor(t["y"], device=dev, dtype=torch.float32)
        b = Fn.binary_cross_entropy(p, y, reduction="none")
        return 0.5 * (b[y == 1].mean() + b[y == 0].mean())

    opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], 1e-3)
    steps = 0
    for ep in range(epochs):
        for kk, i in enumerate(rng.permutation(len(tr))):
            loss(tr[i]).backward()
            if kk % 16 == 15:
                opt.step(); opt.zero_grad(); steps += 1
        with torch.no_grad():
            au = np.mean([roc_auc_score(t["y"], prob(t)[0].cpu().numpy()) for t in val])
        print(f"epoch {ep + 1} val AUROC {au:.4f}  ab {net.ab.detach().cpu().numpy().round(2)}", flush=True)
    sd = net.state_dict()
    np.savez(out / "head.npz", **{q: sd[q].cpu().numpy() for q in ("w1", "b1", "w2", "rk", "ab")})
    (out / "config.json").write_text(json.dumps({"variant": v, "base": str(base), "tables": str(tables), "head_seed": seed,
                                                 "epochs": epochs, "steps": steps, "val_auroc": round(float(au), 4)}, indent=1))
    print("wrote", out / "head.npz", flush=True)


# ---- summary ----

A_RUNS = {"ab_in_d": "local inputs: log d only (kNN-type)", "ab_in_r": "local inputs: log(d/κ) only (LOF-type)",
          "ab_mono0": "unconstrained (non-monotone) head", "ab_rank_uni": "uniform neighbour weights",
          "ab_cal_none": "no per-table calibration", "ab_cal_std": "calibration by mean / sd",
          "ab_comb_lin": "combination: linear logit", "ab_comb_max": "combination: max of logits",
          "ab_k5": "k = 5 neighbours", "ab_k20": "k = 20 neighbours"}
FIGURE5 = {"ab_in_d": "no density ratio", "ab_in_r": "no distance", "ab_k5": "5 neighbours", "ab_k20": "20 neighbours", "ab_mono0": "not monotone",
           "ab_rank_uni": "uniform neighbour weights", "ab_cal_none": "no calibration", "ab_cal_std": "mean and SD", "ab_comb_max": "max", "ab_comb_lin": "linear"}
REF = "reglean"                                        # final configuration, stage-2 seed 0
BENCHES = ("adbench", "oddbench", "ovrbench", "densbench")


def table(R, runs, units, fig):
    rng = np.random.default_rng(0)
    full = {"adbench": 57, "oddbench": 690, "ovrbench": 755, "densbench": 352}
    rows = ["| ID | variant | ADBench | OddBench | OvRBench | DensBench | DensBench w/o grad | verdict (AD Odd OvR Dens) |",
            "|---|---|---|---|---|---|---|---|"]
    for name, what in runs.items():
        m, cells, verdicts = f"ab-{name}", [], []
        for b in BENCHES:
            if m not in R.get(b, {}) or REF not in R[b]:
                cells += ["–"] * (2 if b == "densbench" else 1); verdicts.append("·"); continue
            U, V = units(R[b][m][R[b][m].seed == 0], b), units(R[b][REF][R[b][REF].seed == 0], b)
            ix = sorted(set(U.index) & set(V.index))
            part = "" if len(ix) == full[b] else f" ({len(ix)}/{full[b]})"
            for k, jx in enumerate([ix] + ([[i for i in ix if not i.startswith("grad")]] if b == "densbench" else [])):
                d = (U[jx] - V[jx]).values
                bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                cells.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{part}")
                if k == 0:
                    fig[FIGURE5[name]][b] = [round(float(x), 3) for x in (d.mean(), lo, hi)]
                    verdicts.append("+" if lo > 0 else ("−" if hi < 0 else "0"))
        rows.append(f"| {name} | {what} | " + " | ".join(cells) + f" | {' '.join(verdicts)} |")
    return rows


def main():
    from bench.leaderboard import load
    from paper.analysis.neighbour_score_alone import units
    R = load([ROOT / "results", ROOT / "runs" / "bench"])
    head_ = ("Generated by `PYTHONPATH=. python paper/analysis/stage2_ablations.py`. Each row: variant minus the final configuration "
             "(stage-2 seed 0), bench seed 0, paired bootstrap 95% interval over datasets. Verdict per bench "
             "(AD Odd OvR Dens), fixed before running: + variant higher (lower bound > 0), − component needed (upper bound < 0), "
             "0 no difference. Partial results show (done/total).")
    D = ROOT / "paper" / "analysis" / "reports"
    if not any(m.startswith("ab-") for b in BENCHES for m in R.get(b, {})):
        sys.exit("no ablation results in runs/bench; train and score the variants first (see the header)")
    fig = {FIGURE5[n]: {} for n in FIGURE5}
    (D / "ablations_stage2.md").write_text("\n".join(["# Stage-2 component ablations", "", head_, "", *table(R, A_RUNS, units, fig), ""]))
    print((D / "ablations_stage2.md").read_text())
    p = ROOT / "paper" / "figures" / "ablation_contamination.json"
    j = json.loads(p.read_text())
    names = dict(zip(BENCHES, ("ADBench", "OddBench", "OvRBench", "DensBench")))
    new = {k: {names[b]: x for b, x in v.items()} for k, v in fig.items()}
    diff = max(abs(a - b) for k in new for n in new[k] for a, b in zip(new[k][n], j["ablation"][k][n]))
    print(f"largest change of a Figure 5 number: {diff:.3f}")
    p.write_text(json.dumps({**j, "ablation": new}, indent=1) + "\n")


def check():
    """default variant retrained here against the released stage-2 head (checkpoints/reglean_stage2/head.npz)"""
    a, b = np.load(ROOT / "runs/reglean/ab_ref/head.npz"), np.load(ROOT / "checkpoints/reglean_stage2/head.npz")
    print({q: float(np.abs(a[q] - b[q]).max()) for q in ("w1", "b1", "w2", "rk", "ab")})


if __name__ == "__main__":
    if sys.argv[1:2] == ["head"]:
        g = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
        var = dict(kv.split("=") for kv in (g("--variant", "") or "").split(",") if kv)
        var = {q: int(x) if q in ("mono", "k") else x for q, x in var.items()}
        head(ROOT / g("--out"), g("--tables"), var, g("--base", str(ROOT / "checkpoints" / "reglean_encoder")))
    elif sys.argv[1:2] == ["check"]:
        check()
    else:
        main()

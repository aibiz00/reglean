"""Fit the six coefficients of the three-term noisy-OR (Table 11, "noisy-OR, fitted") on synthetic stage-2 tables, and a
74-parameter head with its four coefficients on the same tables for comparison. Loss, split, optimizer and schedule are those of
reglean.train_stage2.head. Runs on a CPU.

    PYTHONPATH=. python paper/rowscores/fit_fusion.py tables --shard 0/4     (270 tables in runs/rowscores/stage2; one process for each shard)
    PYTHONPATH=. python paper/rowscores/fit_fusion.py fit --seed 0           (-> runs/rowscores/fitted/{fusion,head}_s0.npz)"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

import reglean.train_stage2 as T
from reglean.paths import CKPT

STORE = Path(__file__).resolve().parents[2] / "runs" / "rowscores"
T.DEV = "cpu"


class Fusion(nn.Module):
    """noisy-OR of the encoder score, the mean log d and the mean log(d / kappa), each calibrated on held-out normals"""
    def __init__(self):
        super().__init__()
        self.ab = nn.Parameter(torch.tensor([1.0, -3.0] * 3))

    def forward(self, t):
        zs = [T.z(t["s"], t["sr"])] + [T.z(t["F"][..., c].mean(1), t["Fr"][..., c].mean(1)) for c in (0, 2)]
        return sum(Fn.softplus(self.ab[2 * j].abs() * z + self.ab[2 * j + 1]) for j, z in enumerate(zs))


def fit(model, S, seed, epochs=30):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = rng.permutation(len(S)); nv = int(0.15 * len(S))
    val, tr = [S[i] for i in idx[:nv]], [S[i] for i in idx[nv:]]
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(epochs):
        for k, i in enumerate(rng.permutation(len(tr))):
            T.loss_fn(model(tr[i]), tr[i]["y"]).backward()
            if k % 16 == 15:
                opt.step(); opt.zero_grad()
    with torch.no_grad():
        return model, np.mean([roc_auc_score(t["y"], model(t).numpy()) for t in val])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("tables", "fit")); ap.add_argument("--shard", default="0/1"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_tables", type=int, default=270); ap.add_argument("--tables", type=Path, default=STORE / "stage2"); ap.add_argument("--out", type=Path, default=STORE / "fitted")
    a = ap.parse_args(); torch.set_num_threads(1)
    if a.step == "tables":
        a.tables.mkdir(parents=True, exist_ok=True); T.N_TABLES = a.n_tables
        T.dump(a.tables, a.shard, CKPT / "reglean_encoder")
    else:
        S = T.load(a.tables / "synth"); a.out.mkdir(parents=True, exist_ok=True)
        m, v = fit(Fusion(), S, a.seed); print(f"{len(S)} tables; three-term fusion: validation AUROC {v:.4f}, coefficients {m.ab.detach().numpy().round(3)}")
        np.savez(a.out / f"fusion_s{a.seed}.npz", ab=m.ab.detach().numpy())
        torch.manual_seed(a.seed); h, v = fit(T.Head(), S, a.seed); print(f"74-parameter head: validation AUROC {v:.4f}")
        np.savez(a.out / f"head_s{a.seed}.npz", **{k: h.state_dict()[k].numpy() for k in ("w1", "b1", "w2", "rk", "ab")})

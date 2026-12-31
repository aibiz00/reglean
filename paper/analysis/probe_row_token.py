"""Appendix D.2 and Section 3: is the LOF ratio linearly readable from the encoder's
row token while its score does not reflect it? Inference only, CPU. DensBench, bench seed 0 split.

Per table: one member (all columns, a context of 512 random train rows, rng 0); for the test rows the row token g (64-d,
net.return_g) and the encoder score s. Targets: log LOF (k = 10, train normals, novelty) and, for reference, the log mean
10-NN distance to the train normals. Within-table probe: test rows split in half (stratified by label, seed 0), ridge
g -> target fitted on one half (alpha by 3-fold CV), Spearman rho on the other half. Compared with rho(s, target) on the
same half and with the same probe on a random 64-d projection of the standardised input z (control).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python paper/analysis/probe_row_token.py run [i/n] [ckpt]  -> runs/exp/ax/probe_<i>of<n>.csv
        (ckpt: another encoder, e.g. runs/reglean/jxa_p10_s0 for prior_share.py; -> runs/exp/ax/<name>/probe_<i>of<n>.csv)
    PYTHONPATH=. python paper/analysis/probe_row_token.py report                          -> paper/analysis/reports/probe_row_token.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "exp" / "ax"


def probe(F, t, a, b):
    from sklearn.linear_model import RidgeCV
    m = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=3).fit(F[a], t[a])
    return spearmanr(m.predict(F[b]), t[b]).correlation


def run(shard="0/1", ckpt=None):
    import reglean.infer as inf
    from bench.datasets import BENCHES
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
    i, n = map(int, shard.split("/"))
    files, split, _, _ = BENCHES["densbench"]
    net, pmax = inf.load(Path(ckpt) if ckpt else ROOT / "checkpoints" / "reglean_encoder")
    net.return_g = True
    net.evid = False                                     # encoder alone (a joint-training run carries a head)
    out = OUT / Path(ckpt).name if ckpt else OUT
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(files())[i::n]:
        Xtr, Xte, y = split(f, 0)
        Xtr, Xte, y = np.asarray(Xtr, float), np.asarray(Xte, float), np.asarray(y)
        rng = np.random.default_rng(0)
        ctx = Xtr[rng.choice(len(Xtr), min(512, len(Xtr)), replace=False)]
        q = inf.scorer(net, ctx)
        G, S = [], []
        for j in range(0, len(Xte), inf.CHUNK):
            o, _ = q(Xte[j:j + inf.CHUNK])
            G.append(o["g"]); S.append(o["chip"])
        G, s = np.concatenate(G), np.concatenate(S)
        lof = -LocalOutlierFactor(n_neighbors=10, novelty=True).fit(Xtr).score_samples(Xte)
        dist = NearestNeighbors(n_neighbors=10).fit(Xtr).kneighbors(Xte)[0].mean(1)
        targets = {"loglof": np.log(lof), "logdist": np.log(dist + 1e-12)}
        med, sd = inf._med_scale(ctx)
        Z = np.nan_to_num(inf.to_z(Xte, med, sd))
        R = Z @ np.random.default_rng(1).normal(size=(Z.shape[1], G.shape[1])) / np.sqrt(Z.shape[1])
        a = np.zeros(len(y), bool)
        for c in (0, 1):
            idx = np.flatnonzero(y == c)
            a[np.random.default_rng(0).permutation(idx)[:len(idx) // 2]] = True
        b = ~a
        row = {"file": f.stem, "kind": f.stem.split("_")[0], "P": Xtr.shape[1]}
        for k, t in targets.items():
            row[f"{k}_g"] = probe(G, t, a, b)
            row[f"{k}_rand"] = probe(R, t, a, b)
            row[f"{k}_s"] = spearmanr(s[b], t[b]).correlation
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / f"probe_{i}of{n}.csv", index=False)


def report():
    from bench.leaderboard import boot
    d = pd.concat(pd.read_csv(p) for p in sorted(OUT.glob("probe_*of*.csv")))
    out = ["# Is the local density ratio readable from the encoder's row token but not used by its score?", "",
           __doc__.split("\n\n")[1], "", f"tables: {len(d)}", ""]
    for k, lab in (("loglof", "log LOF (local density ratio)"), ("logdist", "log mean 10-NN distance (global, reference)")):
        out += [f"## {lab}", "", "| subset | rho(score) | rho(probe on row token) | rho(probe on random projection) | probe − score [95%] | probe − random [95%] |",
                "|---|---|---|---|---|---|"]
        for name, g in (("all", d), ("without grad", d[d.kind != "grad"]), *[(kk, d[d.kind == kk]) for kk in sorted(d.kind.unique())]):
            m1 = boot((g[f"{k}_g"] - g[f"{k}_s"]).values)[:3]
            m2 = boot((g[f"{k}_g"] - g[f"{k}_rand"]).values)[:3]
            out.append(f"| {name} | {g[f'{k}_s'].mean():.3f} | {g[f'{k}_g'].mean():.3f} | {g[f'{k}_rand'].mean():.3f} | "
                       f"{m1[0]:+.3f} [{m1[1]:+.3f}, {m1[2]:+.3f}] | {m2[0]:+.3f} [{m2[1]:+.3f}, {m2[2]:+.3f}] |")
        out.append("")
    (ROOT / "paper" / "analysis" / "reports" / "probe_row_token.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    run(sys.argv[2] if len(sys.argv) > 2 else "0/1", sys.argv[3] if len(sys.argv) > 3 else None) if sys.argv[1] == "run" else report()

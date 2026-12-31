"""Store, for every test row, the scores that ReGlean combines (bench seed 0), so that fusion rules can be compared without
running the encoder again. The random order of reglean.infer.score_stage2 is reproduced, so each stored score equals the one the
full run gives on that row. Public datasets with at most 64 columns; test sets above 2,000 rows are subsampled to 2,000 rows,
stratified by label (both limits keep the run feasible on a CPU).

    PYTHONPATH=. python paper/rowscores/store_scores.py score --shard 0/4 --out runs/rowscores/raw     (one process for each shard)
    PYTHONPATH=. python paper/rowscores/store_scores.py pack --raw runs/rowscores/raw                  (-> runs/rowscores/*.npz)

`score` writes one file for each dataset; it needs the benchmark data (scripts/download_data.sh). `pack` joins them into the few
files that rules.py reads, adds the type of every test outlier (runs/exp/fr3b/codes.npz) and writes runs/rowscores/local_share.csv.
The packed files are part of this repository, so the tables and figures need neither step.

Arrays of a dataset (suffix t: test rows against all training rows; c: test rows against the reference rows of the calibration;
r: held-out training rows against those reference rows):
    y label, dup test row identical to a training row, type 0 normal / 1 global / 2 local / 3 neither / -1 not typed
    s, sr encoder score; ld_* mean of log d; lr_* mean of log(d / kappa); l_* output of the released neighbour head"""
import argparse
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "runs" / "rowscores"
BENCHES = ("adbench", "oddbench", "ovrbench")
MAX_COLUMNS, MAX_ROWS = 64, 2000
TEST_KEYS, HELD_KEYS = ("y", "type", "dup", "s", "ld_t", "lr_t", "l_t", "ld_c", "lr_c", "l_c"), ("sr", "ld_r", "lr_r", "l_r")


def subsample(y):
    """indices of the scored test rows"""
    if len(y) <= MAX_ROWS:
        return np.arange(len(y))
    r = np.random.default_rng(0)
    return np.sort(np.r_[r.choice(np.where(y == 0)[0], round(MAX_ROWS * (1 - y.mean())), replace=False),
                         r.choice(np.where(y == 1)[0], max(1, round(MAX_ROWS * y.mean())), replace=False)])


def shape(z, name):
    """shape of an array of an npz file, from its header only"""
    with z.open(name + ".npy") as h:
        read = np.lib.format.read_array_header_1_0 if np.lib.format.read_magic(h) == (1, 0) else np.lib.format.read_array_header_2_0
        return read(h)[0]


def cost(f):
    """rough scoring cost and number of columns, without loading the data"""
    with zipfile.ZipFile(f) as z:
        if "train.npy" in z.namelist():
            n, P = shape(z, "train"); m = min(shape(z, "test")[0], 20000)
        else:
            m, P = shape(z, "X"); m = n = m // 2
    return (m + min(2000, n // 2)) * max(8, math.ceil(P / 128)) * min(P, 128), P


def score(out, shard, threads):
    import torch
    torch.set_num_threads(threads)
    import reglean.infer as inf
    from bench.run import BENCHES as SPLITS
    from reglean.paths import CKPT
    jobs = [(*cost(f), b, f) for b in ("oddbench", "ovrbench", "adbench") for f in SPLITS[b][0]()]
    jobs = sorted((j for j in jobs if j[1] <= MAX_COLUMNS), key=lambda j: j[0])
    net, pmax = inf.load(CKPT / "reglean_encoder")
    head = inf._stage2_local(dict(np.load(CKPT / "reglean_stage2" / "head.npz")))
    i, n = map(int, shard.split("/"))
    for _, _, b, f in jobs[i::n]:
        dest = out / b / f"{f.parent.name}__{f.stem}.npz"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
        Xtr, Xte, y = SPLITS[b][1](f, 0)
        ii = subsample(y); Xte, y = Xte[ii], y[ii]
        rng = np.random.default_rng(0)
        s = inf.score(net, pmax, Xtr, Xte, rng).mean(0)
        seen = {r.tobytes() for r in Xtr}
        o = dict(y=y.astype(np.int8), s=s.astype(np.float32), dup=np.array([r.tobytes() in seen for r in Xte]), n=len(Xtr))
        if len(Xtr) >= 40:                                         # below 40 training rows ReGlean returns the encoder score
            R, C, sr = inf._held_out(net, pmax, Xtr, rng)
            feats = lambda A, B: inf.local_feats(A, B, rng, ens=1, ctx=inf.FULL_CTX)
            for tag, G in (("t", feats(Xtr, Xte)), ("r", feats(C, R)), ("c", feats(C, Xte))):
                o[f"ld_{tag}"], o[f"lr_{tag}"] = G[..., 0].mean(1).astype(np.float32), G[..., 2].mean(1).astype(np.float32)
                o[f"l_{tag}"] = head(G).astype(np.float32)
            o["sr"] = sr.astype(np.float32)
        np.savez(dest, **o)
        print(f"{b} {f.stem}: {len(Xtr)} training rows, {len(Xte)} test rows, {time.time() - t0:.1f}s", flush=True)


def row_types(codes, b, stem, path, y):
    """type of each scored test row from the stored types of all test outliers of the file"""
    from bench.run import BENCHES as SPLITS
    typ = np.where(y == 1, -1, 0).astype(np.int8)
    c = codes.get(f"{b}__{stem}")
    if c is None:
        return typ
    full = SPLITS[b][1](path, 0)[2]
    pos = np.where(full == 1)[0]
    if len(pos) != len(c):
        return typ
    ii = np.arange(len(full)) if len(full) == len(y) else subsample(full)
    assert (full[ii] == y).all(), stem
    typ[y == 1] = np.minimum(c[np.searchsorted(pos, ii[y == 1])], 2) + 1
    return typ


def pack(raw, parts={"adbench": 1, "oddbench": 2, "ovrbench": 2}):
    from bench.datasets import adbench_family
    from bench.run import BENCHES as SPLITS
    from rules import type_codes
    codes = type_codes(); shares = []
    DEST.mkdir(parents=True, exist_ok=True)
    for b in BENCHES:
        path = {f"{f.parent.name}__{f.stem}": f for f in SPLITS[b][0]()}
        files = [f for f in sorted((raw / b).glob("*.npz")) if len(set(np.load(f)["y"])) == 2]
        size = np.cumsum([f.stat().st_size for f in files])
        for k in range(parts[b]):
            own = [f for f, c in zip(files, size) if k * size[-1] / parts[b] < c <= (k + 1) * size[-1] / parts[b]]
            A = {q: [] for q in (*TEST_KEYS, *HELD_KEYS)}; names, units, n = [], [], []
            for f in own:
                d = dict(np.load(f)); stem = f.stem.split("__", 1)[1]
                d["type"] = row_types(codes, b, stem, path[f.stem], d["y"])
                for q in A:
                    A[q].append(d.get(q, np.zeros(0 if q in HELD_KEYS else len(d["y"]), np.float32)))
                unit = adbench_family(path[f.stem]) if b == "adbench" else stem
                names.append(f.stem); units.append(unit); n.append(int(d["n"]))
                c = codes.get(f"{b}__{stem}")
                shares.append((b, unit, f.stem, np.nan if c is None or not len(c) else (c == 1).mean()))
            name = b if parts[b] == 1 else f"{b}_{k + 1}"
            np.savez_compressed(DEST / f"{name}.npz", name=np.array(names), unit=np.array(units), n=np.array(n),
                                test_end=np.cumsum([len(x) for x in A["y"]]), held_end=np.cumsum([len(x) for x in A["sr"]]),
                                **{q: np.concatenate(v) for q, v in A.items()})
            print(name, len(own), "datasets", f"{(DEST / f'{name}.npz').stat().st_size / 1e6:.1f} MB")
    pd.DataFrame(shares, columns=["bench", "unit", "file", "share"]).to_csv(DEST / "local_share.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("score", "pack")); ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", "--raw", dest="raw", type=Path, default=DEST / "raw")
    a = ap.parse_args()
    score(a.raw, a.shard, a.threads) if a.step == "score" else pack(a.raw)

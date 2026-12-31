"""Stored row scores, the fusion rules built from them, and paired bootstrap intervals over datasets."""
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "runs" / "rowscores"
BENCHES = ("adbench", "oddbench", "ovrbench")
TEST_KEYS, HELD_KEYS = ("y", "type", "dup", "s", "ld_t", "lr_t", "l_t", "ld_c", "lr_c", "l_c"), ("sr", "ld_r", "lr_r", "l_r")


def type_codes():
    """{'<bench>__<file>': type of every test outlier in test order}: 0 global, 1 local, 2 to 7 neither (bench seed 0)"""
    d = np.load(ROOT / "runs" / "exp" / "fr3b" / "codes.npz")
    ends = np.cumsum(d["length"])
    return {str(k): d["code"][e - n:e].astype(int) for k, n, e in zip(d["name"], d["length"], ends)}


def datasets():
    """yield (benchmark, dataset, file, arrays) for every stored file; ADBench files belong to datasets, other files are datasets"""
    for b in BENCHES:
        for p in sorted(STORE.glob(f"{b}*.npz")):
            z = np.load(p); A = {q: z[q] for q in (*TEST_KEYS, *HELD_KEYS)}
            t0 = h0 = 0
            for name, unit, n, t1, h1 in zip(z["name"], z["unit"], z["n"], z["test_end"], z["held_end"]):
                d = {q: A[q][t0:t1] for q in TEST_KEYS} | {q: A[q][h0:h1] for q in HELD_KEYS} | {"n": int(n)}
                t0, h0 = t1, h1
                yield b, str(unit), str(name), d


softplus = lambda x: np.logaddexp(0, x)


def calibrate(x, held):
    """standardise by the median and the median absolute deviation of the held-out normal rows"""
    x, held = x.astype(np.float64), held.astype(np.float64); m = np.median(held)
    return (x - m) / (1.4826 * np.median(np.abs(held - m)) + 1e-6)


def calibrated(d, ref="t"):
    """z_g encoder, z_l learned neighbour head, z_d mean log d, z_r mean log(d / kappa); ref: t or c (see store_scores.py)"""
    return (calibrate(d["s"], d["sr"]), calibrate(d[f"l_{ref}"], d["l_r"]),
            calibrate(d[f"ld_{ref}"], d["ld_r"]), calibrate(d[f"lr_{ref}"], d["lr_r"]))


def noisy_or(ab, *zs):
    """sum of softplus(|a_j| z_j + b_j) with ab = (a_1, b_1, a_2, b_2, ...); the untrained rule uses a = 1, b = -3"""
    return sum(softplus(abs(ab[2 * j]) * z + ab[2 * j + 1]) for j, z in enumerate(zs))


def coefficients():
    """fusion coefficients of the released head, and those fitted for three separate terms (three seeds)"""
    return (np.load(ROOT / "checkpoints" / "reglean_stage2" / "head.npz")["ab"],
            [np.load(STORE / "fitted" / f"fusion_s{i}.npz")["ab"] for i in range(3)])


def all_rules(d, ab, fitted, ref="t"):
    """score of every test row under every rule. z_f = (z_d + z_r) / 2 is the fixed neighbour term, z_l the learned one."""
    if not len(d["sr"]):
        return {}
    from scipy.stats import rankdata
    zg, zl, zd, zr = calibrated(d, ref); zf = (zd + zr) / 2; init = (1, -3) * 3
    return {"encoder": zg, "learned term": zl, "ReGlean": noisy_or(ab, zg, zl),
            "fixed, max": np.maximum(zg, zf), "fixed, noisy-OR": noisy_or(init, zg, zf), "fixed, sum": zg + zf,
            "learned, max": np.maximum(zg, zl), "learned, noisy-OR": noisy_or(init, zg, zl), "learned, sum": zg + zl,
            "three, max": np.maximum.reduce([zg, zd, zr]), "three, noisy-OR": noisy_or(init, zg, zd, zr), "three, sum": zg + zd + zr,
            **{f"three, fitted s{i}": noisy_or(f, zg, zd, zr) for i, f in enumerate(fitted)},
            "sum, log d only": zg + zd, "sum, log(d/kappa) only": zg + zr, "rank average": rankdata(zg) + rankdata(zd + zr)}


def precision_at(y, v, q=.01):
    """precision among the top ceil(q m) of m rows; rows tied at the cut-off count with their expected share"""
    k = math.ceil(q * len(y)); cut = np.sort(v)[::-1][k - 1]; above, tie = v > cut, v == cut
    return (y[above].sum() + (k - above.sum()) * y[tie].mean()) / k


def boot(v, rng, n=4000):
    """bootstrap means of a paired difference, resampling datasets"""
    v = np.asarray(v); return np.concatenate([v[rng.integers(0, len(v), (200, len(v)))].mean(1) for _ in range(n // 200)])


def interval(v, rng, digits=4, scale=1):
    v = scale * np.asarray(v); lo, hi = np.percentile(boot(v, rng), [2.5, 97.5])
    return f"{v.mean():+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"

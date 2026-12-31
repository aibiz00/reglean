"""Recall at 5% false positives and partial AUROC up to 5% (Section 3, Figure 1a, Appendix D.4) for the encoder score z_g, the
neighbour score z_l and their sum. Thresholds are the 95% quantile of each score on the test normals. Datasets with at least 20 test
normals and five outliers among the stored rows.

    PYTHONPATH=. python paper/rowscores/low_false_positives.py      -> runs/rowscores/low_false_positives.csv"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from rules import STORE, calibrated, datasets, interval


def partial_auroc(y, s, a=.05):
    """area under the ROC curve on [0, a] divided by a (linear interpolation)"""
    f, t, _ = roc_curve(y, s, drop_intermediate=False); k = np.searchsorted(f, a, side="right")
    x, v = np.r_[f[:k], a], np.r_[t[:k], np.interp(a, f, t)]
    return np.sum((v[1:] + v[:-1]) * np.diff(x)) / 2 / a


def one(job):
    b, _, name, d = job; y = d["y"]
    if not len(d["sr"]) or y.sum() < 5 or (y == 0).sum() < 20:
        return None
    g, l = calibrated(d)[:2]; o = dict(bench=b, file=name); hit = {}
    for n, s in (("encoder", g), ("neighbour", l), ("sum", g + l)):
        hit[n] = s[y == 1] > np.quantile(s[y == 0], .95); o["recall_" + n] = hit[n].mean(); o["pauc_" + n] = partial_auroc(y, s)
    e, n = hit["encoder"], hit["neighbour"]
    return o | dict(only_encoder=(e & ~n).mean(), only_neighbour=(n & ~e).mean(), shared=(e & n).mean())


if __name__ == "__main__":
    with Pool() as p:
        D = pd.DataFrame([r for r in p.imap(one, datasets(), 8) if r])
    D.to_csv(STORE / "low_false_positives.csv", index=False)
    rng = np.random.default_rng(0)
    print(len(D), "datasets; means in %"); print((100 * D.drop(columns=["bench", "file"]).mean()).round(2).to_string())
    for k in ("recall", "pauc"):
        for c in ("encoder", "neighbour"):
            v = D[f"{k}_sum"] - D[f"{k}_{c}"]
            print(f"{k}: sum - {c} {interval(v, rng, 2, 100)}; above / equal / below on {(v > 1e-9).sum()} / {(v.abs() <= 1e-9).sum()} / {(v < -1e-9).sum()} datasets;",
                  "each benchmark", (100 * v.groupby(D.bench).mean()).round(2).to_dict())

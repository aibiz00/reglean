"""FoMo-0D (Shen et al. 2024, zero-shot; checkpoint third_party/fomo0d/ckpt.zip, unzipped on first use to external/fomo0d/weights = context 5000, 100 features, R 500)
for bench/run.py. Inference as third_party/fomo0d/zero_shot_on_adbench.py (test config):
context = up to 4,999 normal rows, quantile transform (output normal) fitted on the context, feature scale, zero
padding to 100, score = P(outlier) from the 2-class head (here the logit difference, same order).
Differences: input = GenericScorer z (median / IQR, missing -> median), which the quantile transform makes irrelevant
except for clipped and imputed values; more than 100 features: mean over B = 2 * ceil(P / 100) random 100-feature
subsets (two shuffled partitions, every feature twice) instead of one random subset; test rows scored in batches
(rows do not attend to each other; checked against one-by-one in __main__).
Needs the pfn environment (torch 2.4.1, scripts/setup_external.sh): $PFN -m bench.run --method fomo0d --bench adbench
"""

import inspect
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

from bench.baselines import DEV, GenericScorer
from reglean.paths import EXTERNAL as EXT
from reglean.paths import THIRD_PARTY

REPO = THIRD_PARTY / "fomo0d"                                       # vendored, commit 34d4339
CKPT = EXT / "fomo0d" / "weights" / ("ckpt/context5000.feat100.R500.inf-fullFalse.LTFalse.gen1tr1True.reuse100.E200.step1000"
            ".bs8.lr0.001.emb256.hdim512.nhead4.nlayer4.ndevice1/seed0/best.ckpt")
CKPT = Path(os.environ["FOMO_CKPT"]) if os.environ.get("FOMO_CKPT") else CKPT   # FOMO_CKPT: a retrained FoMo-0D checkpoint
D = 100
_NETS = {}


def pfn(repo, ckpt, emsize, nhid, nhead, nlayers):
    """PFN transformer of FoMo-0D / OutFormer (= their make_model_od; FoMo's pfns.train_parallel imports gpytorch priors).
    Both repos ship a package named pfns: one model per process."""
    if ckpt == CKPT and not CKPT.exists():                              # first use: unzip the vendored FoMo-0D checkpoint
        import zipfile
        zipfile.ZipFile(REPO / "ckpt.zip").extractall(EXT / "fomo0d" / "weights")
    if ckpt not in _NETS:
        sys.path.insert(0, str(repo))
        from pfns import encoders, positional_encodings
        from pfns.transformer import TransformerModel
        kw = {"decoder_once_dict": {}} if "decoder_once_dict" in inspect.signature(TransformerModel).parameters else {}
        m = TransformerModel(                                               # OutFormer's TransformerModel has no decoder_once_dict
            encoder=encoders.get_normalized_uniform_encoder(encoders.Linear)(D, emsize), nhead=nhead, ninp=emsize, nhid=nhid,
            nlayers=nlayers, dropout=0.0, style_encoder=None, y_encoder=encoders.Linear(1, emsize), input_normalization=False,
            pos_encoder=positional_encodings.NoPositionalEncoding(emsize, 10000), decoder_dict={"standard": (None, 2)},
            init_method=None, efficient_eval_masking=True, num_global_att_tokens=0, **kw,
            model_para_dict={"num_R": 500, "last_layer_no_R": False})   # both checkpoints keep the router in the last layer
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
        m.load_state_dict({k.replace("model.", "", 1): v for k, v in sd.items() if "criterion" not in k})
        _NETS[ckpt] = m.to(DEV).eval()
    return _NETS[ckpt]


def subsets(P, rng, n=0):
    """feature subsets of size min(P, 100): two shuffled partitions (every feature twice, short chunks topped up),
    then random subsets up to n in total."""
    if P <= D:
        return [np.arange(P)] * max(n, 1)
    S = [np.sort(c) for _ in range(2) for c in np.array_split(rng.permutation(P), -(-P // D))]
    S = [s if len(s) == D else np.sort(np.r_[s, rng.choice(np.setdiff1d(np.arange(P), s), D - len(s), replace=False)]) for s in S]
    return S + [np.sort(rng.choice(P, D, replace=False)) for _ in range(n - len(S))]


class Scorer(GenericScorer):
    NET = (REPO, CKPT, 256, 512, 4, 4)

    def __init__(self, n_ref=4999):
        super().__init__(n_ref)

    def fit_z(self, Z, seed):
        """one context per feature subset: up to 4,999 reference rows (inf_len 5000), quantile transform fitted on them."""
        if len(Z) > 4999:
            Z = Z[np.sort(np.random.default_rng(seed).choice(len(Z), 4999, replace=False))]
        self.qt = QuantileTransformer(output_distribution="normal", random_state=seed).fit(Z)
        Q = self.qt.transform(Z)
        self.ctx = [(s, 0.0, 1.0, self.prep(Q[:, s])) for s in subsets(Z.shape[1], np.random.default_rng(seed))]

    def inp(self, Z):
        return self.qt.transform(Z)

    def prep(self, x):
        x = x / (x.shape[1] / D)                                            # FeatureTransform.feature_scale
        return torch.tensor(np.pad(x, ((0, 0), (0, D - x.shape[1]))), dtype=torch.float32, device=DEV)

    @torch.no_grad()
    def raw_z(self, Z, bs=8192, one_by_one=False):
        """rows go to the GPU once per batch of `bs`; every context scores that batch (no per-context host copy).
        Shared GPU: a batch that runs out of memory is retried at half the size."""
        Q, net = self.inp(Z), pfn(*self.NET)
        out, step, i = np.empty(len(Q)), 1 if one_by_one else bs, 0
        while i < len(Q):
            try:
                q = torch.tensor(Q[i:i + step], dtype=torch.float32, device=DEV)
                acc = 0.0
                for s, mu, sd, c in self.ctx:
                    x = ((q[:, s] - mu) / sd).clamp(-100, 100) / (len(s) / D)   # pfns normalize_data clip, feature_scale
                    lg = net(c[:, None], None, torch.nn.functional.pad(x, (0, D - len(s)))[:, None])[:, 0]
                    acc = acc + (lg[:, 1] - lg[:, 0])
            except torch.OutOfMemoryError:
                if step == 1:
                    raise
                q = acc = None
                torch.cuda.empty_cache()
                step //= 2
                continue
            out[i:i + step] = (acc / len(self.ctx)).cpu().numpy()
            i += step
        return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    R, T = rng.normal(size=(600, 130)), rng.normal(size=(8, 130))
    T[:4] += 4
    sc = Scorer().fit(R, R, R[:2])
    a, b = sc.raw_z(sc.z(T)), sc.raw_z(sc.z(T), one_by_one=True)
    print(a.round(3), np.abs(a - b).max())
    assert np.abs(a - b).max() < 1e-3 and a[:4].min() > a[4:].max()

"""Retraining of a 4-layer OutFormer (OutFormer-L4), one of the three backbones of the training comparison (Section 5.3,
Appendix D.5: Table 3a, Table 14, Figure 1b). Conditions, stored result names (bo_<cond>[_s1|_s2].csv), training loop, losses and
evaluation are those of bb_fomo.py; only the model, its priors and its schedule differ. One more condition:
  iv_wn  as iv_wg without centering and scaling of the backbone's score (training seed 0 only)

    bash scripts/retrain_backbones.sh bo 0                                  # every step of one training seed, in order
    $PFN paper/analysis/bo_outformer.py train --cond i --steps 193500 --out runs/bo/i
    $PFN paper/analysis/bo_outformer.py eval --cond i --ckpt runs/bo/i --bench oddbench

Recipe of OutFormer's repository (config/train/cl_trainer.yaml, pretrain.py, trainer/cl_trainer.py, data_priors/data_generator.py)
with 4 layers instead of 10 and no curriculum: the (prior, dimension bin) of a table is uniform over the 5 x 5 categories. emsize
512, nhid 1024, 8 heads, R 500, 2 tables a step, 5,000 rows, AdamW 1e-4 without weight decay, cosine schedule with 10% warm-up and
a 10% floor, gradient clipping 1.0, 2-class cross-entropy. DataGenerator.process_one_dataset is re-implemented here (it imports
hydra and seeds by process id), and an SCM with 81 or more columns gets max_num_layer = max(5, min_num_layer) as in
reglean/gen.py (the public bounds would make its redraw loop endless).
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bb_fomo as B                                        # noqa: E402
from bb_fomo import D, DEV, OFF, R, SEED, SEQ, TAG, _key   # noqa: E402
from reglean.paths import THIRD_PARTY                      # noqa: E402

OUTF = THIRD_PARTY / "outformer"
BS, LAYERS = 2, 4
BINS = ((2, 21), (21, 40), (40, 59), (59, 78), (78, 101))
PRIORS = ("dependence_copula", "probablistic_copula", "gmm", "structure_scm", "measure_scm")
STAGED = os.environ.get("BX2_STAGED", f"bx2_staged_bo{TAG}")


def outformer_model():
    sys.path.insert(0, str(OUTF))
    from pfns import encoders, positional_encodings
    from pfns.transformer import TransformerModel
    return TransformerModel(
        encoder=encoders.get_normalized_uniform_encoder(encoders.Linear)(D, 512), nhead=8, ninp=512, nhid=1024,
        nlayers=LAYERS, dropout=0.0, style_encoder=None, y_encoder=encoders.Linear(1, 512), input_normalization=False,
        pos_encoder=positional_encodings.NoPositionalEncoding(512, SEQ * 2), decoder_dict={"standard": (None, 2)},
        init_method=None, efficient_eval_masking=True, num_global_att_tokens=0,
        model_para_dict={"num_R": R, "last_layer_no_R": False})


def one_prior(name, dim, n_in=SEQ):
    """DataGenerator.process_one_dataset without its hydra import and pid seeds (caller seeds)."""
    from data_priors.copula import make_dependence_copula, make_probablistic_copula
    from data_priors.gmm import make_NdMclusterGMM
    from data_priors.scm import make_measureSCM, make_structureSCM
    if name == "gmm":
        nc, mm, mv = (np.random.randint(2, 6) for _ in range(3))
        m = make_NdMclusterGMM(dim=dim, num_cluster=nc, weights=torch.tensor([1 / nc] * nc, device=DEV), max_mean=mm, max_var=mv,
                               inflate_full=False, sub_dims=None, percentile=0.9, delta=0.05, device=DEV)
    elif name.endswith("scm"):
        lo = max(int(np.sqrt(dim)) - 3, 2)
        hlo = max(int(math.floor(dim / lo)) + 2, 2)
        m = (make_structureSCM if name == "structure_scm" else make_measureSCM)(dim, lo, max(5, lo), hlo, min(hlo + 7, 40), 1.5, 4.0, device=DEV)
    else:
        m = (make_dependence_copula if name == "dependence_copula" else make_probablistic_copula)(device=DEV, dim=dim)
    i_, a_ = m.draw_batched_data(n_in, SEQ)
    return i_[:n_in].float().to(DEV), a_[:SEQ].float().to(DEV)


def datasets(cond, step):
    rng = np.random.default_rng(_key(10 ** 8, 2, step))
    out = []
    for j in range(BS):
        seed = 10 ** 8 + 2 * 10 ** 7 + OFF + BS * step + j
        lo, hi = BINS[int(rng.integers(len(BINS)))]
        name, dim = PRIORS[int(rng.integers(len(PRIORS)))], int(rng.integers(lo, hi))
        np.random.seed(seed % 2 ** 32); torch.manual_seed(seed)
        for _ in range(3):
            try:
                out.append((*one_prior(name, dim, SEQ if cond == "i" else 2 * SEQ), dim)); break   # twice: room for the calibration rows
            except Exception as e:                         # degenerate draw (e.g. singular copula): redraw
                print("redraw", name, dim, repr(e)[:60], flush=True)
                torch.manual_seed(seed + 7919)
    return out


def train(cond, steps, out):
    torch.manual_seed(SEED); np.random.seed(SEED)
    B.fit(outformer_model().to(DEV), cond, steps, out, 1e-4, steps // 10, 0.1, "bo", STAGED, datasets, BS, 1, clip=1.0)


def eval_bo(cond, ckpt, shard, bench):
    os.environ["OUTFORMER_CKPT"], os.environ["OUTFORMER_NLAYERS"] = str(Path(ckpt) / "best.ckpt"), str(LAYERS)
    B.evaluate(f"bo_{cond}{TAG}", B.scorer(cond, ckpt, "outformer", STAGED), shard, bench)


if __name__ == "__main__":
    B.main(__doc__, (*B.CONDS, "iv_wn"), train, eval_bo)

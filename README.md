# ReGlean

Anonymous code for the submission *Freeze the Encoder, Add the Neighbours: Complementary Evidence for Zero-Shot Tabular Outlier
Detection*.

ReGlean scores the rows of a new table in one forward pass, with the table's (mostly) normal rows as context and without any
training on that table. It keeps two scores apart:

- **Encoder score** z_g: how unusual a row is for the table as a whole, from an encoder of table cells (0.53M parameters) that is
  pretrained on synthetic tables and then frozen (stage 1).
- **Neighbour score** z_l: how far and how sparse a row is relative to its 10 nearest training rows (distance and density ratio),
  read by a monotone head with 74 parameters that is fitted to synthetic tables whose outliers the frozen encoder misses (stage 2).

Both are standardised on held-out normal rows of the table (median and MAD) and combined by a noisy-OR with four coefficients.

## Contents

```
reglean/          encoder (net.py), neighbour graph (graph.py), inference (infer.py), training (train.py, train_stage2*.py),
                  synthetic tables (gen.py, synth.py)
checkpoints/      reglean_encoder (stage 1), reglean_stage2 (head, coefficients and the allocation of the stage-2 tables)
bench/            benchmark loading, scoring, baseline wrappers, DensBench generator, timing; see bench/README.md
paper/            one script for each table, figure and appendix analysis; see paper/README.md
results/, runs/   stored results of every method on every dataset, and the row scores behind Section 5.4; see runs/README.md
scripts/          data download, benchmark runs, environments of the baselines, reproduce_paper.sh
tests/            re-scores a few files and compares them with results/
```

## Install

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate && export PYTHONPATH=.        # run everything from this folder
```

Third-party code is not included. Two repositories are needed for some steps:

```bash
git clone https://github.com/psorus/Outformer third_party/outformer && git -C third_party/outformer checkout 9ae83ca
git clone https://github.com/A-Chicharito-S/FoMo-0D third_party/fomo0d && git -C third_party/fomo0d checkout 34d4339
```

- OutFormer: its synthetic priors are used by stage-1 training, stage-2 tables, the DensBench generator and Figure 3
  (`reglean/gen.py`), and its model by the OutFormer baseline.
- FoMo-0D: the FoMo-0D baseline and the DTE, GOAD, ICL and DDPM baselines.

Scoring with ReGlean, kNN, LOF, KDE and IForest, and every table and figure except Figure 3, need neither.

The weights of the retrained FoMo-0D and OutFormer-L4 (2.3 GB) are not included because of their size: `paper/README.md`,
"Weights that are not included".

## Score a table

```python
import numpy as np
from reglean.infer import load, score_stage2

net, pmax = load("checkpoints/reglean_encoder")                    # stage 1: frozen encoder
head = dict(np.load("checkpoints/reglean_stage2/head.npz"))        # stage 2: neighbour head and combination
scores = score_stage2(net, pmax, X_train, X_test, np.random.default_rng(0), head, 20000)   # higher = more outlying
```

`X_train` holds (mostly) normal rows and `X_test` the rows to score, as numeric arrays with the same columns. Missing cells may be
NaN; the number and the order of columns can differ between tables. `20000` caps the training rows that the neighbour search reads.
It runs on a GPU or a CPU.

To add the frozen head to another detector (Section 5.5), pass its scoring function:

```python
from reglean.infer import score_plug
scores = score_plug(lambda A, B: my_detector_scores(A, B), X_train, X_test, np.random.default_rng(0), head, 20000)
```

## Reproduce the paper

From the stored results, without a GPU and without the benchmark data:

```bash
bash scripts/reproduce_paper.sh          # two to five minutes with 4 processes; paper/README.md maps reports to tables and figures
```

From the data:

```bash
bash scripts/download_data.sh                                    # ADBench, OddBench, OvRBench (about 5 GB) -> data/ (or $REGLEAN_DATA)
python tests/test_reproduce.py reglean reglean-encoder knn lof   # a few files, compared with results/ (CPU: about 8 minutes)
bash scripts/run_bench.sh reglean                                # the three benchmarks -> runs/bench/<benchmark>/reglean.csv
bash scripts/run_bench.sh "dte-np knn+h10f"                      # a baseline; a detector alone and with the frozen head
```

`bench/README.md` lists the baselines and their environments. DensBench: `python -m bench.densbench` writes its 352 tables to
`data/densbench/`, then `bash scripts/run_bench.sh reglean densbench`.

## Train

Stage 1 takes 30,000 steps (8.8 hours on one H100), stage 2 about six minutes. Both need `third_party/outformer`.

```bash
python -m reglean.train --run reglean_encoder --steps 30000 --pmax 128 --extra dens_mix,dens_local,dens_rel \
    --chip_graph --hist 8192 --spec 0.3 --aug --batch 4 --dup 0.25
O=runs/reglean/reglean_s2; C="python -m reglean.train_stage2_alloc --library existing --ctx full --base checkpoints/reglean_encoder"
$C probe --out $O && $C allocate --out $O             # stage-2 tables, allocated by what the frozen encoder misses
for i in 0 1 2; do $C dump --out $O --shard $i/3 & done; wait
python -m reglean.train_stage2 head --out $O          # -> $O/head.npz (released: checkpoints/reglean_stage2)
```

To build stage 2 on your own encoder, pass its folder as `--base`.

## Data and licences

- Code: MIT (`LICENSE`). Stored results and DensBench: CC BY 4.0 (`LICENSE-DATA.md`).
- ADBench (Han et al., NeurIPS 2022): BSD 2-Clause. OddBench, OvRBench and SynBench (macrOData; Ding et al., 2026): MIT. The
  benchmarks are downloaded from their sources and not redistributed.
- OutFormer, FoMo-0D, TACTIC, ZEN, OFA-TAD and TabPFN are not redistributed. ZEN uses TabPFN-3 weights, which have a non-commercial
  licence.

# bench: benchmarks and compared methods

Data and splits `datasets.py`, scoring `run.py` (`python -m bench.run --method <m> --bench <b>`, or
`scripts/run_bench.sh`), tables `leaderboard.py` and `comprehensive.py`, baseline wrappers (below), DensBench
`densbench.py`. ReGlean itself is in `reglean/`; method name `reglean`, the encoder alone `reglean-encoder`.

## Protocol

- **Benchmarks:** ADBench 57 (DTE protocol; the CV and NLP files of a dataset are averaged), OddBench 690 and OvRBench 755
  (macrOData public sets, fixed splits): 1,502 datasets. For analysis: DensBench 352.
- **Splits and seeds:** on ADBench, seeds 0–4 change the split. On OddBench and OvRBench the split is fixed and the
  seed changes only the model's own randomness. Every method sees the same files, rows and seeds (`datasets.py`).
- **Input:** StandardScaler fitted on the training normals. Methods that need their own preprocessing apply it on top
  (e.g. MinMax to [−1, 1] for TACTIC and ZEN, fitted on the training rows).
- **Context:** pretrained models use the training normals as context; the caps are in the table below.
- **Ranks:** only methods with a result on every dataset of a scope are ranked.
- **Metrics:** AUROC, AUPRC, average rank, Elo (initial 1000, K 32, ties within 0.5 points, mean over 20 dataset
  orders), Winrate, rAUC, C∆; definitions in the header of `comprehensive.py`.

## Baselines

Table 2 of the paper runs every method at one default setting: `knn` (k = 5), `lof`, `kde`, `iforest`, `ecod`, `copod`, `dte-np`
(k = 5), `dte-c`, `deepsvdd`, `goad`, `fomo0d`, `outformer`, `tactic`. The grid versions below (`*-grid`) average the metrics over the
settings that OutFormer reports; Table 6 uses their published values.

Settings follow OutFormer, Appendix E.2, Tables 12–13.

| Group | Method | `--method` | Settings | Environment |
|---|---|---|---|---|
| pretrained, zero-shot | ReGlean | `reglean` | encoder context ≤ 512 rows × 8 members; local features from all training rows (≤ 20,000) | main venv, GPU |
| | OutFormer | `outformer` | context ≤ 1,000 rows × 50; input fixed at 100 columns | pfn venv, GPU |
| | FoMo-0D | `fomo0d` | context ≤ 4,999 rows, quantile transform; input fixed at 100 columns | pfn venv, GPU |
| | TabPFN-OD | `tabpfn-od` | a TabPFN v2 regressor predicts each column from the others; mean absolute error; context ≤ 5,000 | tabpfn-cu126 venv, GPU |
| shallow | kNN | `knn-grid` | mean over k ∈ {5, 10, 20, 50, 100} | main venv, CPU |
| | LOF | `lof-grid` | mean over neighbours ∈ {10, 20, 50, 100} | main venv, CPU |
| | IForest | `iforest-grid` | mean over trees ∈ {50, 100, 200} × samples ∈ {64, 128, 256} | main venv, CPU |
| | DTE-NP | `dte-np-grid` | mean over k ∈ {5, 10, 20, 50, 100} | main venv, CPU |
| deep, trained on each dataset | DeepSVDD | `deepsvdd` | 50 epochs, batch 128 | main venv, GPU |
| | GOAD | `goad` | 256 transformations, 1 epoch | main venv, GPU |
| | ICL | `icl` | 2,000 epochs | main venv, GPU |
| | DDPM | `ddpm` | 400 epochs, T 1000 | main venv, GPU |
| | DTE-C | `dte-c` | 400 epochs, T 400, 7 bins | main venv, GPU |

Code: `outformer_baselines.py` (grid methods, DTE family, DeepSVDD), `tabpfn_od.py`, `fomo.py`, `outformer.py`. The DTE
code is taken from the FoMo-0D repository (`third_party/fomo0d/DTE`, MIT; see the top-level README for cloning).
Environments: `scripts/setup_external.sh` (pfn venv and OutFormer weights; `--tabpfn` for TabPFN-OD).

**Published values (†).** In Table 6 the baselines use the authors' published values on each dataset where they exist
(`results/published/README.md`): ADBench from the OutFormer paper (Tables 34–35), OddBench and OvRBench from the
macrOData leaderboard. DeepSVDD on OddBench and OvRBench has no published values and is run here (`results/`). The
OvRBench ICL column of the leaderboard equals its DTE-C column, so ICL is not ranked on OvRBench; DDPM is ranked on
ADBench only.

## Other zero-shot detectors (evaluation only, not redistributed)

| | TACTIC | ZEN | TaskBridge |
|---|---|---|---|
| Reference | Marszałek et al., arXiv 2603.14171 | Bershtman & Cohen, arXiv 2610.06693 | Choi et al., arXiv 2609.36968 |
| Code | github.com/gmum/TACTIC, commit 5219155 (weights `clean_tactic.pt`) | github.com/Maximilianb1/zen-focus-tabular-anomaly-detection, commit c98975e; TabPFN-3 weights (Prior Labs non-commercial license) | not run here; compared with its released OddBench results |
| Wrapper | `tactic.py`, `--method tactic` | `zen.py`, `--method zen` | – |
| Settings | context = training normals ≤ 5,000; MinMax [−1, 1]; above 50 columns, mean over 10 random 50-column subsets | context ≤ 5,000; MinMax [−1, 1]; readout `configs/focus_clean.json` (k = 50) | – |

```bash
PYTHONPATH=.:external/tactic external/envs/pfn/bin/python -m bench.run --method tactic --bench adbench
TABPFN_TOKEN=<your token> TABPFN_MODEL_CACHE_DIR=external/tabpfn/weights PYTHONPATH=.:external/zen \
  external/envs/zen/bin/python -m bench.run --method zen --bench adbench
```

`external/tactic` and `external/zen` are clones of the repositories above.

OFA-TAD (`ofatad.py`, `--method ofa-tad`) needs `faiss-cpu` and its code:
`git clone https://github.com/Shiy-Li/OFA-TAD external/ofa-tad && git -C external/ofa-tad checkout 0e1db28`.

## Running the baselines

```bash
bash scripts/run_bench.sh "knn-grid lof-grid iforest-grid dte-np-grid deepsvdd goad"
bash scripts/run_bench.sh "dte-c ddpm icl" adbench
bash scripts/setup_external.sh --tabpfn && bash scripts/run_bench.sh tabpfn-od adbench
python -m bench.leaderboard --extra runs/bench
python -m bench.comprehensive --extra runs/bench
```

**TabPFN-OD environment:** recent tabpfn releases pull a torch build for CUDA 13; on older drivers it falls back to
the CPU. `requirements-tabpfn.txt` pins torch 2.8.0+cu126. The Python path variable in the scripts is `PY_TABPFN`
(tabpfn reads `TABPFN*` environment variables as its own settings).

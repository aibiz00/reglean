"""Every path the code uses, in one place. Override with environment variables when data or external models live elsewhere.
  REGLEAN_DATA      public benchmarks: adbench/, oddbench/public/, ovrbench/public/, synbench/   (scripts/download_data.sh)
  REGLEAN_EXTERNAL  downloaded weights and the pfn venv: outformer/weights, fomo0d/weights, envs/pfn (scripts/setup_external.sh)
Third-party code (OutFormer, FoMo-0D) is cloned from the original repositories into third_party/ (THIRD_PARTY; see README.md).
  REGLEAN_RUNS      new training runs and scratch benchmark output"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("REGLEAN_DATA", ROOT / "data"))
EXTERNAL = Path(os.environ.get("REGLEAN_EXTERNAL", ROOT / "external"))
RUNS = Path(os.environ.get("REGLEAN_RUNS", ROOT / "runs"))
THIRD_PARTY = ROOT / "third_party"
CKPT = ROOT / "checkpoints"
RESULTS = ROOT / "results"

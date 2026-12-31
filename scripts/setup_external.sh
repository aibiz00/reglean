#!/bin/bash
# What FoMo-0D / OutFormer need besides the vendored code in third_party/ -> external/ (or $REGLEAN_EXTERNAL):
#   external/envs/pfn            venv with requirements-pfn.txt (torch 2.4.1, CUDA 12.1 wheels): $PFN for FoMo-0D / OutFormer
#   external/outformer/weights   HF MacrOData-CMU/OutFormer outformer.ckpt (543 MB, MIT): too large for git
#   --tabpfn: external/envs/tabpfn-cu126 (requirements-tabpfn.txt, torch cu126) + TabPFN v2 regressor weights, for the TabPFN-OD baseline
# The FoMo-0D checkpoint is in third_party/fomo0d/ckpt.zip and is unzipped on first use.
# ReGlean inference, training and kNN / LOF / IForest need none of this.
set -e
cd "$(dirname "$0")/.."
E="${REGLEAN_EXTERNAL:-external}"
mkdir -p "$E/outformer/weights" "$E/envs"
PFN="$E/envs/pfn/bin/python"
if [ ! -x "$PFN" ]; then
  python3 -m venv "$E/envs/pfn"
  "$PFN" -m pip install -q --upgrade pip
  "$PFN" -m pip install -q -r requirements-pfn.txt
fi
[ -f "$E/outformer/weights/outformer.ckpt" ] || "$PFN" -c "from huggingface_hub import hf_hub_download as h; h('MacrOData-CMU/OutFormer', 'outformer.ckpt', local_dir='$E/outformer/weights')"
if [ "$1" = "--tabpfn" ]; then                                       # TabPFN-OD baseline (bench/tabpfn_od.py): own venv, v2 weights
  TP="$E/envs/tabpfn-cu126/bin/python"
  [ -x "$TP" ] || { python3 -m venv "$E/envs/tabpfn-cu126" && "$TP" -m pip install -q --upgrade pip && "$TP" -m pip install -q -r requirements-tabpfn.txt --extra-index-url https://download.pytorch.org/whl/cu126; }
  mkdir -p "$E/tabpfn/weights"
  TABPFN_MODEL_CACHE_DIR="$E/tabpfn/weights" "$TP" -c "import numpy as np; from tabpfn import TabPFNRegressor as R; from tabpfn.constants import ModelVersion as V; R.create_default_for_version(V.V2).fit(np.random.rand(20, 3), np.random.rand(20))"   # first fit downloads the v2 regressor (ungated)
  echo "PY_TABPFN=$TP"
fi
echo "done. PFN=$PFN"
echo "check:  PYTHONPATH=. $PFN tests/test_reproduce.py fomo0d outformer"

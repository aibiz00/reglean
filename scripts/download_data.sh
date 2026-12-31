#!/bin/bash
# Public benchmarks -> data/ (or $REGLEAN_DATA). About 5 GB. Layout read by bench/datasets.py:
#   data/adbench/{Classical,CV_by_ResNet18,NLP_by_BERT}/*.npz   ADBench 121 files (github Minqi824/ADBench @ 3dac822, BSD-2)
#   data/oddbench/public/*.npz                                  OddBench 690 (HF MacrOData-CMU/OddBench, MIT)
#   data/ovrbench/public/*.npz                                  OvRBench 755 (HF MacrOData-CMU/OvRBench, MIT)
#   data/synbench/*.npz                                         SynBench 800 (HF MacrOData-CMU/SynBench, MIT), optional
set -e
cd "$(dirname "$0")/.."
D="${REGLEAN_DATA:-data}"
mkdir -p "$D"
PY="${PYTHON:-.venv/bin/python}"; [ -x "$PY" ] || PY=python3             # the venv of requirements.txt (has huggingface_hub)
"$PY" -c "import huggingface_hub" || { echo "pip install huggingface_hub first (requirements.txt)"; exit 1; }

if [ ! -d "$D/adbench/Classical" ]; then
  tmp=$(mktemp -d)
  git clone -q --filter=blob:none --no-checkout https://github.com/Minqi824/ADBench.git "$tmp/ADBench"
  git -C "$tmp/ADBench" sparse-checkout set adbench/datasets/Classical adbench/datasets/CV_by_ResNet18 adbench/datasets/NLP_by_BERT
  git -C "$tmp/ADBench" checkout -q 3dac8221081e190f157d78e93bfa8867f90d0965
  mkdir -p "$D/adbench"
  mv "$tmp/ADBench/adbench/datasets/"{Classical,CV_by_ResNet18,NLP_by_BERT} "$D/adbench/"
  cp "$tmp/ADBench/LICENSE" "$D/adbench/LICENSE_ADBench.txt" 2>/dev/null || true
  rm -rf "$tmp"
fi
for b in OddBench OvRBench; do
  "$PY" -c "from huggingface_hub import snapshot_download as s; s('MacrOData-CMU/$b', repo_type='dataset', local_dir='$D/${b,,}', allow_patterns=['public/*', 'README.md'])"
done
[ "$1" = "--synbench" ] && "$PY" -c "from huggingface_hub import snapshot_download as s; s('MacrOData-CMU/SynBench', repo_type='dataset', local_dir='$D/synbench')"
"$PY" - "$D" <<'PY'
import sys; from pathlib import Path
d = Path(sys.argv[1])
n = {"adbench": len(list(d.glob("adbench/*/*.npz"))), "oddbench": len(list(d.glob("oddbench/public/*.npz"))),
     "ovrbench": len(list(d.glob("ovrbench/public/*.npz"))), "synbench": len(list(d.glob("synbench/*.npz")))}
print(n, "expected adbench 121, oddbench 690, ovrbench 755 (synbench 800 with --synbench)")
PY

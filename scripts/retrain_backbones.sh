#!/bin/bash
# Retrain a backbone of the training comparison (Table 3a, Table 14) and score every condition: bb = FoMo-0D, bo = OutFormer-L4.
#   bash scripts/retrain_backbones.sh <bb|bo> <training seed 0|1|2>
# Needs the pfn environment, third_party/{fomo0d,outformer} (scripts/setup_external.sh), the benchmarks (scripts/download_data.sh) and
# one GPU with 45 GB. A finished step is skipped, so a stopped run resumes by the same command. A rerun does not give the stored
# scores bit by bit (the generators are not deterministic); move the stored csv files away first, or their rows are kept.
# DRY=1 prints the commands.
set -e
cd "$(dirname "$0")/.."
X=${1:?bb or bo}; K=${2:?training seed}
T=$([ "$K" = 0 ] || echo "_s$K")
export BB_SEED=$K BB_TAG=$T REGLEAN_SEEDS=${REGLEAN_SEEDS:-0} PYTHONPATH=. OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PFN=${PFN:-external/envs/pfn/bin/python}; PY=${PYTHON:-.venv/bin/python}
case $X in
  bb) S=paper/analysis/bb_fomo.py; BASE=fomo0d; FULL=61500; CONT=3000; ONLY2=3420; export FOMO_CKPT=runs/bb/i$T/best.ckpt ;;
  bo) S=paper/analysis/bo_outformer.py; BASE=outformer; FULL=193500; CONT=12000; ONLY2=13680; export OUTFORMER_CKPT=runs/bo/i$T/best.ckpt OUTFORMER_NLAYERS=4 ;;
  *) echo "bb or bo"; exit 1 ;;
esac
do_() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
train() { [ -f "runs/$X/$1$T/best.ckpt" ] || do_ "$PFN" $S train --cond "$1" --steps "$2" --out "runs/$X/$1$T"; }
score() { for b in adbench oddbench ovrbench; do do_ "$3" $S eval --cond "$1" --ckpt "runs/$X/$2$T" --bench $b; done; }

train i $FULL
H=runs/reglean/bx2_staged_$X$T                                  # the stage-2 head fitted for this backbone
if [ ! -f $H/head.npz ]; then
  for step in probe allocate dump; do do_ "$PFN" -m reglean.train_stage2_alloc --library existing --ctx full $step --base $BASE --out $H; done
  do_ "$PY" -m reglean.train_stage2 head --out $H
fi
score i i "$PFN"; score iii_r i "$PFN"; score v_u i "$PY"
for c in ii_x iv_x; do train $c $FULL; score $c $c "$PFN"; done
for c in iii_ws iv_ws iv_wo iv_wl iv_wg; do train $c $CONT; score $c $c "$PFN"; done
score iv_wsh iv_ws "$PFN"
for c in iii_w iv_w; do train $c $ONLY2; score $c $c "$PFN"; done
if [ $X$K = bo0 ]; then train iv_wn $CONT; score iv_wn iv_wn "$PFN"; fi      # training seed 0 only

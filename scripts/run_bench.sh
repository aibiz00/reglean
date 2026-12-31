#!/bin/bash
# Score methods on benchmarks with bench.run -> runs/bench/<bench>/<method>.csv, logs in runs/logs/.
#   bash scripts/run_bench.sh <methods> [benches] [shards]
#   bash scripts/run_bench.sh reglean-encoder                                   # ADBench + OddBench + OvRBench, 1 process each
#   bash scripts/run_bench.sh "outformer fomo0d" "adbench oddbench ovrbench synbench" 2
#   bash scripts/run_bench.sh all                                          # every released method = full re-run of results/
#   bash scripts/run_bench.sh ckpt:runs/reglean/my_run                       # your own checkpoint
# Logs: runs/logs/<bench>_<method>_<i>of<n>[_s<seeds>].log (seeds in the name when REGLEAN_SEEDS is set).
# Benches run one after another; within a bench, <shards> processes share the files (each process holds its own model
# and the largest table it meets on the GPU: raise <shards> only with memory to spare). Re-running resumes: finished
# (file, seed) rows are skipped.
# fomo0d / outformer use $PFN (default external/envs/pfn/bin/python, scripts/setup_external.sh); the rest use $PYTHON
# (default .venv/bin/python, else python3). Afterwards: python -m bench.leaderboard --extra runs/bench
set -e
cd "$(dirname "$0")/.."
METHODS="${1:?methods}"; BENCHES="${2:-adbench oddbench ovrbench}"; N="${3:-1}"
[ "$METHODS" = "all" ] && METHODS="reglean reglean-encoder knn lof iforest fomo0d outformer"
PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3
PFN="${PFN:-${REGLEAN_EXTERNAL:-external}/envs/pfn/bin/python}"
PY_TABPFN="${PY_TABPFN:-${REGLEAN_EXTERNAL:-external}/envs/tabpfn-cu126/bin/python}"     # not TABPFN*: tabpfn reads those env vars
export PYTHONPATH=. OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# glibc malloc maps and unmaps large arrays on every call: ~250k page faults/s per process, 2/3 of CPU in the kernel,
# and the memory traffic slowed a concurrent training 0.91 -> 1.3 s/step. tcmalloc: same AUROC, 25-35% faster,
# 4.5x fewer faults. Used when installed; REGLEAN_TCMALLOC=0 turns it off.
TCM=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
[ "${REGLEAN_TCMALLOC:-1}" = 1 ] && [ -f "$TCM" ] && export LD_PRELOAD="$TCM${LD_PRELOAD:+:$LD_PRELOAD}"
mkdir -p runs/logs
for m in $METHODS; do
  case "$m" in fomo0d|outformer|fomo0d+*|outformer+*|rank:fomo0d+*|rank:outformer+*) py="$PFN" ;; tabpfn-od) py="$PY_TABPFN" ;; *) py="$PYTHON" ;; esac
  [ -x "$py" ] || { echo "$m: no python at $py (scripts/setup_external.sh)"; exit 1; }
  tag=$(basename "${m#ckpt:}")
  for b in $BENCHES; do printf '%s\t%s\t%s\n' "$b" "$tag" "starts after the previous bench" >> runs/logs/queue.tsv; done
  for b in $BENCHES; do
    sed -i "/^$b\t$tag\t/d" runs/logs/queue.tsv
    echo "$(date +%m-%d\ %H:%M) $m $b ($N process)"
    pids=()
    for i in $(seq 0 $((N - 1))); do
      "$py" -W ignore -m bench.run --method "$m" --bench "$b" --shard "$i/$N" > "runs/logs/${b}_${tag}_${i}of${N}${REGLEAN_SEEDS:+_s${REGLEAN_SEEDS//,/}}.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || { echo "$m $b: a shard failed, see runs/logs/${b}_${tag}_*of${N}*.log"; exit 1; }; done
  done
done
echo "$(date +%m-%d\ %H:%M) done. python -m bench.leaderboard --extra runs/bench"

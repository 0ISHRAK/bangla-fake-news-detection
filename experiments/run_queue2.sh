#!/usr/bin/env bash
# Second GPU queue (register control), starts after run_all_neural.sh finishes.
cd "$(dirname "$0")/.."
while pgrep -f "run_all_neural.sh" >/dev/null; do sleep 30; done
PY=~/.venvs/bfn/bin/python
run() { echo "== $(date +%T) $*"; $PY experiments/run_neural.py "$@" >> logs/neural_runs.log 2>&1 || echo "FAILED: $*"; }
for m in banglabert xlmr mbert; do run $m BanJachai-26-newsstyle --seeds 13,42,87; done
for m in bilstm cnn; do run $m BanJachai-26-newsstyle --seeds 13,42,87; done
echo "== QUEUE2 DONE $(date +%T)"

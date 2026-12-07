#!/usr/bin/env bash
# Sequential GPU queue for all neural experiments (GTX 1650, ~4 h). Logs: logs/neural_*.log
cd "$(dirname "$0")/.."
PY=~/.venvs/bfn/bin/python
M=~/.cache/bfn_models
run() { echo "== $(date +%T) $*"; $PY experiments/run_neural.py "$@" >> logs/neural_runs.log 2>&1 || echo "FAILED: $*"; }
for m in bilstm cnn; do
  for p in v2-random BanJachai-26-random; do run $m $p --seeds 13,21,42,87,100; done
  for p in BanJachai-26-lofo-rs2dl BanJachai-26-lofo-dl2rs BanJachai-26-temporal; do run $m $p --seeds 13,42,87; done
done
run banglabert BanJachai-26-random --seeds 13,21,42,87,100 --save $M/banglabert_BanJachai-26-random
run banglabert v2-random --seeds 13,42,87 --save $M/banglabert_v2-random
for p in BanJachai-26-lofo-rs2dl BanJachai-26-lofo-dl2rs BanJachai-26-temporal; do run banglabert $p --seeds 13,42,87; done
run banglabert BanJachai-26-random --input claim+retrieved --seeds 13,42,87
run banglabert BanJachai-26-random --input claim+oracle --seeds 13,42,87
run banglabert v2-random --input claim+oracle --seeds 13,42,87
for m in xlmr mbert; do
  run $m BanJachai-26-random --seeds 13,42,87
  run $m v2-random --seeds 13,42,87
  for p in BanJachai-26-lofo-rs2dl BanJachai-26-lofo-dl2rs BanJachai-26-temporal; do run $m $p --seeds 13,42,87; done
done
run banglabert bfn2-train --seeds 42
echo "== ALL DONE $(date +%T)"

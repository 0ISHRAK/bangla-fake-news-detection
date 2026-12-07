#!/usr/bin/env bash
# Resume the GPU experiments after the suspend crash of 2026-12-05 20:41 (lid closed).
# Already done: all BiLSTM/CNN runs, BanglaBERT BanJachai-26-random seeds 13/21/42 (model saved).
# Runs under systemd-inhibit so the machine does not idle-suspend. KEEP THE LID OPEN.
cd "$(dirname "$0")/.."
PY=~/.venvs/bfn/bin/python
M=~/.cache/bfn_models
run() { echo "== $(date +%T) $*"; $PY experiments/run_neural.py "$@" >> logs/neural_runs.log 2>&1 || echo "FAILED: $*"; }
$PY -c "import torch; torch.zeros(1, device='cuda'); print('GPU ok')" || { echo "GPU not usable: reboot or reload nvidia_uvm first"; exit 1; }
run banglabert BanJachai-26-random --seeds 87,100
run banglabert v2-random --seeds 13,42,87 --save $M/banglabert_v2-random
for p in BanJachai-26-lofo-rs2dl BanJachai-26-lofo-dl2rs BanJachai-26-temporal BanJachai-26-newsstyle; do run banglabert $p --seeds 13,42,87; done
run banglabert BanJachai-26-random --input claim+retrieved --seeds 13,42,87
run banglabert BanJachai-26-random --input claim+oracle --seeds 13,42,87
run banglabert v2-random --input claim+oracle --seeds 13,42,87
for m in xlmr mbert; do
  run $m BanJachai-26-random --seeds 13,42,87
  run $m v2-random --seeds 13,42,87
  for p in BanJachai-26-lofo-rs2dl BanJachai-26-lofo-dl2rs BanJachai-26-temporal BanJachai-26-newsstyle; do run $m $p --seeds 13,42,87; done
done
for m in bilstm cnn; do run $m BanJachai-26-newsstyle --seeds 13,42,87; done
run banglabert bfn2-train --seeds 42
echo "== $(date +%T) OOC"; $PY experiments/run_ooc.py > logs/ooc.log 2>&1 || echo "FAILED: ooc"
echo "== $(date +%T) LIME"; $PY experiments/run_explain.py --lime > logs/explain.log 2>&1 || echo "FAILED: explain"
echo "== ALL DONE $(date +%T)"

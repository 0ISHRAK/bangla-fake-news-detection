#!/usr/bin/env bash
# Short GPU queue (about 1 h, seed 42 only) run after the suspend crash; replaces run_resume.sh.
cd "$(dirname "$0")/.."
PY=~/.venvs/bfn/bin/python
M=~/.cache/bfn_models
run() { echo "== $(date +%T) $*"; $PY experiments/run_neural.py "$@" >> logs/neural_runs.log 2>&1 || echo "FAILED: $*"; }
run banglabert v2-random --seeds 42 --save $M/banglabert_v2-random
for p in BanJachai-26-lofo-rs2dl BanJachai-26-lofo-dl2rs BanJachai-26-temporal BanJachai-26-newsstyle; do run banglabert $p --seeds 42; done
run banglabert BanJachai-26-random --input claim+retrieved --seeds 42
run xlmr BanJachai-26-random --seeds 42
run mbert BanJachai-26-random --seeds 42
echo "== $(date +%T) LIME (GPU)"; $PY experiments/run_explain.py --lime > logs/explain_gpu.log 2>&1 || echo "FAILED: explain"
echo "== SHORT GPU DONE $(date +%T)"

#!/usr/bin/env bash
cd "$(dirname "$0")/.."
while ! grep -q "SHORT GPU DONE" logs/short_gpu.log; do sleep 30; done
echo "== $(date +%T) banglabert claim+retrieved bs8"
~/.venvs/bfn/bin/python experiments/run_neural.py banglabert BanJachai-26-random --input claim+retrieved --seeds 42 --bs 8 >> logs/neural_runs.log 2>&1 || echo FAILED
echo "== AFTER DONE $(date +%T)"

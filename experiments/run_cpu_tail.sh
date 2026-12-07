#!/usr/bin/env bash
# CPU-only finish (the user asked not to use the GPU any more): OOC with SigLIP-2, then LIME on BanglaBERT.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
PY=~/.venvs/bfn/bin/python
echo "== $(date +%T) OOC (CPU)"; $PY experiments/run_ooc.py > logs/ooc.log 2>&1 || echo "FAILED: ooc"
echo "== $(date +%T) SHAP + LIME (CPU)"; $PY experiments/run_explain.py --lime > logs/explain.log 2>&1 || echo "FAILED: explain"
echo "== CPU DONE $(date +%T)"

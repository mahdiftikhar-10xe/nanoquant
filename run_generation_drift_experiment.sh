#!/usr/bin/env bash
# Layer-by-layer float-vs-quant generation drift experiment.
# Quantizes the WHOLE model (default: all layers), keeps a float copy, feeds one
# GSM8K sample, lets each generate autoregressively, and records per-layer +
# lm_head activation drift at every generation step. Runs inside the CUDA image.
#
# All tunables live as CONSTANTS at the top of generation_drift_experiment.py --
# edit them there, not here. This wrapper takes no arguments.
#
# NOTE: docker-compose does NOT bind-mount the repo, so we mount just the
# experiment script + host results/checkpoints dirs into the container. The
# nanoquant package itself is already installed in the image.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs" "$REPO_DIR/results/generation_drift"

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$REPO_DIR/logs/generation_drift__${TS}.log"

echo "==============================================================="
echo " Generation drift experiment (float vs quant, per layer per token)"
echo "   script  : generation_drift_experiment.py (edit CONSTANTS there)"
echo "   results : ./results/generation_drift"
echo "   log     : $LOG_FILE"
echo "==============================================================="

docker compose run --rm \
    -v "$REPO_DIR/generation_drift_experiment.py:/workspace/nanoquant/generation_drift_experiment.py:ro" \
    -v "$REPO_DIR/results:/workspace/nanoquant/results" \
    -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
    nanoquant \
    python generation_drift_experiment.py \
    2>&1 | tee "$LOG_FILE"

echo "Done. Results: ./results/generation_drift  |  Log: $LOG_FILE"

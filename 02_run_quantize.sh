#!/usr/bin/env bash
# Quantize a model with NanoQuant inside the CUDA docker image and evaluate it.
# Edit the config vars below to change the run.
set -euo pipefail

# ----------------------------------------------------------------------------
# Config — edit these
# ----------------------------------------------------------------------------
MODEL_ID="google/gemma-3-1b-it"
QUANT_LAYERS="all"        # all | middle_half | a:b | comma-separated indices
BITS="1.0"
CALIB_DATASET="metamathqa"  # wikitext2 | c4 | openwebmath | proofpile | gsm8k | metamathqa | orca_math | disk path
PPL_TASK="wikitext2"
ZEROSHOT_TASK="arc_challenge,arc_easy,gsm8k"
LIMIT="250"               # per-task sample limit for zero-shot eval

# ----------------------------------------------------------------------------
# Derive a filesystem-safe run name: <model>__<layers>__<bits>bit
# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
LAYERS_TAG="$(sanitize "$QUANT_LAYERS")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
CALIB_TAG="$(sanitize "$CALIB_DATASET")"
RUN_NAME="${MODEL_TAG}__${LAYERS_TAG}__${BITS_TAG}bit__${CALIB_TAG}"
TS="$(date +%Y%m%d_%H%M%S)"

# Host dirs (checkpoints is bind-mounted into the container at
# /workspace/nanoquant/checkpoints; logs stay on the host).
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"     # path as seen INSIDE the container
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
echo "==============================================================="
echo " NanoQuant run: $RUN_NAME"
echo "   model_id      : $MODEL_ID"
echo "   quant_layers  : $QUANT_LAYERS"
echo "   bits          : $BITS"
echo "   calib_dataset : $CALIB_DATASET"
echo "   checkpoint    : ./checkpoints/${RUN_NAME}.pt"
echo "   ppl task      : $PPL_TASK"
echo "   zeroshot task : $ZEROSHOT_TASK"
echo "   sample limit  : $LIMIT"
echo "   log           : $LOG_FILE"
echo "==============================================================="

docker compose run --rm nanoquant \
    python -m nanoquant.main \
        --model_id "$MODEL_ID" \
        --bits "$BITS" \
        --quant_layers "$QUANT_LAYERS" \
        --calib_dataset "$CALIB_DATASET" \
        --qmodel_path "$QMODEL_PATH" \
        --ppl_task "$PPL_TASK" \
        --zeroshot_task "$ZEROSHOT_TASK" \
        --limit "$LIMIT" \
    2>&1 | tee "$LOG_FILE"

echo "Done. Checkpoint: ./checkpoints/${RUN_NAME}.pt  |  Log: $LOG_FILE"

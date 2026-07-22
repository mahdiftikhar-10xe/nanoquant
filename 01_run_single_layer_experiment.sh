#!/usr/bin/env bash
# Quantize ONLY one decoder layer (default: layer 0), keep the rest in full
# precision, then (1) run GSM8K (250 samples, 5-shot) and (2) compare the
# output activations of every sub-layer inside that layer against an fp32
# reference. Runs inside the CUDA docker image.
#
# NOTE: docker-compose does NOT bind-mount the repo, so we mount just the
# experiment script + a host results dir into the container. The nanoquant
# package itself is already installed in the image.
set -euo pipefail

# ----------------------------------------------------------------------------
# Config — edit these
# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
QUANT_LAYERS="0:2"                # which layers to quantize: a:b | i,j,k | all | middle_half
                                 # ("0:2" = first two layers; "0" = single layer 0)
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"
PROBE_SEQLEN="256"                # tokens pushed through the activation probe

# ----------------------------------------------------------------------------
# Derive a filesystem-safe run name: <model>__layers<spec>__<bits>bit
# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
LAYERS_TAG="$(sanitize "$QUANT_LAYERS")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
RUN_NAME="${MODEL_TAG}__layers${LAYERS_TAG}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs" "$REPO_DIR/results/${RUN_NAME}"

# Paths as seen INSIDE the container
QMODEL_PATH="checkpoints/${RUN_NAME}.pt"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
echo "==============================================================="
echo " Single-layer experiment: $RUN_NAME"
echo "   model_id      : $MODEL_ID"
echo "   quant_layers  : $QUANT_LAYERS (only these layers quantized)"
echo "   bits          : $BITS"
echo "   gsm8k         : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot"
echo "   checkpoint    : ./${QMODEL_PATH}"
echo "   results       : ./${OUTPUT_DIR}"
echo "   log           : $LOG_FILE"
echo "==============================================================="

docker compose run --rm \
    -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
    -v "$REPO_DIR/results:/workspace/nanoquant/results" \
    nanoquant \
    python single_layer_experiment.py \
        --model_id "$MODEL_ID" \
        --quant_layers "$QUANT_LAYERS" \
        --bits "$BITS" \
        --qmodel_path "$QMODEL_PATH" \
        --gsm8k_limit "$GSM8K_LIMIT" \
        --gsm8k_fewshot "$GSM8K_FEWSHOT" \
        --probe_seqlen "$PROBE_SEQLEN" \
        --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"

echo "Done. Results: ./${OUTPUT_DIR}  |  Checkpoint: ./${QMODEL_PATH}  |  Log: $LOG_FILE"

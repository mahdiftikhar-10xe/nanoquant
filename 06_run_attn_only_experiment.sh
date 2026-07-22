#!/usr/bin/env bash
# Quantize ONLY the attention projections (self_attn.q/k/v/o_proj) across ALL
# decoder layers, keep every MLP linear in full precision, then run GSM8K (250,
# 5-shot). Tests the "MLP is the weak point" hypothesis from the activation probe.
# Runs inside the CUDA docker image.
set -euo pipefail

# ----------------------------------------------------------------------------
# Config — edit these
# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
QUANT_LAYERS="all"                # quantize every decoder layer...
QUANT_MODULES="attn"              # ...but only the attention sub-layers (mlp stays fp)
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"

# ----------------------------------------------------------------------------
# Derive a filesystem-safe run name: <model>__<layers>__<modules>__<bits>bit
# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
LAYERS_TAG="$(sanitize "$QUANT_LAYERS")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
RUN_NAME="${MODEL_TAG}__${LAYERS_TAG}__${QUANT_MODULES}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs" "$REPO_DIR/results/${RUN_NAME}"

# Paths as seen INSIDE the container
QMODEL_PATH="checkpoints/${RUN_NAME}.pt"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"

# ----------------------------------------------------------------------------
# Run (GSM8K only; activation probe skipped — not the focus here)
# ----------------------------------------------------------------------------
echo "==============================================================="
echo " Attention-only quant experiment: $RUN_NAME"
echo "   model_id      : $MODEL_ID"
echo "   quant_layers  : $QUANT_LAYERS"
echo "   quant_modules : $QUANT_MODULES (mlp kept fp)"
echo "   bits          : $BITS"
echo "   gsm8k         : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot"
echo "   results       : ./${OUTPUT_DIR}"
echo "   log           : $LOG_FILE"
echo "==============================================================="

docker compose run --rm \
    -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
    -v "$REPO_DIR/results:/workspace/nanoquant/results" \
    -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
    nanoquant \
    python single_layer_experiment.py \
        --model_id "$MODEL_ID" \
        --quant_layers "$QUANT_LAYERS" \
        --quant_modules "$QUANT_MODULES" \
        --bits "$BITS" \
        --qmodel_path "$QMODEL_PATH" \
        --gsm8k_limit "$GSM8K_LIMIT" \
        --gsm8k_fewshot "$GSM8K_FEWSHOT" \
        --skip_activations \
        --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"

echo "Done. Results: ./${OUTPUT_DIR}  |  Checkpoint: ./${QMODEL_PATH}  |  Log: $LOG_FILE"

#!/usr/bin/env bash
# Quantize a QuantX-ROTATED Qwen3-1.7B (block-Hadamard rotation only, no quant yet)
# with NanoQuant. Keep the fragility trough 16-19 in fp; 1-bit everything else
# (0-15, 20-27). MetaMathQA calibration. Eval GSM8K, 250 samples, 5-shot.
#
# Mirrors 16_run_quantize_scaled_keep16_19.sh; only the input model differs, so the
# scaled-vs-rotated comparison is apples-to-apples.
#
# NOTE: input model is the QuantX output on THIS machine (Lightning studio), a
# local directory, NOT a HF hub id. The container can't see host paths unless we
# bind-mount them, so ROTATED_MODEL_DIR is mounted read-only at the same absolute
# path inside the container and passed straight through as --model_id.
#
# Batch size is left at the "auto" default (lm-eval probes it) — running on an
# A100-80GB, no need to pin it.
set -euo pipefail

# ----------------------------------------------------------------------------
# Config — edit these
# ----------------------------------------------------------------------------
ROTATED_MODEL_DIR="/teamspace/studios/this_studio/quantx/Qwen3/qwen3-1.7b-rotated"
MODEL_TAG="qwen3-1.7b-rotated"     # for run/checkpoint/log names
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"
CALIB_DATASET="metamathqa"

# Quantize all layers EXCEPT the trough 16-19 (kept fp). Comma list only; the
# resolver doesn't accept mixed range+comma.
QUANT_LAYERS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,20,21,22,23,24,25,26,27"
PROTECTED_TAG="keep16_19_metamathqa"

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

if [ ! -d "$ROTATED_MODEL_DIR" ]; then
    echo "ERROR: rotated model dir not found: $ROTATED_MODEL_DIR" >&2
    exit 1
fi

BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
RUN_NAME="${MODEL_TAG}__${PROTECTED_TAG}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"       # inside container
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

echo "==============================================================="
echo " Quantize QuantX-rotated model (keep 16-19 fp): $RUN_NAME"
echo "   rotated model: $ROTATED_MODEL_DIR"
echo "   quantized    : layers 0-15, 20-27  (24 layers, 1-bit)"
echo "   kept fp      : layers 16-19  (the fragility trough)"
echo "   calibration  : $CALIB_DATASET"
echo "   gsm8k        : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot, batch=auto"
echo "   log          : $LOG_FILE"
echo "==============================================================="

docker compose run --rm \
    -v "$ROTATED_MODEL_DIR:$ROTATED_MODEL_DIR:ro" \
    -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
    -v "$REPO_DIR/src/nanoquant/utils/data_utils.py:/usr/local/lib/python3.12/dist-packages/nanoquant/utils/data_utils.py:ro" \
    -v "$REPO_DIR/results:/workspace/nanoquant/results" \
    -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
    nanoquant \
    python single_layer_experiment.py \
        --model_id "$ROTATED_MODEL_DIR" \
        --quant_layers "$QUANT_LAYERS" \
        --bits "$BITS" \
        --calib_dataset "$CALIB_DATASET" \
        --qmodel_path "$QMODEL_PATH" \
        --gsm8k_limit "$GSM8K_LIMIT" \
        --gsm8k_fewshot "$GSM8K_FEWSHOT" \
        --skip_activations \
        --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"

echo "Done. Results: ./${OUTPUT_DIR}  |  Log: $LOG_FILE"

#!/usr/bin/env bash
# Mixed-precision run: INT4 the fragility trough instead of keeping it bf16.
#
# Exp 8/12 pinned the trough at layers 16-19, and Exp 13 (keep16_19) kept those 4
# layers in bf16 while 1-bit quantizing the other 24. That works, but the 4 spared
# layers dominate the compressed decoder: ~14% of decoder weights carrying ~73% of
# decoder bits, because 16 bpw next to ~1 bpw swamps everything.
#
# This run sends those same 4 layers to group-wise INT4 (4.25 bpw) instead. It is a
# strict compression win over keep16_19 -- the trough is still protected relative to
# 1-bit, just at 4 bits instead of 16 -- so the accuracy floor should be close to the
# bf16-protected number while decoder bpw drops ~2.2x.
#
# Comparison set (same model, same harness, same GSM8K settings):
#   results/Qwen3-1.7B__keep16_19_metamathqa__1p0bit   <- trough at bf16 (Exp 13)
#   results/Qwen3-1.7B__all__...                       <- nothing protected
#   this run                                           <- trough at INT4
set -euo pipefail

# ----------------------------------------------------------------------------
# Config -- edit these
# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"
CALIB_DATASET="metamathqa"

# Everything is quantized; the trough goes to INT4 rather than being spared.
# NOTE: --int4_layers takes precedence over --quant_layers, and an EMPTY
# --int4_layers means none (unlike --quant_layers, where empty means all).
# NOTE: the resolver treats "a:b" as half-open, so "16:19" would be only 3 layers.
# Use an explicit comma list for the 4-layer trough.
QUANT_LAYERS="all"
INT4_LAYERS="16,17,18,19"
INT4_GROUP_SIZE="128"
INT4_METHOD="rtn"

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
INT4_TAG="$(sanitize "$INT4_LAYERS")"
# The INT4 config MUST be part of the run name. from_pretrained_quantize returns
# early when the .pt already exists, so a name that collides with a previous
# 1-bit run would silently load that checkpoint and report it as an INT4 result.
RUN_NAME="${MODEL_TAG}__int4_${INT4_TAG}_g${INT4_GROUP_SIZE}_${CALIB_DATASET}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

echo "==============================================================="
echo " INT4 trough experiment: $RUN_NAME"
echo "   model        : $MODEL_ID"
echo "   1-bit        : layers 0-15, 20-27  (24 layers, binary factorized)"
echo "   INT4         : layers $INT4_LAYERS  (group_size=$INT4_GROUP_SIZE, $INT4_METHOD)"
echo "   kept bf16    : none"
echo "   calibration  : $CALIB_DATASET"
echo "   gsm8k        : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot"
echo "   checkpoint   : ./checkpoints/${RUN_NAME}.pt"
echo "   log          : $LOG_FILE"
echo "==============================================================="

# The nanoquant package is `pip install .`-ed into the image, so the INT4 source
# changes have to be baked in. Rebuilding is deliberate rather than bind-mounting
# the changed files individually: a stale compress_model.py in the image next to a
# freshly mounted int4_linear.py fails in confusing ways. Layer caching means only
# the steps from `COPY src` onward re-run (torch is not re-downloaded).
echo "Rebuilding image so the INT4 code is present in the container..."
docker compose build nanoquant

docker compose run --rm \
    -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
    -v "$REPO_DIR/results:/workspace/nanoquant/results" \
    -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
    nanoquant \
    python single_layer_experiment.py \
        --model_id "$MODEL_ID" \
        --quant_layers "$QUANT_LAYERS" \
        --int4_layers "$INT4_LAYERS" \
        --int4_group_size "$INT4_GROUP_SIZE" \
        --int4_method "$INT4_METHOD" \
        --bits "$BITS" \
        --calib_dataset "$CALIB_DATASET" \
        --qmodel_path "$QMODEL_PATH" \
        --gsm8k_limit "$GSM8K_LIMIT" \
        --gsm8k_fewshot "$GSM8K_FEWSHOT" \
        --skip_activations \
        --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"

echo "Done. Results: ./${OUTPUT_DIR}  |  Log: $LOG_FILE"
echo
echo "Compare against the bf16-protected baseline:"
echo "  results/Qwen3-1.7B__keep16_19_metamathqa__1p0bit"
echo "Look for the 'Weight size accounting' table in the log for measured bpw."

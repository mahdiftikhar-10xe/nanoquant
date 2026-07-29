#!/usr/bin/env bash
# Quantize the MAJORITY of the model, spare only the most problematic layers.
# Exp 8/12 pin the fragility trough at layers 16–19. Every prior protect-band run
# kept the whole broad band (8–23) in fp — only 12 of 28 layers quantized (~35% of
# weights). This inverts that: 1-bit EVERYTHING except the trough 16–19, so 24 of
# 28 layers (~86% of layers) are quantized and only the 4 worst are kept in full
# precision. With MetaMathQA calibration (the Exp 10/12 lever that flattened the
# U-shape), the question is: can we compress the majority and still clear the
# Bonsai GSM8K 0.42 target?
set -euo pipefail

# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"
CALIB_DATASET="metamathqa"

# Quantize all layers EXCEPT the trough 16–19 (kept fp). Comma list; the resolver
# doesn't accept mixed range+comma.
QUANT_LAYERS="0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19,20,21,22,23,24,25,26,27"
PROTECTED_TAG="keep12_15_metamathqa"     # for the run name

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
RUN_NAME="${MODEL_TAG}__${PROTECTED_TAG}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

echo "==============================================================="
echo " Quantize-majority experiment (MetaMathQA calib): $RUN_NAME"
echo "   quantized   : layers 0–15, 20–27  (24 layers, 1-bit, ~86% of layers)"
echo "   kept fp     : layers 16–19  (the fragility trough)"
echo "   calibration : $CALIB_DATASET"
echo "   gsm8k       : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot"
echo "   log         : $LOG_FILE"
echo "==============================================================="

docker compose run --rm \
    -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
    -v "$REPO_DIR/src/nanoquant/utils/data_utils.py:/usr/local/lib/python3.12/dist-packages/nanoquant/utils/data_utils.py:ro" \
    -v "$REPO_DIR/results:/workspace/nanoquant/results" \
    -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
    nanoquant \
    python single_layer_experiment.py \
        --model_id "$MODEL_ID" \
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

#!/usr/bin/env bash
# Protect-band experiment (8–23), MetaMathQA calibration variant.
# Same lever as run_protect_band_experiment.sh: 1-bit the robust end-layers
# (0–7, 24–27), keep the fragile middle (8–23) in full precision. Only change:
# calibrate on in-domain math-reasoning data (meta-math/MetaMathQA) instead of
# wikitext2, to test whether math calibration lifts GSM8K further.
set -euo pipefail

# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"
CALIB_DATASET="metamathqa"

# Quantize ONLY the robust ends and keep the whole fragile middle (8–23) in full
# precision. Quantize layers 0–7 and 24–27 (comma list; the resolver doesn't
# accept mixed range+comma).
QUANT_LAYERS="0,1,2,3,4,5,6,7,24,25,26,27"
PROTECTED_TAG="keep8_23_metamathqa"     # for the run name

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
echo " Protect-band experiment (MetaMathQA calib): $RUN_NAME"
echo "   quantized   : layers 0–7, 24–27  (12 robust end-layers, 1-bit)"
echo "   kept fp     : layers 8–23  (the fragile middle)"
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

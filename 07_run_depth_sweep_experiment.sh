#!/usr/bin/env bash
# Depth sweep: quantize a sliding window of consecutive decoder layers (all other
# layers kept fp), 1-bit, and measure GSM8K (250, 5-shot) for each window. Maps
# WHERE in depth 1-bit quantization triggers reasoning collapse.
#
# Each window is a separate quantization run (own checkpoint / results / log),
# executed sequentially inside the CUDA docker image. Global KD tuning stays ON.
set -euo pipefail

# ----------------------------------------------------------------------------
# Config — edit these
# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"

# Sliding windows over the 28 decoder layers, half-open "a:b" (Python slice).
# Default: four contiguous quarters. Edit to taste (e.g. finer windows).
WINDOWS=("0:7" "7:14" "14:21" "21:28")

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
SWEEP_TS="$(date +%Y%m%d_%H%M%S)"
SUMMARY_LOG="$REPO_DIR/logs/depth_sweep__${MODEL_TAG}__${SWEEP_TS}.summary.log"

echo "==============================================================="
echo " Depth sweep: $MODEL_ID  |  bits=$BITS  |  windows: ${WINDOWS[*]}"
echo "   gsm8k        : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot (tune_model ON)"
echo "   summary log  : $SUMMARY_LOG"
echo "==============================================================="

for WIN in "${WINDOWS[@]}"; do
    WIN_TAG="$(sanitize "$WIN")"
    RUN_NAME="${MODEL_TAG}__layers${WIN_TAG}__${BITS_TAG}bit"
    TS="$(date +%Y%m%d_%H%M%S)"

    QMODEL_PATH="checkpoints/${RUN_NAME}.pt"       # inside container
    OUTPUT_DIR="results/${RUN_NAME}"
    LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
    mkdir -p "$REPO_DIR/results/${RUN_NAME}"

    echo ""
    echo "---------------------------------------------------------------"
    echo " Window $WIN  ->  $RUN_NAME"
    echo "   checkpoint : ./${QMODEL_PATH}"
    echo "   results    : ./${OUTPUT_DIR}"
    echo "   log        : $LOG_FILE"
    echo "---------------------------------------------------------------"

    docker compose run --rm \
        -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
        -v "$REPO_DIR/results:/workspace/nanoquant/results" \
        -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
        nanoquant \
        python single_layer_experiment.py \
            --model_id "$MODEL_ID" \
            --quant_layers "$WIN" \
            --bits "$BITS" \
            --qmodel_path "$QMODEL_PATH" \
            --gsm8k_limit "$GSM8K_LIMIT" \
            --gsm8k_fewshot "$GSM8K_FEWSHOT" \
            --skip_activations \
            --output_dir "$OUTPUT_DIR" \
        2>&1 | tee "$LOG_FILE"

    # Append this window's GSM8K to the sweep summary (best-effort).
    GSM_JSON="$REPO_DIR/results/${RUN_NAME}/gsm8k_results.json"
    if [ -f "$GSM_JSON" ]; then
        STRICT="$(grep -oE '"exact_match,strict-match": [0-9.]+' "$GSM_JSON" | head -1 | grep -oE '[0-9.]+$' || echo '?')"
        FLEX="$(grep -oE '"exact_match,flexible-extract": [0-9.]+' "$GSM_JSON" | head -1 | grep -oE '[0-9.]+$' || echo '?')"
        echo "window ${WIN}: gsm8k strict=${STRICT} flexible=${FLEX}" | tee -a "$SUMMARY_LOG"
    else
        echo "window ${WIN}: gsm8k results not found ($GSM_JSON)" | tee -a "$SUMMARY_LOG"
    fi
done

echo ""
echo "==============================================================="
echo " Depth sweep complete. Summary:"
cat "$SUMMARY_LOG"
echo "==============================================================="

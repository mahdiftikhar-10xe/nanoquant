#!/usr/bin/env bash
# DO-NEXT #3 + #4 — Bit-width sweep (whole model).
# Quantize the ENTIRE model at several bit-widths and measure GSM8K, to map the
# cost/quality curve: how far below 1-bit before total death (#4), and where task
# accuracy returns as bpw rises to 4/8-bit (#3).
#
# In NanoQuant, `bits` sets the low-rank budget (total_budget_bits = a*b*bits), so
# it's a continuous bpw knob — higher bits = higher rank = more capacity.
#
# Each bit-width is a separate run (own checkpoint / results / log), sequential.
set -euo pipefail

# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
QUANT_LAYERS="all"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"

# Bit-widths to sweep. Below-1 tests the cliff (#4); 4/8 test recovery (#3).
BITS_LIST=("0.8" "1.0" "4.0" "8.0")

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
SWEEP_TS="$(date +%Y%m%d_%H%M%S)"
SUMMARY_LOG="$REPO_DIR/logs/bpw_sweep__${MODEL_TAG}__${SWEEP_TS}.summary.log"

echo "==============================================================="
echo " Bit-width sweep: $MODEL_ID  |  quant_layers=$QUANT_LAYERS"
echo "   bits         : ${BITS_LIST[*]}"
echo "   gsm8k        : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot"
echo "   summary log  : $SUMMARY_LOG"
echo "==============================================================="

for BITS in "${BITS_LIST[@]}"; do
    BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
    RUN_NAME="${MODEL_TAG}__all__${BITS_TAG}bit"
    TS="$(date +%Y%m%d_%H%M%S)"

    QMODEL_PATH="checkpoints/${RUN_NAME}.pt"
    OUTPUT_DIR="results/${RUN_NAME}"
    LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
    mkdir -p "$REPO_DIR/results/${RUN_NAME}"

    echo ""
    echo "---------------------------------------------------------------"
    echo " bits=$BITS  ->  $RUN_NAME"
    echo "   log : $LOG_FILE"
    echo "---------------------------------------------------------------"

    docker compose run --rm \
        -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
        -v "$REPO_DIR/results:/workspace/nanoquant/results" \
        -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
        nanoquant \
        python single_layer_experiment.py \
            --model_id "$MODEL_ID" \
            --quant_layers "$QUANT_LAYERS" \
            --bits "$BITS" \
            --qmodel_path "$QMODEL_PATH" \
            --gsm8k_limit "$GSM8K_LIMIT" \
            --gsm8k_fewshot "$GSM8K_FEWSHOT" \
            --skip_activations \
            --output_dir "$OUTPUT_DIR" \
        2>&1 | tee "$LOG_FILE"

    GSM_JSON="$REPO_DIR/results/${RUN_NAME}/gsm8k_results.json"
    if [ -f "$GSM_JSON" ]; then
        STRICT="$(grep -oE '"exact_match,strict-match": [0-9.]+' "$GSM_JSON" | head -1 | grep -oE '[0-9.]+$' || echo '?')"
        FLEX="$(grep -oE '"exact_match,flexible-extract": [0-9.]+' "$GSM_JSON" | head -1 | grep -oE '[0-9.]+$' || echo '?')"
        echo "bits ${BITS}: gsm8k strict=${STRICT} flexible=${FLEX}" | tee -a "$SUMMARY_LOG"
    else
        echo "bits ${BITS}: gsm8k results not found ($GSM_JSON)" | tee -a "$SUMMARY_LOG"
    fi
done

echo ""
echo "==============================================================="
echo " Bit-width sweep complete. Summary:"
cat "$SUMMARY_LOG"
echo "==============================================================="

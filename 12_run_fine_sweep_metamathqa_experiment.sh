#!/usr/bin/env bash
# Fine depth sweep, MetaMathQA calibration variant (re-run of Exp 8).
# Exp 10 showed metamathqa calib recovers GSM8K to ~fp at the keep-8-23 scope.
# This re-runs the full 4-layer tiling of the whole net (0–27) with metamathqa
# calibration to re-map the per-window cost — i.e. find how much MORE we can
# quantize once calibration is in-domain. Compare each window directly against
# the Exp 8 (wikitext2) numbers.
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
CALIB_DATASET="metamathqa"
CALIB_TAG="metamathqa"                # keeps result dirs distinct from Exp 8

# Constant-size (4-layer) windows tiling the WHOLE network (0–27), so every layer
# is covered exactly once on one fair, equal-size axis. All run fresh.
WINDOWS=("0:4" "4:8" "8:12" "12:16" "16:20" "20:24" "24:28")

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
SWEEP_TS="$(date +%Y%m%d_%H%M%S)"
SUMMARY_LOG="$REPO_DIR/logs/fine_sweep_${CALIB_TAG}__${MODEL_TAG}__${SWEEP_TS}.summary.log"

echo "==============================================================="
echo " Fine depth sweep ($CALIB_TAG calib): $MODEL_ID  |  bits=$BITS  |  windows: ${WINDOWS[*]}"
echo "   calibration  : $CALIB_DATASET"
echo "   gsm8k        : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot (tune_model ON)"
echo "   summary log  : $SUMMARY_LOG"
echo "==============================================================="

for WIN in "${WINDOWS[@]}"; do
    WIN_TAG="$(sanitize "$WIN")"
    RUN_NAME="${MODEL_TAG}__layers${WIN_TAG}_${CALIB_TAG}__${BITS_TAG}bit"
    TS="$(date +%Y%m%d_%H%M%S)"

    QMODEL_PATH="checkpoints/${RUN_NAME}.pt"       # inside container
    OUTPUT_DIR="results/${RUN_NAME}"
    LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
    mkdir -p "$REPO_DIR/results/${RUN_NAME}"

    echo ""
    echo "---------------------------------------------------------------"
    echo " Window $WIN  ->  $RUN_NAME"
    echo "   results    : ./${OUTPUT_DIR}"
    echo "   log        : $LOG_FILE"
    echo "---------------------------------------------------------------"

    docker compose run --rm \
        -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
        -v "$REPO_DIR/src/nanoquant/utils/data_utils.py:/usr/local/lib/python3.12/dist-packages/nanoquant/utils/data_utils.py:ro" \
        -v "$REPO_DIR/results:/workspace/nanoquant/results" \
        -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
        nanoquant \
        python single_layer_experiment.py \
            --model_id "$MODEL_ID" \
            --quant_layers "$WIN" \
            --bits "$BITS" \
            --calib_dataset "$CALIB_DATASET" \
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
        echo "window ${WIN}: gsm8k strict=${STRICT} flexible=${FLEX}" | tee -a "$SUMMARY_LOG"
    else
        echo "window ${WIN}: gsm8k results not found ($GSM_JSON)" | tee -a "$SUMMARY_LOG"
    fi
done

echo ""
echo "==============================================================="
echo " Fine sweep ($CALIB_TAG) complete. Summary:"
cat "$SUMMARY_LOG"
echo "==============================================================="

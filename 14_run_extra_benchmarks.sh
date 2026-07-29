#!/usr/bin/env bash
# Eval-only: score an EXISTING quantized checkpoint on extra benchmarks
# (HumanEval + MATH-500), 250 samples each. Does not re-quantize — it loads the
# .pt produced by a quantize run (e.g. 13_run_quantize_majority_experiment.sh).
# The checkpoint carries its own compressed structure, so the quant scope does NOT
# need to be restated here — only PROTECTED_TAG, to locate the right .pt.
set -euo pipefail

# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
TASKS="humaneval,math500"
LIMIT="250"
BATCH_SIZE="8"            # fixed batch size (was "auto"); lower if OOM

# Selects which checkpoint to evaluate (must match the quantize run's tag).
PROTECTED_TAG="keep16_19_metamathqa"   # NOTE: script 13's tag; edit if you renamed it

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
RUN_NAME="${MODEL_TAG}__${PROTECTED_TAG}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"           # path INSIDE the container
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__extra_bench__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

if [ ! -f "$REPO_DIR/${QMODEL_PATH}" ]; then
    echo "ERROR: checkpoint $REPO_DIR/${QMODEL_PATH} not found."
    echo "Run the quantize script first, or fix QUANT_LAYERS/PROTECTED_TAG to match an existing .pt."
    exit 1
fi

echo "==============================================================="
echo " Extra-benchmark eval: $RUN_NAME"
echo "   checkpoint : ./${QMODEL_PATH}"
echo "   tasks      : $TASKS  (limit $LIMIT each)"
echo "   log        : $LOG_FILE"
echo "==============================================================="

# HF_ALLOW_CODE_EVAL=1 is required for HumanEval (executes generated code).
docker compose run --rm \
    -e HF_ALLOW_CODE_EVAL=1 \
    -v "$REPO_DIR/eval_benchmarks.py:/workspace/nanoquant/eval_benchmarks.py:ro" \
    -v "$REPO_DIR/src/nanoquant/utils/data_utils.py:/usr/local/lib/python3.12/dist-packages/nanoquant/utils/data_utils.py:ro" \
    -v "$REPO_DIR/results:/workspace/nanoquant/results" \
    -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
    nanoquant \
    python eval_benchmarks.py \
        --model_id "$MODEL_ID" \
        --bits "$BITS" \
        --qmodel_path "$QMODEL_PATH" \
        --tasks "$TASKS" \
        --limit "$LIMIT" \
        --batch_size "$BATCH_SIZE" \
        --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"

echo "Done. Results: ./${OUTPUT_DIR}/extra_benchmarks_results.json  |  Log: $LOG_FILE"

#!/usr/bin/env bash
# Eval-only: score a quantized checkpoint on HumanEval (pass@1). Loads an existing .pt
# and does NOT re-quantize. Sibling of 15_run_minerva_math_eval.sh.
#
# Reference numbers (Qwen3-1.7B, this harness, limit 250 => all 164 problems):
#   fp16 baseline                      0.378   <- retention denominator
#   Bonsai (competitor, same budget)   0.323   <- the number to beat = 85% retention
#   NanoQuant 24/28 1-bit, wikitext2   0.000
#   NanoQuant 24/28 1-bit, metamathqa  0.000
#
# Both NanoQuant runs scoring exactly 0.000 across 164 problems is collapse, not weak
# coding: even a poor 1.7B solves the trivial ones. LOG_SAMPLES=1 (the default here) dumps
# the generations so the failure is readable — prose/looping output means the code
# capability is gone, while near-correct bodies with broken indentation or a missed stop
# token mean it is a formatting failure, and those need different fixes.
#
# Usage:
#   ./19_run_humaneval_eval.sh                              # ship config, quantized only
#   ./19_run_humaneval_eval.sh int4_16_17_18_19_g128_magicoder
#   SKIP_FP=0 ./19_run_humaneval_eval.sh                    # also re-measure the fp16 baseline
#   FP_ONLY=1 ./19_run_humaneval_eval.sh                    # baseline only (no .pt needed)
#   TASKS=humaneval,mbpp ./19_run_humaneval_eval.sh         # add MBPP (also code-exec)
#   LOG_SAMPLES=0 ./19_run_humaneval_eval.sh                # scores only, no generation dump
set -euo pipefail

# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
TASKS="${TASKS:-humaneval}"   # HumanEval is 164 problems; LIMIT below is a cap, not a target
LIMIT="${LIMIT:-250}"
BATCH_SIZE="${BATCH_SIZE:-8}" # lower if OOM
LOG_SAMPLES="${LOG_SAMPLES:-1}"

# Which checkpoint to evaluate (must match the quantize run's tag). Default is the ship
# config from Exp 13. Code-calibrated checkpoints from 20_run_quantize_code_calib.sh use
# tags like `int4_16_17_18_19_g128_magicoder`.
PROTECTED_TAG="${1:-${PROTECTED_TAG:-keep16_19_metamathqa}}"

# The fp16 baseline is already measured (0.378), so it does NOT re-run by default here —
# unlike script 15, where the denominator did not exist yet.
SKIP_FP="${SKIP_FP:-1}"
FP_ONLY="${FP_ONLY:-0}"

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
RUN_NAME="${MODEL_TAG}__${PROTECTED_TAG}__${BITS_TAG}bit"
TASKS_TAG="$(sanitize "$TASKS")"
TS="$(date +%Y%m%d_%H%M%S)"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"           # path INSIDE the container
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TASKS_TAG}__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

FP_RUN_NAME="${MODEL_TAG}__fp_baseline"
FP_OUTPUT_DIR="results/${FP_RUN_NAME}"
FP_LOG_FILE="$REPO_DIR/logs/${FP_RUN_NAME}__${TASKS_TAG}__${TS}.log"
mkdir -p "$REPO_DIR/results/${FP_RUN_NAME}"

if [ "$FP_ONLY" != "1" ] && [ ! -f "$REPO_DIR/${QMODEL_PATH}" ]; then
    echo "ERROR: checkpoint $REPO_DIR/${QMODEL_PATH} not found." >&2
    echo "Run the quantize script first, or pass a PROTECTED_TAG matching an existing .pt." >&2
    echo "" >&2
    echo "Checkpoints present in $REPO_DIR/checkpoints:" >&2
    if compgen -G "$REPO_DIR/checkpoints/*.pt" > /dev/null; then
        for f in "$REPO_DIR"/checkpoints/*.pt; do
            echo "  $(basename "$f")" >&2
        done
    else
        echo "  (none — quantize runs write the .pt here; on the Lightning studio," >&2
        echo "   not on a laptop that only holds results/ and logs/)" >&2
    fi
    exit 1
fi

EXTRA_FLAGS=()
[ "$LOG_SAMPLES" = "1" ] && EXTRA_FLAGS+=(--log_samples --print_samples 8)

# HF_ALLOW_CODE_EVAL=1 plus --confirm_run_unsafe_code (set inside eval_benchmarks.py) let
# the harness execute the model's generated code against the HumanEval unit tests. That
# execution happens inside this container, which is the isolation boundary for it.
#
# $1 = output_dir, $2 = log file, rest = extra eval_benchmarks.py flags.
run_eval() {
    local out_dir="$1"; shift
    local log_file="$1"; shift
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
            --tasks "$TASKS" \
            --limit "$LIMIT" \
            --batch_size "$BATCH_SIZE" \
            --output_dir "$out_dir" \
            "$@" \
        2>&1 | tee "$log_file"
}

if [ "$FP_ONLY" != "1" ]; then
    echo "==============================================================="
    echo " HumanEval eval (quantized): $RUN_NAME"
    echo "   checkpoint : ./${QMODEL_PATH}"
    echo "   tag        : $PROTECTED_TAG"
    echo "   tasks      : $TASKS  (limit $LIMIT)"
    echo "   samples    : $([ "$LOG_SAMPLES" = 1 ] && echo "logged to results/" || echo "not logged")"
    echo "   log        : $LOG_FILE"
    echo "==============================================================="
    run_eval "$OUTPUT_DIR" "$LOG_FILE" --qmodel_path "$QMODEL_PATH" ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
    echo "Done (quantized). Results: ./${OUTPUT_DIR}/extra_benchmarks_${TASKS_TAG}_results.json"
fi

if [ "$SKIP_FP" != "1" ]; then
    echo "==============================================================="
    echo " HumanEval eval (fp16 baseline): $FP_RUN_NAME"
    echo "   model      : $MODEL_ID  (unquantized, straight from the Hub)"
    echo "   expect     : pass@1 ~0.378 at limit 250 — re-measure only to re-verify"
    echo "   log        : $FP_LOG_FILE"
    echo "==============================================================="
    run_eval "$FP_OUTPUT_DIR" "$FP_LOG_FILE" --fp_baseline ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
    echo "Done (fp16). Results: ./${FP_OUTPUT_DIR}/fp_baseline_${TASKS_TAG}_results.json"
fi

echo
echo "Read pass@1 against: fp16 0.378 · Bonsai 0.323 · metamathqa-calibrated NanoQuant 0.000."
[ "$LOG_SAMPLES" = "1" ] && echo "If pass@1 is still ~0, read the *_samples.jsonl before running another config."

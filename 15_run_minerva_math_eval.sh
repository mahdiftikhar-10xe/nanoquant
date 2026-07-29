#!/usr/bin/env bash
# Eval-only: score a quantized checkpoint on Minerva MATH. Loads an existing .pt
# (does NOT re-quantize) and runs the lm-eval `minerva_math` group.
# Sibling of 14_run_extra_benchmarks.sh.
#
# NOTE: minerva_math is a GROUP of MATH subtasks; LIMIT applies PER subtask.
#
# Runs the quantized checkpoint AND the fp16 baseline by default — the baseline is
# the denominator that turns a raw Minerva score into a retention figure.
#
# Usage:
#   ./15_run_minerva_math_eval.sh                          # ship config + fp baseline
#   SKIP_FP=1 ./15_run_minerva_math_eval.sh                # quantized only
#   FP_ONLY=1 ./15_run_minerva_math_eval.sh                # fp baseline only (no .pt needed)
#   ./15_run_minerva_math_eval.sh layers0_4_metamathqa      # light-compression config
#   PROTECTED_TAG=... ./15_run_minerva_math_eval.sh         # same, via env
set -euo pipefail

# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
TASKS="minerva_math"     # lm-eval group of MATH subtasks (sympy-checked, ~4-shot)
LIMIT="250"              # per subtask
BATCH_SIZE="8"           # lower if OOM

# Which checkpoint to evaluate (must match the quantize run's tag). Default is the
# ship config: only layers 16-19 kept at fp16, everything else 1-bit. Best GSM8K
# strict at max compression, and the best of the three keep16_19 variants:
#
#   keep16_19_metamathqa   Exp 13 · 24/28 layers 1-bit · GSM8K 0.472  <- default
#   keep12_15_metamathqa   Exp 18 · 24/28 layers 1-bit · GSM8K 0.452
#   layers0_4_metamathqa   Exp 12 ·  4/28 layers 1-bit · GSM8K 0.720  (barely
#                                                       compressed — not the ship config)
#
# The scaled (0.372) and rotated (0.328) keep16_19 variants scored worse on GSM8K
# strict; they live under a different MODEL_ID, so eval them via that run's script.
#
# Override with argv[1] or the PROTECTED_TAG env var.
PROTECTED_TAG="${1:-${PROTECTED_TAG:-keep16_19_metamathqa}}"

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
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__minerva_math__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

# The fp16 baseline is the reference every quantized Minerva number is read
# against, so it runs by default alongside the checkpoint. Toggles:
#   SKIP_FP=1   quantized only (baseline already scored)
#   FP_ONLY=1   baseline only  (no checkpoint needed)
SKIP_FP="${SKIP_FP:-0}"
FP_ONLY="${FP_ONLY:-0}"

FP_RUN_NAME="${MODEL_TAG}__fp_baseline"
FP_OUTPUT_DIR="results/${FP_RUN_NAME}"
FP_LOG_FILE="$REPO_DIR/logs/${FP_RUN_NAME}__minerva_math__${TS}.log"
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

# minerva_math builds its prompt templates through sympy/math_verify at task-load
# time and hard-errors without them ("`sympy`, `math_verify` and
# `antlr4-python3-runtime==4.11` are required"). They are baked into the image now,
# but install-if-missing here so an older image still runs without a rebuild. Once
# the image is rebuilt this is a fast no-op.
#
# $1 = output_dir, $2 = log file, rest = extra eval_benchmarks.py flags.
run_eval() {
    local out_dir="$1"; shift
    local log_file="$1"; shift
    docker compose run --rm \
        -v "$REPO_DIR/eval_benchmarks.py:/workspace/nanoquant/eval_benchmarks.py:ro" \
        -v "$REPO_DIR/src/nanoquant/utils/data_utils.py:/usr/local/lib/python3.12/dist-packages/nanoquant/utils/data_utils.py:ro" \
        -v "$REPO_DIR/results:/workspace/nanoquant/results" \
        -v "$REPO_DIR/checkpoints:/workspace/nanoquant/checkpoints" \
        nanoquant \
        bash -c '
            python -c "import sympy, math_verify, antlr4" 2>/dev/null \
                || python -m pip install --quiet sympy math_verify "antlr4-python3-runtime==4.11"
            model_id="$1"; bits="$2"; tasks="$3"; limit="$4"; bs="$5"; out="$6"; shift 6
            exec python eval_benchmarks.py \
                --model_id "$model_id" \
                --bits "$bits" \
                --tasks "$tasks" \
                --limit "$limit" \
                --batch_size "$bs" \
                --output_dir "$out" \
                "$@"
        ' _ "$MODEL_ID" "$BITS" "$TASKS" "$LIMIT" "$BATCH_SIZE" "$out_dir" "$@" \
        2>&1 | tee "$log_file"
}

if [ "$FP_ONLY" != "1" ]; then
    echo "==============================================================="
    echo " Minerva MATH eval (quantized): $RUN_NAME"
    echo "   checkpoint : ./${QMODEL_PATH}"
    echo "   tag        : $PROTECTED_TAG"
    echo "   tasks      : $TASKS  (limit $LIMIT per subtask)"
    echo "   log        : $LOG_FILE"
    echo "==============================================================="
    run_eval "$OUTPUT_DIR" "$LOG_FILE" --qmodel_path "$QMODEL_PATH"
    echo "Done (quantized). Results: ./${OUTPUT_DIR}/extra_benchmarks_${TASKS}_results.json"
fi

if [ "$SKIP_FP" != "1" ]; then
    echo "==============================================================="
    echo " Minerva MATH eval (fp16 baseline): $FP_RUN_NAME"
    echo "   model      : $MODEL_ID  (unquantized, straight from the Hub)"
    echo "   tasks      : $TASKS  (limit $LIMIT per subtask)"
    echo "   log        : $FP_LOG_FILE"
    echo "==============================================================="
    run_eval "$FP_OUTPUT_DIR" "$FP_LOG_FILE" --fp_baseline
    echo "Done (fp16). Results: ./${FP_OUTPUT_DIR}/fp_baseline_${TASKS}_results.json"
fi

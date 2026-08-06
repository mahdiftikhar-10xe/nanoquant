#!/usr/bin/env bash
# Code-calibrated mixed-precision run, aimed at HumanEval instead of GSM8K.
#
# Why: the calibration domain is the largest single lever measured in this study
# (wikitext2 -> metamathqa moved GSM8K 0.272 -> 0.680 at fixed scope, Exp 10). Every run so
# far calibrated on generic text or math QA, and both give HumanEval pass@1 exactly 0.000.
# This script swaps only --calib_dataset to a code corpus, keeping the Exp 18 INT4-trough
# scope, so the comparison against `int4_16_17_18_19_g128_metamathqa` is single-variable.
#
# Targets (Qwen3-1.7B, limit 250 => all 164 HumanEval problems):
#   fp16 0.378 · Bonsai 0.323 (= 85% retention) · current NanoQuant 0.000
#
# Note on expectations: 85% retention is above anything this quantizer has shown — 67% on
# GSM8K (its own calibration domain) and 33% on Minerva MATH. HumanEval is long structured
# generation, i.e. the Minerva regime rather than the GSM8K one, so calibration alone is
# unlikely to clear Bonsai. Spend bits too: raise INT4_LAYERS (below) to trade bpw for
# pass@1 and find where the curve crosses 0.323.
#
# Calibration options (see CALIB_CODE_DATASETS in src/nanoquant/utils/data_utils.py):
#   magicoder        75k spec->solution rows, prose stripped to fenced code   <- default
#   mbpp             tightest HumanEval analog, but only ~470 rows (windows overlap)
#   evol_codealpaca  second instruct-style code set; replication, not new capability
#   python_code      raw Python source, no instructions — completion-style control
#   magicoder,metamathqa   50/50 mix — hold GSM8K while buying HumanEval
#
# Usage:
#   ./20_run_quantize_code_calib.sh                                  # magicoder, INT4 trough
#   CALIB_DATASET=magicoder,metamathqa ./20_run_quantize_code_calib.sh
#   CALIB_DATASET=python_code ./20_run_quantize_code_calib.sh
#   INT4_LAYERS="12,13,14,15,16,17,18,19" ./20_run_quantize_code_calib.sh   # spend more bits
#
# Then score it:  ./19_run_humaneval_eval.sh "<the tag printed at the end of this run>"
set -euo pipefail

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"

# The only variable that changes vs the metamathqa INT4-trough run.
CALIB_DATASET="${CALIB_DATASET:-magicoder}"

# Same scope as 18_run_quantize_int4_trough.sh: everything quantized, the fragility trough
# at group-wise INT4 rather than spared at bf16.
# NOTE: --int4_layers takes precedence over --quant_layers, and an EMPTY --int4_layers
# means none (unlike --quant_layers, where empty means all).
# NOTE: the resolver treats "a:b" as half-open, so "16:19" would be only 3 layers. Use an
# explicit comma list.
QUANT_LAYERS="all"
INT4_LAYERS="${INT4_LAYERS:-16,17,18,19}"
INT4_GROUP_SIZE="${INT4_GROUP_SIZE:-128}"
INT4_METHOD="${INT4_METHOD:-rtn}"

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
INT4_TAG="$(sanitize "$INT4_LAYERS")"
CALIB_TAG="$(sanitize "$CALIB_DATASET")"
# The calibration set AND the INT4 config must both be in the run name:
# from_pretrained_quantize returns early when the .pt already exists, so a name that
# collides with a previous run would silently load that checkpoint and report its
# activations as this configuration's result.
RUN_NAME="${MODEL_TAG}__int4_${INT4_TAG}_g${INT4_GROUP_SIZE}_${CALIB_TAG}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

echo "==============================================================="
echo " Code-calibrated INT4-trough run: $RUN_NAME"
echo "   model        : $MODEL_ID"
echo "   calibration  : $CALIB_DATASET   <-- the variable under test"
echo "   INT4         : layers $INT4_LAYERS  (group_size=$INT4_GROUP_SIZE, $INT4_METHOD)"
echo "   1-bit        : all remaining layers (binary factorized)"
echo "   kept bf16    : none"
echo "   gsm8k        : $GSM8K_LIMIT samples, $GSM8K_FEWSHOT-shot (in-run; watch for the"
echo "                  code-for-math trade a pure code calib set may cause)"
echo "   checkpoint   : ./checkpoints/${RUN_NAME}.pt"
echo "   log          : $LOG_FILE"
echo "==============================================================="

# The nanoquant package is `pip install .`-ed into the image, so the new code-calibration
# registry in data_utils.py has to be present inside the container. Rebuild (layer caching
# means only the steps from `COPY src` onward re-run) AND bind-mount the file, so a stale
# image cannot silently fall back to the old registry and fail the calib-name assert.
echo "Rebuilding image so the code-calibration datasets are present in the container..."
docker compose build nanoquant

docker compose run --rm \
    -v "$REPO_DIR/single_layer_experiment.py:/workspace/nanoquant/single_layer_experiment.py:ro" \
    -v "$REPO_DIR/src/nanoquant/utils/data_utils.py:/usr/local/lib/python3.12/dist-packages/nanoquant/utils/data_utils.py:ro" \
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
echo "Next — score HumanEval on this checkpoint:"
echo "  ./19_run_humaneval_eval.sh int4_${INT4_TAG}_g${INT4_GROUP_SIZE}_${CALIB_TAG}"
echo
echo "Compare against (same scope, math calibration):"
echo "  results/Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit   GSM8K 0.448, HumanEval 0.000"
echo "Look for the 'Weight size accounting' table in the log for measured bpw."

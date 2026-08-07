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
#   magicoder_code   Magicoder solutions only, no spec text at all             <- default
#   magicoder        same rows with the spec as comments (multi-line comment bug now fixed)
#   mbpp             tightest HumanEval analog, but only ~470 rows (windows overlap)
#   evol_codealpaca  second instruct-style code set; replication, not new capability
#   python_code      raw Python source, no instructions — completion-style control
#   magicoder_code,metamathqa   50/50 mix — hold GSM8K while buying HumanEval
#
# Why the default is `magicoder_code`: the first run used `magicoder`, whose template
# commented only the first line of a multi-line spec. Instruction prose and fenced skeletons
# containing `# Your code here` leaked into the windows, and the model learned to imitate
# them — HumanEval 0.043 where 164/164 completions restated the signature and 142 emitted a
# stub body. Solutions-only windows give it nothing but working Python to continue.
#
# Usage:
#   ./20_run_quantize_code_calib.sh                                  # magicoder_code, bf16 anchor
#   CALIB_DATASET=magicoder_code,metamathqa ./20_run_quantize_code_calib.sh
#   ANCHOR=int4 ./20_run_quantize_code_calib.sh                       # anchor at INT4 instead
#   ANCHOR_LAYERS="12,13,14,15,16,17,18,19" ./20_run_quantize_code_calib.sh  # wider anchor
#
# HumanEval is scored automatically at the end by chaining 19_run_humaneval_eval.sh
# (SKIP_HUMANEVAL=1 to stop after the checkpoint is written). The in-run GSM8K eval still
# happens too — it is the trade-off measurement, not the target.
set -euo pipefail

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
MODEL_ID="Qwen/Qwen3-1.7B"
BITS="1.0"
GSM8K_LIMIT="250"
GSM8K_FEWSHOT="5"

# The variable under test.
CALIB_DATASET="${CALIB_DATASET:-magicoder_code}"

# Anchor width. `fp16` keeps ANCHOR_LAYERS at bf16 (the Exp 13 recipe); `int4` quantizes
# everything and sends those blocks to group-wise INT4 instead (the Exp 19/20 recipe).
#
# Default is fp16 while calibration is the thing being measured. The INT4 anchor costs
# accuracy on top of whatever the calibration set does — Exp 19 read GSM8K 0.448 against
# Exp 13's 0.472 — and stacking both changes at once makes a bad HumanEval number
# unattributable. Switch to int4 once a calibration set is chosen, to buy the bpw back.
ANCHOR="${ANCHOR:-fp16}"
ANCHOR_LAYERS="${ANCHOR_LAYERS:-16,17,18,19}"
INT4_GROUP_SIZE="${INT4_GROUP_SIZE:-128}"
INT4_METHOD="${INT4_METHOD:-rtn}"

# Block count for --quant_layers list construction. Qwen3-1.7B has 28 decoder blocks.
N_LAYERS="${N_LAYERS:-28}"

# NOTE: --int4_layers takes precedence over --quant_layers, and an EMPTY --int4_layers
# means none (unlike --quant_layers, where empty means all).
# NOTE: the resolver treats "a:b" as half-open, so "16:19" would be only 3 blocks. Both
# branches below pass explicit comma lists to avoid that.
case "$ANCHOR" in
    fp16)
        # Quantize every block EXCEPT the anchors; the anchors are simply left untouched.
        anchor_csv=",${ANCHOR_LAYERS},"
        QUANT_LAYERS=""
        for ((i = 0; i < N_LAYERS; i++)); do
            case "$anchor_csv" in *",$i,"*) continue ;; esac
            QUANT_LAYERS="${QUANT_LAYERS:+$QUANT_LAYERS,}$i"
        done
        INT4_LAYERS=""
        SCOPE_DESC="1-bit everywhere except $ANCHOR_LAYERS, which stay bf16"
        ;;
    int4)
        QUANT_LAYERS="all"
        INT4_LAYERS="$ANCHOR_LAYERS"
        SCOPE_DESC="1-bit everywhere, $ANCHOR_LAYERS at INT4 g${INT4_GROUP_SIZE} ($INT4_METHOD)"
        ;;
    *)
        echo "ERROR: ANCHOR must be 'fp16' or 'int4', got '$ANCHOR'." >&2
        exit 1
        ;;
esac

# ----------------------------------------------------------------------------
sanitize() { echo "$1" | tr '/:, ' '____'; }
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$REPO_DIR/checkpoints" "$REPO_DIR/logs"

MODEL_TAG="$(sanitize "$(basename "$MODEL_ID")")"
BITS_TAG="$(echo "$BITS" | tr '.' 'p')"
ANCHOR_TAG="$(sanitize "$ANCHOR_LAYERS")"
CALIB_TAG="$(sanitize "$CALIB_DATASET")"
# The calibration set AND the anchor config must both be in the run name:
# from_pretrained_quantize returns early when the .pt already exists, so a name that
# collides with a previous run would silently load that checkpoint and report its
# activations as this configuration's result.
#
# The fp16-anchor form matches the existing Exp 13/18 naming (`keep16_19_metamathqa`), so a
# code-calibrated run sits directly alongside its math-calibrated twin.
if [ "$ANCHOR" = "fp16" ]; then
    RUN_TAG="keep${ANCHOR_TAG}_${CALIB_TAG}"
else
    RUN_TAG="int4_${ANCHOR_TAG}_g${INT4_GROUP_SIZE}_${CALIB_TAG}"
fi
RUN_NAME="${MODEL_TAG}__${RUN_TAG}__${BITS_TAG}bit"
TS="$(date +%Y%m%d_%H%M%S)"

QMODEL_PATH="checkpoints/${RUN_NAME}.pt"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="$REPO_DIR/logs/${RUN_NAME}__${TS}.log"
mkdir -p "$REPO_DIR/results/${RUN_NAME}"

echo "==============================================================="
echo " Code-calibrated run: $RUN_NAME"
echo "   model        : $MODEL_ID"
echo "   calibration  : $CALIB_DATASET   <-- the variable under test"
echo "   anchor       : $ANCHOR on blocks $ANCHOR_LAYERS"
echo "   scope        : $SCOPE_DESC"
echo "   quant_layers : $QUANT_LAYERS"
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

echo "Done quantizing. Results: ./${OUTPUT_DIR}  |  Log: $LOG_FILE"

# HumanEval is the point of this run, so it is scored here rather than left to a follow-up
# command. It cannot go through single_layer_experiment.py: that path only knows GSM8K, and
# HumanEval needs generated code executed against unit tests (HF_ALLOW_CODE_EVAL=1 plus
# --confirm_run_unsafe_code), which only eval_benchmarks.py sets up. Hence the second stage.
# SKIP_HUMANEVAL=1 stops after quantizing.
if [ "${SKIP_HUMANEVAL:-0}" != "1" ]; then
    echo
    echo "==============================================================="
    echo " Chaining HumanEval eval on the checkpoint just written"
    echo "==============================================================="
    "$REPO_DIR/19_run_humaneval_eval.sh" "$RUN_TAG"
else
    echo
    echo "SKIP_HUMANEVAL=1 — score it later with:"
    echo "  ./19_run_humaneval_eval.sh $RUN_TAG"
fi

echo
echo "Compare against (same scope, math calibration):"
echo "  results/Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit   GSM8K 0.448, HumanEval 0.000"
echo "  results/Qwen3-1.7B__int4_16_17_18_19_g128_magicoder__1p0bit    GSM8K 0.008, HumanEval 0.043, PPL 504"
echo "Look for the 'Weight size accounting' table in the log for measured bpw."

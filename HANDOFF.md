# Handoff — NanoQuant mixed-precision study (`mahd` branch)

Everything on the `mahd` branch that is not on `main` is mine. This file explains what the
code does and how to run it; **[`REPORT.md`](REPORT.md) is the research record** and is the
document to read first if you want the findings rather than the plumbing.

- **Upstream** (`main`): Samsung's NanoQuant — sub-1-bit PTQ via binary low-rank
  factorization + ADMM + distillation. See [`README.md`](README.md).
- **My fork** (`mahd`): 11 commits, 48 files. Adds partial/mixed-precision quantization, a
  second (INT4) quantizer, math and code calibration corpora, a Docker/GPU setup, eval
  harnesses, and 19 logged experiments on Qwen3-1.7B.

```bash
# See every change I made
git diff main...mahd --stat
git log --oneline main..mahd
```

---

## 1. TL;DR — what was learned and what ships

- **Goal:** compress Qwen3-1.7B as far as possible while keeping GSM8K ≥ 0.42 (what Bonsai
  reports at comparable compression).
- **Two checkpoints clear the bar:**

| Config | GSM8K strict | Decoder bpw | Whole model | Use |
| --- | ---: | ---: | ---: | --- |
| fp16 baseline | 0.700 | 16.00 | 3 281.7 MiB | reference |
| Exp 13 — 24/28 blocks 1-bit, blocks 16–19 **bf16** | 0.472 ±0.032 | 3.13 | 1 119.7 MiB | best accuracy |
| Exp 19 — 24/28 blocks 1-bit, blocks 16–19 **INT4** | 0.448 ±0.032 | **1.45** | **837.7 MiB** | best compression |

- **Headline result:** no layer needs full precision, but four of them need *more than one
  bit*. Swapping the four bf16 "anchor" blocks for group-wise INT4 costs 0.024 GSM8K
  (within ±0.032 stderr) and halves decoder storage. That INT4 path is the main code
  contribution.
- **Headline caveat:** GSM8K flatters these checkpoints because MetaMathQA — the calibration
  set — is GSM8K-shaped. Retention against fp16 is **67% on GSM8K, 33% on Minerva MATH, 0%
  on HumanEval**. Do not present any of this as a general-purpose compressed model.
- **Open work in progress:** code-domain calibration to fix the HumanEval zero. Scripts and
  data loaders are committed; the run has not been done. See `REPORT.md` → *Next*.

---

## 2. Where things live

| Path | What it is |
| --- | --- |
| `REPORT.md` | **The research record.** 19 experiments, findings, full run log, next steps. |
| `NN_run_*.sh` | One runner per experiment. Self-documenting headers with rationale + usage. |
| `single_layer_experiment.py` | **The main quantize driver** most scripts call (see §5). |
| `eval_benchmarks.py` | Eval-only harness — loads an existing `.pt`, scores it, no re-quantize. |
| `generation_drift_experiment.py` | Float-vs-quant token-by-token divergence probe (Exp 4). |
| `verify_int4.py`, `verify_int4_roundtrip.py` | CPU-only INT4 correctness tests. No GPU, no downloads. |
| `gen_charts.py` | Regenerates every chart in `REPORT.md` from raw result JSONs. |
| `src/nanoquant/` | Library changes (§4). |
| `results/<run_name>/` | `experiment_results.json` (config + sizes + PPL) and `*_results.json` per eval. |
| `logs/` | Full stdout of every run, 74 files. Per-block PPL traces are only here. |
| `report_charts/` | Generated PNGs, 01–14. |
| `archive/` | Superseded reports. Ignore unless tracing history. |
| `Dockerfile`, `docker-compose.yml` | CUDA 12.4 image (§3). |

**`checkpoints/` is empty in this checkout.** All `.pt` files live on the Lightning studio.
Eval-only scripts must run there; they print what *is* present when the requested file is
missing.

---

## 3. Environment

Runs happened in a CUDA container on a Lightning AI studio, not locally.

```bash
# Build (quantize-only image; kernels are not needed for this work)
docker compose build

# Interactive GPU shell
docker compose run --rm nanoquant

# Sync local edits up to the studio (also a Zed task, "rsync -> light")
rsync -avzh . light:/teamspace/studios/this_studio/nanoquant \
    --exclude-from=".rsyncignore" --progress
```

Notes that will cost you an hour if missed:

- **`src/nanoquant/` edits need `docker compose build`** before the next run — the package is
  installed non-editable in the image. Scripts 10, 12, 18 and 20 work around this by
  bind-mounting the single edited file read-only over the installed path. Copy that pattern
  for a quick iteration, rebuild for anything real.
- **Do not bind-mount the whole repo** into the container. It shadows the compiled CUDA
  kernels baked into the image. `docker-compose.yml` mounts only the HF cache and
  `./checkpoints`.
- **`BUILD_KERNELS=0` is the default.** The quantize and eval paths are pure PyTorch;
  kernels are only for `--use_quant_kernels` and kernel benchmarking. Set
  `BUILD_KERNELS=1` if you need them.
- **lm-eval's `math` extra is baked into the Dockerfile** (`sympy`, `math_verify`,
  `antlr4-python3-runtime==4.11`). `minerva_math` builds its prompt templates through sympy
  at *task-load* time and hard-errors without them. Script 15 also installs them if missing,
  so an un-rebuilt image still runs.
- `HF_TOKEN` in the environment or a `.env` file for gated models.

---

## 4. Library changes (`src/nanoquant/`)

### 4a. Partial quantization — quantize a subset of blocks

Upstream quantizes every decoder block. Two new selectors:

- **`--quant_layers`** — which decoder blocks get 1-bit binary factorization. Everything
  unselected stays bf16. Accepts `all` (default), `middle_half`, an `a:b` range, or a
  comma-separated index list. Resolved by `utils.resolve_layers_to_quantize()`.
- **`--quant_modules`** — which sub-layers *inside* a selected block get factorized:
  `all` (default), `attn` (self_attn.\* only), `mlp` (mlp.\* only). Used for Exp 6.

Unselected blocks still run their forward pass during compression, so downstream blocks
calibrate against correct activations. `compress_block_recon` in `core/compress_model.py`
carries the branch.

> **`--quant_modules` is not a `nanoquant.main` flag.** The config field and the core logic
> honor it, and `single_layer_experiment.py` / `eval_benchmarks.py` both expose it, but
> `python -m nanoquant.main` does not. Add it there if you need it.

### 4b. Group-wise INT4 — a second quantizer (`modules/int4_linear.py`, new)

The reason this exists: **`--bits` is a rank budget, not a bit width.** Rank is clamped to
`min(in_features, out_features)`, so the binary path tops out near 1 bpw and *cannot express
4 bpw at all.* A separate quantizer was the only way to put a bit-width floor under a block.

- **Flags:** `--int4_layers` (block spec), `--int4_group_size` (default 128),
  `--int4_method` (only `rtn` implemented).
- **Storage per linear layer**, at group size 128:

  | Tensor | Layout | bpw |
  | --- | --- | ---: |
  | `qweight` | nibble-packed uint8, 2 values/byte | 4.000 |
  | `scales` | bf16, one per (row, group) | 0.125 |
  | `qzeros` | bf16, one per (row, group) | 0.125 |
  | | | **4.250** |

- **Dequant convention is fixed** as `w = (q - z) * s` with `q ∈ [0, 15]`.
  `quantize_int4_rtn` and `NanoQuantInt4Linear._dequant` are the only two places that encode
  it and they must agree.
- **`qweight` stays packed in RAM.** That makes INT4's 4.25 bpw real at runtime — unlike the
  binary path, whose factors unpack to bf16 ±1 at load time (§6).
- Distillation tunes INT4 `scales`/`qzeros` alongside the binary layers' scales.
- `int4_linear.py` imports only torch, deliberately: it gets imported from *inside functions*
  in `load_utils` to avoid the `modules/__init__ → hub → core.compress_model → utils.load_utils`
  cycle.

### 4c. Calibration corpora (`utils/data_utils.py`)

Upstream supported `wikitext2` and `c4`. Calibration domain turned out to be the largest
single lever in the study — the same config scored 0.272 on wikitext2 and 0.680 on
MetaMathQA. **Mechanism:** ADMM and both tuning stages minimize reconstruction error *on the
activations they are shown*, so calibrating on prose and then asking for arithmetic
reconstructs the wrong subspace.

Three loader shapes, because document length differs by corpus:

| Registry | Datasets | How windows are built |
| --- | --- | --- |
| `CALIB_DATASETS` | `wikitext2`, `c4`, `openwebmath`, `proofpile` | Stream, filter for docs longer than `seq_len`, random-slice. |
| `CALIB_QA_DATASETS` | `gsm8k`, `metamathqa`, `orca_math` | Q/A rows are far shorter than `seq_len`, so concatenate the split into one stream, then slice. |
| `CALIB_CODE_DATASETS` | `mbpp`, `magicoder`, `evol_codealpaca`, `python_code` | Incremental concatenate-and-slice; never materializes the corpus as one string (code corpora run to tens of millions of tokens). |

- **Comma-separated names mix sources in equal shares** — `--calib_dataset magicoder,metamathqa`
  is half code windows, half math. The seed is offset per part; a shared seed would make every
  part slice its stream at the same offsets and correlate the mix instead of diversifying it.
- **Code templates render each row as something that reads like a Python file**
  (`# {spec}\n{code}`), not as `### Instruction:`. HumanEval prompts with a bare signature plus
  docstring and scores the raw completion, so chat framing would calibrate on formatting the
  benchmark never emits. `code_only=True` additionally strips prose down to fenced code bodies.

### 4d. Size accounting (`utils.compute_model_bits` / `format_model_bits`)

Mixed precision makes model size non-obvious and `--bits` does not imply it, so size is
**measured** and printed at the end of every run. Reports stored vs runtime bytes, and
decoder vs whole-model bpw, broken down by quantizer. This is where every number in
`REPORT.md`'s cost tables comes from.

### 4e. Checkpoint save/load hardening (`utils/load_utils.py`)

The INT4 path had four ways to silently produce a model that runs and returns
plausible-but-wrong logits. All four are now loud:

- **`qweight` is a buffer, not a parameter.** `get_compressed_state_dict` pass 1 walks
  `named_parameters()`, which never yields buffers — packed weights would have been absent
  from the checkpoint entirely. Both quantizers now route through pass 2.
- **INT4 keys deliberately avoid `_packed` / `_shape` suffixes.**
  `_load_and_process_state_dict` routes *every* `*_packed` key through `binary_unpacker`,
  which would expand INT4 data as if it were 1-bit. Plain `qweight`/`scales`/`qzeros` pass
  through untouched.
- **`group_size` is derived from the checkpoint** (`in_features // scales.shape[1]`), not from
  the config. The config is rebuilt from CLI args on the re-eval path, so a config-carried
  group size could disagree with the stored tensors.
- **Missing-key silence.** Layer detection triggers on *any* of the three INT4 keys, a partial
  set raises, and `_assert_int4_keys_loaded` turns missing INT4 keys from `load_state_dict`
  into an error. The leftover-meta guard was extended to persistent buffers (excluding
  non-persistent ones — `rotary_emb.inv_freq` and the `i_norm`/`o_norm` calibration stats are
  never in a checkpoint by construction, so including them would fail every load).

### 4f. Smaller fixes

- `num_fewshot=-1` now means "use each task's own default" (gsm8k=5, MC tasks=0) instead of
  forcing 0. `gsm8k` added to the default zero-shot task list.
- `dtype=` → `torch_dtype=` in `from_pretrained` (transformers compatibility).
- Generated model cards record `quant_layers` and the INT4 config.

---

## 5. Running things

**`single_layer_experiment.py` is the real quantize driver.** The name is a leftover — it
started as a one-layer probe and grew into the general entry point that supports
`--quant_layers`, `--int4_layers`, `--quant_modules`, GSM8K eval, and per-sub-layer activation
comparison. Most scripts call it; only `02_run_quantize.sh` calls `python -m nanoquant.main`.
Rename it if you like, but update all the scripts.

### Script index

Scripts are numbered in the order they were written. **Script numbers do not map cleanly to
experiment numbers** — some were edited in place to run a follow-up. Trust
`config.quant_layers` in each run's `experiment_results.json` over any script.

| Script | Purpose | Exp |
| --- | --- | --- |
| `01_run_single_layer_experiment.sh` | One block 1-bit, rest fp, plus sub-layer error probe | 1, 5 |
| `02_run_quantize.sh` | Plain `nanoquant.main` quantize + eval wrapper | — |
| `04_run_generation_drift_experiment.sh` | Float-vs-quant generation divergence | 4 |
| `06_run_attn_only_experiment.sh` | Attention projections only, all blocks | 6 |
| `07_run_depth_sweep_experiment.sh` | Sliding 7-block window | 7 |
| `08_run_fine_sweep_experiment.sh` | 3- and 4-block windows, wikitext2 | 7b, 8 |
| `09/10_run_protect_band_*.sh` | Quantize the ends, spare 8–23 — wikitext2 / MetaMathQA | 9, 10 |
| `11_run_bpw_sweep_experiment.sh` | `bits` 0.8 / 0.9 sweep — **written, never run** | 11 |
| `12_run_fine_sweep_metamathqa_experiment.sh` | Exp 8 re-run under MetaMathQA | 12 |
| `13_run_quantize_majority_experiment.sh` | 24/28 blocks 1-bit, bf16 anchor | 13, 18 |
| `14_run_extra_benchmarks.sh` | Eval-only: HumanEval / MATH-500 / ASDiv | 14 |
| `15_run_minerva_math_eval.sh` | Eval-only: Minerva MATH + fp16 baseline | 15 |
| `16/17_run_quantize_*_keep16_19.sh` | QuantX scaled / rotated input bases | 16, 17 |
| `18_run_quantize_int4_trough.sh` | **INT4 anchor instead of bf16** | 19 |
| `19_run_humaneval_eval.sh` | Eval-only: HumanEval pass@1, `LOG_SAMPLES=1` by default | — |
| `20_run_quantize_code_calib.sh` | Code-calibrated run aimed at HumanEval — **not yet run** | — |

Each script's header states its rationale, its comparison set, and its env-var knobs. Read the
header before editing.

### Typical loop

```bash
# 1. Quantize (on the studio, inside the container)
./18_run_quantize_int4_trough.sh

# 2. Cross-check outside the calibration domain — a GSM8K number alone is not enough
./15_run_minerva_math_eval.sh <run_tag>
./19_run_humaneval_eval.sh   <run_tag>

# 3. Regenerate charts + tables locally
python3 gen_charts.py        # new runs go in ALL_RUNS, and HEADLINE for chart 09
```

### fp16 baselines

`eval_benchmarks.py --fp_baseline` scores the unquantized Hub model on the same tasks — no
`.pt`, no calibration — into `results/<model>__fp_baseline/`. Both denominators are already
measured (**Minerva 0.3903, HumanEval 0.378**), so each cross-check now costs one eval run.
Script 15 runs both sides by default: `SKIP_FP=1` for quantized only, `FP_ONLY=1` for baseline
only.

### INT4 correctness tests

```bash
python verify_int4.py            # pack/unpack round trip, group-size derivation, 2 regression tests
python verify_int4_roundtrip.py  # mixed-precision checkpoint save/load on a synthetic model
```

Both are CPU-only and take seconds. **Run the second one after touching anything in the
save/load path** — it is the only check that catches missing-key silence, nibble-order
mismatch and group-size mis-derivation together. What they don't cover: driver dispatch,
per-block PPL, tuning and KD, all of which need a GPU and a real model.

---

## 6. Traps

Each of these produced a wrong result at least once.

**Quantization config**

- **`--int4_layers` takes precedence over `--quant_layers`, and empty means *none*** — whereas
  an empty `--quant_layers` means *all*. The asymmetry is deliberate (it keeps existing 1-bit
  runs 1-bit) and it is easy to trip over.
- **The layer resolver treats `a:b` as half-open.** `16:19` is three blocks, not four. Use
  `16,17,18,19` or `16:20`.
- **The full config must appear in the run name.** `from_pretrained_quantize` returns early
  when the `.pt` already exists, so a colliding name silently loads a *previous* checkpoint and
  reports it as this configuration's result. Calibration set and INT4 config both go in the tag.
- **Pin `--gsm8k_batch_size`.** Exp 16 pinned 8, Exp 17 left it on `auto` (probed to 32). Batch
  size affects throughput, not score, so that comparison stands — but pin it anyway.

**Reading results**

- **Never compare absolute perplexity across different base models or transforms.** Normalize
  to each run's own block-0 PPL and compare degradation factors. Absolute PPL ranked the QuantX
  bases exactly backwards.
- **Per-block PPL is not reproducible to better than ~15%.** Exp 13 and Exp 19 quantize block 0
  identically, same seed and calibration set, and report 19.70 vs 22.40. Read trajectories and
  ratios, never individual values.
- **Compare only within the same calibration set *and* the same quantized-block count.** Both
  dominate the score more than anything else being varied.
- **A `strict` vs `flex` gap on GSM8K is format damage, not reasoning damage** — the model
  reaches the right number but lost the `#### N` form. A pipeline scoring only flexible
  extraction under-reports it.
- **No single metric detects collapse.** Perplexity misses it (Exp 2 read PPL 19.22 while
  ARC-c sat at chance) and so does one task (GSM8K 0.472 alongside HumanEval 0.000).

**Storage vs memory**

- **The binary path's compression is currently file-only.** Factors unpack to bf16 ±1 at load
  time, so those 24 blocks are 142 MiB on disk and 2 245.8 MiB resident (~15.6 bpw).
  Whole-model resident is 2 941.5 MiB vs fp16's 3 281.7 MiB — **1.12× saving at runtime, not
  3.9×.** Realizing the storage win needs a packed inference kernel, which does not exist here.
  INT4 is the exception: it stays packed in RAM.
- **Embeddings are 71% of the best checkpoint.** The tied embedding table is 311 M weights,
  never quantized, 593.7 MiB. Further decoder compression now buys very little.

**Infrastructure**

- **Known-broken evals:** `math500` is not a registered lm-eval 0.4.12 task name, and `asdiv`
  returns acc 0.0 even on a checkpoint scoring GSM8K 0.720 (answer-extraction mismatch). Do not
  cite the asdiv number. `gsm8k`, `arc_challenge`, `minerva_math` and `humaneval` all work.
- **HumanEval needs code execution enabled.** `eval_benchmarks.py` sets `HF_ALLOW_CODE_EVAL=1`
  and `confirm_run_unsafe_code=True` automatically for `humaneval` and `mbpp`.
- **`results/` nests as `results/results/…`** for older runs — a docker mount artifact. New runs
  write `results/<run_name>/`.

---

## 7. Picking it up

`REPORT.md` → *Next* has the full ordered list with rationale. The short version:

1. **How low can the anchor go?** Two untested dimensions, both cheap: *count* (3, 2, 1 INT4
   blocks instead of 4) and *width* (2- or 3-bit anchors). The floor is somewhere between 1 and
   4 bits and nothing pins it down. The count sweep needs no code change; the width sweep needs
   a 2/3-bit path.
2. **Qwen3 zero-floor control.** All 28 blocks 1-bit on Qwen3-1.7B + MetaMathQA. One run, and it
   closes the weakest claim in the report — the only all-1-bit end-task number is on
   gemma-3-1b.
3. **Minerva and HumanEval on the Exp 19 checkpoint.** Both retention figures were measured on
   the *bf16*-anchor checkpoint. The INT4-anchor one is what would ship and has never been
   scored outside GSM8K.
4. **The HumanEval push** (scripts and loaders committed, run not done). Read the logged samples
   first — `19_run_humaneval_eval.sh` defaults to `LOG_SAMPLES=1` — because 0.000 across 164
   problems is collapse, not weakness, and prose-vs-broken-indentation tells you which. Note
   Bonsai's 0.323 is 85% retention, above anything measured here, so treat code calibration as
   necessary but not sufficient and sweep anchor width in the same pass.
5. **Embedding quantization.** Untouched, and now the largest remaining term.

**Closed, don't redo:** anchor position (interchangeable, Exp 18) · QuantX scaling and rotation
pre-transforms (both hurt — the transform spends headroom ADMM and KD would otherwise use;
branch dropped, Exp 16/17) · whether the anchor must be full precision (it must not, Exp 19).

---

_Mahd Iftikhar · branch `mahd` · last run 2026-08-06_

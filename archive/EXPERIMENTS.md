# NanoQuant Experiments Log

Tracks the quantization experiments run so far, the scripts behind them, and an
analysis of results. NanoQuant here = **1-bit** (binary ±1 low-rank factorized)
quantization. Base model unless noted: **Qwen/Qwen3-1.7B** (28 decoder layers).

Raw outputs: `results/` (JSON + HTML reports), `logs/` (per-run console logs).

Last updated: 2026-07-19.

---

## Summary table

| #   | Date   | Script                               | Model               | Quant scope                         | Eval                                  | Headline result                           | Status         |
| --- | ------ | ------------------------------------ | ------------------- | ----------------------------------- | ------------------------------------- | ----------------------------------------- | -------------- |
| 1   | Jul 17 | `single_layer_experiment.py`         | Qwen3-1.7B          | **only layer 0** quantized, rest fp | GSM8K 250 / 5-shot + activation probe | GSM8K **0.660** strict / 0.652 flex       | ✅ done        |
| 2   | Jul 15 | `nanoquant.main` (`run_quantize.sh`) | Qwen3-1.7B          | **middle_half** (layers 7–20) 1-bit | wikitext2 PPL + ARC                   | PPL **19.22**, ARC-c 0.284n, ARC-e 0.474n | ✅ done        |
| 3   | Jul 10 | `eval_keep_fp` (`keep_layer0.log`)   | Qwen3-1.7B-**Base** | all 1-bit except layer 0            | GSM8K                                 | — (aborted mid-eval)                      | ❌ incomplete  |
| 4   | Jul 19 | `run_quantize.sh`                    | gemma-3-1b-it       | **all** layers 1-bit                | wikitext2 + ARC + GSM8K               | PPL **61.21**, GSM8K 0.0/0.024, ARC-c 0.204n, ARC-e 0.348n | ✅ done        |
| 5   | Jul 19 | `generation_drift_experiment.py`     | Qwen3-1.7B          | **all** 1-bit vs float              | per-layer/token activation drift      | quant **collapses** (blank output, 0/256 tok match); cos-dist grows 0.07→0.75 with depth | ✅ done |
| 6   | Jul 19 | `single_layer_experiment.py`         | Qwen3-1.7B          | **first two layers (0–1)** quantized, rest fp | GSM8K 250 / 5-shot + activation probe (isolated) | GSM8K **0.612** (vs 0.660 for L0-only); L1 less fragile than L0 | ✅ done |
| 7   | Jul 19 | `single_layer_experiment.py` (`run_attn_only_experiment.sh`) | Qwen3-1.7B | **attention only, all layers** (mlp kept fp) | GSM8K 250 / 5-shot | GSM8K **0.088** strict / 0.112 flex — **still collapses** | ✅ done |
| 8   | Jul 20 | `single_layer_experiment.py` (`run_depth_sweep_experiment.sh`) | Qwen3-1.7B | **sliding window** of layers (0:7, 7:14, 14:21, 21:28) 1-bit | GSM8K 250 / 5-shot per window | **U-shaped**: 0.42 / 0.16 / **0.024** / 0.45 — mid-deep (14–20) worst | ✅ done |
| 9   | Jul 20 | `single_layer_experiment.py` (`run_fine_sweep_experiment.sh`) | Qwen3-1.7B | **3-layer windows** across band (7:10 … 19:22) 1-bit | GSM8K 250 / 5-shot per window | **monotonic** 0.556→0.212; worst band **19–21**; U-shape was window-size artifact | ✅ done |

n = acc_norm. Strict/flex = GSM8K strict-match / flexible-extract.

---

## Experiment details

### 1. Single-layer probe — quantize ONLY layer 0

- **Script:** `single_layer_experiment.py` (via `run_single_layer_experiment.sh`)
- **Config:** bits=1.0, quant_layers="0", tune_model=on, calib=wikitext2/128, 5-shot GSM8K (250).
- **Results dir:** `results/results/Qwen3-1.7B__layer0__1p0bit/`
- **GSM8K:** 0.660 strict / 0.652 flexible (latest run). An earlier run of the same
  config scored 0.672 / 0.668 — ~1pt run-to-run variance (3 runs on Jul 17).
- **Activation probe** (quant layer-0 sub-layers vs fp32, same forced input),
  worst-first by relative L2 error:

  | sub-layer                   |    rel L2 |    cosine |
  | --------------------------- | --------: | --------: |
  | mlp.up_proj                 |     0.680 |     0.761 |
  | mlp (down_proj / block out) |     0.672 |     0.767 |
  | post_attention_layernorm    |     0.623 |     0.807 |
  | mlp.act_fn                  |     0.554 |     0.853 |
  | self_attn.v_proj            |     0.518 |     0.859 |
  | self_attn.o_proj            |     0.473 |     0.884 |
  | **decoder layer output**    | **0.437** | **0.899** |
  | self_attn.q_proj            |     0.260 |     0.973 |
  | self_attn.k_proj            |     0.242 |     0.971 |
  | input_layernorm             |     0.002 |     1.000 |

  → The **MLP path is the dominant error source** inside a quantized layer
  (up_proj / down_proj rel-L2 ≈ 0.68); attention projections quantize far more
  cleanly (q/k_proj rel-L2 ≈ 0.25). Yet the whole-layer output still lands at
  cosine 0.90, and end-task GSM8K barely moves — one quantized layer is absorbed.

### 2. middle_half 1-bit

- **Script:** `python -m nanoquant.main` via `run_quantize.sh` (QUANT_LAYERS="middle_half" → layers 7–20 quantized, first/last quarter fp).
- **Results:** wikitext2 **PPL 19.22**; ARC-challenge acc 0.259 / norm 0.284;
  ARC-easy acc 0.534 / norm 0.474.
- → ARC-challenge (norm 0.284) is at **random-chance floor** (~0.25). Quantizing
  the middle half already guts multi-choice reasoning while PPL stays "only"
  ~19 — **perplexity understates the damage**.

### 3. Qwen3-1.7B-**Base** keep-layer0 — INCOMPLETE

- `keep_layer0.log` ends mid-eval (model loaded, GSM8K started, no result written).
- Uses `eval_keep_fp` on the full 1-bit checkpoint, keeping `layers.0` in fp.
- Note: uses `Qwen3-1.7B-Base`, a **different base model** than the instruct
  `Qwen3-1.7B` used elsewhere. Rerun to completion before cross-comparing.

### 4. gemma-3-1b-it all-layers 1-bit

- **Script:** `run_quantize.sh` with MODEL_ID=gemma-3-1b-it, QUANT_LAYERS="all".
- **Log:** `logs/gemma-3-1b-it__all__1p0bit__20260719_072523.log` (the earlier
  `…071153.log` is a partial build-only run).
- **Results:** wikitext2 **PPL 61.21**; GSM8K (250) 0.000 strict / 0.024 flex;
  ARC-challenge acc 0.188 / norm 0.204; ARC-easy acc 0.392 / norm 0.348.
- → Full-model 1-bit **collapses the model**: GSM8K ≈ 0, both ARC tasks at or
  **below random chance** (ARC-c norm 0.204 < 0.25), PPL blows up to ~61.

### 5. Generation drift (float vs quant, per layer per token)

- **Script:** `generation_drift_experiment.py` (via `run_generation_drift_experiment.sh`).
- **Config:** Qwen3-1.7B, quant_layers="all", 1-bit, GSM8K sample 0, 256 tokens,
  greedy, independent generation. Float ref bf16.
- **Outputs:** `results/generation_drift/{drift.json, report.html}`,
  `logs/generation_drift__20260719_090722.log`.
- **Result — quant generation collapses.** Quant model emits **degenerate output**
  (repeated newlines); **0/256** tokens match float; trajectories diverge at token 0.
  Same collapse seen end-to-end in #4.
- **Per-layer drift (token-0 column = pure quant error on identical prompt):**
  cosine distance grows monotonically with depth — layer 0 **0.07** (cos sim 0.93)
  → mid/deep layers **~0.75** (cos sim ~0.25, near-orthogonal). Shallow layers
  (0–3) survive; collapse sets in ~layers 15–22.
- **lm_head:** per-token cos distance up to **1.40** (anti-correlated logits) →
  wrong output distribution → greedy decode falls into the newline loop.
- **Caveat:** independent generation means the post-token-0 curves blend quant
  error with context divergence (quant went off-trajectory at token 0). The
  **token-0 / prefill column is the trustworthy per-layer attribution**; raw MSE
  is misleading (grows with residual-stream norm, not error) — use cosine.

### 6. Two-layer probe — quantize layers 0 AND 1

- **Script:** `single_layer_experiment.py` with `--quant_layers "0:2"` (indices [0,1]),
  GSM8K + isolated per-sub-layer activation probe for **each** quantized layer.
- **Results dir:** `results/results/Qwen3-1.7B__layers0_2__1p0bit/` (per-layer
  subdirs `layer0/`, `layer1/`).
- **GSM8K:** **0.612** strict / 0.612 flex. Two quantized layers cost ~5pts vs
  layer-0-only (#1, 0.660) — still near fp. Consistent with #5 (shallow layers survive).
- **Isolated activation probe (decoder-layer output vs fp32, force-fed input):**

  | probed layer | layer-out rel L2 | cosine | mlp.up_proj rel L2 | attn.q_proj rel L2 |
  |---|---:|---:|---:|---:|
  | layer 0 | 0.436 | 0.900 | 0.682 | 0.260 |
  | layer 1 | 0.296 | 0.955 | 0.513 | 0.259 |

  → **Layer 0's numbers reproduce #1 exactly** (rel-L2 0.436 / cos 0.900) — the
  isolated probe is stable across runs. **Layer 1 is less fragile than layer 0**
  (cos 0.955 vs 0.900). MLP (up_proj) is the dominant sub-layer error in **both**
  (~0.51–0.68) vs attention (~0.26) — reinforces the #7 attention-only hypothesis.
- **Probe mode: Option A (isolated)** — each probed layer force-fed the fp32 input,
  so metrics reflect only that layer's own quantization. Enabling script change:
  `single_layer_experiment.py` gained `--quant_layers` / `--probe_layers` and loops
  the probe over every quantized index.

### 7. Attention-only 1-bit (MLP kept fp)

- **Script:** `single_layer_experiment.py --quant_layers all --quant_modules attn
  --skip_activations` via `run_attn_only_experiment.sh`.
- **Results dir:** `results/Qwen3-1.7B__all__attn__1p0bit/`; log confirms filter:
  `Factorizing sub-layers (attn): [q_proj, v_proj, o_proj, k_proj]`, MLP untouched.
- **Hypothesis (REFUTED):** the probe (#1/#6) showed MLP is the dominant *per-layer*
  error source (~0.68 rel-L2 vs ~0.26 attn), so keeping MLP fp was expected to
  rescue GSM8K.
- **Result:** GSM8K **0.088** strict / 0.112 flex. Quantizing only attention across
  all 28 layers **still collapses** the model (baseline ~0.66). Slightly better than
  full-1-bit (~0, #4) but nowhere near usable.
- → **Per-sublayer activation error does NOT predict end-task damage.** Attention
  carries *lower* rel-L2 per layer yet quantizing it in every layer breaks reasoning
  — and attention is a *minority* of params (GQA: k/v are half-width), so this is
  little compression for total collapse. **Depth accumulation (#5) dominates over
  sublayer-type**: stacking 1-bit error across all layers kills the model regardless
  of which sublayer is quantized.
- **Enabling change:** added `quant_modules` knob (`all` | `attn` | `mlp`) to
  `NanoQuantConfigDataclass`; `compress_block_recon` filters `layers_to_factorize`
  by it. **Requires `docker compose build` before running** (package is installed
  non-editable; src edits don't reach the container otherwise).
  Files: `src/nanoquant/modules/hub.py`, `src/nanoquant/core/compress_model.py`,
  `single_layer_experiment.py`.

### 8. Depth sweep — sliding window of quantized layers

- **Script:** `run_depth_sweep_experiment.sh` — `single_layer_experiment.py` per window
  with `--quant_layers "a:b" --skip_activations`, GSM8K 250 / 5-shot, KD tuning ON.
- **Results (each window = 7 layers 1-bit, rest fp):**

  | window | layers | GSM8K strict | Δ vs ~0.66 |
  |---|---|---:|---:|
  | 0:7   | shallow    | 0.420 | −0.24 |
  | 7:14  | early-mid  | 0.164 | −0.50 |
  | 14:21 | mid-deep   | **0.024** | −0.64 (worst) |
  | 21:28 | deep/last  | 0.452 | −0.21 (best) |

- **Findings:**
  1. **End-task fragility is U-shaped, not monotonic with depth.** Both ends tolerate
     quantization (0.42 / 0.45); the middle collapses. "Deeper = worse" is false — the
     *last* 7 layers are the most robust window.
  2. **Critical band ≈ layers 14–20.** Quantizing it alone drops GSM8K to 0.024. This
     is where the reasoning capability concentrates.
  3. **Consistent with #5.** Generation-drift cos-distance accelerated hardest at layers
     ~19–22; window 14:21 sits on that acceleration → worst GSM8K. Two methods agree.
  4. **7 layers hurts everywhere.** Even the best window (0.452) is well below the
     two-layer result (0.612, #6). Placement sets severity; count still matters.
- → **Mixed-precision lever is now concrete:** protect layers ~14–20 at higher bits,
  quantize the ends more aggressively.
- **Output:** per-window `results/Qwen3-1.7B__layers<a_b>__1p0bit/gsm8k_results.json`
  + combined `logs/depth_sweep__…summary.log`. Runtime ~30–35 min/window (~2 h total).

### 9. Fine depth sweep — 3-layer windows across the band

- **Script:** `run_fine_sweep_experiment.sh` — constant **3-layer** windows, rest fp.
- **Results:**

  | window | layers | GSM8K strict |
  |---|---|---:|
  | 7:10  | 7–9   | 0.556 |
  | 10:13 | 10–12 | 0.428 |
  | 13:16 | 13–15 | 0.372 |
  | 16:19 | 16–18 | 0.320 |
  | 19:22 | 19–21 | **0.212** (worst) |

- **Findings:**
  1. **Monotonic with depth, not a middle peak.** At equal window size, GSM8K damage
     rises steadily 7→22. Worst tested band = layers **19–21**.
  2. **The #8 U-shape was a window-size artifact.** Coarse sweep used 7-layer windows,
     confounding count with position. 3-layer windows score far higher (fewer layers
     quantized) — cross-size comparison is invalid. Fair (equal-size) comparison shows
     a monotonic rise, peaking ~19–21.
  3. **Peak ≈ 19–21, likely drops after.** #8's 7-layer 21:28 window is robust (0.45),
     implying layers 22–27 are cheap — so fragility peaks ~19–21 then falls. Untested
     gap: 3-layer windows `22:25`, `25:28`.
  4. **Agrees with drift #5** — cosine-distance accelerated hardest at layers ~19–22.
- **Caveat:** window SIZE dominates absolute score (more quantized layers = worse), so
  only compare within equal-size sweeps.

---

## Cross-experiment analysis

1. **One quantized layer is harmless; the whole model is fatal.** Quantizing only
   layer 0 keeps GSM8K at ~0.66, near fp (#1) — one quantized layer is absorbed
   downstream (its output stays at cosine 0.90). But full-model 1-bit collapses
   the model: gemma-3-1b all-1-bit gives GSM8K ≈ 0, ARC at/below chance, PPL ~61
   (#4). Damage **compounds across depth**, not any single layer.

2. **Per-sublayer activation error does NOT predict end-task damage.** The probe
   (#1/#6) shows MLP up/down_proj carry higher rel-L2 (~0.68) than attention
   (~0.25) — but keeping MLP fp and quantizing **only attention** across all layers
   *still collapses* GSM8K (0.088, #7). So the "MLP is the weak point" reading is
   wrong: what matters is error **accumulated across depth**, not which sublayer
   looks worst in an isolated layer. (Attention is also a minority of params under
   GQA — big damage for little compression.)

3. **Perplexity hides task collapse.** middle_half sits at PPL ~19 yet ARC-challenge
   is already at chance (#2). Track **task accuracy (GSM8K/ARC), not just PPL.**

4. **Fragility rises with depth, peaking at layers ~19–21.** At equal window size (#9,
   3-layer windows) GSM8K damage is **monotonic** with depth: 0.556 (7–9) → 0.212
   (19–21). The apparent U-shape in #8 was a **window-size artifact** — its 7-layer
   windows confounded how-many with where. Fair comparison: worst band ≈ **19–21**,
   then likely cheaper toward 22–27 (#8's 21:28 window is robust). Agrees with #5,
   where cosine-drift accelerates hardest at layers ~19–22. (Only compare within equal
   window size — count dominates absolute score.)

5. **Concrete mixed-precision lever.** Protect the deep-mid band (~16–21) at higher
   precision; the shallow layers and the final layers (22–27) tolerate 1-bit far better.
   Layer *count* also matters independently, so a budget must bound both *which* layers
   and *how many*.

## Housekeeping notes

- `results/` currently nests as `results/results/…` (a docker mount artifact); new
  runs write to `results/<run_name>/`.
- Model-id inconsistency: some runs use `Qwen3-1.7B` (instruct), #3 uses
  `Qwen3-1.7B-Base`. Pin one per comparison.
- Baseline fp GSM8K was not run as a standalone; the single-layer run (#1, ~0.66)
  is the closest proxy. Consider an explicit fp baseline row.
- **`src/nanoquant/` edits require `docker compose build` before the next run.** The
  package is installed non-editable into the image; the run wrappers mount only the
  experiment script, not `src/`. `docker compose run` won't rebuild an existing image
  on its own (hit this on #7 — new `quant_modules` field → TypeError until rebuild).

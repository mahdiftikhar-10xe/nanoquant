# NanoQuant 1-bit Study — Qwen3-1.7B

## Summary

Best configuration: 24/28 layers 1-bit, 4 layers kept fp, MetaMathQA calibration → GSM8K 0.472 (Exp 13). Above the 0.42 Bonsai target at ~86% of layers quantized — **on GSM8K**; see the retention caveat below before treating that as general math capability.

- Calibration domain is the largest lever. wikitext2 → MetaMathQA on the same quantized model: 0.272 → 0.680 (Exp 10).
- Quantized-layer count controls the score; at least one fp anchor is required. All-layers 1-bit collapses to ~0 (Exp 13b, gemma; Exp 4 drift on Qwen3).
- Layer position is not significant under in-domain calibration. The wikitext2 U-shape (trough 16–19) flattens under MetaMathQA (Exp 12); moving the anchor 16–19 → 12–15 changes nothing (Exp 18: 0.452 vs 0.472, within ±0.032 stderr).
- Pre-transforming the base does not help: QuantX scaling (Exp 16, 0.372) and block-Hadamard rotation (Exp 17, 0.328) both score below the stock base (0.472) on an identical recipe.
- **⚠️ GSM8K overstates the ship config by ~2×.** On Minerva MATH against a matched fp16 baseline, it retains only **33%** of dense (0.1291 vs 0.3903 math_verify, 1750 problems) where GSM8K implies 67% (0.472 vs 0.700). Damage concentrates on hard, long-chain subtasks — retention ~0.43 on prealgebra but ~0.19 on num_theory (Exp 15). Treat the GSM8K headline as calibration-domain-favourable, not as general math capability.

Setup: Qwen/Qwen3-1.7B (28 layers), NanoQuant 1-bit (binary ±1 low-rank), GSM8K 250 / 5-shot, fp baseline 0.70. Minerva MATH 250/subtask / 4-shot, fp baseline 0.3903 math_verify. Updated 2026-07-29.

![Every 1-bit run, ranked by GSM8K strict](report_charts/09_master_gsm8k.png)

---

## Budget curve

Under MetaMathQA calibration, GSM8K decreases monotonically with quantized-layer count. A small fp anchor holds the score above target to ~86% coverage; with no anchor it collapses.

| Layers 1-bit | fp anchor | Calib | GSM8K | Note |
| -----------: | :-------- | :---- | ----: | :--- |
| 0 / 28 | all fp | — | **0.70** | baseline |
| 1 / 28 | 27 fp | wikitext2 | 0.660 | one layer is free |
| 4 / 28 | keep 0–3 quantized | metamathqa | **0.720** | Exp 12 — at/above fp within noise |
| 12 / 28 | keep 8–23 | metamathqa | **0.680** | Exp 10 — near-fp at ~43% of layers |
| 24 / 28 | keep 16–19 | metamathqa | **0.472** | Exp 13 — best configuration |
| 24 / 28 | keep 12–15 | metamathqa | **0.452** | Exp 18 — anchor position is interchangeable |
| 28 / 28 | none | metamathqa | **0.048** | Exp 13b — collapse, but measured on **gemma-3-1b**, not Qwen3 |

The anchor is a binary condition (some fp layers vs none); the count sets the score. Position is not significant under in-domain calibration.

**Caveat on the zero-anchor row:** the only all-layers-1-bit GSM8K number we have is gemma-3-1b (Exp 13b). No Qwen3-1.7B all-1-bit GSM8K run exists — the Qwen3 evidence for zero-anchor collapse is the generation-drift probe (Exp 4: 0/256 tokens match fp), which is qualitative. Treat "anchor is mandatory" as strongly indicated, not measured end-task on Qwen3.

![Budget curve under MetaMathQA calibration](report_charts/10_budget_curve.png)

---

## Findings

### 1. Calibration domain is the dominant lever

Same quant scope, same bits, same tuning — **only `--calib_dataset` changed** (wikitext2 → MetaMathQA):

- Exp 9 → Exp 10: **0.272 → 0.680** at 12 layers 1-bit.
- Fine sweep (Exp 12): every 4-layer window **≥ 0.556**; the wikitext2 trough at 16–19 goes **0.120 → 0.640 (+0.52)**.

In-domain calibration lets ADMM/KD reconstruct quantized layers on task-relevant activations. **Caveat:** MetaMathQA derives from the GSM8K *train* split (disjoint from test, distribution-close), so part of the gain is task adaptation — fair for the max-compression goal, flag it against general baselines.

![Calibration lever: wikitext2 vs MetaMathQA at the same quant scope](report_charts/06_calib_lever.png)

### 2. Budget dominates position; a small fp anchor is mandatory

- Quantizing the "cheap" ends together (12 layers) scored only **0.272** — worse than quantizing 7 layers (0.42). The cheap layers aren't cheap in bulk; total count dominates *which* layers (Exp 9).
- All 28 layers 1-bit **collapses to 0.048** even with MetaMathQA (Exp 13b, **gemma-3-1b** — no Qwen3 equivalent run yet). With zero fp layers, per-layer error compounds through the whole residual stream with nothing to absorb it; on Qwen3 the drift probe (Exp 4) shows the same collapse qualitatively.
- Keep just **4 fp layers** and 24/28 1-bit still scores **0.472** (Exp 13).
- Move that anchor from 16–19 to 12–15 and the score is **0.452** (Exp 18) — a 0.020 gap against ±0.032 stderr. **Anchor position confirmed interchangeable.**

**Rule:** leave *some* layers fp; then minimize the count of fp layers. Which 4 you keep is interchangeable under in-domain calib.

![Anchor position is interchangeable](report_charts/12_anchor_position.png)

### 3. The "fragile middle" was mostly a calibration artifact

Under wikitext2 the fine sweep showed a sharp U-shape (trough 16–19 = 0.120). Under MetaMathQA it **flattens** — no window below 0.556. The mid-band fragility was reconstruction on off-distribution activations, not an intrinsic weak spot.

![Fine sweep per window: wikitext2 vs MetaMathQA](report_charts/08_fine_sweep_lines.png)

### 4. Pre-transforming the base (QuantX scaling or rotation) hurts the 1-bit path

Same recipe as Exp 13 (24/28 1-bit, keep 16–19 fp, MetaMathQA calib); only the **input model** changed:

| Base | GSM8K strict | flex | strict/flex gap | end-to-end PPL blow-up |
| ---- | -----------: | ---: | --------------: | ---------------------: |
| stock fp Qwen3-1.7B (Exp 13) | **0.472** | 0.472 | 0.000 | ×8.2 |
| QuantX **scaled** (Exp 16) | 0.372 | 0.444 | 0.072 | ×9.6 |
| QuantX **rotated** (Exp 17) | 0.328 | 0.384 | 0.056 | ×14.3 |

Three things to read off this:

1. **Both transforms lose ground, rotation more than scaling.** Neither clears 0.42 on strict; scaled clears it on flex only (0.444). On flex, scaled is within noise of stock (0.444 vs 0.472, diff 0.028 vs ±0.045 on the difference) while rotated is ~2σ down.
2. **Answer *formatting* degrades faster than reasoning.** Stock has strict == flex exactly; both transformed bases open a gap, meaning the model still reaches the right number but stops emitting it in GSM8K's strict `#### N` form. A pipeline scoring on flexible extraction would under-report this damage.
3. **The scaled model's low absolute PPL is a trap.** Its final wikitext PPL is 112.8 vs stock's 162.0 — *better* looking. But it also *starts* lower (11.8 vs 19.7), because scaling changes the weight space before any quantization. Normalize each run to its own block-0 PPL and the ordering flips to match GSM8K exactly: stock ×8.2 < scaled ×9.6 < rotated ×14.3. **Compare relative degradation, never absolute PPL, across different base transforms.**

![Base transform comparison: GSM8K and relative PPL degradation](report_charts/11_base_transform.png)

**Conclusion:** QuantX's scaling/rotation front-end is not complementary to NanoQuant's ADMM+KD reconstruction — it consumes the headroom the reconstruction would otherwise use. Rotation is the worse of the two. **Don't pursue this branch** unless the goal changes to a rotation-aware quantizer.

### 5. Perplexity vs task accuracy

Middle-half quant reads PPL ~19 while ARC-challenge is at random chance (Exp 2). Do not judge a compression level on PPL alone; track task accuracy.

### 6. GSM8K accuracy also overstates capability — by ~2× on harder math

The same lesson as finding 5, one level up: a *task* score can flatter a config the way PPL does. The ship config retains 67% of dense on GSM8K but **33% on Minerva MATH** against a matched fp16 baseline (Exp 15, 1750 problems each side).

![Minerva MATH per subtask, and retention vs subtask difficulty](report_charts/13_minerva.png)

| Benchmark | fp16 | 1-bit (24/28) | retention |
|---|---|---|---|
| GSM8K (250, 5-shot, strict) | 0.700 | 0.472 | **0.674** |
| Minerva MATH (1750, 4-shot, math_verify) | 0.3903 | 0.1291 | **0.331** |

Two reasons GSM8K reads high, and both are structural rather than accidental:

1. **It is the calibration domain.** MetaMathQA is GSM8K/MATH-style, so the reconstruction is optimized on exactly the distribution GSM8K tests. Finding 1 shows how large that lever is (0.272 → 0.680 from a calibration swap alone) — the flip side is that in-domain scores are the *most* flattered by it.
2. **It is short-chain.** Retention degrades with reasoning depth: ~0.43 on prealgebra, ~0.19–0.26 on num_theory / precalc / intermediate_algebra. Quantization removes long-chain capability faster than it removes arithmetic.

**Practical consequence:** every ranking elsewhere in this report is a GSM8K ranking, and the anchor-count/anchor-position conclusions were drawn from it. Those conclusions are still the best evidence available for *relative* comparison, but no GSM8K number here should be quoted as general math capability, and the ≥0.42 target is a GSM8K target only. Re-check the final config on Minerva before shipping.

---

## Failure mode

All-layers quantization produces degenerate output rather than degraded output: lm_head receives near-random directions, greedy decode loops on newlines, 0/256 tokens match the float model (Exp 4). Divergence concentrates in a deep band (layers ~15–21) and the final layer and does not recover across generation.

An fp anchor keeps the residual stream on-distribution so compounded error stays bounded.

![Cosine similarity: layer depth × generation token](report_charts/01_similarity_heatmap.png)
![GSM8K across configs](report_charts/02_gsm8k.png)

---

## Full experiment log

### A. Every GSM8K-scored run, ranked

All 32 runs that produced a GSM8K number, sorted by strict-match. **Bold** = clears the 0.42 Bonsai target. `flex` = flexible-extract; a gap between the two means answer-format damage rather than reasoning damage. Compare rows only within the same calib set *and* the same 1-bit layer count — both dominate the score.

| Exp | Scope | Base | 1-bit layers | Calib | GSM8K strict | flex | ±stderr |
| --- | ----- | ---- | -----------: | ----- | -----------: | ---: | ------: |
| 12 | 1-bit 0–3 (4L) | stock fp | 4/28 (14%) | metamathqa | **0.720** | 0.720 | ±0.028 |
| 8 | 1-bit 24–27 (4L) | stock fp | 4/28 (14%) | wikitext2 | **0.684** | 0.692 | ±0.029 |
| 10 | 1-bit ends, keep 8–23 fp | stock fp | 12/28 (43%) | metamathqa | **0.680** | 0.688 | ±0.030 |
| 12 | 1-bit 4–7 (4L) | stock fp | 4/28 (14%) | metamathqa | **0.676** | 0.676 | ±0.030 |
| 12 | 1-bit 24–27 (4L) | stock fp | 4/28 (14%) | metamathqa | **0.668** | 0.664 | ±0.030 |
| 1 | 1-bit layer 0 only | stock fp | 1/28 (4%) | wikitext2 | **0.660** | 0.652 | ±0.030 |
| 8 | 1-bit 0–3 (4L) | stock fp | 4/28 (14%) | wikitext2 | **0.644** | 0.644 | ±0.030 |
| 12 | 1-bit 16–19 (4L) | stock fp | 4/28 (14%) | metamathqa | **0.640** | 0.640 | ±0.030 |
| 12 | 1-bit 8–11 (4L) | stock fp | 4/28 (14%) | metamathqa | **0.632** | 0.632 | ±0.031 |
| 12 | 1-bit 20–23 (4L) | stock fp | 4/28 (14%) | metamathqa | **0.620** | 0.620 | ±0.031 |
| 5 | 1-bit layers 0–1 | stock fp | 2/28 (7%) | wikitext2 | **0.612** | 0.612 | ±0.031 |
| 12 | 1-bit 12–15 (4L) | stock fp | 4/28 (14%) | metamathqa | **0.556** | 0.560 | ±0.031 |
| 7b | 1-bit 7–9 (3L) | stock fp | 3/28 (11%) | wikitext2 | **0.556** | 0.556 | ±0.031 |
| 8 | 1-bit 4–7 (4L) | stock fp | 4/28 (14%) | wikitext2 | **0.528** | 0.528 | ±0.032 |
| **13** | **1-bit 24/28, keep 16–19 fp** | stock fp | **24/28 (86%)** | metamathqa | **0.472** | 0.472 | ±0.032 |
| 7 | 1-bit 21–27 (7L) | stock fp | 7/28 (25%) | wikitext2 | **0.452** | 0.444 | ±0.032 |
| **18** | **1-bit 24/28, keep 12–15 fp** | stock fp | **24/28 (86%)** | metamathqa | **0.452** | 0.452 | ±0.032 |
| 7b | 1-bit 10–12 (3L) | stock fp | 3/28 (11%) | wikitext2 | **0.428** | 0.428 | ±0.031 |
| 7 | 1-bit 0–6 (7L) | stock fp | 7/28 (25%) | wikitext2 | **0.420** | 0.420 | ±0.031 |
| 8 | 1-bit 8–11 (4L) | stock fp | 4/28 (14%) | wikitext2 | 0.392 | 0.392 | ±0.031 |
| 7b | 1-bit 13–15 (3L) | stock fp | 3/28 (11%) | wikitext2 | 0.372 | 0.372 | ±0.031 |
| 16 | 1-bit 24/28, keep 16–19 fp | **QuantX-scaled** | 24/28 (86%) | metamathqa | 0.372 | 0.444 | ±0.031 |
| 17 | 1-bit 24/28, keep 16–19 fp | **QuantX-rotated** | 24/28 (86%) | metamathqa | 0.328 | 0.384 | ±0.030 |
| 7b | 1-bit 16–18 (3L) | stock fp | 3/28 (11%) | wikitext2 | 0.320 | 0.308 | ±0.030 |
| 9 | 1-bit ends, keep 8–23 fp | stock fp | 12/28 (43%) | wikitext2 | 0.272 | 0.280 | ±0.028 |
| 8 | 1-bit 12–15 (4L) | stock fp | 4/28 (14%) | wikitext2 | 0.268 | 0.272 | ±0.028 |
| 7b | 1-bit 19–21 (3L) | stock fp | 3/28 (11%) | wikitext2 | 0.212 | 0.200 | ±0.026 |
| 8 | 1-bit 20–23 (4L) | stock fp | 4/28 (14%) | wikitext2 | 0.208 | 0.208 | ±0.026 |
| 7 | 1-bit 7–13 (7L) | stock fp | 7/28 (25%) | wikitext2 | 0.164 | 0.164 | ±0.023 |
| 8 | 1-bit 16–19 (4L) | stock fp | 4/28 (14%) | wikitext2 | 0.120 | 0.276 | ±0.021 |
| 6 | 1-bit attention only, all 28L | stock fp | 28/28 (100%) | wikitext2 | 0.088 | 0.112 | ±0.018 |
| 7 | 1-bit 14–20 (7L) | stock fp | 7/28 (25%) | wikitext2 | 0.024 | 0.036 | ±0.010 |

_Table and all charts regenerate from the raw JSONs: `python3 gen_charts.py` (run list lives in `ALL_RUNS`)._

### B. Runs with no GSM8K number (diagnostics / other models / broken)

| # | Scope | Calib | Result | Status |
| --- | ----- | ----- | ------ | ------ |
| 2 | Qwen3-1.7B middle_half (7–20) | wikitext2 | PPL 19.22, ARC-c at chance — PPL hides collapse | ✅ |
| 3 | **gemma-3-1b**, all 28 layers | wikitext2 | PPL 61.21, GSM8K 0.0 | ✅ |
| 4 | Qwen3-1.7B all 1-bit vs fp (generation drift) | — | 0/256 tokens match fp; dark band 15–21 | ✅ |
| 13b | **gemma-3-1b**, all layers | metamathqa | GSM8K 0.048, PPL 306 — calib can't rescue zero anchor | ✅ |
| 11 | bpw sweep (0.8 / 0.9) | — | script written, **not run** | ⬜ todo |
| 14 | eval-only on Exp 13 .pt (HumanEval / MATH-500 / asdiv) | — | **inconclusive** — asdiv 0.0 (metric bug), math500 unregistered task | ⚠️ broken |
| 15 | eval-only on Exp 13 .pt — **minerva_math**, 7×250 | — | **0.1069 em / 0.1291 mv** — 33% of fp16, vs 67% on GSM8K | ✅ |
| 15-fp | same, **fp16 baseline** (`FP_ONLY=1`) — retention denominator | — | **0.3091 em / 0.3903 mv** | ✅ |

<details>
<summary><b>Per-experiment detail</b></summary>

#### Depth sweeps (Exp 7, 7b, 8) — where it breaks under wikitext2

Coarse 7-layer windows: 0:7 = 0.420 · 7:14 = 0.164 · 14:21 = **0.024** · 21:28 = 0.452. Fine 4-layer windows tiling all 28: 0.644 / 0.528 / 0.392 / 0.268 / **0.120** / 0.208 / 0.684 (trough 16–19). Both agree on a U-shape — but Exp 12 later shows this is calibration-driven, not intrinsic.

![Fine-window depth sweep](report_charts/05_fine_sweep.png)

**Exp 7b — 3-layer windows across the mid band** (Jul 20, wikitext2; previously only in `archive/EXPERIMENTS.md`): 7–9 = 0.556 · 10–12 = 0.428 · 13–15 = 0.372 · 16–18 = 0.320 · 19–21 = **0.212**. Monotonic decrease, worst band **19–21** — not 16–19. So the "trough" location moves with window size, another sign the U-shape is a measurement artifact rather than a fixed weak spot. Paths: `results/Qwen3-1.7B__layers{7_10,10_13,13_16,16_19,19_22}__1p0bit/`.

#### 9. Protect-the-band (keep 8–23 fp) — 0.272

12 layers 1-bit (~35% of weights), middle 8–23 fp. Functional but below the 7-layer robust-window baseline (0:7 = 0.420) — stacking 12 quantized layers costs more than any single window predicts. Established "budget dominates position." Path: `results/Qwen3-1.7B__keep8_23__1p0bit/`.

#### 10. Protect-the-band + MetaMathQA — 0.680

Only `--calib_dataset` changed vs Exp 9. 2.5× accuracy at the same compression (~35% weights), no bit-width or scope change. Path: `results/Qwen3-1.7B__keep8_23_metamathqa__1p0bit/`.

#### 12. Fine sweep under MetaMathQA — U-shape flattens

Every 4-layer window ≥ 0.556; trough 16–19 gains +0.52. Gain scales with prior fragility (robust ends barely move). No band to protect at the 4-layer scope. Paths: `results/Qwen3-1.7B__layers{0_4,…,24_28}_metamathqa__1p0bit/`.

| window | 0–3 | 4–7 | 8–11 | 12–15 | **16–19** | 20–23 | 24–27 |
| ------ | ---- | ---- | ---- | ----- | --------- | ----- | ----- |
| Exp 8 (wikitext2) | 0.644 | 0.528 | 0.392 | 0.268 | **0.120** | 0.208 | 0.684 |
| Exp 12 (metamathqa) | 0.720 | 0.676 | 0.632 | 0.556 | **0.640** | 0.620 | 0.668 |
| Δ | +0.076 | +0.148 | +0.240 | +0.288 | **+0.520** | +0.412 | −0.016 |

#### 13. Majority-quantize (keep only 16–19 fp) — 0.472

24/28 layers 1-bit (~86%), only the trough 16–19 kept fp, MetaMathQA. Doubling quantized layers 12 → 24 costs 0.680 → 0.472 — still clears target. **Open Q:** under MetaMathQA the trough is no longer specially fragile, so keeping *any* 4 layers fp may score the same — driver is the 24-vs-28 count, not that 16–19 is protected. Path: `results/Qwen3-1.7B__keep16_19_metamathqa__1p0bit/`.

#### 13b. All-layers 1-bit + MetaMathQA (gemma-3-1b) — 0.048

Dead model: GSM8K 0.048, wikitext2 ppl 306. Exp 3 (wikitext) was 0.0 — metamathqa lifts it a hair but nowhere near usable. **Calibration domain cannot rescue a zero-anchor model.** Confirms the anchor is mandatory. Log: `logs/gemma-3-1b-it__all__1p0bit__metamathqa__20260723_083841.log`.

#### 16. QuantX-scaled base, keep 16–19 fp — 0.372 / 0.444

Input = QuantX scaling-only Qwen3-1.7B (`qwen3-1.7b-scaled`, local dir bind-mounted RO), same scope as Exp 13. Compressed size 3.15 GB. Pre-scaling doesn't help NanoQuant's 1-bit path; clears 0.42 on flex only. Path: `results/qwen3-1.7b-scaled__keep16_19_metamathqa__1p0bit/`. Log: `logs/qwen3-1.7b-scaled__keep16_19_metamathqa__1p0bit__20260728_100036.log`.

#### 17. QuantX-rotated base, keep 16–19 fp — 0.328 / 0.384

Input = QuantX block-Hadamard **rotation-only** Qwen3-1.7B (`qwen3-1.7b-rotated`), identical scope and recipe to Exp 16 so the scaled-vs-rotated comparison is apples-to-apples. **Worst of the three bases** on both metrics; misses 0.42 on flex too. Per-block PPL degrades ×14.3 end-to-end vs stock's ×8.2, i.e. rotation makes the residual stream *harder* for ADMM to reconstruct at 1 bit, not easier. Path: `results/qwen3-1.7b-rotated__keep16_19_metamathqa__1p0bit/`. Log: `logs/qwen3-1.7b-rotated__keep16_19_metamathqa__1p0bit__20260728_130511.log`.

This answers Exp 16's open question — the loss is not specific to scaling. **Any** QuantX pre-transform of the weight space costs NanoQuant accuracy, and the more aggressive transform (rotation) costs more. See finding 4 above and `report_charts/11_base_transform.png`.

_Run note: Exp 16 pinned `--gsm8k_batch_size 8`; Exp 17 left it on `auto` (probed to 32). Batch size affects throughput, not the score, so the comparison stands — but pin it in future runs for exactness._

#### 18. Anchor position — keep 12–15 fp instead of 16–19 — 0.452

Same as Exp 13, anchor moved from 16–19 to 12–15. **0.452 vs 0.472** — a 0.020 gap against ±0.032 stderr on each, so statistically indistinguishable. Confirms the report's standing hypothesis: the driver is the *count* of fp layers (24 quantized vs 28), not which four are protected. Path: `results/Qwen3-1.7B__keep12_15_metamathqa__1p0bit/`. Logs: `logs/Qwen3-1.7B__keep12_15_metamathqa__1p0bit__2026072*.log`.

#### 14. Extra benchmarks (HumanEval / MATH-500 / ASDiv) — ⚠️ broken

Eval-only runs against the Exp 13 and Exp 12 checkpoints. **Do not cite these numbers.** Two separate causes, both identified from the logs:

1. **`math500` is not a registered lm-eval task** in the container's `lm_eval 0.4.12` — the exact error is `Spec 'math500' is not a registered task/group/tag name or valid YAML path`. It's a task-*name* bug in `14_run_extra_benchmarks.sh`, not an extraction bug.
2. **`asdiv` returns acc 0.0 / stderr 0.0** on *both* checkpoints — including `layers0_4_metamathqa`, which scores GSM8K 0.720. A model that good cannot be at 0.0 on ASDiv, so this is a genuine metric/answer-extraction mismatch in how the harness scores that task.

Debug runs on the Exp 12 checkpoint show the harness itself is sound: `arc_challenge` returned **acc 0.344 / acc_norm 0.372** (250 samples) — real numbers, correctly extracted. So `eval_benchmarks.py`'s load-and-evaluate path works; only those two task wirings are broken. Logs: `logs/Qwen3-1.7B__{keep16_19,layers0_4}_metamathqa__1p0bit__extra_bench__*.log`.

#### 15. Minerva MATH, ship config vs fp16 — **only 33% retention** ⚠️

First non-GSM8K generative benchmark with a matched fp16 baseline. Both runs: `minerva_math` group, 7 subtasks × 250 = 1750 problems, harness-default 4-shot, sympy-checked, batch 8. Quantized side is the Exp 13 checkpoint (`keep16_19_metamathqa`, 24/28 layers 1-bit).

| Subtask | fp16 em | 1-bit em | fp16 math_verify | 1-bit math_verify | retention (mv) |
|---|---|---|---|---|---|
| prealgebra | 0.544 | 0.252 | 0.660 | 0.284 | 0.430 |
| algebra | 0.508 | 0.200 | 0.624 | 0.248 | 0.397 |
| geometry | 0.256 | 0.076 | 0.324 | 0.104 | 0.321 |
| counting_and_prob | 0.312 | 0.104 | 0.400 | 0.116 | 0.290 |
| intermediate_algebra | 0.120 | 0.028 | 0.152 | 0.040 | 0.263 |
| precalc | 0.136 | 0.032 | 0.216 | 0.044 | 0.204 |
| num_theory | 0.288 | 0.056 | 0.356 | 0.068 | 0.191 |
| **aggregate (1750)** | **0.3091 ± 0.0105** | **0.1069 ± 0.0071** | **0.3903 ± 0.0109** | **0.1291 ± 0.0077** | **0.331** |

**This is the most important negative result in the study.** GSM8K said the ship config retains 67% of dense performance (0.472 / 0.700). Minerva MATH says it retains **33%** (0.1291 / 0.3903) — GSM8K overstates the config's robustness by roughly 2×. The gap is not noise: the aggregate is 1750 problems and the two intervals are ~15 stderr apart.

Charted in `report_charts/13_minerva.png` (see finding 6): per-subtask fp16 vs 1-bit on the left, and retention against the subtask's own fp16 score on the right. The retention spread is not random — it tracks dense difficulty at **r = 0.82**, so "harder subtask ⇒ smaller surviving fraction" is a gradient across all seven, not a prealgebra-vs-num_theory anecdote.

Reading it:

- **GSM8K is not a sufficient acceptance test for this quantizer.** It is grade-school single-to-few-step arithmetic, and it happens to be the calibration domain (MetaMathQA is GSM8K/MATH-style). Minerva MATH is competition multi-step math. The 67%→33% drop between them is the cost of everything GSM8K doesn't probe. Any future config decision made on GSM8K alone should be re-checked here before shipping.
- **Damage concentrates on the hard subtasks.** Retention runs ~0.40–0.43 on prealgebra/algebra but ~0.19–0.26 on num_theory, precalc, and intermediate_algebra. Quantization is not a uniform accuracy tax; it disproportionately removes the long-chain reasoning the hard subtasks need. `num_theory` is the worst hit (0.191) despite fp16 handling it moderately well (0.356), so this tracks reasoning depth more than raw fp16 difficulty.
- **The difficulty gradient is a property of the benchmark, not evidence of preserved reasoning.** fp16 also falls prealgebra 0.660 → intermediate_algebra 0.152. What quantization does is *steepen* it: the fp16 easy:hard spread is 4.3×, the 1-bit spread is 7.1×. (An earlier draft of this section read the gradient's survival as a positive signal — with the baseline in hand, that reading is wrong.)
- **`math_verify` > `exact_match` by ~2 points on both sides**, so it's answer-formatting loss, not capability, and it does not distort the retention ratio (em retention 0.346 vs mv 0.331). Cite `math_verify` as capability, `exact_match` as strict.

Paths: `results/Qwen3-1.7B__keep16_19_metamathqa__1p0bit/extra_benchmarks_minerva_math_results.json` (1-bit) and `results/Qwen3-1.7B__fp_baseline/fp_baseline_minerva_math_results.json` (fp16). Logs: `logs/Qwen3-1.7B__keep16_19_metamathqa__1p0bit__minerva_math__20260729_111606.log`, `logs/Qwen3-1.7B__fp_baseline__minerva_math__20260729_124437.log`.

_Two harness fixes were needed to get here, both now in the repo:_ the image lacked lm-eval's `math` extra (`minerva_math` builds its prompt templates through sympy/math_verify at **task-load** time and hard-errors without them), and script 15 defaulted to the wrong checkpoint. `sympy` / `math_verify` / `antlr4-python3-runtime==4.11` are baked into the Dockerfile, with an install-if-missing preflight in script 15 so an un-rebuilt image still runs.

#### 1–6. Early diagnostics

- **1. Layer-0-only 0.660** — one layer is essentially free; MLP up_proj carries most per-layer error but layer output stays cos 0.90 (absorbed downstream).
- **5. Layers 0–1 0.612** — a small budget is survivable; L1 less fragile than L0.
- **6. Attention-only 0.088** — refutes "MLP is the weak point"; still collapses. Sub-layer choice doesn't predict end-task damage.
- **2. Middle-half PPL 19 / ARC-c chance** — perplexity hides collapse.
- **3/4. gemma all-1-bit & drift** — full quantization is dead, not noisy.

</details>

---

## Next (goal: max compression at GSM8K ≥ 0.42)

1. Minimum fp anchor: keep 3, 2, 1 layer fp under MetaMathQA; determine the floor that still clears 0.42. No code change (`--quant_layers`). **Highest value remaining.**
2. Sub-1-bit: bits 0.8 / 0.9 on the Exp 13 scope (`11_run_bpw_sweep_experiment.sh`, written but never run).
3. Qwen3 zero-anchor control: all 28 layers 1-bit on Qwen3-1.7B + MetaMathQA, to replace the gemma-3-1b stand-in for the collapse claim. Cheap, closes the one gap in the budget curve.
4. Variable bit-width per layer (code change: `bits_per_layer` through `NanoQuantConfigDataclass` → `calculate_ranks` → `compress_block_recon`). Only if 1–3 leave a gap.

**Reprioritized by Exp 15:** the anchor-floor sweep (item 1) should be scored on **both** GSM8K and Minerva MATH. A config that clears GSM8K 0.42 at 1–3 fp layers may be near-useless on harder math, and GSM8K alone cannot see that. Script 15 now runs the fp baseline alongside the checkpoint, so the retention figure comes for free — the fp16 Minerva denominator (0.3903 mv) is already measured and does not need re-running.

**Closed:** anchor position (Exp 18 — interchangeable) · QuantX pre-transform, both scaling and rotation (Exp 16/17 — both hurt; branch dropped) · Minerva MATH wiring + fp16 baseline (Exp 15 — both done; 33% retention).

**Blocked:** `humaneval` / `math500` / `asdiv` (Exp 14) — task-name and metric bugs, unrelated to the Minerva path. Fix before reporting those three.

_Compare only within equal bit-budget **and** same calib set — layer count, bpw, and calibration domain all dominate the score._

---

<details>
<summary>Housekeeping</summary>

- Regenerate charts: `python3 gen_charts.py` → rebuilds all PNGs in `report_charts/` from raw JSONs (and, for the per-block PPL panel, from the run logs). Run list for the master chart/table lives in `ALL_RUNS` / `HEADLINE` at the bottom of that file — add new runs there.
- Chart index: 01/01b drift · 02 configs · 03 sub-layer · 04 fragility · 05/05a depth sweeps · 06 calib lever · 07/08 fine-sweep compare · **09 headline configs ranked** · **10 budget curve** · **11 base transforms** · **12 anchor position**.
- `results/` nests as `results/results/…` (docker mount artifact); new runs write `results/<run_name>/`.
- `src/nanoquant/` edits need `docker compose build` before the next run (package installed non-editable), or mount the edited file RO over the installed path (scripts 10/12 do this for the calib-dataset change).
- Calibration datasets: `wikitext2`, `c4`, `openwebmath`, `proofpile`, plus in-domain math QA `gsm8k`, `metamathqa`, `orca_math`. Select via `--calib_dataset`.
- **Extra-benchmark eval partly broken** — `asdiv` scores 0.0 (metric mismatch) and `math500` is not a registered lm-eval 0.4.12 task name. `arc_challenge` and `minerva_math` both work, so the harness itself is fine. See Exp 14 detail.
- **`minerva_math` needs lm-eval's `math` extra** (`sympy`, `math_verify`, `antlr4-python3-runtime==4.11`) — it builds prompt templates at *task-load* time and hard-errors without them. Now in the Dockerfile; script 15 also installs-if-missing so an un-rebuilt image still runs. Rebuild (`docker compose build nanoquant`) to make that preflight a no-op.
- **fp16 baselines:** `eval_benchmarks.py --fp_baseline` scores the unquantized Hub model on the same tasks (no `.pt`, no calibration) and writes `fp_baseline_<tasks>_results.json` into `results/<model>__fp_baseline/`. Script 15 runs quantized + baseline by default; `SKIP_FP=1` for quantized only, `FP_ONLY=1` for baseline only.
- **Checkpoints (`.pt`) live on the Lightning studio, not in this repo checkout** — `checkpoints/` is empty locally, so eval-only scripts (14, 15) must run there. They now list what's present when the requested `.pt` is missing.
- **QuantX-base runs (Exp 16/17):** input is a QuantX scaling-only or rotation-only checkpoint on the Lightning studio (local dir, not a HF id), bind-mounted RO at the same absolute path inside the container. See `16_run_quantize_scaled_keep16_19.sh` and `17_run_quantize_rotated_keep16_19.sh`.
- **Across different base transforms, compare relative PPL degradation, not absolute PPL** — the transforms shift the pre-quantization starting point (block-0 PPL 19.7 stock / 11.8 scaled / 13.8 rotated), so absolute end PPL ranks them backwards.
- Old reports archived in `archive/`.

</details>

_NanoQuant · Qwen3-1.7B 1-bit study · consolidated 2026-07-29_

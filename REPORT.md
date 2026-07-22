# NanoQuant 1-bit Study — Qwen3-1.7B

**Do this:** if you 1-bit quantize this model, protect the fragile middle (layers **~8–23**, trough at **16–19**) at higher precision and quantize the robust ends (**0–7, 24–27**) hard. That single lever is what every experiment below points to.

**Direct test (Exp 9):** we left the fragile middle (layers 8–23) at full precision and 1-bit quantized only the "robust" ends (layers 0–7 and 24–27) — 12 layers, **~35% of the model's weights**. Result: **GSM8K 0.272** (27%), vs fp baseline 0.70 (70%) and all-layers-1-bit ~0.

- **It's a working model, not a dead one** (0.272 ≫ the ~0 you get quantizing everything). So protecting the middle *does* help.
- **But it scores below quantizing just 7 layers** (0:7 window = 0.42). More layers quantized → lower score, even when they're the "cheap" ones.
- **The cheap ends aren't cheap in bulk.** Each end window alone scores 0.53–0.68; quantize all of them together and it drops to 0.27 — damage compounds faster than the per-window numbers suggest.
- **Takeaway:** choosing *which* layers to quantize isn't enough to compress hard and stay usable. You need **variable bit-width** — spend more bits on the fragile middle, fewer on the ends.

**One-line result:** 1-bit damage is not local — it **compounds with depth** and concentrates in a **broad mid band (~8–23), worst at layers 16–19**. Quantize one layer → fine (GSM8K 0.66 vs fp 0.70). Quantize all → dead (GSM8K ≈ 0).

**Setup:** Qwen/Qwen3-1.7B (28 layers) · NanoQuant 1-bit (binary ±1 low-rank) · GSM8K 250 / 5-shot · 9 experiments (all complete) · updated 2026-07-22.

---

## Top findings (ranked)

> **The load-bearing result (Exp 9): count beats position.** Quantizing the two "robust" ends together — 12 layers, ~35% of weights — scores GSM8K **0.272**: a working model, but below quantizing just 7 layers (0.42). The cheap layers aren't cheap in bulk; total budget dominates *which* layers you pick. Position-only protection won't reach usable accuracy at real compression → need **variable bit-width**.

1. **One layer is free, the whole model collapses.** fp baseline = **0.70**; layer-0-only = **0.660** (within ~1 layer of full precision). All layers = **~0**.
2. **Damage concentrates in a broad mid band, U-shaped across depth.** Full-network sweep (equal 4-layer windows) pins the trough at **16–19** (GSM8K **0.120**); fragility is graded across **8–23**; only the ends are cheap (0–3 = 0.64, 24–27 = 0.68). Coarse 7-layer windows agreed (worst 14–20 = 0.024).
3. **Which sub-layer you pick doesn't matter.** Attention-only across all layers still collapses (**0.088**), even though MLP carries 2.6× the per-layer error.
4. **A few layers are survivable.** Two layers = **0.612**. The model absorbs a small budget before sliding.
5. **Perplexity lies.** Middle-half quant reads PPL ~19 while ARC-challenge is already at random chance. Track task accuracy, not PPL.

---

## The centerpiece — similarity across layers × generation depth (Exp 4)

**Takeaway:** the quantized model tracks the float model well only in a mid band (layers ~2–14). A dark band at layers **15–21** and the **final layer 27** stay diverged through the entire generation — that's where the model actually breaks.

![Cosine similarity: layer depth × generation token](report_charts/01_similarity_heatmap.png)

**How to read it:** each cell = cosine similarity between quant and float activations. Bright/yellow = aligned (good, ~1), dark/purple = diverged (bad, ~0). Vertical axis = layer depth (0 top → 27 bottom); horizontal axis = generation depth (token 0 → 255).

**Three things the heatmap shows:**

1. **Persistent dark band at layers 15–21** — low similarity across *every* token position. This is the structural weak spot, and it lines up with the GSM8K critical band (worst window 14–20, Exp 7).
2. **Final layer (27) is solid dark** — feeds near-random directions straight into `lm_head`, which is why output degenerates.
3. **Layers 0–1 start bright then go dark** — aligned at token 0, diverged afterward. Once the quant model emits a wrong token, even shallow layers process a different token stream → similarity drops. That's context divergence, not extra quant error.

Mean cosine similarity across all 256 tokens (not just token 0):

| layer | sim @ token 0 | sim mean (all 256) | state                    |
| ----: | ------------: | -----------------: | :----------------------- |
|     0 |          0.93 |               0.25 | aligned → context-drifts |
|    10 |          0.79 |           **0.54** | most stable band         |
|    16 |          0.63 |               0.23 | critical band            |
|    21 |          0.28 |               0.39 | critical band            |
|    27 |          0.25 |           **0.06** | near-random → lm_head    |

**Why it dies:** the deep band (15–21) and final layer never recover across generation. `lm_head` receives near-random directions → greedy decode loops on newlines → **blank output, 0 of 256 tokens match the float model.**

### lm_head output alone, over generation depth

**Takeaway:** the output head starts at 0.40 distance from fp at token 0 (pure quant error), then blows past **orthogonal (1.0), peaking at 1.4** in the first ~30 tokens, before settling around 0.6–0.8. The logits are wrong from the first token and never recover.

![lm_head cosine distance vs generation depth](report_charts/01b_lmhead.png)

- **Token 0 (0.40):** even before any wrong token is emitted, the logit direction is already 40% off. That alone corrupts the greedy pick.
- **Early spikes to 1.4 (> 1.0):** anti-correlated logits — the head is pushing toward the *opposite* of the correct token. This is the newline-loop trap.
- **Settling at ~0.7:** once stuck in the degenerate loop, output is consistently far from fp but no longer spiking.

---

## GSM8K by config — count beats type

**Takeaway:** keep the quantized-layer count small → fine. Quantize all → broken, no matter which sub-layer.

![GSM8K across configs](report_charts/02_gsm8k.png)

fp baseline = **0.70**. \* Full-1-bit GSM8K not run standalone; collapse shown by degenerate output (Exp 4) + gemma all-1-bit = 0.0 (Exp 3).

---

## Where it breaks — depth sweep

**Takeaway:** at equal window size (7 layers each), quantization fragility is U-shaped — both ends of the network tolerate 1-bit, the mid-deep band (14–20) collapses.

![Coarse depth sweep](report_charts/05a_depth_sweep.png)

| window | position  | GSM8K     |
| ------ | --------- | --------: |
| 0:7    | shallow   |     0.420 |
| 7:14   | early-mid |     0.164 |
| 14:21  | mid-deep  | **0.024** |
| 21:28  | deep      |     0.452 |

All four windows quantize the same number of layers (7), so this is a fair position comparison. The mid-deep band is the reasoning bottleneck; the last 7 layers are the *most* robust window. Agrees with the drift band (Exp 4), which stays dark at layers ~15–21.

### Full-network fine sweep — trough at 16–19 (Exp 8)

**Takeaway:** finer 4-layer windows tiling *all* 28 layers resolve the U-shape cleanly. Fragility rises from the shallow end, bottoms at **layers 16–19 (GSM8K 0.120)**, then recovers sharply — the last 4 layers are essentially free (0.684 ≈ fp proxy).

![Full-network depth sweep](report_charts/05_fine_sweep.png)

| window | layers | GSM8K     |
| ------ | ------ | --------: |
| 0:4    | 0–3    |     0.644 |
| 4:8    | 4–7    |     0.528 |
| 8:12   | 8–11   |     0.392 |
| 12:16  | 12–15  |     0.268 |
| 16:20  | 16–19  | **0.120** |
| 20:24  | 20–23  |     0.208 |
| 24:28  | 24–27  |     0.684 |

**Two things this adds over the coarse sweep:**

1. **The fragile zone is broad (8–23), not a narrow band.** Even 4 mid-layers quantized alone cost heavily (8–11 → 0.39, 16–19 → 0.12). Damage is graded and additive, so protecting a *narrow* band won't recover the model — the whole 8–23 middle needs higher precision.
2. **Recovery is sharp and late.** 20–23 is still degraded (0.21); only 24–27 snaps back to fp-level. Robust zones are just the two ends (0–7, 24–27). The worst band also *reasons but loses format* — 16–19 strict 0.12 vs flexible 0.28.

---

## Inside one layer — the probe that misled us (Exp 1, 5)

**Takeaway:** MLP carries most per-layer error. Real measurement — but it does **not** predict end-task damage (see finding 3).

![Per-sub-layer error, isolated layer 0](report_charts/03_sublayer_error.png)

**Layer 1 is less fragile than layer 0** (isolated, cosine similarity to fp):

![Layer 0 vs 1 fragility](report_charts/04_fragility.png)

| probed layer | layer-out cosine | note                     |
| :----------- | ---------------: | :----------------------- |
| layer 0      |            0.900 | reproduces Exp 1 exactly |
| layer 1      |            0.955 | less fragile             |

---

## All 9 experiments

| #   | Script                       | Quant scope                | Result                                     | Status  |
| --- | ---------------------------- | -------------------------- | ------------------------------------------ | ------- |
| 1   | `single_layer_experiment.py` | only layer 0               | GSM8K **0.660**                            | ✅ done |
| 2   | `nanoquant.main`             | middle_half (7–20)         | PPL **19.22**, ARC-c 0.284 (chance)        | ✅ done |
| 3   | `run_quantize.sh`            | gemma-3-1b, all layers     | PPL **61.21**, GSM8K 0.0, ARC below chance | ✅ done |
| 4   | `generation_drift_*.py`      | all 1-bit vs float         | **collapse**; dark band at layers 15–21    | ✅ done |
| 5   | `single_layer_experiment.py` | layers 0–1                 | GSM8K **0.612**; L1 less fragile           | ✅ done |
| 6   | `single_layer_experiment.py` | attention only, all layers | GSM8K **0.088** — refuted MLP hypothesis   | ✅ done |
| 7   | `run_depth_sweep_*.sh`       | 7-layer windows            | U-shape 0.42 / 0.16 / 0.024 / 0.45         | ✅ done |
| 8   | `run_fine_sweep_*.sh`        | 4-layer windows, all 28    | U-shape, trough 16–19 (0.12); ends free    | ✅ done |
| 9   | `run_protect_band_*.sh`      | 1-bit ends (0–7,24–27), middle fp | GSM8K **0.272** — partial recovery, not full | ✅ done |

<details>
<summary><b>Per-experiment detail (click to expand)</b></summary>

#### 1. Layer-0-only — GSM8K **0.660** / 0.652

- **Config:** bits=1.0, quant_layers="0", KD on, calib wikitext2/128
- **Note:** earlier run 0.672 / 0.668 (~1pt variance). MLP up_proj rel-L2 ≈ 0.68 vs attn q/k ≈ 0.25, but layer output stays cos 0.90 → absorbed downstream
- **Path:** `results/Qwen3-1.7B__layer0__1p0bit/`

#### 2. Middle-half (7–20) — PPL **19.22**, ARC-c at chance

- **Config:** `run_quantize.sh`, QUANT_LAYERS="middle_half"
- **Result:** ARC-c 0.259 / 0.284; ARC-e 0.534 / 0.474
- **Note:** ARC-challenge at chance while PPL looks fine → perplexity understates damage

#### 3. gemma-3-1b all-1-bit — PPL **61.21**, GSM8K **0.0**

- **Result:** GSM8K 0.000 / 0.024; ARC-c 0.188 / 0.204; ARC-e 0.392 / 0.348 (both ARC at/below chance)
- **Log:** `logs/gemma-3-1b-it__all__1p0bit__20260719_072523.log`

#### 4. Generation drift — **collapse**, dark band at 15–21

- **Config:** quant_layers="all", GSM8K sample 0, 256 tokens greedy
- **Result:** degenerate output; 0/256 tokens match. Full layer×token similarity matrix shows a persistent low-similarity band at layers 15–21 + final layer 27; lm_head cos-dist up to 1.40
- **Path:** `results/generation_drift/`

#### 5. Two-layer (0–1) — GSM8K **0.612**

- **Config:** `--quant_layers "0:2"`
- **Result:** isolated probe — L0 rel-L2 0.436 / cos 0.900 (reproduces Exp 1); L1 rel-L2 0.296 / cos 0.955 (less fragile)
- **Path:** `results/Qwen3-1.7B__layers0_2__1p0bit/`

#### 6. Attention-only — GSM8K **0.088** (hypothesis refuted)

- **Config:** `--quant_layers all --quant_modules attn` (needs `docker compose build` first)
- **Result:** hypothesis "MLP is the weak point" REFUTED — still collapses. Attention is a minority of params under GQA → little compression for total collapse
- **Path:** `results/Qwen3-1.7B__all__attn__1p0bit/`

#### 7. Depth sweep — U-shape, worst mid-deep

- **Config:** `run_depth_sweep_experiment.sh`, equal 7-layer windows (0:7 / 7:14 / 14:21 / 21:28)
- **Result:** both ends robust (0.42 / 0.45), mid-deep worst (0.024)
- **Runtime:** ~30–35 min/window (~2 h total)

#### 8. Fine sweep (full coverage) — trough 16–19

- **Config:** `run_fine_sweep_experiment.sh`, equal 4-layer windows tiling all 28 layers (0:4 … 24:28)
- **Result:** U-shape confirmed with full coverage — 0.644 / 0.528 / 0.392 / 0.268 / **0.120** / 0.208 / 0.684. Trough at 16–19; fragile zone broad (8–23); ends free. Worst band reasons but loses format (strict 0.12 vs flex 0.28)
- **Note:** an earlier partial (3-layer, 7–21) looked monotonic because it stopped before the tail recovery — full coverage restores the U-shape
- **Paths:** `results/Qwen3-1.7B__layers{0_4,4_8,…,24_28}__1p0bit/`

#### 9. Protect-the-band (keep 8–23 fp) — GSM8K **0.272**

- **Config:** `--quant_layers "0,1,2,3,4,5,6,7,24,25,26,27"`, bits=1.0, quant_modules=all. 12 layers 1-bit (**43% of blocks, ~35% of weights**); middle 8–23 left fp.
- **Result:** GSM8K **0.272** strict / **0.280** flex vs fp 0.70.
- **Read:** the main lever **partially works** — 0.272 is functional, far above the ~0 all-quant collapse (Exp 4) — but it does **not** recover to a usable score, and it lands *below* the 7-layer robust-window baseline (0:7 = 0.420). Stacking 12 quantized layers costs more than any single window predicts in isolation (each end window ≥0.53 alone). **Conclusion: layer count / total budget dominates position.** Position-only protection caps out under 0.42 at real compression → need variable bit-width (Do next #2).
- **Path:** `results/Qwen3-1.7B__keep8_23__1p0bit/`

</details>

---

## Why (the analysis, 5 points)

1. Damage **compounds across depth**, not from any single layer (Exp 1 vs 3/4).
2. Per-sublayer error does **not** predict end-task damage — attention-only still dies (Exp 6).
3. **Perplexity hides collapse** — track GSM8K/ARC (Exp 2).
4. Fragility is **U-shaped**, concentrated in a **broad mid band (~8–23), trough at 16–19** (Exp 7, 8), matching the persistent dark band in the drift heatmap (Exp 4). The zone is broad and graded, so a *narrow* protected band won't recover the model. **But position is a marginal-cost map, not a recipe** — quantizing all the "cheap" layers at once (Exp 9) still lands at 0.272, so **layer count / total budget dominates position**. Use the U-shape to *allocate bits*, not to pick a layer subset.
5. Compare **only within equal window size** — layer count dominates the absolute score.

---

## Do next — goal: max compression at GSM8K ≥ 0.42

**Target = 0.42 is the Bonsai competitor model's GSM8K.** Goal: match or beat it at maximum compression.

**Where the bar sits.** Uniform 1-bit holds 0.42 only at *low* compression — 7 robust layers (0:7 = 0.420, 21:28 = 0.452). Stacking 12 layers (Exp 9) already drops to 0.272. So position alone caps out below the goal at real compression; more compression @ 0.42 requires spending bits, not just picking layers.

1. **Cheapest-layers uniform-1bit — no code, run now.** Quantize only the two cheapest 4-layer windows: `--quant_layers "0,1,2,3,24,25,26,27"` (8 layers). Fine sweep says these cost least (0–3 = 0.644, 24–27 = 0.684). Likely ≥0.42 — sets the best no-code reference before the code change, and beats Exp 9 by dropping the costly 4–7 window.
2. **Variable bit-width per layer — the main lever for max compression @ 0.42.** *Needs code change.* Allocate bits by fragility (the fine sweep *is* the map): ends 0–7 / 24–27 at <1 bit, middle 8–23 higher; minimize average bpw subject to GSM8K ≥ 0.42. Thread a `bits_per_layer` map through `NanoQuantConfigDataclass` → `calculate_ranks` → `compress_block_recon`. Open question: allocation rule (activation error / GSM8K sensitivity / learned budget).
3. **Bit-width sweep.** `run_bpw_sweep_experiment.sh` — whole model at bits 0.8 / 1.0 / 4.0 / 8.0 (NanoQuant `bits` = continuous low-rank/bpw knob). Maps the cost/quality curve and calibrates the per-layer budget for #2.

_Compare all of the above only within equal bit-budget — layer count and bpw both dominate the absolute score. Scripts written and syntax-checked; #2 pending the code change._

---

<details>
<summary>Housekeeping notes</summary>

**Hygiene tasks:**
- Regenerate charts anytime: `python3 gen_charts.py` → rebuilds all 6 PNGs from raw JSONs.

**Environment / data notes:**
- `results/` nests as `results/results/…` (docker mount artifact); new runs write `results/<run_name>/`.
- `src/nanoquant/` edits need `docker compose build` before the next run (package installed non-editable).
- Old reports archived in `archive/`.

</details>

_NanoQuant · Qwen3-1.7B 1-bit study · consolidated 2026-07-21_

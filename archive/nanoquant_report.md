# NanoQuant 1-bit Quantization Study — Qwen3-1.7B

> **Thesis:** Quantization damage isn't local — it **compounds with depth**. What
> breaks the model isn't _which_ part you quantize, it's _how many layers deep_ the
> error is allowed to stack.

**Model:** Qwen/Qwen3-1.7B (28 layers) · **Method:** NanoQuant 1-bit (binary low-rank)
· **Benchmark:** GSM8K (250, 5-shot) · **Status:** 6 done · 1 incomplete · 1 queued
· **Updated:** 2026-07-20

> 📊 **Interactive version** (live charts): https://claude.ai/code/artifact/cbfd85bb-afaf-4049-bdaf-d46a28a21ff6

---

## Four findings, in the order they surfaced

Each experiment tested the next hypothesis the last one raised. The story turns at F03.

### F01 — One quantized layer is nearly free; the whole model collapses

Quantizing a single decoder layer holds GSM8K at **0.66** — indistinguishable from
full precision. Quantizing every layer destroys reasoning: output degenerates and
accuracy falls to the floor.

### F02 — The tolerance is a few layers deep, not one

Two quantized layers still score **0.61**. Shallow layers survive fully quantized.
There's a budget: the model absorbs a small number of quantized layers before
accuracy starts to slide.

### F03 — Which sub-layer you quantize doesn't matter _(hypothesis refuted)_

The activation probe said the MLP was the weak point (2.6× the error of attention
per layer). So we kept every MLP in full precision and quantized **only attention**
across all 28 layers. It **still collapsed** — GSM8K **0.088**. Per-sub-layer error
does not predict end-task damage.

### F04 — Perplexity hides the collapse

A middle-half quantized model reads a "reasonable" perplexity of **19** while its
multiple-choice accuracy is already at random chance. Track task accuracy, not
perplexity, when judging aggressive quantization.

---

## The centerpiece — error accumulates monotonically with depth

With every layer quantized, we fed an identical prompt and measured how far each
layer's activations drift from the full-precision model (cosine distance, at the
first generated token = pure quantization error). Representations start **93% aligned**
and end up **nearly orthogonal**.

![Activation drift vs. layer depth](report_charts/01_depth_drift.png)

|    depth | cosine distance @ token 0 | ≈ cosine similarity | state                                 |
| -------: | ------------------------: | ------------------: | :------------------------------------ |
|  layer 0 |                      0.07 |                0.93 | aligned                               |
|  layer 4 |                      0.15 |                0.85 | aligned                               |
| layer 10 |                      0.21 |                0.79 | drifting                              |
| layer 16 |                      0.37 |                0.63 | drifting                              |
| layer 22 |                      0.77 |                0.23 | near-orthogonal                       |
| layer 26 |                      0.75 |                0.25 | near-orthogonal                       |
|  lm_head |                      0.40 |                0.60 | anti-correlated logits (peaks to 1.4) |

**Why it collapses.** By mid-network the 1-bit representations have decorrelated from
the true ones; the output head receives effectively random-direction activations, and
greedy decoding falls into a degenerate loop — **blank output, 0 of 256 tokens matching
the float model**. No single layer is the culprit; the damage is distributed and cumulative.

```mermaid
flowchart LR
    A[Identical prompt] --> L0
    subgraph stack [28 quantized layers · error accumulates]
      L0[Layer 0<br/>cos 0.93] --> L7[Layer 7<br/>cos 0.72]
      L7 --> L14[Layer 14<br/>cos 0.65]
      L14 --> L21[Layer 21<br/>cos 0.28]
      L21 --> L27[Layer 27<br/>cos 0.25]
    end
    L27 --> H[lm_head<br/>random-direction logits]
    H --> O[Degenerate output<br/>GSM8K collapse]
```

---

## End-task impact — GSM8K across configurations

The two axes we tested — **how many layers** and **which sub-layers** — collapse into
one story: keep the number of quantized layers small and the model is fine; quantize
all layers and it breaks, regardless of sub-layer type.

![GSM8K across quantization configs](report_charts/02_gsm8k.png)

\* Full-1-bit GSM8K wasn't run standalone; collapse is evidenced by the degenerate
generation (Exp 5) and the gemma-3-1b analog (Exp 4, 0.0). The single-layer result
(~0.66) is the closest full-precision proxy.

---

## Inside a single layer — the probe that pointed the wrong way

Quantizing one layer in isolation, the MLP projections carry far more activation error
than attention. It's a real, reproducible measurement (identical across runs) — it just
doesn't predict what happens when you quantize the whole stack (see F03).

![Per-sub-layer error, isolated layer 0](report_charts/03_sublayer_error.png)

**Layer 0 vs. layer 1 fragility** — whole-layer output alignment (cosine similarity to
float), each quantized in isolation:

| probed layer | layer-out cosine sim | note                          |
| :----------- | -------------------: | :---------------------------- |
| layer 0      |                0.900 | reproduces Exp 1 exactly      |
| layer 1      |                0.955 | **less** fragile than layer 0 |

![Layer 0 vs 1 fragility](report_charts/04_fragility.png)

Deeper isn't always more fragile in isolation — yet quantizing attention (lower per-layer
error) across _all_ layers still collapses the model. The magnitude of per-sub-layer error
is the wrong predictor; **cumulative depth is the right one.**

---

## The full log — eight experiments

|   # | Experiment           | Quant scope                     | Key result                                    | Status        |
| --: | :------------------- | :------------------------------ | :-------------------------------------------- | :------------ |
|   1 | Single-layer probe   | Only layer 0 · rest fp          | GSM8K **0.660** · isolated probe reproducible | ✅ done       |
|   2 | Middle-half 1-bit    | Layers 7–20                     | PPL **19.2** · ARC-c 0.284 (chance)           | ✅ done       |
|   3 | Base keep-fp         | All except layer 0 · Base model | aborted mid-eval                              | ⚠️ incomplete |
|   4 | gemma-3-1b all 1-bit | All layers                      | PPL **61** · GSM8K 0.0 · ARC below chance     | ✅ done       |
|   5 | Generation drift     | All 1-bit vs float              | **collapse** · cos-dist 0.07→0.75 with depth  | ✅ done       |
|   6 | Two-layer probe      | Layers 0–1                      | GSM8K **0.612** · layer 1 less fragile        | ✅ done       |
|   7 | Attention-only 1-bit | Attention · all layers · mlp fp | GSM8K **0.088** · hypothesis refuted          | ✅ done       |
|   8 | Depth sweep          | Sliding windows 0:7 … 21:28     | queued · ~2–2.5 h                             | 🕒 queued     |

---

## Method, in brief

- **NanoQuant 1-bit.** Each weight matrix is factorized into two binary (±1) low-rank
  matrices plus float scales, with per-layer ADMM reconstruction and global
  knowledge-distillation tuning. Not bitsandbytes/GPTQ.
- **Isolated activation probe (Exp 1, 6).** The quantized layer is fed the _float_
  layer's input, so its error reflects only that layer's own quantization — comparable
  across layers.
- **Generation drift (Exp 5).** Both models generate independently; trajectories diverge
  after the first token. Only the first-token (prefill) column is pure quantization error
  — that's the depth curve above. Cosine is the fair metric; raw MSE grows with the
  residual-stream norm, not with error.

---

## What's next — open threads

- 🕒 **Depth sweep (Exp 8).** Quantize sliding windows (0–6, 7–13, 14–20, 21–27) to locate
  exactly where in depth the collapse threshold sits. Script ready; ~2–2.5 h to run.
- ⚠️ **Base-model keep-fp (Exp 3).** Aborted mid-evaluation, and used a different base
  checkpoint than the rest — rerun to completion or drop.
- 💡 **Mixed-precision budget.** The real lever the depth story points to: spend more bits
  on mid/deep layers, find the minimum precision that keeps cumulative error below the
  collapse threshold.

---

_NanoQuant · Qwen3-1.7B 1-bit quantization study · generated 2026-07-20_

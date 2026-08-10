# NanoQuant on Qwen3-1.7B — how much of a small model can go to 1 bit?

_19 experiments, Jul 10 – Jul 30 2026. Consolidated 2026-08-04._

- **Method.** NanoQuant replaces a linear layer's weight matrix with a product of binary (±1)
  low-rank factors, then repairs the damage: ADMM solves for the factors against calibration
  activations, followed by two tuning rounds (per-layer, then whole-model knowledge distillation
  against the fp teacher).
- **`--bits` is a rank budget, not a bit width.** At `bits=1.0` a quantized layer stores ~0.99
  bits per weight once the ±1 factors are packed.
- **The question.** On a 1.7B model, how many layers can be pushed to 1 bit before math ability
  collapses, and where do the remaining bits have to go?
- **The bar.** GSM8K ≥ 0.42, which is what Bonsai reports at comparable compression.
- **Scope.** Everything below is Qwen/Qwen3-1.7B (28 decoder blocks, 7 linear layers each)
  unless a row says otherwise.

---

## Where things stand

| Config                                         |     GSM8K strict | Decoder bpw |   Whole model | Reading                      |
| ---------------------------------------------- | ---------------: | ----------: | ------------: | ---------------------------- |
| fp16 baseline                                  |            0.700 |       16.00 |   3 281.7 MiB | reference                    |
| 24/28 blocks 1-bit, 4 blocks **bf16** (Exp 13) | **0.472** ±0.032 |        3.13 |   1 119.7 MiB | best accuracy over target    |
| 24/28 blocks 1-bit, 4 blocks **INT4** (Exp 19) | **0.448** ±0.032 |    **1.45** | **837.7 MiB** | best compression over target |
| 28/28 blocks 1-bit, nothing spared             |             ~0 † |        0.99 |     759.4 MiB | collapse                     |

† Not measured end-task on Qwen3 — see the budget curve for exactly what evidence exists.

Two results carry the study.

**1. The whole model can be quantized. No layer needs full precision, but four of them need
more than one bit.**

- Exp 19 sends blocks 16–19 to group-wise INT4 (4.25 bpw) instead of sparing them at bf16, and
  loses 0.024 GSM8K against ±0.032 stderr — nothing the benchmark can resolve.
- That buys a 2.16× cut in decoder storage: 3.13 → 1.45 bpw, 526 → 244 MiB.
- The requirement is a _bit-width floor on a few blocks_, not full precision anywhere.

**2. Every benchmark outside the calibration domain says the checkpoint is worse than GSM8K
claims, and one says it is destroyed.**

| Benchmark (Exp 13 checkpoint)             |   fp16 |  1-bit | retention |
| ----------------------------------------- | -----: | -----: | --------: |
| GSM8K (250, 5-shot, strict)               |  0.700 |  0.472 | **0.674** |
| Minerva MATH (1 750, 4-shot, math_verify) | 0.3903 | 0.1291 | **0.331** |
| HumanEval (164, pass@1)                   |  0.378 |  0.000 | **0.000** |

- GSM8K is short-chain _and_ it is the calibration domain, which makes it the most flattering
  measurement available here.
- Retention falls as the task moves away from that domain: 67% on grade-school math, 33% on
  competition math, 0% on code.
- Every ranking in this report is a GSM8K ranking. They are valid for _relative_ comparison
  between configurations; none is a statement about general capability.

![Every headline 1-bit run, ranked by GSM8K strict](report_charts/09_master_gsm8k.png)

---

## Setup, and how to read the numbers

**Model and method**

- Qwen3-1.7B, 28 blocks × 7 linear layers (q/k/v/o, gate/up/down).
- 1.41 B decoder weights, plus 0.31 B in the tied embedding table, which is never quantized.
- Quantization is per-block and sequential: block _i_ is compressed against activations from the
  already-compressed blocks below it, and cumulative wikitext perplexity is printed after each
  block.

**Calibration**

- 128 samples × 2048 tokens.
- `--calib_dataset` ∈ {`wikitext2`, `c4`, `openwebmath`, `proofpile`, `gsm8k`, `metamathqa`,
  `orca_math`, and for code `mbpp`, `magicoder`, `evol_codealpaca`, `python_code`}.
- Comma-separated names mix sources in equal shares (`magicoder,metamathqa` = half code windows,
  half math).
- Nearly every run after Exp 9 uses `metamathqa`.

**Benchmarks**

- _GSM8K_ — 250 problems, 5-shot, lm-eval. fp16 baseline 0.700. Stderr at n=250 is ~±0.03, so
  differences under ~0.06 are noise.
- _Minerva MATH_ — 7 subtasks × 250 = 1 750 problems, 4-shot, sympy-checked. fp16 baseline
  0.3903 (`math_verify`) / 0.3091 (`exact_match`).
- _HumanEval_ — all 164 problems, pass@1 with real code execution (`HF_ALLOW_CODE_EVAL=1`,
  `confirm_run_unsafe_code=True`). fp16 baseline 0.378.
- _wikitext2 perplexity_ — printed per block during compression. Diagnostic only.

**Rules that keep comparisons honest** — each exists because a run in this study violated it and
produced a wrong conclusion:

1. **Compare only within the same calibration set and the same quantized-layer count.** Both
   dominate the score more than anything else being varied.
2. **`strict` vs `flex`.** GSM8K's strict match requires the `#### N` form, so a gap between
   strict and flexible-extract means the model still reaches the right number but has lost the
   output format — format damage, not reasoning damage.
3. **Never compare absolute perplexity across different base models or transforms.** Normalize
   each run to its own block-0 perplexity and compare degradation factors; absolute PPL ranked
   the QuantX bases exactly backwards (finding 4).
4. **Per-block perplexity is not reproducible to better than ~15%.** Exp 13 and Exp 19 quantize
   block 0 identically, same seed and calibration set, and report 19.70 vs 22.40. Read
   trajectories and ratios, never individual values.
5. **No single metric detects capability collapse.** Perplexity misses it (finding 5a) and so
   does one task (finding 5b).

---

## Findings

### 1. Calibration domain is the largest single lever

- Changing only `--calib_dataset` from `wikitext2` to `metamathqa`, at identical scope, bit budget
  and tuning, moved a 12-layer configuration from **0.272 to 0.680** (Exp 9 → 10).
- In the 4-layer fine sweep the same swap lifted every window; the worst one, layers 16–19, went
  from 0.120 to 0.640.
- **Mechanism.** ADMM and both tuning stages minimize reconstruction error _on the activations
  they are shown_. Calibrating on Wikipedia prose and then asking for arithmetic reconstructs the
  wrong subspace. Nothing about the compressed representation changed here — only what it was
  fitted to.
- **Caveat, as important as the result.** MetaMathQA derives from the GSM8K _train_ split. It is
  disjoint from the test set but distribution-close, so part of the 0.4 gain is task adaptation
  rather than better compression. Fair for a max-compression goal on a known task; not fair to
  quote against general baselines.
- **The lever cuts both ways.** Fitting reconstruction to math activations is the likeliest reason
  the same checkpoint scores 0.000 on HumanEval (finding 5b). Domain choice is not free — it
  decides what survives.

![Calibration lever: wikitext2 vs MetaMathQA at the same quant scope](report_charts/06_calib_lever.png)

### 2. The number of quantized layers sets the score; which ones barely matters

- Every 4-layer window scores 0.556–0.720 — a spread of only 0.16 across the entire depth of the
  model (Exp 12).
- Quantizing 12 blocks at the "cheap" ends (0–7 and 24–27) scored _worse_ than quantizing 7 blocks
  in a robust window: 0.272 vs 0.420 under wikitext2 (Exp 9). Cheap layers are not cheap in bulk.
- Moving the four spared blocks from 16–19 to 12–15 changes the score by 0.020 against ±0.032
  stderr — indistinguishable (Exp 18).
- **The "fragile middle" was a calibration artifact.** Under wikitext2 the fine sweep showed a deep
  U with its trough at 16–19 (0.120). That U flattens under MetaMathQA, and the trough moves with
  window size — at 3-layer windows the worst band is 19–21, not 16–19 (Exp 7b). Both facts point
  at reconstruction on off-distribution activations rather than an intrinsic weak spot.
- **Where position still matters:** the bit-width floor of finding 3. Blocks 16–19 were chosen for
  INT4 because of the old trough result, and no other choice has been tested in that role.

![Fine sweep per window: wikitext2 vs MetaMathQA](report_charts/08_fine_sweep_lines.png)
![Anchor position is interchangeable](report_charts/12_anchor_position.png)

### 3. The model needs a bit-width floor, not full precision — INT4 anchors work

The newest and most useful result.

- Quantizing all 28 blocks to 1 bit destroys the model; sparing any four at bf16 recovers 0.472.
- **bf16 is an absurdly expensive way to spare a block.** Four bf16 blocks are 14% of decoder
  weights carrying **73% of decoder bits** — 16 bits next to 1 bit swamps the accounting. The
  "1-bit model" was really a 3.13 bpw model, and almost three-quarters of that was the anchor.
- **Exp 19 sends those same four blocks to group-wise INT4** (RTN, group size 128, 4.25 bpw),
  leaving nothing in full precision: **0.448 vs 0.472**, a 0.024 gap against ±0.032 stderr on each
  side, at less than half the decoder storage.

|                                |   Exp 13 (bf16 anchor) |     Exp 19 (INT4 anchor) |
| ------------------------------ | ---------------------: | -----------------------: |
| GSM8K strict                   |           0.472 ±0.032 |             0.448 ±0.032 |
| 24 one-bit blocks, stored      |              142.0 MiB |                142.0 MiB |
| 4 anchor blocks, stored        |              384.0 MiB |                102.0 MiB |
| anchor share of decoder bits   |                  73.0% |                    41.8% |
| decoder                        |   526.0 MiB · 3.13 bpw | **244.0 MiB · 1.45 bpw** |
| whole model (incl. embeddings) | 1 119.7 MiB · 5.46 bpw | **837.7 MiB · 4.08 bpw** |
| end-to-end PPL degradation     |                   ×8.2 |                     ×8.4 |

- **The per-block PPL trace shows how little the INT4 anchor costs.** Exp 13's curve is exactly
  flat across blocks 16–19 because those blocks are untouched; Exp 19's rises ~1% per INT4 block,
  ~4% over all four. From block 20 on, the two curves run parallel with that small offset, ending
  at ×8.4 vs ×8.2.
- **Why an INT4 block can stand in for a bf16 one.** The anchor's job is to keep the residual
  stream on-distribution so error from the 1-bit blocks does not compound into directions the
  lm_head cannot read. INT4 at 128-wide groups has ~0.011 normalized weight error per layer, small
  enough that the block still behaves like the original. A 1-bit block does not, however much
  reconstruction is applied.
- **Untested:** whether fewer than four anchor blocks suffice, and whether 2- or 3-bit anchors
  work. The floor is somewhere between 1 and 4 bits and nothing here pins it down. Both are cheap
  runs and both are in Next.
- **Correctness of the INT4 path is tested, not inferred from the score.** Two CPU-only scripts:
  `verify_int4.py` (pack/unpack round-trip, group-size derivation, layer resolution, two
  regression tests for known landmines) and `verify_int4_roundtrip.py` (mixed-precision checkpoint
  save/load on a synthetic model — the one check that catches missing-key silence, nibble-order
  mismatch and group-size mis-derivation together).

![INT4 anchor vs bf16 anchor: accuracy, bit cost, and per-block PPL](report_charts/14_int4_anchor.png)

### 4. Pre-transforming the base with QuantX makes things worse

QuantX applies scaling or Hadamard rotation before quantization, which helps uniform quantizers by
flattening outliers. It does not help this one. Same recipe as Exp 13 in every respect; only the
input model changed:

| Base                         | GSM8K strict |  flex | strict/flex gap | PPL degradation |
| ---------------------------- | -----------: | ----: | --------------: | --------------: |
| stock fp Qwen3-1.7B (Exp 13) |    **0.472** | 0.472 |           0.000 |            ×8.2 |
| QuantX **scaled** (Exp 16)   |        0.372 | 0.444 |           0.072 |            ×9.6 |
| QuantX **rotated** (Exp 17)  |        0.328 | 0.384 |           0.056 |           ×14.3 |

- **Both transforms lose ground, rotation more than scaling.** Neither clears 0.42 on strict. On
  flexible extraction, scaled is within noise of stock (0.444 vs 0.472 against ±0.045 on the
  difference) while rotated is about 2σ down.
- **Output format degrades before reasoning does.** Stock has strict exactly equal to flex; both
  transformed bases open a gap, meaning the model still computes the right answer but stops
  emitting it in the `#### N` form. A pipeline scoring only flexible extraction would under-report
  this damage.
- **The scaled model's low absolute perplexity is a trap.** Its final wikitext PPL is 112.8 against
  stock's 162.0 — apparently better. But it also _starts_ lower (11.8 vs 19.7), because scaling
  changes the weight space before any quantization. Normalize to each run's own block-0 value and
  the order flips to match GSM8K exactly: ×8.2 stock < ×9.6 scaled < ×14.3 rotated.
- **Conclusion.** QuantX's front-end and NanoQuant's reconstruction are not complementary — the
  transform spends the headroom ADMM and KD would otherwise use. Branch closed.

![Base transform comparison: GSM8K and relative PPL degradation](report_charts/11_base_transform.png)

### 5a. Perplexity does not see collapse

- Exp 2 quantized the middle half and read wikitext PPL 19.22 — a number that looks like mild
  damage. ARC-challenge on the same checkpoint was at random chance.
- **Why.** Perplexity averages next-token predictions dominated by easy tokens; multi-step
  reasoning is a thin tail it barely weighs.
- **Use it for one thing only:** tracking _relative_ damage across blocks within a single run.

### 5b. GSM8K does not see it either — retention is 67% / 33% / 0% depending on the benchmark

- The same lesson one level up: a _task_ score can flatter a configuration the way perplexity does.
  All three rows are the same Exp 13 checkpoint against matched fp16 baselines.

| Benchmark                                 |   fp16 | 1-bit (24/28) | retention |
| ----------------------------------------- | -----: | ------------: | --------: |
| GSM8K (250, 5-shot, strict)               |  0.700 |         0.472 | **0.674** |
| Minerva MATH (1 750, 4-shot, math_verify) | 0.3903 |        0.1291 | **0.331** |
| HumanEval (164, pass@1)                   |  0.378 |         0.000 | **0.000** |

- **The Minerva gap is not sampling noise** — 1 750 problems, and the two intervals are roughly 15
  stderr apart.
- **HumanEval is a total loss, and it is a real measurement rather than a harness fault.** The same
  code path scores fp16 at 0.378 with execution enabled, so a wiring bug would have zeroed both
  sides. See the HumanEval push in Next for what to do about it.
- **Two structural reasons GSM8K reads high:**
  - _It is the calibration domain._ MetaMathQA is GSM8K-style, so reconstruction is optimized on
    the exact distribution GSM8K tests. Finding 1 shows how big that lever is; the flip side is
    that in-domain scores are the ones it flatters most.
  - _It is short-chain._ Retention degrades with reasoning depth: ~0.43 on prealgebra, ~0.19–0.26
    on number theory, precalculus and intermediate algebra.
- **The difficulty gradient is systematic, not anecdotal.** Retention across the seven Minerva
  subtasks tracks the dense model's own score on each at r = 0.82.
- **Quantization steepens an existing slope rather than creating one.** fp16 itself falls from
  0.660 on prealgebra to 0.152 on intermediate algebra; the easy:hard spread is 4.3× dense and
  7.1× at 1 bit.
- **Practical consequence.** The 0.42 bar is a GSM8K bar only, any configuration decision made on
  GSM8K should be re-checked on Minerva before shipping, and nothing here should be presented as a
  general-purpose compressed model. Both fp16 denominators are measured already, so each re-check
  costs one eval run.

![Minerva MATH per subtask, and retention vs subtask difficulty](report_charts/13_minerva.png)

### 6. Code calibration is the only thing that moves HumanEval — and it costs everything else

Finding 1 said the calibration domain is the largest lever. Code is where that turns into a
problem rather than a win: the lever works, but at 1 bit the two domains appear to be mutually
exclusive rather than additive.

| Calibration | Anchor | HumanEval pass@1 | GSM8K strict | wikitext PPL |
| ----------- | ------ | ---------------: | -----------: | -----------: |
| — (fp16 dense) | — | **0.378** | 0.700 | — |
| **Bonsai** (competitor) | — | **0.323** | — | — |
| wikitext2 | bf16 | 0.000 | — | — |
| metamathqa (Exp 13) | bf16 | 0.000 | **0.472** | 162 |
| metamathqa (Exp 19) | INT4 | 0.000 | 0.448 | 189 |
| magicoder (Exp 20) | INT4 | 0.043 | 0.008 | 504 |
| magicoder_code (Exp 21) | bf16 | **0.067** | 0.000 | 385 |

- **Every non-code calibration scores exactly 0.000; both code sets score above zero.** Same
  quantizer, same scope, same bits — so the domain lever is as real on code as it was on math.
- **It is not a trade, it is damage.** A specialization trade would cost GSM8K some accuracy and
  leave perplexity roughly flat. Instead wikitext PPL runs 2.4–2.7× the math-calibrated equivalent
  at matched scope, and GSM8K goes to zero. Pure code is a narrow activation distribution —
  punctuation, identifiers, indentation, almost no prose — so the reconstruction fits statistics
  that generalize nowhere. **Single-domain code calibration is a dead end; the open question is the
  mix ratio.**
- **The gap to Bonsai is 5×, and most of it is capability rather than formatting.** Of the 164
  completions from the best run, 105 are stubs (`pass` / `# your code here`) and of the 59 that
  commit to a real implementation, 48 are wrong. fp16 gets 0.378 on the same prompts.
- **One caveat on all HumanEval numbers here:** the model restates the function signature on
  164/164 completions instead of continuing the body. That is survivable under this metric —
  Python's second definition wins, and 11 such completions passed — but it means these scores are
  a lower bound for a harness that extracts the function body (as bigcode-evaluation-harness does).
  Comparisons against fp16 0.378 and Bonsai 0.323 are like-for-like because all three go through
  this same strict path.

![HumanEval by calibration domain, and the GSM8K trade](report_charts/15_humaneval.png)

---

## Budget curve

- Under MetaMathQA calibration, GSM8K falls smoothly with the number of 1-bit blocks.
- Four blocks held above 1 bit keep the score over target at 86% of blocks binarized.
- With nothing held above 1 bit, the model dies.

| Blocks 1-bit | Rest           |     GSM8K | Source                                                                             |
| -----------: | :------------- | --------: | :--------------------------------------------------------------------------------- |
|       0 / 28 | all fp         | **0.700** | baseline                                                                           |
|       1 / 28 | 27 fp          |     0.660 | Exp 1 — one layer is essentially free (**wikitext2**, the only non-metamathqa row) |
|       4 / 28 | 24 fp          | **0.720** | Exp 12, blocks 0–3 — at or above fp within noise                                   |
|      12 / 28 | 16 fp          | **0.680** | Exp 10 — near-fp at 43% coverage                                                   |
|      24 / 28 | 4 bf16         | **0.472** | Exp 13 — best accuracy                                                             |
|      24 / 28 | 4 bf16 (moved) | **0.452** | Exp 18 — position interchangeable                                                  |
|      24 / 28 | 4 **INT4**     | **0.448** | Exp 19 — best compression                                                          |
|      28 / 28 | nothing        |     0.048 | Exp 13b — collapse, but measured on **gemma-3-1b**                                 |

**The zero-anchor row is the weakest evidence in this report.**

- The only all-1-bit GSM8K number is gemma-3-1b (Exp 13b: 0.048, PPL 306).
- No Qwen3-1.7B all-1-bit GSM8K run exists; the Qwen3 evidence is the generation-drift probe
  (Exp 4), which is qualitative.
- So "a bit-width floor is mandatory" is strongly indicated across two models and two calibration
  sets, but not measured end-task on Qwen3. Closing that gap is one cheap run and it is in Next.

![Budget curve under MetaMathQA calibration](report_charts/10_budget_curve.png)

---

## What collapse looks like without a floor

- All-blocks quantization produces a degenerate model, not a degraded one: the lm_head receives
  near-random directions and greedy decoding loops on newlines.
- **0 of 256 generated tokens match the float model** (Exp 4).
- Divergence concentrates in a deep band around blocks 15–21 and in the final block, and never
  recovers within a generation.
- Calibration cannot rescue it: MetaMathQA lifted gemma's all-1-bit score from 0.000 to 0.048,
  which is the difference between dead and dead.
- **Mechanism — compounding.** Each 1-bit block leaves residual error in the stream. With every
  block quantized there is nothing left that maps its input to a faithful output, so error
  accumulates monotonically instead of being absorbed. A block with enough bits to behave like the
  original — bf16 or INT4 — resets that accumulation.

![Cosine similarity: layer depth × generation token](report_charts/01_similarity_heatmap.png)
![GSM8K across early configs](report_charts/02_gsm8k.png)

---

## What a "1-bit model" actually costs on disk and in RAM

Bits-per-weight claims are easy to mis-state, so two distinctions stay separate here. Numbers come
from the accounting table printed at the end of each run (`compute_model_bits`); Exp 13 predates
that table, so its anchor cost is computed — 201 326 592 weights × 2 bytes = 384.0 MiB exactly,
not an estimate.

**Decoder vs whole model**

- The tied embedding table is 311 M weights, never quantized, 593.7 MiB at bf16.
- At 1.45 bpw in the decoder, embeddings are **71% of the checkpoint**.
- Whole-model bpw for the best configuration is therefore 4.08, not 1.45.
- Further decoder compression now buys very little; the next real win is embedding quantization,
  which this study has not touched.

|                         |            fp16 |   Exp 13 (bf16 anchor) | Exp 19 (INT4 anchor) |
| ----------------------- | --------------: | ---------------------: | -------------------: |
| decoder, stored         |     2 688.0 MiB |       526.0 MiB (5.1×) |    244.0 MiB (11.0×) |
| embeddings + norms      |       593.7 MiB |              593.7 MiB |            593.7 MiB |
| **whole model, stored** | **3 281.7 MiB** | **1 119.7 MiB (2.9×)** | **837.7 MiB (3.9×)** |

**Stored vs runtime**

- The binary factors are unpacked to bf16 ±1 at load time, so the 1-bit path's compression is
  currently **file-only**: those 24 blocks occupy 142 MiB on disk and 2 245.8 MiB resident
  (~15.6 bpw).
- Whole-model resident memory is 2 941.5 MiB for Exp 19 against fp16's 3 281.7 MiB — a 1.12×
  saving, not 3.9×.
- Realizing the storage win at inference needs a packed kernel, which does not exist in this repo.
- **INT4 is the exception:** `qweight` stays packed in RAM, so its 4.25 bpw is real at runtime.
  That is a second reason to prefer INT4 anchors over bf16 ones.

---

## Complete run log

### A. Every GSM8K-scored run, ranked

All 33 runs that produced a GSM8K number, sorted by strict match. **Bold** clears the 0.42 target.
Compare rows only within the same calibration set _and_ the same quantized-layer count.

| Exp    | Scope                                        | Base               |       1-bit blocks | Calib      |    strict |  flex | ±stderr |
| ------ | -------------------------------------------- | ------------------ | -----------------: | ---------- | --------: | ----: | ------: |
| 12     | 1-bit 0–3 (4L)                               | stock fp           |         4/28 (14%) | metamathqa | **0.720** | 0.720 |  ±0.028 |
| 8      | 1-bit 24–27 (4L)                             | stock fp           |         4/28 (14%) | wikitext2  | **0.684** | 0.692 |  ±0.029 |
| 10     | 1-bit ends, keep 8–23 fp                     | stock fp           |        12/28 (43%) | metamathqa | **0.680** | 0.688 |  ±0.030 |
| 12     | 1-bit 4–7 (4L)                               | stock fp           |         4/28 (14%) | metamathqa | **0.676** | 0.676 |  ±0.030 |
| 12     | 1-bit 24–27 (4L)                             | stock fp           |         4/28 (14%) | metamathqa | **0.668** | 0.664 |  ±0.030 |
| 1      | 1-bit block 0 only                           | stock fp           |          1/28 (4%) | wikitext2  | **0.660** | 0.652 |  ±0.030 |
| 8      | 1-bit 0–3 (4L)                               | stock fp           |         4/28 (14%) | wikitext2  | **0.644** | 0.644 |  ±0.030 |
| 12     | 1-bit 16–19 (4L)                             | stock fp           |         4/28 (14%) | metamathqa | **0.640** | 0.640 |  ±0.030 |
| 12     | 1-bit 8–11 (4L)                              | stock fp           |         4/28 (14%) | metamathqa | **0.632** | 0.632 |  ±0.031 |
| 12     | 1-bit 20–23 (4L)                             | stock fp           |         4/28 (14%) | metamathqa | **0.620** | 0.620 |  ±0.031 |
| 5      | 1-bit 0–1 (2L)                               | stock fp           |          2/28 (7%) | wikitext2  | **0.612** | 0.612 |  ±0.031 |
| 12     | 1-bit 12–15 (4L)                             | stock fp           |         4/28 (14%) | metamathqa | **0.556** | 0.560 |  ±0.031 |
| 7b     | 1-bit 7–9 (3L)                               | stock fp           |         3/28 (11%) | wikitext2  | **0.556** | 0.556 |  ±0.031 |
| 8      | 1-bit 4–7 (4L)                               | stock fp           |         4/28 (14%) | wikitext2  | **0.528** | 0.528 |  ±0.032 |
| **13** | **1-bit 24/28, keep 16–19 bf16**             | stock fp           |    **24/28 (86%)** | metamathqa | **0.472** | 0.472 |  ±0.032 |
| 7      | 1-bit 21–27 (7L)                             | stock fp           |         7/28 (25%) | wikitext2  | **0.452** | 0.444 |  ±0.032 |
| 18     | 1-bit 24/28, keep 12–15 bf16                 | stock fp           |        24/28 (86%) | metamathqa | **0.452** | 0.452 |  ±0.032 |
| **19** | **1-bit 24/28, INT4 16–19 (nothing spared)** | stock fp           | **24/28 + 4 INT4** | metamathqa | **0.448** | 0.448 |  ±0.032 |
| 7b     | 1-bit 10–12 (3L)                             | stock fp           |         3/28 (11%) | wikitext2  | **0.428** | 0.428 |  ±0.031 |
| 7      | 1-bit 0–6 (7L)                               | stock fp           |         7/28 (25%) | wikitext2  | **0.420** | 0.420 |  ±0.031 |
| 8      | 1-bit 8–11 (4L)                              | stock fp           |         4/28 (14%) | wikitext2  |     0.392 | 0.392 |  ±0.031 |
| 7b     | 1-bit 13–15 (3L)                             | stock fp           |         3/28 (11%) | wikitext2  |     0.372 | 0.372 |  ±0.031 |
| 16     | 1-bit 24/28, keep 16–19 bf16                 | **QuantX-scaled**  |        24/28 (86%) | metamathqa |     0.372 | 0.444 |  ±0.031 |
| 17     | 1-bit 24/28, keep 16–19 bf16                 | **QuantX-rotated** |        24/28 (86%) | metamathqa |     0.328 | 0.384 |  ±0.030 |
| 7b     | 1-bit 16–18 (3L)                             | stock fp           |         3/28 (11%) | wikitext2  |     0.320 | 0.308 |  ±0.030 |
| 9      | 1-bit ends, keep 8–23 fp                     | stock fp           |        12/28 (43%) | wikitext2  |     0.272 | 0.280 |  ±0.028 |
| 8      | 1-bit 12–15 (4L)                             | stock fp           |         4/28 (14%) | wikitext2  |     0.268 | 0.272 |  ±0.028 |
| 7b     | 1-bit 19–21 (3L)                             | stock fp           |         3/28 (11%) | wikitext2  |     0.212 | 0.200 |  ±0.026 |
| 8      | 1-bit 20–23 (4L)                             | stock fp           |         4/28 (14%) | wikitext2  |     0.208 | 0.208 |  ±0.026 |
| 7      | 1-bit 7–13 (7L)                              | stock fp           |         7/28 (25%) | wikitext2  |     0.164 | 0.164 |  ±0.023 |
| 8      | 1-bit 16–19 (4L)                             | stock fp           |         4/28 (14%) | wikitext2  |     0.120 | 0.276 |  ±0.021 |
| 6      | 1-bit attention only, all 28 blocks          | stock fp           |       28/28 (100%) | wikitext2  |     0.088 | 0.112 |  ±0.018 |
| 7      | 1-bit 14–20 (7L)                             | stock fp           |         7/28 (25%) | wikitext2  |     0.024 | 0.036 |  ±0.010 |

### B. Runs with no GSM8K number

| #     | Scope                                        | Calib      | Result                                                                    | Status           |
| ----- | -------------------------------------------- | ---------- | ------------------------------------------------------------------------- | ---------------- |
| 2     | middle half (7–20)                           | wikitext2  | PPL 19.22, ARC-c at chance                                                | ✅               |
| 3     | **gemma-3-1b**, all 28 blocks                | wikitext2  | PPL 61.21, GSM8K 0.0                                                      | ✅               |
| 4     | all 1-bit vs fp, generation drift            | —          | 0/256 tokens match; dark band 15–21                                       | ✅               |
| 13b   | **gemma-3-1b**, all blocks                   | metamathqa | GSM8K 0.048, PPL 306                                                      | ✅               |
| 15    | Minerva MATH on the Exp 13 checkpoint, 7×250 | —          | 0.1069 em / 0.1291 mv                                                     | ✅               |
| 15-fp | same, fp16 baseline (`FP_ONLY=1`)            | —          | 0.3091 em / 0.3903 mv                                                     | ✅               |
| 11    | bpw sweep (0.8 / 0.9)                        | —          | script written, **not run**                                               | ⬜ todo          |
| 14    | HumanEval / MATH-500 / ASDiv eval-only       | —          | HumanEval **pass@1 0.000** (real); asdiv metric bug, math500 unregistered | ⚠️ partly broken |
| 20-fp | HumanEval fp16 baseline, 164 problems        | —          | **pass@1 0.378** — the retention denominator                              | ✅               |
| 20    | INT4 trough, code calibration                | magicoder  | HumanEval **0.043**, GSM8K 0.008, PPL 504 — template bug, see the HumanEval push | ⚠️ rerun |
| 21    | Exp 13 scope, clean code calibration         | magicoder_code | HumanEval **0.067**, GSM8K 0.000, PPL 385 — pure code calib confirmed harmful | ✅ |

<details>
<summary><b>Per-experiment detail</b></summary>

#### 1–6. Early diagnostics (Jul 10–19, wikitext2)

- **1. Block 0 only — 0.660.** One layer is essentially free. MLP `up_proj` carries most of the
  per-layer error, but block output stays at cosine 0.90 and downstream blocks absorb it.
- **5. Blocks 0–1 — 0.612.** A small budget is survivable; block 1 is less fragile than block 0.
- **6. Attention only, all 28 blocks — 0.088.** Refutes "the MLP is the weak point": sparing every
  MLP and binarizing every attention projection still collapses. Sub-layer choice does not predict
  end-task damage.
- **2. Middle half — PPL 19.22, ARC-c at chance.** Origin of finding 5a.
- **3 / 4. gemma all-1-bit, and the drift probe.** Full quantization is dead, not noisy.

#### 7, 7b, 8. Depth sweeps — where it breaks under wikitext2

- **Coarse 7-block windows:** 0–6 = 0.420 · 7–13 = 0.164 · 14–20 = **0.024** · 21–27 = 0.452.
- **Fine 4-block windows tiling all 28:** 0.644 / 0.528 / 0.392 / 0.268 / **0.120** / 0.208 /
  0.684 — trough at 16–19.
- **Exp 7b, 3-block windows across the mid band** (Jul 20): 7–9 = 0.556 · 10–12 = 0.428 ·
  13–15 = 0.372 · 16–18 = 0.320 · 19–21 = **0.212**. Monotonic decrease with the worst band at
  19–21, not 16–19 — the trough moves with window size, which first suggested the U-shape was a
  measurement artifact.
- Paths: `results/Qwen3-1.7B__layers{7_10,10_13,13_16,16_19,19_22}__1p0bit/`.

![Fine-window depth sweep](report_charts/05_fine_sweep.png)

#### 9. Protect the band, keep 8–23 fp — 0.272

- 12 blocks 1-bit at the ends, middle spared, wikitext2.
- Functional but below the 7-block window baseline (0.420), which established that stacked count
  costs more than any single window predicts.
- Path: `results/Qwen3-1.7B__keep8_23__1p0bit/`.

#### 10. Same scope, MetaMathQA — 0.680

- Only `--calib_dataset` changed against Exp 9; 2.5× the accuracy at identical compression.
- Path: `results/Qwen3-1.7B__keep8_23_metamathqa__1p0bit/`.

#### 12. Fine sweep under MetaMathQA — the U flattens

| window              | 0–3    | 4–7    | 8–11   | 12–15  | **16–19**  | 20–23  | 24–27  |
| ------------------- | ------ | ------ | ------ | ------ | ---------- | ------ | ------ |
| Exp 8 (wikitext2)   | 0.644  | 0.528  | 0.392  | 0.268  | **0.120**  | 0.208  | 0.684  |
| Exp 12 (metamathqa) | 0.720  | 0.676  | 0.632  | 0.556  | **0.640**  | 0.620  | 0.668  |
| Δ                   | +0.076 | +0.148 | +0.240 | +0.288 | **+0.520** | +0.412 | −0.016 |

- Gain scales with prior fragility — the robust ends barely move.
- No band worth protecting at 4-block scope.
- Paths: `results/Qwen3-1.7B__layers{0_4,…,24_28}_metamathqa__1p0bit/`.

#### 13. Majority quantize, keep only 16–19 — 0.472

- 24/28 blocks 1-bit (86%), trough spared at bf16, MetaMathQA.
- Doubling quantized blocks from 12 to 24 costs 0.680 → 0.472 and still clears target.
- The accuracy-best checkpoint, and the one evaluated on Minerva and HumanEval.
- Path: `results/Qwen3-1.7B__keep16_19_metamathqa__1p0bit/`.

#### 13b. All blocks 1-bit + MetaMathQA on gemma-3-1b — 0.048

- GSM8K 0.048, wikitext2 PPL 306, against 0.000 under wikitext2 calibration.
- Calibration domain cannot rescue a model with no bit-width floor.
- Still the only end-task measurement of the zero-floor case, and it is on the wrong model.
- Log: `logs/gemma-3-1b-it__all__1p0bit__metamathqa__20260723_083841.log`.

#### 16 / 17. QuantX-scaled and rotated bases — 0.372 and 0.328

- Input is a QuantX scaling-only or rotation-only Qwen3-1.7B checkpoint on the Lightning studio (a
  local directory, not a Hub id), bind-mounted read-only at the same absolute path inside the
  container.
- Scope and recipe identical to Exp 13 and to each other, so the scaled-vs-rotated comparison is
  clean.
- Rotated is worst on both metrics and degrades per-block PPL ×14.3 against stock's ×8.2 —
  rotation makes the residual stream _harder_ for ADMM to reconstruct at 1 bit, not easier.
- Together they answer Exp 16's open question: the loss is not specific to scaling, and the more
  aggressive transform costs more.
- Paths: `results/qwen3-1.7b-{scaled,rotated}__keep16_19_metamathqa__1p0bit/`.
- _Run note:_ Exp 16 pinned `--gsm8k_batch_size 8`; Exp 17 left it on `auto` (probed to 32). Batch
  size affects throughput, not the score, so the comparison stands — but pin it in future runs.

#### 18. Anchor position — keep 12–15 instead of 16–19 — 0.452

- Same as Exp 13 with the spared blocks moved: 0.452 vs 0.472 against ±0.032 on each, so
  statistically indistinguishable.
- The driver is the count of blocks held above 1 bit, not which ones.
- Path: `results/Qwen3-1.7B__keep12_15_metamathqa__1p0bit/`.

#### 19. INT4 anchor, nothing spared — 0.448

- `--quant_layers all --int4_layers 16,17,18,19 --int4_group_size 128 --int4_method rtn`,
  MetaMathQA, otherwise identical to Exp 13.
- Every block is quantized; blocks 16–19 land at 4.25 bpw instead of 16.
- GSM8K 0.448, strict = flex (no format damage).
- Decoder 1.453 bpw over 1.41 B weights, 244.0 MiB stored; whole model 4.085 bpw, 837.8 MiB.
- Per-layer INT4 reconstruction error ~0.010–0.013 normalized. Compression took 1 h 22 m on the
  studio GPU.
- **Three implementation traps, each of which would silently corrupt a result:**
  - `--int4_layers` takes precedence over `--quant_layers`, and an _empty_ `--int4_layers` means
    none — whereas an empty `--quant_layers` means all.
  - The INT4 config has to appear in the run name: `from_pretrained_quantize` returns early when
    the `.pt` already exists, so a colliding name loads a previous 1-bit checkpoint and reports it
    as an INT4 result.
  - The layer resolver treats `a:b` as half-open, so `16:19` would be three blocks — hence the
    explicit comma list.
- Path: `results/Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit/`.
- Log: `logs/Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit__20260730_122759.log`.

#### 14. Extra benchmarks — HumanEval real, MATH-500 and ASDiv broken

Eval-only runs against the Exp 13 and Exp 12 checkpoints.

- **HumanEval was mis-filed here as broken.** It ran to completion over all 164 problems and
  returned `pass@1 0.000`; fp16 scores 0.378 through the same path, so that zero is a real
  measurement of the checkpoint, not a wiring failure. See the HumanEval push in Next.
- **`math500` is not a registered lm-eval 0.4.12 task** —
  `Spec 'math500' is not a registered task/group/tag name or valid YAML path`. A task-name bug in
  `14_run_extra_benchmarks.sh`, not an extraction bug.
- **`asdiv` returns acc 0.0 / stderr 0.0 on _both_ checkpoints**, including the one scoring GSM8K
  0.720. A model that good cannot be at zero on ASDiv, so this is an answer-extraction mismatch in
  how the harness scores that task. Do not cite the asdiv number.
- **The harness itself is sound.** `arc_challenge` on the Exp 12 checkpoint returned acc 0.344 /
  acc_norm 0.372 over 250 samples, and `minerva_math` and `humaneval` both work. Only those two
  task wirings are broken.

#### 15. Minerva MATH, Exp 13 checkpoint vs fp16 — 33% retention

Both sides: `minerva_math` group, 7 subtasks × 250 = 1 750 problems, harness-default 4-shot,
sympy-checked, batch 8.

| Subtask              |            fp16 em |           1-bit em |            fp16 mv |           1-bit mv | retention (mv) |
| -------------------- | -----------------: | -----------------: | -----------------: | -----------------: | -------------: |
| prealgebra           |              0.544 |              0.252 |              0.660 |              0.284 |          0.430 |
| algebra              |              0.508 |              0.200 |              0.624 |              0.248 |          0.397 |
| geometry             |              0.256 |              0.076 |              0.324 |              0.104 |          0.321 |
| counting_and_prob    |              0.312 |              0.104 |              0.400 |              0.116 |          0.290 |
| intermediate_algebra |              0.120 |              0.028 |              0.152 |              0.040 |          0.263 |
| precalc              |              0.136 |              0.032 |              0.216 |              0.044 |          0.204 |
| num_theory           |              0.288 |              0.056 |              0.356 |              0.068 |          0.191 |
| **aggregate (1750)** | **0.3091 ±0.0105** | **0.1069 ±0.0071** | **0.3903 ±0.0109** | **0.1291 ±0.0077** |      **0.331** |

- `math_verify` runs ~2 points above `exact_match` on both sides, so that difference is answer
  formatting rather than capability, and it does not distort the ratio (em retention 0.346 vs mv
  0.331). Quote `math_verify` as capability, `exact_match` as strict.
- `num_theory` is the worst hit (0.191) despite fp16 handling it moderately well (0.356), so the
  damage tracks reasoning depth more than raw dense difficulty.
- **Two harness fixes were needed and are now in the repo:** the image lacked lm-eval's `math`
  extra (`minerva_math` builds its prompt templates through sympy/math_verify at _task-load_ time
  and hard-errors without them), and script 15 defaulted to the wrong checkpoint. `sympy` /
  `math_verify` / `antlr4-python3-runtime==4.11` are baked into the Dockerfile, with an
  install-if-missing preflight in script 15 so an un-rebuilt image still runs.
- Paths: `results/Qwen3-1.7B__keep16_19_metamathqa__1p0bit/extra_benchmarks_minerva_math_results.json`
  and `results/Qwen3-1.7B__fp_baseline/fp_baseline_minerva_math_results.json`.

</details>

---

## Next

Ordered by value. The goal is still maximum compression at GSM8K ≥ 0.42, but a GSM8K number alone
no longer qualifies a configuration — both fp16 denominators (Minerva 0.3903, HumanEval 0.378) are
measured, so each cross-check costs one eval run.

1. **How low can the anchor go?** Two untested dimensions, both cheap: _count_ (3, 2, 1 INT4 blocks
   instead of 4) and _width_ (2- or 3-bit anchors instead of INT4). Finding 3 puts the floor between
   1 and 4 bits on 4 blocks and no closer. The count sweep needs no code change; the width sweep
   needs a 2/3-bit path.
2. **Qwen3 zero-floor control.** All 28 blocks 1-bit on Qwen3-1.7B + MetaMathQA, replacing the
   gemma-3-1b stand-in in the budget curve. One run, closes the weakest claim in the report.
3. **Minerva and HumanEval on the Exp 19 checkpoint.** Both retention figures are measured on the
   bf16-anchor checkpoint. The INT4-anchor checkpoint is the one that would ship and has never been
   scored outside GSM8K.
4. **Sub-1-bit.** `bits` 0.8 / 0.9 on the Exp 19 scope (`11_run_bpw_sweep_experiment.sh`, written
   but never run). Worth less than it looks: the decoder is already 1.45 bpw and embeddings are 71%
   of the checkpoint.
5. **Embedding quantization.** Untouched, and now the largest remaining term — 593.7 MiB of an
   837.7 MiB checkpoint. Probably the biggest available win in whole-model bpw.
6. **Per-layer variable bit width.** A generalization of finding 3: a width per block instead of one
   anchor width for four blocks. Code change through `NanoQuantConfigDataclass` →
   `calculate_ranks` → `compress_block_recon`. Only if 1–3 leave a gap.

### The HumanEval push (results in finding 6; this is what remains)

- **What is landing:** code calibration sets (`mbpp`, `magicoder`, `evol_codealpaca`,
  `python_code`) plus comma-separated calibration mixing in `src/nanoquant/utils/data_utils.py`,
  and scripts `19_run_humaneval_eval.sh` / `20_run_quantize_code_calib.sh`. This applies finding 1's
  in-domain-calibration lever to code.
- **Numbers to beat,** all at limit 250 (= all 164 HumanEval problems, this harness):

| Model                                   | HumanEval pass@1 | vs fp16 |
| --------------------------------------- | ---------------: | ------: |
| fp16 Qwen3-1.7B                         |        **0.378** |       — |
| **Bonsai** (competitor)                 |        **0.323** |   0.854 |
| NanoQuant 24/28 1-bit, wikitext2 calib  |            0.000 |   0.000 |
| NanoQuant 24/28 1-bit, metamathqa calib |            0.000 |   0.000 |
| NanoQuant INT4-trough, **magicoder** calib |         0.043 |   0.113 |
| NanoQuant bf16-anchor, **magicoder_code** calib |    0.067 |   0.177 |

- **HumanEval scoring is not broken.** fp16 scores 0.378 through the same path, so the quantized
  0.000 is a real result. Exp 14's wiring bugs are `math500` and `asdiv` only.

#### Exp 20 — first code-calibrated run: 0.043, and the number is measuring a template bug

Same scope and bpw as Exp 19 (all blocks quantized, 16–19 at INT4 g128, 1.453 bpw decoder);
only `--calib_dataset` changed, metamathqa → magicoder.

| Metric | metamathqa (Exp 19) | magicoder (Exp 20) |
| ------ | ------------------: | -----------------: |
| HumanEval pass@1 | 0.000 | **0.043** (7/164) |
| GSM8K strict | 0.448 | **0.008** |
| wikitext PPL (end) | 188.6 | **504.3** |
| PPL blow-up vs block 0 | ×8.4 | **×22.2** |
| final KD loss | 0.3640 | 0.4884 |

- **First non-zero HumanEval, but the sample dump disqualifies the number.** All 164 completions
  restate the function signature at column 0 instead of continuing the body, and 142 of them fill
  it with a stub (`# Your code here` / bare `pass`). Python lets the second definition win, so the
  graded program calls a function that returns `None`. The 7 passes are rows where the restated
  body happened to be a real implementation.
- **Cause is the calibration template, not the quantizer.** `template="# {q}\n{a}"` comments only
  the *first* line of a multi-line spec. Magicoder's `problem` field is instruction prose wrapping
  a fenced skeleton that carries literal `# Your code here` markers, so all of it entered the
  windows as raw text and the model learned to reproduce it. `code_only=True` never applied — it
  strips fences from `solution` only. Fixed by `_comment_block` (comments every line) plus a new
  `magicoder_code` source that drops the spec entirely, now the script default.
- **The trade is not a trade — it is a worse reconstruction.** A domain trade would drop GSM8K to
  ~0.15–0.25 with PPL roughly flat. Instead PPL degrades 2.7× more than the math-calibrated run and
  KD loss ends 34% higher. Pure code is a narrow activation distribution — punctuation, identifiers,
  indentation, almost no natural language — so ADMM reconstructs against statistics that generalize
  to nothing else. Expect any single-domain code set to need a mix.

#### Exp 21 — clean template, bf16 anchor: 0.067, and pure code calibration is confirmed harmful

Exact Exp 13 scope (24 blocks 1-bit, 16–19 bf16, 3.131 bpw linear); **only `--calib_dataset`
differs**, metamathqa → `magicoder_code` (Magicoder solutions only, no spec text, prose-only rows
dropped). Calibration was healthy: 2 316 documents, 16 unfenced rows dropped.

| Metric | Exp 13 metamathqa | Exp 21 magicoder_code |
| ------ | ----------------: | --------------------: |
| HumanEval pass@1 | 0.000 | **0.067** (11/164) |
| GSM8K strict | **0.472** | 0.000 |
| wikitext PPL (end) | 162.0 | 385.2 |
| PPL blow-up vs block 0 | ×8.2 | ×16.7 |

- **Code calibration does buy HumanEval, and only code calibration does.** Every non-code corpus
  scores exactly 0.000; both code runs are non-zero. The lever from finding 1 is real on code too.
- **The price is the entire rest of the model.** GSM8K 0.472 → 0.000 and PPL 162 → 385 at the most
  forgiving anchor available. This is not domain specialization, it is a reconstruction fitted to a
  distribution that generalizes nowhere. **No single-domain code calibration should be run again;
  the open question is the mix ratio, not the corpus.**
- **The restatement habit is corpus-intrinsic, not a template artifact.** Still 164/164 completions
  re-declare the function even with specs fully removed, because Magicoder solutions *are* complete
  function definitions — solutions-only windows teach "emit a whole def", never "continue a partial
  body". Dropping the specs cut only the stub rate (142 → 105 of 164). Restating is survivable
  anyway (Python's second definition wins, and 11 such completions passed); the stub is what fails.
- **Of the 59 completions that wrote a real body, 48 were wrong.** So beyond the formatting habit
  there is genuine capability loss: when the model does commit to an implementation it is wrong
  ~81% of the time, against fp16's 0.378.
- **Attribution caveat:** Exp 20 → 21 changed three things at once (anchor width, comment fix, spec
  dropping), so the +0.024 between them is unattributable. The Exp 13 comparison above is the clean
  single-variable one and is what should be cited.
- **Calibration alone probably will not clear Bonsai.** 0.323/0.378 is **85% retention**, above
  anything measured here: 67% on GSM8K, which is this quantizer's _own_ calibration domain, and 33%
  on Minerva MATH. HumanEval is long structured generation, i.e. the Minerva regime rather than the
  GSM8K one.
- **So treat code calibration as necessary but not sufficient,** and sweep anchor width/count
  (item 1) on HumanEval in the same pass — `INT4_LAYERS` in script 20 is the knob that trades bpw
  for pass@1.

**Closed:** anchor position (Exp 18 — interchangeable) · QuantX pre-transforms, scaling and rotation
(Exp 16/17 — both hurt, branch dropped) · Minerva wiring and fp16 baseline (Exp 15) · whether the
anchor must be full precision (Exp 19 — it must not) · HumanEval wiring and fp16 baseline
(Exp 14 / 20-fp — works, 0.378 dense).

**Blocked:** `math500` (unregistered task name in lm-eval 0.4.12) and `asdiv` (metric returns 0.0
even on a GSM8K-0.720 checkpoint), both from Exp 14 and both unrelated to the working GSM8K,
Minerva and HumanEval paths.

---

<details>
<summary><b>Reproducing this</b></summary>

- **Charts and the master table** regenerate from the raw result JSONs (and, for the per-block PPL
  panels, from the run logs): `python3 gen_charts.py`. New runs go in `ALL_RUNS`, and in `HEADLINE`
  if they belong on chart 09.
- **Chart index:** 01/01b drift · 02 early configs · 03 sub-layer error · 04 fragility · 05/05a
  depth sweeps · 06 calibration lever · 07/08 fine-sweep comparison · **09 headline configs
  ranked** · **10 budget curve** · 11 base transforms · 12 anchor position · 13 Minerva MATH ·
  **14 INT4 vs bf16 anchor** · **15 HumanEval by calibration domain**.
- **Script numbers do not map cleanly to experiment numbers.** Some scripts were edited in place to
  run a follow-up: `18_run_quantize_int4_trough.sh` is Exp 19, and
  `13_run_quantize_majority_experiment.sh` currently carries **Exp 18's** layer list (`keep 12–15`)
  rather than Exp 13's (`0–15,20–27`). Trust the `config.quant_layers` field in each run's
  `experiment_results.json` over any script.
- **INT4 correctness** is checked without a GPU or a model download: `python verify_int4.py` and
  `python verify_int4_roundtrip.py`.
- **`src/nanoquant/` edits need `docker compose build`** before the next run — the package is
  installed non-editable. Alternatively mount the edited file read-only over the installed path, as
  scripts 10 and 12 do for the calibration-dataset change.
- **Checkpoints (`.pt`) live on the Lightning studio, not in this checkout.** `checkpoints/` is
  empty locally, so eval-only scripts (14, 15, 19) must run there. They list what is present when
  the requested `.pt` is missing.
- **`results/` nests as `results/results/…`** for older runs — a docker mount artifact. New runs
  write `results/<run_name>/`.
- **fp16 baselines:** `eval_benchmarks.py --fp_baseline` scores the unquantized Hub model on the
  same tasks (no `.pt`, no calibration) and writes `fp_baseline_<tasks>_results.json` into
  `results/<model>__fp_baseline/`. Script 15 runs quantized + baseline by default; `SKIP_FP=1` for
  quantized only, `FP_ONLY=1` for baseline only.
- **HumanEval needs code execution enabled** — `eval_benchmarks.py` sets `HF_ALLOW_CODE_EVAL=1` and
  `confirm_run_unsafe_code=True` automatically for `humaneval` and `mbpp` tasks.
- **Known-broken evals:** `asdiv` (metric mismatch) and `math500` (not a registered lm-eval 0.4.12
  task name). `arc_challenge`, `gsm8k`, `minerva_math` and `humaneval` all work.
- **Superseded reports** are in `archive/` (`REPORT_2026-07-29.md`, `new_report_2026-07-28.md`, and
  older HTML).

</details>

_NanoQuant · Qwen3-1.7B · 1-bit and mixed-precision study · 2026-08-04_

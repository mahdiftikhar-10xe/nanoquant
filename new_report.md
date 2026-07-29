# NanoQuant 1-bit — Qwen3-1.7B: Conclusions

Qwen/Qwen3-1.7B (28 layers), NanoQuant 1-bit (binary ±1 low-rank). GSM8K 250 / 5-shot, fp baseline 0.70, target 0.42 (Bonsai). Updated 2026-07-28.

Full run-by-run log and per-experiment detail: `REPORT.md`. This file is the current conclusions only.

## Best configuration

24/28 layers 1-bit, 4 layers kept fp, MetaMathQA calibration → **GSM8K 0.472** (Exp 13). Clears the 0.42 target at 86% of layers quantized. The 4 fp layers can be any 4 (Exp 18); only the count matters.

## Conclusions

1. **Calibration domain is the dominant lever.** Same scope/bits/tuning, only `--calib_dataset` changed (wikitext2 → MetaMathQA): 0.272 → 0.680 (Exp 9 → 10). The wikitext2 mid-layer "fragility" is largely a calibration-mismatch artifact — under MetaMathQA every 4-layer window scores ≥ 0.556 (Exp 12). Caveat: MetaMathQA is from the GSM8K train split, so part of the gain is task adaptation; flag against general baselines.

2. **Quantized-layer count sets the score; layer position does not.** More 1-bit layers → lower score, monotonically. Which layers are quantized is not significant under in-domain calibration (Exp 12, 18).

3. **A full-precision anchor is required.** With no fp layers the model collapses (Exp 13b on gemma: 0.048; Exp 4 drift probe on Qwen3: 0/256 tokens match fp). Per-layer error compounds through the residual stream with nothing to absorb it. One fp anchor prevents this.

4. **Base pre-transforms hurt (branch dropped).** Feeding NanoQuant a QuantX-transformed base instead of the stock fp model, identical recipe: scaling → 0.372, rotation → 0.328, vs 0.472 stock (Exp 16, 17). QuantX's front-end consumes reconstruction headroom rather than adding to it. Not complementary; not worth pursuing.

5. **Report task accuracy, not perplexity.** PPL understates collapse (Exp 2: PPL ~19 while ARC-c at chance). Across different base transforms, absolute PPL even inverts the true ordering — compare relative (per-block-normalized) degradation only.

## Budget curve (MetaMathQA)

| Layers 1-bit | fp anchor | GSM8K | Source |
| -----------: | :-------- | ----: | :----- |
| 0 / 28 | all fp | 0.70 | baseline |
| 4 / 28 | keep 0–3 quantized | 0.720 | Exp 12 (≥ fp within noise) |
| 12 / 28 | keep 8–23 | 0.680 | Exp 10 |
| 24 / 28 | keep 16–19 | 0.472 | Exp 13 (best) |
| 24 / 28 | keep 12–15 | 0.452 | Exp 18 (anchor moved) |
| 28 / 28 | none | 0.048* | Exp 13b |

\* gemma-3-1b — no Qwen3 all-1-bit GSM8K run exists yet; Qwen3 zero-anchor collapse is evidenced only by the drift probe (Exp 4). Closing this is a Next item.

![Every 1-bit run, ranked by GSM8K strict](report_charts/09_master_gsm8k.png)
![Budget curve under MetaMathQA calibration](report_charts/10_budget_curve.png)

## Recent developments (Jul 28)

- **Exp 18 — anchor position confirmed interchangeable.** Moving the 4 fp layers from 16–19 to 12–15: 0.472 → 0.452, a 0.020 gap against ±0.032 stderr (statistically indistinguishable). Settles conclusion 2 at whole-model scope.
- **Exp 16 / 17 — QuantX base pre-transforms both hurt.** Scaling 0.372, rotation 0.328 strict; rotation is worse and degrades per-block PPL ×14.3 vs stock ×8.2. Both open a strict/flex gap (reasoning intact, strict answer-format lost). Branch dropped.
- **Exp 14/15 — extra-benchmark eval is broken.** asdiv returned acc 0.0 / stderr 0.0 (harness bug); HumanEval and MATH-500 did not run. No usable non-GSM8K number yet. Fix `eval_benchmarks.py` task wiring before citing anything beyond GSM8K.

![Base transform comparison: GSM8K and relative PPL degradation](report_charts/11_base_transform.png)

## Next

1. **Minimum fp anchor** — keep 3, 2, 1 layer fp under MetaMathQA; find the floor that still clears 0.42. No code change (`--quant_layers`). Highest value remaining.
2. **Qwen3 zero-anchor control** — all 28 layers 1-bit on Qwen3-1.7B + MetaMathQA, to replace the gemma stand-in in the budget curve. Cheap; closes the one gap.
3. **Sub-1-bit** — bits 0.8 / 0.9 on the Exp 13 scope (`11_run_bpw_sweep_experiment.sh`, written, not run).
4. **Variable bit-width per layer** — code change (`bits_per_layer` through `NanoQuantConfigDataclass` → `calculate_ranks` → `compress_block_recon`). Only if 1–3 leave a gap.

Closed: anchor position (Exp 18), QuantX pre-transform (Exp 16/17).
Blocked: extra-benchmark eval (Exp 14/15).

## Reading the numbers

- Compare runs only within the same calibration set **and** the same 1-bit layer count — both dominate the score.
- `strict` vs `flex` (flexible-extract): a gap means answer-format damage, not reasoning damage.
- ±stderr on GSM8K@250 is ~0.03; treat differences under ~0.06 as noise.

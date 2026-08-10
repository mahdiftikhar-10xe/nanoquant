# Figure and table plan

For each item: what it shows, the data it needs, and whether that data exists yet.
Update the "Data status" column as logs come in. Nothing here should be plotted
from values that are not in a real artifact.

---

## Figure 1 — Sensitivity divergence (Section 5)

**Shows.** Per-layer-group sensitivity ranked two ways: by WikiText2 perplexity impact and by GSM8K impact. Scatter or slope-graph, one point per layer group, with the rank correlation annotated.

**Why it matters.** This is the visual justification for the whole paper. If the two orderings diverge at sub-1-bit, generic calibration is optimizing the wrong objective for reasoning. If they coincide, the paper's premise weakens and the figure must show that honestly.

**Data needed.** Per-layer-group ablation results — for each group, task metric and perplexity when that group alone is compressed (or its rank reduced) with the rest held fixed.

**Data status.** [TODO — awaiting logs]

**Reference point.** TASA reports Kendall τ ≈ 0 at 3–4 bits. Annotate ours against that as an external comparison, clearly labelled.

---

## Figure 2 — Pareto frontier, GSM8K versus effective bits-per-weight (Section 6)

**Shows.** x-axis effective bits-per-weight (log scale, spanning roughly 0.5 to 4+), y-axis GSM8K accuracy. One curve per calibration condition (general vs. task-conditioned), plus discrete points for FP16 and any low-bit baselines actually run.

**Why it matters.** This is the figure that makes the honest claim — best accuracy _at a given budget_ — legible, and forecloses the "beats SOTA" overstatement.

**Data needed.** Multiple operating points per condition, each with its ebpw computed by the repository's own accounting. A single point per condition is not enough to draw a frontier; if only one point per condition exists, this becomes a table and the paper says so.

**Data status.** [TODO — awaiting logs; check whether enough operating points were swept to form a curve]

---

## Figure 3 — Calibration mixing ratio sweep (Section 7)

**Shows.** x-axis general:task calibration mixing ratio from 100:0 to 0:100, y-axis normalized performance, with three series: GSM8K, WikiText2 perplexity (inverted), and held-out task mean.

**Why it matters.** Directly tests the inversion hypothesis. If GSM8K peaks at pure task data while the others fall, that is the contradiction of TASA at a new operating point. If GSM8K peaks in the middle, TASA's finding extends below one bit.

**Data needed.** At least four mixing ratios, ideally more, each with all three metric families measured.

**Data status.** [TODO — awaiting logs; if fewer than three ratios were swept, this cannot be plotted and the hypothesis remains untested]

---

## Figure 4 — The specialization tax (Section 8.1)

**Shows.** Radar or grouped-bar comparison across GSM8K, WikiText2 perplexity, ARC-C, HellaSwag, WinoGrande, PIQA, BoolQ — general calibration versus task-conditioned, at matched ebpw. Normalized to FP16 = 1.0 so the trade is visible as one axis rising while others fall.

**Data needed.** Full benchmark sweep for both conditions at matched budget.

**Data status.** [TODO — awaiting logs]

---

## Figure 5 — Format adherence, and how much constrained decoding recovers (Section 8.2)

**Shows.** Grouped bars over format metrics (valid JSON rate, tool-call schema compliance, correct stop behaviour, IFEval-style satisfaction), four series: FP16, uniform sub-1-bit, task-conditioned sub-1-bit, and task-conditioned with constrained decoding.

**Why it matters.** The agentic claim lives or dies here. The gap between the last two bars is the novel quantity — how much of the format penalty is recoverable by decoding constraints instead of by spending bits.

**Data needed.** Format-compliance evaluation runs. This is the measurement most likely to be missing entirely, since neither NanoQuant nor most quantization work tests it.

**Data status.** [TODO — likely a genuine gap requiring new runs]

---

## Figure 6 — Allocation versus addition at matched memory (Section 8.3)

**Shows.** Three bars (task-agnostic base + adapter; task-conditioned, no adapter; both) across GSM8K, held-out mean, and format adherence, all at matched total memory.

**Why it matters.** Answers "isn't this just the adapter pattern?" with data. Whichever way it resolves, it is the cleanest architectural result available.

**Data needed.** A LoRA adapter trained on the task over a task-agnostic sub-1-bit base — likely a new experiment.

**Data status.** [TODO — probably not yet run]

---

## Figure 7 — Fleet economics (Section 8.4)

**Shows.** Memory footprint stacked comparison: N sub-1-bit specialists co-resident versus one 4-bit generalist of the same base model, with N determined by the measured artifact size.

**Why it matters.** Makes the deployment argument concrete rather than rhetorical. Also honest about the swap cost.

**Data needed.** Measured on-disk and in-memory artifact size per specialist at the operating ebpw; wall-clock quantization cost per specialist.

**Data status.** [TODO — should be cheap to obtain from existing artifacts]

---

## Tables

| Table | Section | Content                                                         | Data status |
| ----- | ------- | --------------------------------------------------------------- | ----------- |
| 1     | 5       | Per-layer-group sensitivity, both orderings, rank correlation   | [TODO]      |
| 2     | 6       | GSM8K vs. ebpw, all configurations, strict and flexible scoring | [TODO]      |
| 3     | 7       | Mixing-ratio sweep                                              | [TODO]      |
| 4     | 8.1     | Breadth cost across held-out benchmarks                         | [TODO]      |
| 5     | 8.2     | Format and instruction adherence ± constrained decoding         | [TODO]      |
| 6     | 8.3     | Allocation vs. addition at matched memory                       | [TODO]      |
| 7     | 9       | Transfer to unseen arithmetic benchmarks                        | [TODO]      |

---

## Styling notes for when these get built

- Report strict and flexible GSM8K scoring side by side wherever both exist; the gap is itself a result (format failure versus reasoning failure).
- Label every ebpw explicitly on every figure. Any comparison not at matched ebpw must be visually marked as such.
- Show error bars if more than one seed was run. If only one seed, omit error bars and state the seed count in the caption rather than implying stability.
- Annotate external reference values (TASA's τ ≈ 0, Apple's 2 bpw and 3.7 bpw operating points) in a visually distinct style so they are never mistaken for measurements from this work.

# Below One Bit, Specialize: Task-Conditioned Sub-1-Bit Quantization of Large Language Models

**Authors.** Mahd Iftikhar, 10xEngineers. [TODO: co-authors, affiliations, contact]

**Status of this draft.** Sections 1–4 are written and grounded in verified sources. Sections 5–9 are scaffolds: every quantitative claim is marked `[TODO: …]` until it can be traced to a specific artifact from the experiment logs. `[INFERRED: …]` marks statements read off code or commit history rather than a recorded measurement. Nothing in this file is a fabricated result, and no external number appears without an explicit citation to its source.

---

## Abstract

Weight-only post-training quantization (PTQ) has advanced to the point where large language models can be compressed to binary and sub-1-bit precision. Recent work such as NanoQuant achieves this by reformulating quantization as low-rank binary factorization, establishing a new Pareto frontier in low-memory PTQ (Chong et al., 2026). These methods are calibrated on generic corpora and evaluated by perplexity. We argue that this evaluation protocol conceals a qualitative change in what compressed models can do: below one bit per weight, _general-purpose_ capability becomes unaffordable, while _task-specific_ capability may not.

We investigate task-conditioned sub-1-bit quantization, in which the compression procedure itself is specialized toward a single downstream task rather than producing a general-purpose artifact. Concretely, we (i) characterize which layers and which factorization ranks are most sensitive under sub-1-bit compression, (ii) evaluate mixed allocation schemes that assign 1-bit and 4-bit representations non-uniformly across layers, and (iii) study calibration set composition for multi-step arithmetic reasoning, evaluated on GSM8K.

Our central empirical question is whether a finding established at moderate precision inverts at extreme compression. Prior work reports that _pure_ task-specific calibration degrades quantized model quality, with the optimum at an intermediate mixture of general and task data (arXiv:2607.00908). We test whether this holds at sub-1-bit, where capacity is scarce enough that specialization may cease to be wasteful and become necessary.

[TODO: results sentence — state the measured outcome of the mixing-ratio sweep, iso-compression GSM8K accuracy, and the measured specialization tax, once logs are available.]

We further measure what specialization costs, including retained language modeling, held-out task breadth, and — critically for deployment in agentic pipelines — instruction following and output format adherence. [TODO: headline specialization-tax numbers.] We situate these results against the deployed practice of pairing extreme quantization with task adapters and constrained decoding, and we distinguish task-conditioned quantization from both adapter-based specialization and mixture-of-experts routing.

---

## 1. Introduction

Weight-only PTQ is the standard route to serving large language models under memory constraints, and the frontier has moved rapidly toward the extreme. NanoQuant demonstrates post-training compression to binary and sub-1-bit levels by casting quantization as a low-rank binary factorization problem, using an ADMM procedure to initialize latent binary matrices and scales before block and model reconstruction, and reports 25.8× compression of Llama2-70B in 13 hours on a single H100 — enough to place a 70B model on a consumer 8GB GPU (Chong et al., 2026, arXiv:2602.06694).

Two properties of this literature motivate our work.

**Compression is calibrated and evaluated generically.** NanoQuant calibrates on approximately 128 WikiText2 samples and reports perplexity. This is standard practice, and it implicitly assumes that a single compressed artifact should serve all downstream uses, and that perplexity tracks the capabilities that matter. Both assumptions have recently come under direct attack: TASA reports a "Perplexity Illusion" in which the layers most critical to reasoning have near-zero rank correlation (Kendall _τ_ ≈ 0) with the layers most sensitive by perplexity (arXiv:2607.00908). If the layers that matter for reasoning are not the layers a perplexity-driven procedure protects, then a perplexity-calibrated sub-1-bit model is being optimized for the wrong objective whenever reasoning is the downstream use.

**Below one bit, the generalist may simply be unaffordable.** As the per-weight budget shrinks, the question shifts from _how accurately can we represent these weights_ to _which capabilities can we afford to retain at all_. A model that must remain competent at language modeling, commonsense inference, arithmetic reasoning, code, and instruction following has to spread a vanishing budget across all of them. A model that must only do arithmetic reasoning does not.

This suggests a reframing. Rather than asking how to build the best general-purpose sub-1-bit model, we ask whether a sub-1-bit model specialized for one task can be _useful_ at a memory budget where no general-purpose model is. The application context that makes this worth asking is agentic systems. Agentic workflows decompose into narrow, repetitive, well-specified subtasks, which motivates serving them with heterogeneous fleets of small specialists rather than a single generalist (Belcak et al., 2025, arXiv:2506.02153). If the orchestrator knows which step of a pipeline it is executing, the task identity is available at request time — precisely the condition under which task-conditioned compression is deployable.

### 1.1 What we are and are not proposing

Task-conditioned quantization is easily confused with two adjacent architectures, and the distinction determines what our results mean.

**Not mixture-of-experts.** MoE routes at the token level among jointly trained experts, and all experts must be resident in memory regardless of which are activated: "all parameters need to be loaded in RAM, so memory requirements are high" (HuggingFace, _Mixture of Experts Explained_). MoE reduces computation, not memory footprint, and its experts do not specialize by task — observed specializations are granular and token-level, such as punctuation or proper-noun experts. Our constraint is memory, and our routing granularity is the task, not the token. MoE is orthogonal.

**Not adapter-based specialization.** Deployed on-device systems pair one task-agnostic compressed base with small, higher-precision, hot-swappable low-rank adapters. Apple's on-device model quantizes main weights to 2 bits-per-weight via quantization-aware training, with 4-bit embeddings and an 8-bit KV cache, and uses low-rank adapters to recover quality lost to compression (arXiv:2507.13575); the earlier configuration was an explicitly mixed 2-bit and 4-bit palletization averaging 3.7 bits-per-weight, reaching 3.5 bits-per-weight "without significant quality loss," with adapters "dynamically loaded and swapped" to specialize the base model on the fly (Apple, 2024). Google's AICore similarly loads developer-supplied LoRA adapters onto a distilled Gemini Nano (Android Developers Blog, 2023). In this pattern, compression is shared and specialization is _additive_, expressed in weights of higher precision than the base.

**What we propose** is that the compression itself is task-conditioned: specialization is expressed by _how a fixed and severely limited budget is allocated_, not by adding capacity back at higher precision. This produces one independently compressed artifact per task, with no shared base and no additive module.

The distinction is scientifically load-bearing. Under the adapter pattern, specialized behaviour lives in the higher-precision adapter, so the specialization is not itself operating at the base model's precision. Our question is whether allocation _alone_ can buy task competence at a budget where nothing generic works. We test this directly in Section 8 by comparing allocation against addition at matched memory.

### 1.2 Contributions

1. A layer and rank sensitivity analysis for sub-1-bit low-rank binary factorization, identifying which components collapse first under extreme compression. (Section 5)
2. An iso-compression evaluation of mixed 1-bit/4-bit allocation schemes, reported as a Pareto frontier over effective bits-per-weight rather than as isolated operating points. (Section 6)
3. A calibration-composition study for multi-step arithmetic reasoning at sub-1-bit, testing whether the reported penalty for pure task-specific calibration inverts at extreme compression. (Section 7)
4. A measurement of the _specialization tax_: what a task-specialized sub-1-bit model gives up in language modeling, task breadth, and instruction/format adherence — the last being a prerequisite for agentic deployment that the compression literature does not routinely test. (Section 8)
5. An allocation-versus-addition ablation distinguishing task-conditioned quantization from adapter-based specialization at matched memory. (Section 8.3)

---

## 2. Background

### 2.1 NanoQuant

NanoQuant formulates weight-only PTQ as a low-rank binary factorization problem: full-precision weight matrices are represented by low-rank binary matrices together with scales, using a "mixture-of-rank binary bases." An alternating direction method of multipliers (ADMM) procedure — approximately 400 outer iterations — initializes the latent binary matrices and scales, after which the initialized parameters are tuned through block and then model reconstruction. The method requires calibration only, with no retraining (Chong et al., 2026).

Reported operating characteristics: calibration on ~128 WikiText2 samples; 8 epochs of non-factored followed by 8 epochs of factored decomposition; evaluation by perplexity via a `--ppl_task` argument; support for OPT, Llama 1–3, Qwen 2.5/3, Gemma 2/3, and Rnj-1; custom CUDA kernels for GEMV during decode and GEMM during prefill; and 25.8× compression of Llama2-70B in 13 hours on one H100, with roughly 3× faster decoding and 10× memory reduction relative to FP16.

[TODO: verify each of the above against the repository at the commit used for these experiments; note any divergence, especially in default epoch counts, ADMM iterations, and calibration sample count.]

### 2.2 Rank allocation is not bit allocation

The mixed-precision quantization literature almost universally allocates _bit-width_ per layer, group, or channel. NanoQuant's capacity knob is different: the representational budget of a layer is governed principally by the _rank_ of its binary factorization, together with the granularity of its scales. Two consequences follow.

First, the allocation problem has a different structure. Bit-width is a small integer set with a direct and linear relationship to storage. Rank interacts with the reconstruction objective and with the conditioning of the ADMM subproblem, so the mapping from a rank assignment to both storage and achievable reconstruction error is less direct. [INFERRED: this characterization follows from the method description; confirm the exact storage accounting from the repository's own bits-per-weight computation rather than deriving it independently.]

Second, sensitivity metrics developed for bit allocation do not transfer unexamined. A layer that tolerates aggressive bit-width reduction is not necessarily a layer whose weight matrix is well approximated at low rank; these are different properties of the same matrix. Section 5 therefore measures sensitivity in the rank domain directly rather than importing a bit-domain criterion.

### 2.3 Effective bits-per-weight and iso-compression comparison

Every comparison in this paper is reported at matched _effective bits-per-weight_ (ebpw), computed as total stored bits — binary factor matrices, scales, any layers retained at higher precision, and embedding/head storage — divided by the parameter count of the corresponding full-precision model. We state ebpw for every configuration, and we do not compare configurations at differing ebpw without labelling them as such.

This is not a formality. A mixed scheme that assigns 4-bit representations to some layers necessarily spends more storage than a uniform 1-bit scheme, so any accuracy advantage it shows is uninterpretable until the budgets are matched. [TODO: state the exact ebpw accounting formula used, taken from the repository's own computation, including whether embeddings and the LM head are counted.]

---

## 3. Related work

**Extreme-precision quantization.** BitNet and the 1.58-bit line established that ternary-weight models are trainable from scratch (Ma et al., 2024, arXiv:2402.17764), and subsequent work has explored the bottom of the precision range from a post-training angle, including binary weight and activation PTQ (arXiv:2504.05352). NanoQuant extends PTQ to binary and sub-1-bit through low-rank binary factorization (arXiv:2602.06694) and is the baseline we build on. [TODO: add the specific low-bit PTQ baselines actually compared against in the experiments; do not cite methods that were not run.]

**Task-aware quantization.** Two lines are closely related to ours and must be positioned precisely.

TASA (arXiv:2607.00908) challenges both the sufficiency of perplexity as a proxy and the adequacy of generic calibration data. It reports the Perplexity Illusion — near-zero rank correlation between reasoning-critical and perplexity-sensitive layers — and combines auto-calibrated data mixing with inter- and intra-layer mixed-precision allocation. It evaluates GSM8K alongside ARC-Challenge, HellaSwag, WinoGrande, PIQA, BoolQ, and WikiText-2 perplexity on LLaMA-3-8B and Qwen2.5-7B, at 3, 4, and 8 bits, reporting that at 3.5-bit average precision it matches several 4-bit uniform baselines while retaining 97.2% of FP16 accuracy, and exceeds W3 baselines on GSM8K by over 20 absolute points. Most relevant to us, TASA finds that _pure_ task-specific calibration data degrades quantization quality — attributed to degenerate Hessian eigenspectra that preserve task-relevant subspaces while distorting broader representational capacity — with the optimum at an intermediate general/task mixing ratio.

TAQ ("You Had One Job: Per-Task Quantization Using LLMs' Hidden Representations") is a training-free weight-only mixed-precision PTQ framework that allocates higher precision to task-relevant transformer layers under a fixed bit budget, using small unlabeled calibration prompts, and validates gains with hardware throughput and latency measurements.

Our work differs from both in operating regime and in allocation variable: both operate at 3 bits and above and allocate bit-width, whereas we operate below 1 bit and allocate factorization rank. The TASA mixing-ratio finding is the specific claim we test for inversion at extreme compression. We do not claim novelty for the ideas that reasoning-critical layers differ from perplexity-critical layers, or that task-aligned calibration data can be beneficial — both are established by this prior work, and Section 5 and Section 7 should be read as extending them to a new regime rather than discovering them.

**Reasoning-aware calibration at extreme precision.** ScaleQ-1.58 with AYOT calibration (arXiv:2608.01078) is the nearest prior work at the extreme end. It performs ternary (1.58-bit) PTQ for reasoning models by calibrating on reasoning traces and final answers generated by the full-precision target model itself, arguing that conventional calibration collapses on hard tasks precisely because it ignores the model's chain-of-thought process. It reports Qwen3-1.7B reaching over 90.52% of the performance of BitNet b1.58 2B4T averaged over four mathematics and coding tasks, with an absolute gain of 8.97% on Qwen3-4B, across dense and MoE models up to 235B, using approximately 4M calibration tokens. We differ in operating below 1.58 bits, in a factorization-based rather than ternary parameterization, and in explicitly measuring the breadth cost of specialization rather than only task gains. [TODO: if AYOT-style self-generated trace calibration was among the calibration schemes actually run, report it as a comparison; if not, state that as a limitation.]

**Calibration data curation.** A broader literature studies which calibration data preserves which capabilities, including domain-specialized compression (arXiv:2502.18424) and capability-preserving calibration curation (arXiv:2510.10618). Our calibration study sits in this line, distinguished by operating below one bit.

**Adapter-based specialization and MoE.** Discussed in Section 1.1 and revisited in Section 8.3. Deployed on-device systems combine extreme quantization with task adapters and, notably, with _constrained decoding_: Apple's developer framework provides "guided generation, constrained tool calling, and LoRA adapter fine-tuning" (arXiv:2507.13575). This is directly relevant to the specialization tax, because it indicates that in production the output-format failures characteristic of heavily compressed models are addressed structurally rather than left to the model. We therefore measure format adherence both with and without constrained decoding in Section 8.2.

---

## 4. Method and experimental design

### 4.1 Sensitivity in the rank domain

[TODO: describe the sensitivity criterion actually implemented — e.g. per-layer reconstruction error at fixed rank, per-layer contribution to end-task loss, gradient- or Hessian-based salience, or a leave-one-layer-out sweep. Take this from the repository, not from the literature.]

We report sensitivity separately against (i) WikiText2 perplexity and (ii) GSM8K accuracy, and we report the rank correlation between the two orderings. If the orderings diverge at sub-1-bit as TASA reports at 3–4 bits, that divergence is the justification for task-conditioned allocation; if they agree, task conditioning has little to offer and we should say so.

### 4.2 Mixed allocation

[TODO: describe the allocation rule actually used — which layer groups receive 1-bit versus 4-bit representations, how rank is assigned, whether allocation is solved (ILP, dynamic programming, greedy) or fixed by hand, and what budget constraint is enforced.]

### 4.3 Task-conditioned calibration

[TODO: list the calibration sets actually constructed, their sizes in samples and tokens, their sources, and their exact construction procedure. State explicitly which split of GSM8K supplied calibration data.]

Following TASA's finding at moderate precision, we sweep the mixing ratio between general-domain calibration data and task-aligned data rather than testing only the two endpoints. [TODO: state the ratios swept.]

### 4.4 Evaluation protocol

Because low-bit models fail in ways that confound accuracy measurement, the protocol must be stated precisely.

- **GSM8K.** [TODO: number of shots, whether chain-of-thought prompting was used, exact answer-extraction rule, and whether scoring was strict-match or flexible-extraction. Report both strict and flexible if available, since the gap between them measures format failure rather than reasoning failure.]
- **Seeds and variance.** [TODO: number of seeds per configuration and observed variance. If only one seed was run, state that here and in Limitations rather than reporting point estimates as if stable.]
- **Held-out breadth.** [TODO: which of ARC-Challenge, HellaSwag, WinoGrande, PIQA, BoolQ, and WikiText2 perplexity were evaluated, and with what harness and version.]
- **Instruction and format adherence.** [TODO: the metrics used — valid JSON emission rate, tool-call schema compliance, stop-token behaviour, IFEval-style constraint satisfaction — and whether each was measured with and without constrained decoding.]
- **Generalization.** [TODO: which unseen math benchmarks were used for transfer, e.g. SVAMP, ASDiv, MultiArith, MATH.]
- **Deployment measurements.** [TODO: whether decode/prefill latency and peak memory were measured on hardware, or whether only theoretical compression ratios are reported. State which.]

### 4.5 Setup

[TODO: models and checkpoints, hardware, CUDA and PyTorch versions, NanoQuant commit, wall-clock cost per quantization run.]

---

## 5. Layer and rank sensitivity at sub-1-bit

[TODO: results.]

**Table 1.** Per-layer-group sensitivity under sub-1-bit factorization.

| Layer group                 | Sensitivity (perplexity) | Sensitivity (GSM8K) | Rank in ppl order | Rank in GSM8K order |
| --------------------------- | ------------------------ | ------------------- | ----------------- | ------------------- |
| Q/K/V projections           | [TODO]                   | [TODO]              | [TODO]            | [TODO]              |
| Attention output projection | [TODO]                   | [TODO]              | [TODO]            | [TODO]              |
| FFN up/gate                 | [TODO]                   | [TODO]              | [TODO]            | [TODO]              |
| FFN down                    | [TODO]                   | [TODO]              | [TODO]            | [TODO]              |
| Embeddings / LM head        | [TODO]                   | [TODO]              | [TODO]            | [TODO]              |
| Early vs. late blocks       | [TODO]                   | [TODO]              | [TODO]            | [TODO]              |

Rank correlation between the perplexity and GSM8K sensitivity orderings: **[TODO: Kendall τ and Spearman ρ]**. For reference, TASA reports Kendall _τ_ ≈ 0 at 3–4 bits (external result, arXiv:2607.00908).

[TODO: narrative — which layers collapse first, whether the collapse is gradual or sharp in rank, and the proposed mechanism. Do not assert a mechanism the data does not support.]

---

## 6. Mixed allocation at matched compression (E1)

**Table 2.** GSM8K accuracy versus effective bits-per-weight. All rows state ebpw explicitly; rows at differing ebpw are not directly comparable and are marked.

| Configuration                                     | ebpw   | GSM8K (strict) | GSM8K (flexible) | WikiText2 ppl | Notes               |
| ------------------------------------------------- | ------ | -------------- | ---------------- | ------------- | ------------------- |
| FP16 baseline                                     | 16.0   | [TODO]         | [TODO]           | [TODO]        | upper bound         |
| NanoQuant uniform, general calibration            | [TODO] | [TODO]         | [TODO]           | [TODO]        | reproduced baseline |
| Mixed 1-bit/4-bit, general calibration            | [TODO] | [TODO]         | [TODO]           | [TODO]        |                     |
| Mixed 1-bit/4-bit, task calibration               | [TODO] | [TODO]         | [TODO]           | [TODO]        |                     |
| [TODO: additional low-bit baselines actually run] | [TODO] | [TODO]         | [TODO]           | [TODO]        |                     |

[TODO: Pareto frontier figure — GSM8K accuracy against ebpw, one curve per calibration condition. See FIGURES.md.]

**Claim discipline.** The defensible claim from this table is _best GSM8K accuracy at a given memory budget_, not "beats state of the art on GSM8K." We do not expect to match FP16, and [TODO: state whether the specialized sub-1-bit model matches or trails 4-bit baselines at their respective budgets].

---

## 7. Task-conditioned calibration and the mixing-ratio question (E3b)

**Table 3.** Effect of general/task calibration mixing ratio at sub-1-bit.

| General : task ratio | ebpw   | GSM8K  | WikiText2 ppl | Held-out mean | Notes                |
| -------------------- | ------ | ------ | ------------- | ------------- | -------------------- |
| 100 : 0              | [TODO] | [TODO] | [TODO]        | [TODO]        | baseline calibration |
| [TODO: swept ratios] | [TODO] | [TODO] | [TODO]        | [TODO]        |                      |
| 0 : 100              | [TODO] | [TODO] | [TODO]        | [TODO]        | pure task            |

**The inversion hypothesis.** TASA reports, at 3–4 bits, that pure task calibration degrades quality and that the optimum lies at an intermediate mixture. Our hypothesis is that this inverts below one bit, where capacity is scarce enough that specialization stops being wasteful. The outcome is: **[TODO: state which — optimum at pure task data (inversion, contradicting prior work at a new operating point), optimum at an intermediate mixture (confirmation at a new regime), or no significant effect].**

Both outcomes are reportable. If the optimum is intermediate, the correct conclusion is that TASA's finding extends below one bit, which is a useful negative result and not a failure of the study.

---

## 8. The specialization tax (E2)

### 8.1 Breadth cost

**Table 4.** What specialization costs, at matched ebpw.

| Configuration       | ebpw   | GSM8K  | WikiText2 ppl | ARC-C  | HellaSwag | WinoGrande | PIQA   | BoolQ  |
| ------------------- | ------ | ------ | ------------- | ------ | --------- | ---------- | ------ | ------ |
| General calibration | [TODO] | [TODO] | [TODO]        | [TODO] | [TODO]    | [TODO]     | [TODO] | [TODO] |
| Task-conditioned    | [TODO] | [TODO] | [TODO]        | [TODO] | [TODO]    | [TODO]     | [TODO] | [TODO] |
| Δ                   | —      | [TODO] | [TODO]        | [TODO] | [TODO]    | [TODO]     | [TODO] | [TODO] |

### 8.2 Instruction following and output format adherence

This is the measurement on which the agentic application claim depends. A specialist whose arithmetic is strong but which cannot emit parseable output is not deployable in an agent loop, however good its GSM8K score.

**Table 5.** Format and instruction adherence, with and without constrained decoding.

| Configuration                           | Valid JSON rate | Tool-call schema compliance | Correct stop behaviour | IFEval-style constraint satisfaction |
| --------------------------------------- | --------------- | --------------------------- | ---------------------- | ------------------------------------ |
| FP16                                    | [TODO]          | [TODO]                      | [TODO]                 | [TODO]                               |
| Uniform sub-1-bit, general calib.       | [TODO]          | [TODO]                      | [TODO]                 | [TODO]                               |
| Task-conditioned sub-1-bit              | [TODO]          | [TODO]                      | [TODO]                 | [TODO]                               |
| Task-conditioned + constrained decoding | [TODO]          | [TODO]                      | [TODO]                 | [TODO]                               |

The delta between the last two rows quantifies how much of the format component of the specialization tax is recoverable by decoding constraints rather than by spending bits. Production on-device systems pair extreme quantization with guided generation and constrained tool calling (arXiv:2507.13575), which suggests this delta is the practically relevant quantity. [TODO: report it, or state that constrained decoding was not evaluated.]

### 8.3 Allocation versus addition (E4)

The architectural question: at extreme compression, is it better to _allocate_ a scarce budget toward a task, or to compress generically and _add_ higher-precision task capacity back?

**Table 6.** Allocation versus addition at matched total memory.

| Configuration                                        | Total memory | ebpw (base) | Adapter params | GSM8K  | Held-out mean | Format adherence |
| ---------------------------------------------------- | ------------ | ----------- | -------------- | ------ | ------------- | ---------------- |
| (i) Task-agnostic sub-1-bit base + task LoRA adapter | [TODO]       | [TODO]      | [TODO]         | [TODO] | [TODO]        | [TODO]           |
| (ii) Task-conditioned sub-1-bit, no adapter          | [TODO]       | [TODO]      | 0              | [TODO] | [TODO]        | [TODO]           |
| (iii) Task-conditioned sub-1-bit + task adapter      | [TODO]       | [TODO]      | [TODO]         | [TODO] | [TODO]        | [TODO]           |

If (ii) matches or exceeds (i) at matched memory, allocation beats addition at extreme compression and task-conditioned quantization is justified on accuracy grounds. If (i) wins, the honest conclusion is that the deployed adapter pattern dominates and task-conditioned quantization does not justify its per-task compression cost. **Outcome: [TODO].**

### 8.4 Production cost of the specialist fleet

Task-conditioned quantization produces one full artifact per task, where the adapter pattern produces one base plus small per-task modules. Two costs follow and must be reported honestly.

- **Compression cost.** N tasks require N quantization runs. [TODO: measured wall-clock and hardware cost per run, and the implied cost of a fleet of N specialists.]
- **Storage and residency.** [TODO: artifact size per specialist at the operating ebpw, how many specialists fit in the memory occupied by one 4-bit generalist of the same base model, and the cost of swapping specialists at inference time.]

The storage comparison is the crux of the deployment argument: if several sub-1-bit specialists are co-resident within the footprint of a single higher-precision generalist, the fleet architecture is viable; if not, the accuracy results must carry the argument alone.

---

## 9. Generalization versus benchmark fitting (E3)

Calibrating on GSM8K training data and evaluating on GSM8K test is legitimate but insufficient to establish that arithmetic reasoning was preserved rather than the benchmark fitted.

**Table 7.** Transfer to unseen arithmetic reasoning benchmarks.

| Configuration       | GSM8K  | SVAMP  | ASDiv  | MultiArith | MATH   |
| ------------------- | ------ | ------ | ------ | ---------- | ------ |
| General calibration | [TODO] | [TODO] | [TODO] | [TODO]     | [TODO] |
| Task-conditioned    | [TODO] | [TODO] | [TODO] | [TODO]     | [TODO] |

**Contamination audit.** [TODO: state explicitly which GSM8K split supplied calibration data, confirm no test-split overlap, and describe the check performed. Reviewers should be assumed to suspect contamination until this is shown.]

---

## 10. Limitations

[TODO: complete from the actual experimental record. Candidates to address explicitly:]

- Seed count and measurement variance on GSM8K at low bit-width. [TODO]
- Model and scale coverage; whether findings were verified on more than one architecture or size. [TODO]
- Whether real latency and memory were measured on hardware, or only theoretical compression reported. [TODO]
- Whether mixed allocation is supported by the existing CUDA kernels, or requires kernel work not undertaken here — a mixed 1-bit/4-bit scheme complicates the kernel story that makes uniform sub-1-bit fast in the first place. [TODO]
- Single task studied (arithmetic reasoning); whether the specialization argument transfers to other agentic subtasks such as tool selection, extraction, or classification is untested. [TODO]
- Comparison coverage: whether AYOT-style self-generated reasoning-trace calibration and the TASA/TAQ allocation methods were reproduced as baselines, or only cited. [TODO]

---

## 11. Conclusion

[TODO: write after results. The conclusion must not overstate. If the evidence supports it, the claim is that at sub-1-bit, task-conditioned compression yields usable task-specific models at memory budgets where general-purpose models are unusable, and that this makes fleets of cheap specialists a plausible substrate for agentic pipelines. If the evidence does not support it, state the operating point at which specialization stops paying and why.]

---

## References

Verified as of drafting. [TODO: complete bibliographic details — venue, volume, pages — and confirm each resolves before submission.]

- Chong, H., Kim, D., Kim, C., Choi, M. _NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models._ ICML 2026. arXiv:2602.06694.
- _Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization_ (TASA). arXiv:2607.00908.
- _You Had One Job: Per-Task Quantization Using LLMs' Hidden Representations_ (TAQ). OpenReview `r01XsoS9Wu`. [TODO: confirm venue and author list.]
- _Attend to Your Own Thoughts: Breaking the Barrier for Post-Training Quantization of Reasoning LLMs through the Lens of 1.58-Bit Quantization_ (ScaleQ-1.58 / AYOT). arXiv:2608.01078.
- _Compressing Language Models for Specialized Domains._ arXiv:2502.18424.
- _Preserving LLM Capabilities through Calibration Data Curation: From Analysis to Optimization._ arXiv:2510.10618.
- Belcak, P., Heinrich, G., et al. _Small Language Models are the Future of Agentic AI._ arXiv:2506.02153.
- Ma, S., et al. _The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits._ arXiv:2402.17764.
- _Achieving binary weight and activation for LLMs using Post-Training Quantization._ arXiv:2504.05352.
- Apple. _Apple Intelligence Foundation Language Models — Tech Report 2025._ arXiv:2507.13575.
- Apple Machine Learning Research. _Introducing Apple's On-Device and Server Foundation Models._ 2024.
- Android Developers Blog. _A New Foundation for AI on Android._ December 2023.
- HuggingFace. _Mixture of Experts Explained._ Blog post.
- [TODO: GSM8K — Cobbe et al., 2021; and citations for each held-out benchmark actually evaluated.]

# Industry and deployment landscape

_Evidence sweep for PAPER.md §1 (motivation), §3 (related work), §8.3 (allocation vs. addition)
and §8.4 (fleet economics). Compiled 2026-08-11._

## How to read this

Every number below carries one of three tags. Nothing is asserted without one.

| Tag | Meaning |
| --- | --- |
| `[EXTERNAL]` | From a cited third party. Not reproduced here. Vendor claims are marked as such. |
| `[DERIVED]` | Computed in this document from `[REPO]` figures plus stated arithmetic. Formula shown. |
| `[REPO]` | Measured in this repository. Path given. |

**Source grade** is stated per item: **primary** (vendor engineering blog, model card, arXiv,
official docs), **secondary** (reputable trade press, curated case-study database), or
**unsourced** (content marketing — recorded only so it is not mistaken for evidence later).

---

## 1. The competitive floor moved, and it landed on our exact base model

This is the most consequential finding in the sweep. It bears directly on the paper's central
premise, and it is not favourable.

### 1.1 What PrismML shipped

**PrismML** is a Caltech-originated lab that came out of stealth in late March 2026.
Source grade: **primary** (vendor announcements, HuggingFace model cards, Apache 2.0 artifacts).

| Release | Date | Format | Notes |
| --- | --- | --- | --- |
| 1-bit Bonsai 8B / 4B / 1.7B | 2026-03-31 | `Q1_0_g128` | Apache 2.0, GGUF + MLX |
| Ternary Bonsai 8B / 4B / 1.7B | 2026-04-16 | 1.58-bit ternary | group-128, FP16 scale |
| 1-bit Bonsai 27B | 2026-07 | `Q1_0_g128` | ~4 GB, phone via WebGPU |

**The `Q1_0` format, precisely** `[EXTERNAL]`: each weight is one bit — `0 → −scale`,
`1 → +scale` — and every group of 128 weights shares one FP16 scale. That is
**1.125 effective bits per weight** (1 sign bit + 16 bits amortised over 128). Applied
**end-to-end: embeddings, attention projections, MLP projections, and the LM head**, with — in
their words — no higher-precision escape hatches.

Note the structural resemblance to our own accounting: a sign bit plus an amortised group scale
is the same shape as our INT4 4.25 bpw figure (4 bits + two 16-bit group tensors over 128). Their
bpw arithmetic is honest and directly comparable to `compute_model_bits`.

### 1.2 Bonsai-1.7B is derived from Qwen3-1.7B

`[EXTERNAL]`, from the `prism-ml/Bonsai-1.7B-gguf` model card:

- Base: **Qwen3-1.7B**. Same 28 decoder blocks, GQA 16 query / 8 KV heads, SwiGLU, RoPE, RMSNorm,
  vocab 151,936, 32,768 context. **The same checkpoint this study compresses.**
- **0.24 GB GGUF on disk (~248 MB ≈ 236 MiB)**, 14.2× smaller than FP16.
- **1.125 bpw across the whole network**, embeddings and LM head included.
- **GSM8K 66.3.**
- Apache 2.0, downloadable today.

### 1.3 The comparison that will decide the paper's reception

| Artifact | Whole-model bpw | Stored | GSM8K | General-purpose? | Source |
| --- | ---: | ---: | ---: | :---: | --- |
| Qwen3-1.7B FP16 | 16.000 | 3 281.7 MiB | 0.700 | yes | **unverified** — no artifact in repo (see §6.2) |
| **Bonsai-1.7B** | **1.125** | **~236 MiB** | **0.663** | **yes** | `[EXTERNAL]` vendor card |
| This work, Exp 13 (bf16 anchor) | 5.459 | 1 119.8 MiB | 0.472 | no | `[REPO]` `results/Qwen3-1.7B__keep16_19_metamathqa__1p0bit/` |
| This work, Exp 19 (INT4 anchor) | 4.085 | 837.8 MiB | 0.448 | no | `[REPO]` `results/Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit/` |

Read plainly: **from the same base model, a general-purpose artifact at 1.125 bpw is roughly
3.6× smaller than our best task-conditioned artifact and scores ~48% higher on the very task
ours was specialised for.**

**The paper's premise is the specific casualty.** PAPER.md §1 argues that below one bit,
"general-purpose capability becomes unaffordable, while task-specific capability may not."
Bonsai-1.7B is a general-purpose model at 1.125 bpw that is neither unaffordable nor
incapable. The premise cannot stand in its current form.

### 1.4 Four fair counterarguments — none of which rescue the premise, but all of which belong in the paper

1. **Protocol mismatch, and it is real.** Ours is lm-eval 0.4.12, 250 problems, 5-shot,
   strict-match, no chat template `[REPO]`. Bonsai-8B's card states EvalScope v1.4.2 + vLLM
   0.15.1 on H100; the 1.7B card does not state a protocol at all `[EXTERNAL]`. Sample count,
   shot count and extraction rule are all unknown for the 1.7B figure. This is a genuine
   caveat — but a 0.663-vs-0.448 gap at 3.6× less memory is far outside what harness
   differences plausibly explain.
2. **PTQ vs. undisclosed method.** NanoQuant is calibration-only PTQ with no retraining
   `[REPO]`, ~1.5 GPU-hours per artifact. PrismML does not disclose whether Bonsai is QAT,
   PTQ, or distillation `[EXTERNAL]` — the announcement and both model cards are silent. If it
   is QAT, this is not a method-to-method comparison. It remains a deployment-to-deployment
   comparison, which is the one a reviewer will make.
3. **Bonsai is a product, not a reproducible baseline.** Undisclosed method, undisclosed
   training data, vendor-run evaluations. It cannot be cited as a scientific result. It can and
   will be cited as evidence that the operating point is occupied.
4. **They solved the term we never touched.** Our unquantized tied embedding table is
   593.7 MiB — **71% of our best checkpoint** `[REPO]`. Bonsai quantizes embeddings and the LM
   head at the same 1.125 bpw as everything else. Our REPORT.md "Next" item 5 already
   identified embedding quantization as the largest remaining win; this is external
   confirmation that it was the right call and that we did not make it.

### 1.5 The cheap experiment that settles it

`prism-ml/Bonsai-1.7B-gguf` is Apache 2.0 and on HuggingFace. Running our exact protocol
(lm-eval 0.4.12, `gsm8k`, `limit=250`, `num_fewshot=5`, strict + flexible) against it costs one
eval run and produces a like-for-like number under our own harness. Until that is done, both
0.663 and any rebuttal of it are hearsay. **This should be the first thing run when the studio
is back.**

---

## 2. The adapter pattern — the E4 opponent, in detail

PAPER.md §1.1 currently frames adapter-based specialization as a design choice found in some
deployed systems. That understates it considerably. It is mature, heavily optimised serving
infrastructure with named production deployments, and it is the arm of E4 our approach must beat.

### 2.1 What is actually deployed

| System | What it does | Source grade |
| --- | --- | --- |
| **S-LoRA** ([arXiv:2311.03285](https://arxiv.org/abs/2311.03285)) | **Thousands** of concurrent adapters on one GPU. Unified Paging puts adapter weights of differing ranks and KV-cache tensors of differing lengths in one memory pool to cut fragmentation; adapters live in host RAM and are fetched on demand. Custom CUDA kernels for heterogeneous batching. **Up to 4× throughput** over HF PEFT and naive-LoRA vLLM, and adapter count up by "several orders of magnitude." | primary |
| **LoRAX** (Predibase) | Dynamic adapter loading over a shared base. Powers LoRA Land. | primary |
| **vLLM multi-LoRA** ([vLLM blog, 2026-02-26](https://vllm.ai/blog/2026-02-26-multi-lora)) | vLLM 0.15.0+, dense *and* MoE bases (GPT-OSS, Qwen3-MoE, DeepSeek, Llama MoE). Benchmarked at 8 adapters in parallel, rank 32, on GPT-OSS 20B. After optimisation: **+19% output tokens/sec and −8% TTFT versus the base-only baseline**; 454% OTPS improvement across releases. Final: 171 OTPS, 124 ms TTFT. | primary |
| **AWS SageMaker / Bedrock** | Multi-LoRA productised on managed infrastructure. | primary |
| **Modular MAX** | LoRA adapter serving documented as a first-class feature. | primary |

The overhead figure deserves emphasis: **multi-adapter serving is now roughly free** relative to
serving the base alone. It was 10× worse on TTFT at first; engineering closed the gap.

### 2.2 Named production deployments

- **Convirza** ([Predibase case study](https://predibase.com/blog/convirza-case-study),
  [ZenML](https://www.zenml.io/llmops-database/multi-lora-serving-for-agent-performance-analysis-at-scale)) —
  **60+ task-specific LoRA adapters, one per performance indicator, on a single Llama-3-8B
  base.** Millions of call-hours per month. **10× lower cost than OpenAI, +8% F1, +80%
  throughput, sub-0.1 s inference.** Source grade: primary (vendor) / secondary (ZenML).
  This is a direct, operating instance of "a fleet of task specialists serving an agentic
  pipeline" — built the other way.
- **Predibase LoRA Land** ([arXiv:2405.00732](https://arxiv.org/abs/2405.00732)) — 310 models
  across 10 bases × 31 tasks. 4-bit LoRA beats base models by 34 points and GPT-4 by 10 on
  average, **on their own tasks**. 25 Mistral-7B adapters served concurrently from one
  A100-80GB. **Under $8 of GPU cost per fine-tune.** Source grade: primary.

### 2.3 The storage arithmetic

This is the decisive quantitative comparison, and it is unambiguous.

**Layer dimensions**, verified from the model repr in
`logs/Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit__20260730_122759.log` `[REPO]`:
28 blocks × {q 2048→2048, k 2048→1024, v 2048→1024, o 2048→2048, gate 2048→6144,
up 2048→6144, down 6144→2048}. Linear weights 1,409,286,144; embeddings + norms 311,288,832;
total 1,720,574,976 — all three exactly matching `compute_model_bits` output.

**LoRA parameter count** `[DERIVED]`. A rank-`r` adapter on a weight of shape (out × in) adds
`r·(in + out)` parameters.

- Per block, all seven linears: `4096r + 3072r + 3072r + 4096r + 8192r + 8192r + 8192r = 38 912r`
- Across 28 blocks: **1,089,536·r** parameters
- Attention-only (q, k, v, o), the common production choice: `14 336r` per block →
  **401,408·r** parameters

| Adapter scope | rank | Params | Size at bf16 |
| --- | ---: | ---: | ---: |
| Attention-only | 8 | 3.21 M | **6.12 MiB** |
| Attention-only | 16 | 6.42 M | **12.25 MiB** |
| Attention-only | 32 | 12.85 M | **24.50 MiB** |
| All linears | 16 | 17.43 M | 33.25 MiB |
| All linears | 32 | 34.87 M | 66.50 MiB |

**Fleet footprint for N tasks** `[DERIVED]`, using attention-only rank-16 adapters (12.25 MiB)
and a hypothetical uniform 4-bit generalist base
(`1,720,574,976 × 4 / 8 / 1024² = 820.4 MiB`):

| Architecture | N = 1 | N = 10 | N = 60 |
| --- | ---: | ---: | ---: |
| **(A) 4-bit base + adapters** | 832.7 MiB | **943 MiB** | **1 555 MiB** |
| (B) Bonsai-1.7B base + adapters *(untested — see §2.5)* | 248 MiB | 359 MiB | 971 MiB |
| **(C) This paper — independent artifacts** | 837.8 MiB | **8 378 MiB** | **50 268 MiB** |
| (D) This paper + shared embedding table | 837.7 MiB | 3 034 MiB | 15 234 MiB |

Ratio of (C) to (A): **1.01× at N=1, 8.9× at N=10, 32.3× at N=60.** Even the most generous
variant (D), which assumes specialists share one unquantized embedding table, is 3.2× worse at
N=10 and 9.8× worse at N=60.

**At runtime it is worse still.** Our binary factors unpack to bf16 ±1 at load, so a specialist
is **2 941.5 MiB resident** `[REPO]` and swapping tasks means reloading ~2.9 GiB. The adapter
pattern keeps one base resident and swaps a few MiB, with S-LoRA-style host-RAM paging for cold
adapters. **Exactly one of our specialists is co-resident.**

**Conclusion for §8.4:** task-conditioned compression has no storage advantage at N=1 and loses
by an order of magnitude at fleet scale. The fleet-economics argument cannot be made in the
paper's current direction. It has to be reported as a negative result.

### 2.4 Adapters over quantized bases already work

This matters because the natural rebuttal — "adapters need a high-precision base" — is false at
4 bits `[EXTERNAL]`, from vLLM docs and forums (primary):

- vLLM serves **bitsandbytes QLoRA, GPTQ, and AWQ** bases with adapters applied at inference,
  unmerged.
- **GPTQ and AWQ support dynamic adapter hot-swapping.**
- Limits worth noting: bitsandbytes QLoRA fixes adapter selection at startup (no hot-swap),
  is Llama-only, and lacks tensor/pipeline parallelism; and **adapters containing
  `embed_tokens.weight` are unsupported on quantized bases**.

That last limitation is quietly interesting for us: embeddings are exactly where our remaining
budget sits, and the adapter pattern cannot reach them.

### 2.5 How far down the adapter pattern has been pushed

| Work | Base precision | Result |
| --- | --- | --- |
| **Apple on-device** ([arXiv:2507.13575](https://arxiv.org/abs/2507.13575)) | 2-bit QAT | Adapters recover quality lost to compression. Framework ships "guided generation, constrained tool calling, and LoRA adapter fine-tuning" — all three confirmed in the abstract. |
| **Recover-LoRA** ([arXiv:2606.04238](https://arxiv.org/abs/2606.04238)) | W4 base, gate+up at 2-bit | **80–95% accuracy recovery on 9 of 12 benchmarks** on Qwen3-4B, from **10k synthetic samples, no labels**. 7.5–23.3% TPS gain over uniform W4. **Does not test below 2 bits.** Note the structure: selective mixed precision with most layers held higher — the same "anchor" idea as our INT4 blocks, reached independently. |
| **LowRA** ([arXiv:2502.08141](https://arxiv.org/abs/2502.08141)) | under 2 bits | LoRA fine-tuning below 2-bit base precision. |
| **LoTA-QAF** ([arXiv:2505.18724](https://arxiv.org/abs/2505.18724)) | quantized | Ternary adaptation that merges losslessly into quantized weights; beats 16-bit LoRA by up to 5.14% on MMLU. |
| **BitLoRA** (Expert Systems with Applications) | **BitNet 1.58-bit** | Adapter whose linear layers are themselves BitLinear at 1.58-bit, for federated on-device agents. States that no prior architecture combined BitNet-class inference efficiency with LoRA. |

**The genuine gap, and it is ours to take:** the published frontier for adapter-over-quantized-base
stops at **1.58 bits**. Nobody has reported LoRA adapters over a **sub-1-bit** base. E4 as
specified in PAPER.md — arm (i) task-agnostic sub-1-bit base + task adapter — is therefore a
real, unoccupied experiment rather than a formality. It is also the experiment most likely to
kill our approach, which is precisely why it should be run.

---

## 3. Evidence that supports the agentic motivation

This section survives the sweep intact. The motivation is well-founded; only the mechanism is
contested.

- **NVIDIA Data Flywheel Blueprint**
  ([NVIDIA Technical Blog](https://developer.nvidia.com/blog/enhance-your-ai-agent-with-data-flywheels-using-nvidia-nemo-microservices/),
  [GitHub](https://github.com/NVIDIA-AI-Blueprints/data-flywheel)) — a fine-tuned
  **Llama-3.2-1B reaches ~98% of Llama-3.3-70B tool-calling accuracy** in a production agent,
  **cutting inference cost by over 98%** at **70× smaller**. Fine-tuned on xLAM (~60k tool-calling
  examples). NVIDIA is explicit that this holds for "simpler tool calling use cases where an
  agent is routing between a small set of tools." Source grade: **primary**. This is the single
  best citation for PAPER.md §1's claim that agentic subtasks are narrow enough for specialists.
  Corrects a figure I quoted earlier from a secondary source: the 98% is tool-calling accuracy
  retention *and* separately cost reduction, not "94–96% routing accuracy."
- **Better Harnesses, Smaller Models** ([arXiv:2607.08938](https://arxiv.org/html/2607.08938)) —
  recovers **89.7% of frontier performance at 4% of the cost**, by lifting task difficulty out
  of the model and into the harness (instructions, tools, orchestration loops) via a meta-agent
  that learns from agent failures. Works best on "repetitive workflows" and "SLMs with
  sufficient base capabilities." Source grade: **primary**.
  **Cite this as a competing explanation we do not control for.** If harness engineering
  recovers ~90% of frontier quality on a stock small model, the marginal value of a
  task-conditioned *compression* is a residual on top of that, not the whole gap.
- **NVIDIA code review** ([NVIDIA blog](https://developer.nvidia.com/blog/fine-tuning-small-language-models-to-optimize-code-review-accuracy/)) —
  a small model rating code reviews critical/major/minor/trivial. Source grade: primary.
- **ZenML LLMOps Database** ([blog](https://www.zenml.io/blog/llmops-in-production-457-case-studies-of-what-actually-works),
  [dataset](https://huggingface.co/datasets/zenml/llmops-database)) — **1,182 production case
  studies**, curated, with technical detail. Source grade: **secondary but curated**. This is
  the right corpus to cite for deployment claims instead of blog assertions.
- **Snowflake Cortex AI** ships task-specific models (translation, summarisation, sentiment,
  document analysis) as products; **Azure OpenAI Model Distillation** productises
  distil-to-specialist with integrated stored completions and evaluation. Source grade: primary.
  Specialization-as-a-product is real — delivered by distillation and fine-tuning, never by
  compression.

---

## 4. On-device runtimes — I need to correct my earlier claim

In the previous summary I said no mainstream on-device runtime has a sub-1-bit path. That was
wrong in two ways, and the correction matters because it removes one of our claimed obstacles.

**What is actually available** `[EXTERNAL]`, source grade primary (llama.cpp docs, vendor docs):

- **llama.cpp upstream has had sub-2-bit for a long time.** `IQ1_S` is **1.56 bpw**;
  `IQ2_XXS` is **2.06 bpw**. These are the I-quant family.
- **They require an importance matrix** (`imatrix`). `llama-quant.cpp` refuses to emit `IQ1_S`
  without one — *"The result will be garbage, so bailing out."*
- **PrismML ships `Q1_0` kernels at 1.125 bpw** in forks of llama.cpp (CUDA + Metal), MLX, and
  mlx-swift. Forks, not upstream — but shipping, and running on phones.
- Meanwhile the *NPU* path is conservative: Qualcomm AI Hub, Google LiteRT QNN, Arm KleidiAI and
  ExecuTorch standardise on **8-bit, with 4-bit increasingly supported**. Sub-2-bit on NPUs is
  not a thing yet.

**Two consequences for the paper:**

1. **The "no kernel exists" excuse is weaker than PAPER.md §10 assumes.** Sub-1-bit CPU/GPU
   kernels exist and ship. Our binary path's compression being file-only (142 MiB stored →
   2 245.8 MiB resident `[REPO]`) is a gap in *this repository*, not in the field. The
   limitation should be stated as ours, not the state of the art's.
2. **`imatrix` is deployed calibration-conditioned quantization.** It weights quantization error
   by activation importance measured on a calibration corpus — and `llama-quantize --imatrix`
   lets any user supply *their own* corpus. Practitioners have been building task-conditioned
   extreme quantizations informally since I-quants landed. This is prior art in the practice,
   even if not in the literature, and a reviewer familiar with llama.cpp will raise it.

---

## 5. The task-aware quantization literature already owns our motivation

| Work | Regime | What it establishes |
| --- | --- | --- |
| **TAQ** ([arXiv:2511.06516](https://arxiv.org/abs/2511.06516)) | mixed-precision, fixed bit budget | Training-free per-task bit allocation from small unlabeled task prompts. Three scoring rules (TAQ-IS, TAQ-KL, TAQ-O). Includes real throughput/latency measurement. |
| **TASA** ([arXiv:2607.00908](https://arxiv.org/abs/2607.00908)) | 3, 4, 8 bits | Perplexity Illusion; pure task calibration degrades quality; optimum at an intermediate general/task mix. |
| **TACQ** ([arXiv:2504.07389](https://arxiv.org/abs/2504.07389)) | 2–3 bits | Conditions quantization on task "weight circuits" via quantization-aware localization + magnitude-sharpened gradient. Recovers 96% of FP16 MMLU at 3.1 bits on Llama-3-8B-Instruct. **Not currently cited in PAPER.md — it should be.** |
| **AYOT / ScaleQ-1.58** ([arXiv:2608.01078](https://arxiv.org/abs/2608.01078)) | 1.58 bits | Calibration on the model's own reasoning traces. |
| **MLoRQ** ([BMVC 2025](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_668/paper.pdf)) | mixed | **Joint per-layer bit-width *and rank* allocation** under a memory constraint, via intra- then inter-layer optimization. **The direct threat to our "rank allocation is a different problem" claim.** |
| **LittleBit** ([arXiv:2506.13771](https://arxiv.org/abs/2506.13771), NeurIPS 2025) | **0.1 bpw** | Sub-1-bit via latent factorization + binarization, with learned per-rank importance and multi-scale compensation. ~31× memory reduction; Llama2-13B under 0.9 GB. **Someone is already far below us in a factorized parameterization.** |

**TAQ has written our motivation paragraph.** Verbatim from the paper:

> "Many deployed applications require only a narrow subset of model capabilities, such as code
> completion, mathematical reasoning, or domain-specific question answering, which motivates
> compression methods that can preserve the capabilities most relevant to the target use case
> **while avoiding task-specific training or separate fine-tuned models**."

PAPER.md §1 presents this framing as its own. It must be attributed and then differentiated.
After this sweep, the differentiators that survive are narrow: **the operating point (below
1.125 bpw, where the commercial floor now sits) and the allocation variable (rank, contested by
MLoRQ)**. "Task-aware compression is a good idea" is no longer available as a contribution.

---

## 6. Source quality audit

### 6.1 What I deliberately excluded

Searches for practitioner commentary returned mostly content marketing. These claims circulate
widely and are **unsourced**; they should not enter the paper:

- "80% of production use cases work on a laptop model at 95% less cost"
- "a fine-tuned 7B cut tier-1 support costs 90% with 3× faster responses"
- "serving a 7B is 10–30× cheaper than a 70–175B"
- "a hybrid router appears in ~40% of production deployments"

**LinkedIn specifically yielded nothing citable.** LinkedIn is largely closed to search crawlers;
queries aimed at it surfaced Medium reposts and vendor marketing. The Convirza, NVIDIA, and
ZenML items above make the same arguments with attribution. Use those.

### 6.2 What remains unverified in our own work

Independent of the web sweep, and blocking for §4.4 and §8:

- **FP16 GSM8K 0.700** — first appears as a hardcoded literal in `gen_charts.py` (2026-07-22).
  No log, no result JSON, no `--fp_baseline` GSM8K run exists in this repository.
- **FP16 HumanEval 0.378 and Bonsai 0.323** — traced to a conversational message
  (transcript `6c5ac238`, 2026-08-04): *"float baseline for 250 samples is 0.378, bonsai is
  0.323. you don't need to run anything."*

These are the denominators of every retention claim in REPORT.md and PAPER.md. **The Bonsai
0.323 figure is now doubly suspect**: §1 above shows Bonsai-1.7B reports GSM8K 66.3, which does
not sit comfortably with a 0.42 GSM8K bar attributed to the same family. Either the bar came
from a pre-release or different Bonsai artifact, or it is wrong. A reviewer who finds
Bonsai-1.7B will assume we chose a weak baseline. This must be resolved before submission.

---

## 7. What this changes in PAPER.md

Section by section, concretely.

### §1 Introduction — the premise needs rewriting

- The claim "below one bit, general-purpose capability becomes unaffordable" is **contradicted by
  a shipping artifact on our own base model**. It cannot survive as stated.
- Salvageable reframing, if the data supports it after the runs in §8 below: *general-purpose
  capability at extreme compression currently requires either undisclosed training-time methods
  or full-network quantization including embeddings; the question is whether calibration-only
  PTQ, which costs ~1.5 GPU-hours and no retraining, can reach a useful operating point at all,
  and whether task conditioning helps it get there.* That is a much smaller claim. It is also
  defensible, and it is genuinely ours.
- Attribute the "narrow subset of capabilities" motivation to TAQ.
- Add the NVIDIA Data Flywheel figure as the primary agentic citation.

### §1.1 "Not adapter-based specialization" — concede more

- Current text treats adapters as one deployed pattern among several. Replace with the §2
  evidence: thousands of adapters per GPU, ~zero serving overhead, named 60-adapter production
  deployments, adapters over 4-bit bases with hot-swap.
- Then state the narrowed claim honestly: **we do not compete with the adapter pattern on fleet
  economics — we lose.** Our question is whether allocation alone buys task competence at a
  budget where the base itself is sub-1-bit, a regime in which adapters are untested (§2.5).

### §3 Related work — three additions and one correction

- Add **TACQ**, **MLoRQ**, **LittleBit** (all threaten novelty; none currently cited).
- Correct **TAQ** to `arXiv:2511.06516` rather than the bare OpenReview ID.
- Add a paragraph on **deployed practice**: `imatrix`-conditioned I-quants, and PrismML's Q1_0.

### §8.3 Allocation vs. addition — now the paper's most valuable experiment

- §2.5 shows the frontier for adapters-over-quantized-bases stops at 1.58 bits. Below one bit is
  unoccupied. E4 arm (i) is a genuine contribution regardless of outcome.
- Recover-LoRA gives a concrete recipe to port: LoRA + logit distillation on ~10k synthetic
  samples, data-free, 80–95% recovery at 2 bits.

### §8.4 Fleet economics — convert to a negative result

- The §2.3 table is the honest answer: parity at N=1, 8.9× worse at N=10, 32.3× worse at N=60,
  and exactly one specialist co-resident at runtime.
- Frame it as a *finding*: task-conditioned compression buys nothing in fleet storage, so if the
  approach is to be justified it must be on accuracy at a budget the adapter pattern cannot
  reach — which is precisely what E4 tests.

### §10 Limitations — one correction

- "Mixed allocation may require kernel work not undertaken" understates the situation in one
  direction and overstates it in another. Sub-1-bit kernels **exist and ship** (llama.cpp IQ1_S
  at 1.56 bpw; PrismML Q1_0 at 1.125 bpw). Our file-only compression is a limitation of this
  repository, not of the field.

---

## 8. Experiments this sweep implies

Ordered by decisiveness per GPU-hour.

1. **Benchmark Bonsai-1.7B under our own protocol.** One eval run, no quantization. Settles
   §1.3 and fixes the 0.42 bar. **Do this first.**
2. **Quantize the embedding table.** 593.7 MiB is 71% of our checkpoint and Bonsai shows it is
   compressible to ~1.1 bpw. Until this is done, our whole-model bpw cannot be compared to
   anything in the field.
3. **Any run below `bits=1.0`.** Still zero in the repository. `11_run_bpw_sweep_experiment.sh`
   is written and unrun.
4. **E4 arm (i): LoRA over a sub-1-bit base**, Recover-LoRA recipe. The unoccupied gap, and the
   experiment most likely to falsify the approach.
5. **Calibration mixing-ratio sweep.** Still zero data points; the TASA-inversion hypothesis is
   untested.
6. Resolve the FP16 GSM8K and HumanEval baselines (§6.2).

---

## 9. Source index

**Primary — vendor / official**
- PrismML: [1-bit Bonsai](https://prismml.com/news/bonsai-8b) · [Ternary Bonsai](https://prismml.com/news/ternary-bonsai) · [Bonsai 27B](https://prismml.com/news/prismml-releases-bonsai-27b)
- HuggingFace: [Bonsai-1.7B-gguf](https://huggingface.co/prism-ml/Bonsai-1.7B-gguf) · [Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf) · [Bonsai-1.7B-mlx-1bit](https://huggingface.co/prism-ml/Bonsai-1.7B-mlx-1bit)
- [vLLM multi-LoRA blog (2026-02-26)](https://vllm.ai/blog/2026-02-26-multi-lora) · [vLLM bitsandbytes docs](https://docs.vllm.ai/en/stable/features/quantization/bnb/) · [vLLM forum: 4-bit + LoRA](https://discuss.vllm.ai/t/support-for-deploying-4-bit-fine-tuned-model-with-lora-on-vllm/1186)
- [AWS: multi-LoRA on SageMaker/Bedrock](https://aws.amazon.com/blogs/machine-learning/efficiently-serve-dozens-of-fine-tuned-models-with-vllm-on-amazon-sagemaker-ai-and-amazon-bedrock/) · [Modular LoRA docs](https://docs.modular.com/serve/lora-adapters/)
- [Predibase: Convirza case study](https://predibase.com/blog/convirza-case-study)
- NVIDIA: [Data Flywheel blog](https://developer.nvidia.com/blog/enhance-your-ai-agent-with-data-flywheels-using-nvidia-nemo-microservices/) · [Blueprint repo](https://github.com/NVIDIA-AI-Blueprints/data-flywheel) · [SLM code review](https://developer.nvidia.com/blog/fine-tuning-small-language-models-to-optimize-code-review-accuracy/)
- [Arm: LLM quantization on mobile CPUs](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/llm-quantization-for-mobile-deployment) · [Google LiteRT QNN](https://developers.googleblog.com/unlocking-peak-performance-on-qualcomm-npu-with-litert/) · [Qualcomm AI Hub](https://workbench.aihub.qualcomm.com/docs/hub/release_notes.html)
- [Azure OpenAI Model Distillation](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-model-distillation-in-azure-openai-service/4298627) · [Snowflake AI](https://www.snowflake.com/en/product/ai/)
- [llama.cpp quantization techniques](https://deepwiki.com/ggml-org/llama.cpp/7.3-quantization-techniques)

**Primary — academic**
- [S-LoRA 2311.03285](https://arxiv.org/abs/2311.03285) · [LoRA Land 2405.00732](https://arxiv.org/abs/2405.00732)
- [TAQ 2511.06516](https://arxiv.org/abs/2511.06516) · [TASA 2607.00908](https://arxiv.org/abs/2607.00908) · [TACQ 2504.07389](https://arxiv.org/pdf/2504.07389) · [AYOT 2608.01078](https://arxiv.org/abs/2608.01078)
- [MLoRQ (BMVC 2025)](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_668/paper.pdf) · [LittleBit 2506.13771](https://arxiv.org/abs/2506.13771)
- [Recover-LoRA 2606.04238](https://arxiv.org/abs/2606.04238) · [LowRA 2502.08141](https://arxiv.org/pdf/2502.08141) · [LoTA-QAF 2505.18724](https://arxiv.org/abs/2505.18724) · [BitLoRA](https://www.sciencedirect.com/science/article/abs/pii/S0957417426003106)
- [Better Harnesses, Smaller Models 2607.08938](https://arxiv.org/html/2607.08938) · [SLMs are the Future of Agentic AI 2506.02153](https://arxiv.org/abs/2506.02153) · [Apple Foundation Models 2507.13575](https://arxiv.org/abs/2507.13575)

**Secondary — curated**
- [ZenML LLMOps Database](https://www.zenml.io/blog/llmops-in-production-457-case-studies-of-what-actually-works) · [dataset](https://huggingface.co/datasets/zenml/llmops-database)
- [AIwire: PrismML emerges from stealth](https://www.hpcwire.com/aiwire/2026/04/06/prismml-emerges-from-stealth-with-1-bit-llm-family/)

_Compiled 2026-08-11 · companion to PAPER.md, REPORT.md, Figures.md_

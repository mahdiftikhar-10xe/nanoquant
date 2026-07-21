# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Layer-by-layer float-vs-quant generation drift experiment.

Quantizes the *whole* model (default: every decoder layer) with NanoQuant and
keeps a *float* copy of the same model, then feeds ONE GSM8K sample to each and
lets each generate autoregressively (default 256 tokens).

At every generation step we record, for each model:
    * the activation tensor of each decoder layer (last-token hidden state)
    * the lm_head output (logits over the vocabulary)

The two models generate INDEPENDENTLY (each greedily decodes its own tokens),
so the two trajectories diverge once they disagree. The comparison is therefore
POSITIONAL: float_activation[step_t] vs quant_activation[step_t]. The resulting
deviation curve blends pure quantization error with context divergence -- this
is intentional (see the design note in the plan / report).

For every (layer, generation-step) pair we compute two deviation metrics between
the float and quantized activation vectors:
    * cosine distance  (1 - cosine_similarity)
    * MSE

Outputs (written to OUTPUT_DIR):
    drift.json      full per-layer per-step metric arrays + both generations
    report.html     self-contained (inline SVG) per-layer line charts + heatmaps
    drift_cosine.png / drift_mse.png / drift_heatmap.png   (if matplotlib present)

All adjustable parameters are module-level CONSTANTS below (no CLI arguments).
Run inside the CUDA docker image via run_generation_drift_experiment.sh.
"""

import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from nanoquant.modules.hub import NanoQuantConfigDataclass, NanoQuantModel
from nanoquant.utils.load_utils import load_tokenizer
from nanoquant.utils.utils import cleanup_memory, get_decoder_layers


# ============================================================================
# CONSTANTS -- edit these to change the run
# ============================================================================
MODEL_ID = "Qwen/Qwen3-1.7B"
BITS = 1.0
QUANT_LAYERS = "all"          # NanoQuant spec: all | middle_half | a:b | i,j,k

GEN_TOKENS = 256              # tokens each model generates
GSM8K_SAMPLE_INDEX = 0        # which GSM8K sample to feed
GSM8K_SPLIT = "test"          # gsm8k split to draw the sample from
FEWSHOT = 0                   # 0 = zero-shot; >0 prepends N train exemplars
USE_CHAT_TEMPLATE = True      # wrap prompt with tokenizer chat template if present
GREEDY = True                 # True = deterministic argmax decoding

# Quantization / calibration knobs (reused NanoQuant config fields)
SEQLEN = 2048
NUM_CALIB_SAMPLES = 128
CALIB_DATASET = "wikitext2"
SEED = 0
TUNE_MODEL = True             # global KD tuning (set False for a fast smoke test)

# Where the quantized checkpoint is saved/loaded (path INSIDE the container)
QMODEL_PATH = "checkpoints/qwen3_1.7b__all__1p0bit.pt"

# Float reference dtype. bfloat16 keeps both models comfortably in memory;
# switch to torch.float32 for a stricter reference.
FLOAT_DTYPE = torch.bfloat16

OUTPUT_DIR = "results/generation_drift"

DEVICE = "cuda"
# ============================================================================


# ----------------------------------------------------------------------------
# Prompt construction
# ----------------------------------------------------------------------------
def build_gsm8k_prompt(tokenizer):
    """Load one GSM8K sample and build the generation prompt.

    Returns (prompt_text, sample_dict). Uses the HF `gsm8k` dataset directly --
    lm-eval owns the "official" 5/8-shot format, but for single-sample free
    generation a simple Question/Answer prompt is sufficient and self-contained.
    """
    from datasets import load_dataset

    test = load_dataset("gsm8k", "main", split=GSM8K_SPLIT)
    sample = test[GSM8K_SAMPLE_INDEX]

    shots = ""
    if FEWSHOT > 0:
        train = load_dataset("gsm8k", "main", split="train")
        for i in range(FEWSHOT):
            ex = train[i]
            shots += f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"

    user_text = f"{shots}Question: {sample['question']}\nAnswer:"

    if USE_CHAT_TEMPLATE and getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt_text = user_text

    return prompt_text, dict(sample)


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
def load_quant_model():
    """Quantize the whole model (or QUANT_LAYERS) with NanoQuant, return raw HF model."""
    print(f"Loading / quantizing NanoQuant model '{MODEL_ID}' (layers={QUANT_LAYERS})...")
    quant_config = NanoQuantConfigDataclass(
        model_id=MODEL_ID,
        bits=BITS,
        seed=SEED,
        num_calib_samples=NUM_CALIB_SAMPLES,
        calib_dataset=CALIB_DATASET,
        seqlen=SEQLEN,
        device_map="cpu",
        quant_layers=QUANT_LAYERS,
        tune_model=TUNE_MODEL,
    )

    nanoquant_model = NanoQuantModel.from_pretrained_quantize(
        model_id=MODEL_ID,
        qmodel_path=QMODEL_PATH,
        quant_config=quant_config,
        dtype=torch.bfloat16,
        device_map=DEVICE,
    )
    # from_pretrained_quantize double-wraps on the checkpoint-load path
    # (returns cls(cls(hf_model))), so unwrap until we reach the raw HF model.
    q_model = nanoquant_model.model
    while isinstance(q_model, NanoQuantModel):
        q_model = q_model.model
    cleanup_memory()

    if QMODEL_PATH and not os.path.exists(QMODEL_PATH):
        nanoquant_model._save_checkpoint(q_model, QMODEL_PATH)
        print(f"Saved quantized model to {QMODEL_PATH}")

    q_model.config.use_cache = True  # need KV cache for autoregressive capture
    q_model.eval()
    return q_model.to(DEVICE)


def load_float_model():
    """Load a float copy of the same model."""
    print(f"Loading float reference model '{MODEL_ID}' (dtype={FLOAT_DTYPE})...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=FLOAT_DTYPE,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.config.use_cache = True
    model.eval()
    return model.to(DEVICE)


# ----------------------------------------------------------------------------
# Autoregressive generation with per-step activation capture
# ----------------------------------------------------------------------------
@torch.no_grad()
def capture_generation(model, tokenizer, prompt_text, tag):
    """Greedily generate GEN_TOKENS and capture per-step activations.

    Returns dict with:
        hidden : list[step] -> list[layer] -> 1D cpu float32 tensor [hidden]
        logits : list[step] -> 1D cpu float32 tensor [vocab]  (lm_head output)
        token_ids : list[int]  the generated tokens
        text : str  decoded generation
    """
    num_layers = len(get_decoder_layers(model))
    device = next(model.parameters()).device

    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

    hidden_per_step = []   # [step][layer] -> cpu tensor
    logits_per_step = []   # [step] -> cpu tensor
    generated = []

    def record(outputs):
        # hidden_states is a tuple of len (num_layers + 1): index 0 is the
        # embedding output; indices 1..num_layers are the decoder-layer outputs.
        hs = outputs.hidden_states
        layer_vecs = []
        for L in range(1, num_layers + 1):
            layer_vecs.append(hs[L][:, -1, :].squeeze(0).detach().to("cpu", torch.float32))
        hidden_per_step.append(layer_vecs)
        last_logits = outputs.logits[:, -1, :].squeeze(0).detach().to("cpu", torch.float32)
        logits_per_step.append(last_logits)
        return last_logits

    def pick_next(last_logits):
        # GREEDY is the only supported/deterministic path; argmax on cpu logits.
        return int(torch.argmax(last_logits).item())

    # ---- prefill ----
    out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
    last_logits = record(out)
    past = out.past_key_values
    nxt = pick_next(last_logits)
    generated.append(nxt)

    # ---- decode loop (force full length; ignore EOS) ----
    for step in range(1, GEN_TOKENS):
        cur = torch.tensor([[nxt]], device=device)
        out = model(input_ids=cur, past_key_values=past, use_cache=True,
                    output_hidden_states=True)
        last_logits = record(out)
        past = out.past_key_values
        nxt = pick_next(last_logits)
        generated.append(nxt)
        if (step + 1) % 32 == 0:
            print(f"  [{tag}] generated {step + 1}/{GEN_TOKENS} tokens")

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "hidden": hidden_per_step,
        "logits": logits_per_step,
        "token_ids": generated,
        "text": text,
        "num_layers": num_layers,
    }


# ----------------------------------------------------------------------------
# Deviation metrics
# ----------------------------------------------------------------------------
def _cos_dist(a, b):
    return 1.0 - torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-12).item()


def _mse(a, b):
    return (a - b).pow(2).mean().item()


def compute_drift(float_cap, quant_cap):
    """Per-layer, per-step cosine distance + MSE between float and quant.

    Returns dict: layer_label -> {"cos_dist": [T], "mse": [T]}.
    Layer labels are "layer_00".."layer_NN" plus "lm_head".
    """
    steps = min(len(float_cap["hidden"]), len(quant_cap["hidden"]))
    num_layers = float_cap["num_layers"]

    drift = {}
    for L in range(num_layers):
        label = f"layer_{L:02d}"
        drift[label] = {"cos_dist": [], "mse": []}
    drift["lm_head"] = {"cos_dist": [], "mse": []}

    for t in range(steps):
        for L in range(num_layers):
            f = float_cap["hidden"][t][L]
            q = quant_cap["hidden"][t][L]
            label = f"layer_{L:02d}"
            drift[label]["cos_dist"].append(_cos_dist(f, q))
            drift[label]["mse"].append(_mse(f, q))
        # lm_head logits
        f = float_cap["logits"][t]
        q = quant_cap["logits"][t]
        drift["lm_head"]["cos_dist"].append(_cos_dist(f, q))
        drift["lm_head"]["mse"].append(_mse(f, q))

    return drift


# ----------------------------------------------------------------------------
# Visualization -- self-contained inline SVG (no external deps)
# ----------------------------------------------------------------------------
def _svg_line(values, title, color, y_label):
    """Render a 1D series (y vs generation-step index) as an SVG line chart."""
    v = list(values)
    n = len(v)
    vmax = max(v) if v else 1.0
    vmax = vmax or 1.0
    width, height, pad = 520, 150, 34
    plot_w, plot_h = width - 2 * pad, height - 2 * pad
    pts = []
    for i, val in enumerate(v):
        x = pad + (i / max(1, n - 1)) * plot_w
        y = pad + plot_h - (val / vmax) * plot_h
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'style="max-width:{width}px" font-family="monospace" font-size="11">']
    parts.append(f'<text x="{pad}" y="14" font-size="12" font-weight="bold" '
                 f'fill="currentColor">{title}</text>')
    # axes
    parts.append(f'<line x1="{pad}" y1="{pad + plot_h}" x2="{pad + plot_w}" '
                 f'y2="{pad + plot_h}" stroke="#8886" stroke-width="0.7"/>')
    parts.append(f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{pad + plot_h}" '
                 f'stroke="#8886" stroke-width="0.7"/>')
    parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="1.3"/>')
    parts.append(f'<text x="{pad}" y="{pad - 4}" fill="currentColor">max={vmax:.3e} ({y_label})</text>')
    parts.append(f'<text x="{pad}" y="{height - 6}" fill="currentColor">0</text>')
    parts.append(f'<text x="{pad + plot_w - 30}" y="{height - 6}" '
                 f'fill="currentColor">{n} (token idx)</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def _heat_color(t):
    """Map t in [0,1] to a viridis-like hex color."""
    anchors = [(0.0, (68, 1, 84)), (0.25, (59, 82, 139)), (0.5, (33, 145, 140)),
               (0.75, (94, 201, 98)), (1.0, (253, 231, 37))]
    t = max(0.0, min(1.0, t))
    for i in range(len(anchors) - 1):
        t0, c0 = anchors[i]
        t1, c1 = anchors[i + 1]
        if t <= t1:
            f = (t - t0) / (t1 - t0 + 1e-12)
            rgb = tuple(int(c0[k] + f * (c1[k] - c0[k])) for k in range(3))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#fde725"


def _svg_heatmap(matrix, row_labels, title, metric_name):
    """matrix: list[row][col] -> value. row = layer (incl lm_head), col = token idx."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    flat = [x for r in matrix for x in r]
    vmax = max(flat) if flat else 1.0
    vmax = vmax or 1.0
    cell_h, left, top = 12, 90, 34
    # downsample columns to at most 128 for a compact figure
    max_cols = 128
    step = max(1, cols // max_cols)
    draw_cols = list(range(0, cols, step))
    cell_w = max(2, min(6, 640 // max(1, len(draw_cols))))
    width = left + len(draw_cols) * cell_w + 20
    height = top + rows * cell_h + 30
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'style="max-width:{width}px" font-family="monospace" font-size="10">']
    parts.append(f'<text x="6" y="16" font-size="13" font-weight="bold" '
                 f'fill="currentColor">{title}</text>')
    parts.append(f'<text x="{left}" y="{top - 4}" fill="currentColor">max={vmax:.2e}</text>')
    for i in range(rows):
        y = top + i * cell_h
        parts.append(f'<text x="4" y="{y + cell_h - 2}" fill="currentColor">{row_labels[i]}</text>')
        for jj, j in enumerate(draw_cols):
            color = _heat_color(matrix[i][j] / vmax)
            parts.append(f'<rect x="{left + jj * cell_w}" y="{y}" '
                         f'width="{cell_w}" height="{cell_h - 1}" fill="{color}"/>')
    parts.append(f'<text x="{left}" y="{top + rows * cell_h + 16}" '
                 f'fill="currentColor">token idx &#8594; ({metric_name}, deeper = lower row)</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def generate_html_report(drift, out_dir, meta, float_text, quant_text):
    labels = list(drift.keys())  # layer_00.. then lm_head (insertion order)

    def panels(metric, color, y_label):
        blocks = []
        for label in labels:
            svg = _svg_line(drift[label][metric], label, color, y_label)
            blocks.append(f'<div class="chart">{svg}</div>')
        return "\n".join(blocks)

    cos_panels = panels("cos_dist", "#e4572e", "cos dist")
    mse_panels = panels("mse", "#4059ad", "mse")

    heat_rows = [drift[label]["cos_dist"] for label in labels]
    heat_rows_mse = [drift[label]["mse"] for label in labels]
    cos_heat = _svg_heatmap(heat_rows, labels, "Cosine distance -- layer x token", "cos dist")
    mse_heat = _svg_heatmap(heat_rows_mse, labels, "MSE -- layer x token", "mse")

    meta_html = "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in meta.items())

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Generation drift: float vs quant</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1a1a1a; background: #fff; }}
  @media (prefers-color-scheme: dark) {{ body {{ background:#111; color:#eee; }} }}
  h1 {{ font-size: 20px; }} h2 {{ font-size: 16px; margin-top: 28px; }}
  ul {{ font-size: 13px; line-height: 1.5; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 10px; }}
  .chart {{ overflow-x: auto; border: 1px solid #8884; border-radius: 6px; padding: 6px; }}
  pre {{ background: #8881; padding: 10px; border-radius: 6px; white-space: pre-wrap;
         font-size: 12px; max-height: 260px; overflow: auto; }}
</style></head><body>
<h1>Layer-by-layer generation drift: float vs quantized</h1>
<ul>{meta_html}</ul>
<p><b>Note:</b> the two models generate <em>independently</em> (each greedily decodes
its own tokens), so trajectories diverge once they disagree. The comparison is
positional (float step t vs quant step t) and the deviation therefore blends pure
quantization error with context divergence.</p>

<h2>Cosine distance heatmap (all layers)</h2><div class="chart">{cos_heat}</div>
<h2>MSE heatmap (all layers)</h2><div class="chart">{mse_heat}</div>

<h2>Cosine distance per layer (y) vs generated token index (x)</h2>
<div class="grid">{cos_panels}</div>

<h2>MSE per layer (y) vs generated token index (x)</h2>
<div class="grid">{mse_panels}</div>

<h2>Generated text</h2>
<h3>Float</h3><pre>{float_text}</pre>
<h3>Quantized</h3><pre>{quant_text}</pre>
</body></html>"""
    path = Path(out_dir) / "report.html"
    with open(path, "w") as f:
        f.write(html)
    print(f"Wrote HTML report: {path}")


def generate_matplotlib_plots(drift, out_dir):
    """Optional PNG charts if matplotlib is installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"matplotlib unavailable, skipping PNG plots ({e}). HTML report still written.")
        return

    labels = list(drift.keys())

    for metric, color, fname in [("cos_dist", "#e4572e", "drift_cosine.png"),
                                 ("mse", "#4059ad", "drift_mse.png")]:
        ncol = 4
        nrow = (len(labels) + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.4 * nrow),
                                 constrained_layout=True, squeeze=False)
        for idx, label in enumerate(labels):
            ax = axes[idx // ncol][idx % ncol]
            ax.plot(drift[label][metric], color=color, linewidth=1.0)
            ax.set_title(label, fontsize=8)
            ax.set_xlabel("token idx", fontsize=7)
            ax.tick_params(labelsize=6)
        for idx in range(len(labels), nrow * ncol):
            axes[idx // ncol][idx % ncol].axis("off")
        fig.suptitle(f"{metric} per layer vs generated token index (float vs quant)")
        path = Path(out_dir) / fname
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"Wrote PNG plot: {path}")

    # layer x token heatmap (cosine distance)
    import numpy as np
    for metric, fname in [("cos_dist", "drift_heatmap.png"), ("mse", "drift_heatmap_mse.png")]:
        mat = np.array([drift[label][metric] for label in labels])
        fig, ax = plt.subplots(figsize=(12, max(4, 0.22 * len(labels))), constrained_layout=True)
        im = ax.imshow(mat, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_xlabel("generated token index")
        ax.set_title(f"{metric}: layer x token (float vs quant)")
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
        path = Path(out_dir) / fname
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"Wrote PNG heatmap: {path}")


def print_summary(drift):
    print("\n" + "=" * 84)
    print("MEAN DRIFT PER LAYER (float vs quant), averaged over generated tokens")
    print("=" * 84)
    print(f"{'layer':12s} {'mean cos_dist':>16s} {'mean mse':>16s} "
          f"{'final cos_dist':>16s} {'final mse':>16s}")
    print("-" * 84)
    for label, m in drift.items():
        cd, ms = m["cos_dist"], m["mse"]
        mean_cd = sum(cd) / len(cd) if cd else 0.0
        mean_ms = sum(ms) / len(ms) if ms else 0.0
        print(f"{label:12s} {mean_cd:16.4e} {mean_ms:16.4e} "
              f"{cd[-1]:16.4e} {ms[-1]:16.4e}")
    print("=" * 84 + "\n")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 63)
    print(" Generation drift experiment (float vs quant, per layer per token)")
    print(f"   model_id     : {MODEL_ID}")
    print(f"   quant_layers : {QUANT_LAYERS}  |  bits: {BITS}")
    print(f"   gen_tokens   : {GEN_TOKENS}")
    print(f"   gsm8k sample : split={GSM8K_SPLIT} index={GSM8K_SAMPLE_INDEX} fewshot={FEWSHOT}")
    print(f"   output_dir   : {out_dir}")
    print("=" * 63)

    tokenizer = load_tokenizer(MODEL_ID)
    prompt_text, sample = build_gsm8k_prompt(tokenizer)
    print(f"\nPrompt ({len(tokenizer(prompt_text).input_ids)} tokens):\n{prompt_text}\n")

    # --- 1) FLOAT: generate + capture, then free ---
    print("[1/3] Float model generation + capture")
    float_model = load_float_model()
    float_cap = capture_generation(float_model, tokenizer, prompt_text, tag="float")
    print(f"\nFloat generation:\n{float_cap['text']}\n")
    del float_model
    cleanup_memory()

    # --- 2) QUANT: generate + capture, then free ---
    print("[2/3] Quantized model generation + capture")
    quant_model = load_quant_model()
    quant_cap = capture_generation(quant_model, tokenizer, prompt_text, tag="quant")
    print(f"\nQuant generation:\n{quant_cap['text']}\n")
    del quant_model
    cleanup_memory()

    # --- 3) compute drift + visualize ---
    print("[3/3] Computing per-layer drift and writing outputs")
    drift = compute_drift(float_cap, quant_cap)
    print_summary(drift)

    meta = {
        "model_id": MODEL_ID,
        "quant_layers": QUANT_LAYERS,
        "bits": BITS,
        "gen_tokens": GEN_TOKENS,
        "gsm8k_split": GSM8K_SPLIT,
        "gsm8k_sample_index": GSM8K_SAMPLE_INDEX,
        "fewshot": FEWSHOT,
        "greedy": GREEDY,
        "float_dtype": str(FLOAT_DTYPE),
    }

    with open(out_dir / "drift.json", "w") as f:
        json.dump({
            "meta": meta,
            "gsm8k_sample": sample,
            "prompt": prompt_text,
            "float_text": float_cap["text"],
            "quant_text": quant_cap["text"],
            "float_token_ids": float_cap["token_ids"],
            "quant_token_ids": quant_cap["token_ids"],
            "drift": drift,
        }, f, indent=2)
    print(f"Wrote {out_dir / 'drift.json'}")

    generate_html_report(drift, out_dir, meta, float_cap["text"], quant_cap["text"])
    generate_matplotlib_plots(drift, out_dir)

    print(f"\nDone. Results written to {out_dir}/")


if __name__ == "__main__":
    main()

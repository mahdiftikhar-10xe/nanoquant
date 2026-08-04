# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Single-layer quantization probe.

Quantizes ONLY one decoder layer (default: layer 0) and keeps every other
layer in full precision, then:

  1. Evaluates GSM8K (default 250 samples, 5-shot) on the partially-quantized
     model.
  2. Compares the output activations of every sub-layer inside the quantized
     decoder layer against the activations the same sub-layers would produce
     in a full-precision (fp32) reference model.

To make the activation comparison a clean apples-to-apples measurement, the
fp32 reference model's input to the target decoder layer is captured and then
force-fed as the input to the quantized model's target layer. That isolates the
effect of quantizing that single layer from any upstream (embedding) dtype
drift.

Run standalone (inside the CUDA image):

    python single_layer_experiment.py \
        --model_id Qwen/Qwen3-1.7B \
        --layer_index 0 \
        --bits 1.0 \
        --gsm8k_limit 250 \
        --gsm8k_fewshot 5 \
        --qmodel_path checkpoints/qwen3_1.7b__layer0__1p0bit.pt \
        --output_dir results/qwen3_1.7b__layer0__1p0bit
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from nanoquant.modules.hub import NanoQuantConfigDataclass, NanoQuantModel
from nanoquant.utils.eval_utils import evaluate_model
from nanoquant.utils.load_utils import load_tokenizer
from nanoquant.utils.utils import (
    cleanup_memory,
    compute_model_bits,
    format_model_bits,
    get_decoder_layers,
    resolve_layers_to_quantize,
)


# ----------------------------------------------------------------------------
# Args
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Single-layer quantization probe")
    # model / quant
    p.add_argument("--model_id", default="Qwen/Qwen3-1.7B")
    p.add_argument("--layer_index", type=int, default=0,
                   help="Decoder layer index to quantize (all others stay fp). "
                        "Shorthand; ignored if --quant_layers is set.")
    p.add_argument("--quant_layers", default=None,
                   help="Quant scope spec (all | middle_half | a:b | i,j,k). "
                        "Overrides --layer_index. E.g. '0:2' or '0,1' for the first two layers.")
    p.add_argument("--quant_modules", default="all", choices=["all", "attn", "mlp"],
                   help="Which sub-layers to quantize within each layer: "
                        "all | attn (self_attn.* only) | mlp (mlp.* only).")
    p.add_argument("--bits", type=float, default=1.0)
    p.add_argument("--int4_layers", default="",
                   help="Decoder layers to quantize to group-wise INT4 (4.25 bpw) instead of "
                        "1-bit binary factorization. Same spec syntax as --quant_layers, except "
                        "that empty means NONE rather than all. Takes precedence over "
                        "--quant_layers. Note 'a:b' is half-open, so use '16,17,18,19' or '16:20'.")
    p.add_argument("--int4_group_size", type=int, default=128,
                   help="INT4 group size along in_features; must divide in_features exactly.")
    p.add_argument("--int4_method", default="rtn", choices=["rtn"],
                   help="INT4 quantization method.")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--num_calib_samples", type=int, default=128)
    p.add_argument("--calib_dataset", default="wikitext2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_tune_model", action="store_true",
                   help="Disable global KD tuning (faster; per-layer tuning still runs).")
    p.add_argument("--qmodel_path", default=None,
                   help="Where to save/load the quantized checkpoint (.pt).")
    # gsm8k eval
    p.add_argument("--gsm8k_limit", type=int, default=250)
    p.add_argument("--gsm8k_fewshot", type=int, default=5)
    p.add_argument("--gsm8k_batch_size", default="auto")
    p.add_argument("--skip_gsm8k", action="store_true")
    # activation probe
    p.add_argument("--skip_activations", action="store_true")
    p.add_argument("--probe_seqlen", type=int, default=256,
                   help="Number of tokens to push through for the activation probe.")
    p.add_argument("--fp_device", default="cuda",
                   help="Device for the fp32 reference model ('cuda' or 'cpu').")
    p.add_argument("--probe_layers", default=None,
                   help="Comma-separated layer indices to probe. Default: every quantized layer.")
    # output
    p.add_argument("--output_dir", default="results/single_layer_experiment")
    return p.parse_args()


# ----------------------------------------------------------------------------
# fp32 reference model
# ----------------------------------------------------------------------------
def load_fp32_reference(model_id, seqlen, device):
    """Load a genuine full-precision (float32) reference model."""
    print(f"Loading fp32 reference model '{model_id}' on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if not hasattr(model, "seqlen"):
        setattr(model, "seqlen", min(seqlen, model.config.max_position_embeddings))
    model.eval()
    return model.to(device)


# ----------------------------------------------------------------------------
# Activation comparison metrics
# ----------------------------------------------------------------------------
def compare_tensors(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Metrics comparing fp32 reference `a` against quantized `b`."""
    a = a.detach().to(torch.float32).flatten()
    b = b.detach().to(torch.float32).flatten()
    diff = a - b
    a_norm = a.norm()
    metrics = {
        "numel": int(a.numel()),
        "mse": diff.pow(2).mean().item(),
        "mae": diff.abs().mean().item(),
        "max_abs_err": diff.abs().max().item(),
        "rel_l2_err": (diff.norm() / (a_norm + 1e-12)).item(),
        "cosine_sim": torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-12).item(),
        "fp_norm": a_norm.item(),
        "q_norm": b.norm().item(),
    }
    return metrics


def _hook_output_to_tensor(output):
    """Extract the primary tensor from a module output (handles tuples)."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    return None


def register_sublayer_hooks(layer, store: dict):
    """Register forward hooks on every named submodule of `layer`.

    `store[name]` gets set to the submodule's output tensor (cpu, detached).
    The empty-name root ("") captures the whole decoder-layer output.
    """
    handles = []

    def make_hook(name):
        def hook(_module, _inp, output):
            t = _hook_output_to_tensor(output)
            if t is not None:
                store[name] = t.detach().to("cpu", torch.float32)
        return hook

    for name, module in layer.named_modules():
        handles.append(module.register_forward_hook(make_hook(name)))
    return handles


def build_probe_input(tokenizer, seqlen, device):
    """Deterministic token batch for the activation probe."""
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "Quantization reduces the numerical precision of neural network weights "
        "to shrink memory footprint and accelerate inference. In this experiment "
        "we study how compressing a single transformer decoder layer perturbs the "
        "activations flowing through each of its sub-modules, comparing them "
        "against a full-precision reference. Mathematics: 12 + 30 = 42, and "
        "7 times 6 equals 42 as well. "
    ) * 40
    ids = tokenizer(text, return_tensors="pt").input_ids
    ids = ids[:, :seqlen]
    return ids.to(device)


@torch.no_grad()
def run_activation_probe(q_model, fp_model, tokenizer, layer_index, probe_seqlen, fp_device):
    """Compare per-sub-layer activations of the quantized vs fp32 layer.

    The fp32 layer input is captured and force-fed into the quantized layer so
    only the quantization of `layer_index` differs between the two runs.
    """
    q_device = next(q_model.parameters()).device
    q_dtype = next(q_model.parameters()).dtype

    q_layer = get_decoder_layers(q_model)[layer_index]
    fp_layer = get_decoder_layers(fp_model)[layer_index]

    # ---- 1) fp32 pass: capture layer input + every sub-layer output ----
    fp_store = {}
    captured = {}

    def fp_pre_hook(_module, args, kwargs):
        # decoder layer forward(hidden_states, ...) -> hidden_states is args[0]
        captured["hidden_states"] = args[0].detach()
        return args, kwargs

    fp_pre = fp_layer.register_forward_pre_hook(fp_pre_hook, with_kwargs=True)
    fp_handles = register_sublayer_hooks(fp_layer, fp_store)

    fp_ids = build_probe_input(tokenizer, probe_seqlen, fp_device)
    fp_model(fp_ids)

    fp_pre.remove()
    for h in fp_handles:
        h.remove()

    fp_layer_input = captured["hidden_states"]  # on fp_device, float32

    # ---- 2) quantized pass: force-feed the exact same layer input ----
    q_store = {}

    def q_pre_hook(_module, args, kwargs):
        forced = fp_layer_input.to(q_device, q_dtype)
        new_args = (forced,) + tuple(args[1:])
        return new_args, kwargs

    q_pre = q_layer.register_forward_pre_hook(q_pre_hook, with_kwargs=True)
    q_handles = register_sublayer_hooks(q_layer, q_store)

    q_ids = build_probe_input(tokenizer, probe_seqlen, q_device)
    q_model(q_ids)

    q_pre.remove()
    for h in q_handles:
        h.remove()

    # ---- 3) compare matching sub-layers ----
    comparisons = {}
    aligned = {}  # label -> (fp_tensor, q_tensor), both cpu/float32, for heatmaps
    for name in sorted(fp_store.keys()):
        if name not in q_store:
            continue
        a, b = fp_store[name], q_store[name]
        if a.shape != b.shape:
            comparisons[name] = {"skipped": f"shape mismatch fp={tuple(a.shape)} q={tuple(b.shape)}"}
            continue
        label = name if name else "<decoder_layer_output>"
        comparisons[label] = compare_tensors(a, b)
        aligned[label] = (a, b)
    return comparisons, aligned


def _svg_bar_chart(rows, value_key, title, color, fmt="{:.3e}"):
    """Build a horizontal-bar chart as a self-contained SVG string.

    `rows` is a list of (name, metrics) tuples.
    """
    data = [(name, m[value_key]) for name, m in rows if value_key in m]
    if not data:
        return f"<p>No data for {title}.</p>"
    vmax = max(abs(v) for _, v in data) or 1.0
    row_h, label_w, bar_w, pad = 22, 260, 520, 8
    height = pad * 2 + row_h * len(data)
    width = label_w + bar_w + 120
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'style="max-width:{width}px" font-family="monospace" font-size="12">']
    parts.append(f'<text x="{pad}" y="{pad + 2}" font-size="13" font-weight="bold" '
                 f'fill="currentColor">{title}</text>')
    for i, (name, v) in enumerate(data):
        y = pad + 16 + i * row_h
        w = max(1, int(bar_w * abs(v) / vmax))
        parts.append(f'<text x="{pad}" y="{y + row_h - 12}" fill="currentColor">{name[:38]}</text>')
        parts.append(f'<rect x="{label_w}" y="{y}" width="{w}" height="{row_h - 6}" '
                     f'rx="2" fill="{color}"/>')
        parts.append(f'<text x="{label_w + w + 6}" y="{y + row_h - 12}" '
                     f'fill="currentColor">{fmt.format(v)}</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def _error_map(a, b):
    """Absolute-error map [seq, features] from a matched (fp, q) pair.

    Returns (err_2d, per_token, per_channel) as torch tensors, or None if the
    output isn't a [*, seq, features] activation.
    """
    err = (a.to(torch.float32) - b.to(torch.float32)).abs()
    while err.dim() > 2:          # squeeze leading batch dims (e.g. [1, S, F])
        err = err.squeeze(0)
    if err.dim() != 2:
        return None
    per_token = err.mean(dim=1)   # [seq]      how error varies along the sequence
    per_channel = err.mean(dim=0)  # [features] which hidden channels blow up
    return err, per_token, per_channel


def _downsample_2d(err, max_rows=48, max_cols=96):
    """Mean-pool a 2D tensor down to at most (max_rows, max_cols)."""
    r, c = err.shape
    out_r, out_c = min(r, max_rows), min(c, max_cols)
    pooled = torch.nn.functional.adaptive_avg_pool2d(
        err.unsqueeze(0).unsqueeze(0), (out_r, out_c)
    )[0, 0]
    return pooled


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


def _svg_heatmap(mat, title, x_label="hidden channel (pooled)", y_label="token (pooled)"):
    """Render a small 2D tensor as an SVG grid of colored cells."""
    rows, cols = mat.shape
    vmax = mat.max().item() or 1.0
    cell, left, top = 7, 90, 34
    width = left + cols * cell + 20
    height = top + rows * cell + 34
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'style="max-width:{width}px" font-family="monospace" font-size="11">']
    parts.append(f'<text x="6" y="16" font-size="13" font-weight="bold" '
                 f'fill="currentColor">{title}</text>')
    parts.append(f'<text x="6" y="{top - 4}" fill="currentColor">max |Δ|={vmax:.2e}</text>')
    m = mat.tolist()
    for i in range(rows):
        for j in range(cols):
            color = _heat_color(m[i][j] / vmax)
            parts.append(f'<rect x="{left + j * cell}" y="{top + i * cell}" '
                         f'width="{cell}" height="{cell}" fill="{color}"/>')
    parts.append(f'<text x="{left}" y="{top + rows * cell + 16}" '
                 f'fill="currentColor">{x_label}  &#8594;</text>')
    parts.append(f'<text x="6" y="{top + rows * cell // 2}" '
                 f'fill="currentColor">{y_label}</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def _svg_profile(values, title, color, x_label):
    """Render a 1D profile (per-channel or per-token mean abs error) as an SVG area."""
    v = values.tolist()
    n = len(v)
    vmax = max(v) or 1.0
    width, height, pad = 640, 120, 24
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
    parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pad}" y1="{pad + plot_h}" x2="{pad + plot_w}" '
                 f'y2="{pad + plot_h}" stroke="#8886" stroke-width="0.5"/>')
    parts.append(f'<text x="{pad}" y="{height - 4}" fill="currentColor">'
                 f'0</text><text x="{pad + plot_w - 20}" y="{height - 4}" '
                 f'fill="currentColor">{n} ({x_label})</text>')
    parts.append(f'<text x="{pad}" y="{pad - 2}" fill="currentColor">max={vmax:.2e}</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def _build_heatmap_sections(aligned, comparisons, top_k=6):
    """HTML for downsampled heatmaps + marginal profiles of the worst sub-layers."""
    ranked = [k for k, v in sorted(comparisons.items(),
                                   key=lambda kv: kv[1].get("rel_l2_err", -1), reverse=True)
              if "rel_l2_err" in v]
    sections = []
    for label in ranked[:top_k]:
        if label not in aligned:
            continue
        maps = _error_map(*aligned[label])
        if maps is None:
            continue
        err, per_token, per_channel = maps
        heat = _svg_heatmap(_downsample_2d(err), f"|Δ| heatmap — {label}")
        chan = _svg_profile(per_channel, f"per-channel mean |Δ| — {label}", "#e4572e", "hidden dim")
        tok = _svg_profile(per_token, f"per-token mean |Δ| — {label}", "#4059ad", "sequence")
        sections.append(
            f'<div class="hm"><div class="chart">{heat}</div>'
            f'<div class="chart">{chan}</div><div class="chart">{tok}</div></div>'
        )
    return "\n".join(sections)


def generate_html_report(comparisons, out_dir, meta, aligned=None):
    """Write a self-contained HTML report (no external deps)."""
    rows = [(k, v) for k, v in comparisons.items() if "rel_l2_err" in v]
    rows.sort(key=lambda kv: kv[1]["rel_l2_err"], reverse=True)

    # cosine divergence = 1 - cosine_sim (bigger = worse), for a comparable bar
    for _, m in rows:
        m["cos_div"] = 1.0 - m["cosine_sim"]

    rel_svg = _svg_bar_chart(rows, "rel_l2_err", "Relative L2 error (quant vs fp32)", "#e4572e")
    cos_svg = _svg_bar_chart(rows, "cos_div", "Cosine divergence (1 - cos sim)", "#4059ad",
                             fmt="{:.2e}")

    trows = "\n".join(
        f"<tr><td>{n}</td><td>{m['rel_l2_err']:.4e}</td><td>{m['cosine_sim']:.6f}</td>"
        f"<td>{m['mse']:.4e}</td><td>{m['mae']:.4e}</td><td>{m['max_abs_err']:.4e}</td>"
        f"<td>{m['fp_norm']:.3e}</td><td>{m['q_norm']:.3e}</td></tr>"
        for n, m in rows
    )
    meta_html = "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in meta.items())
    heatmap_html = _build_heatmap_sections(aligned, comparisons) if aligned else ""

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Single-layer quant probe</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1a1a1a; background: #fff; }}
  @media (prefers-color-scheme: dark) {{ body {{ background:#111; color:#eee; }} }}
  h1 {{ font-size: 20px; }} h2 {{ font-size: 16px; margin-top: 28px; }}
  table {{ border-collapse: collapse; font-family: monospace; font-size: 12px; margin-top: 8px; }}
  th, td {{ border: 1px solid #8886; padding: 4px 8px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  ul {{ font-size: 13px; line-height: 1.5; }}
  .chart {{ overflow-x: auto; margin: 10px 0; }}
  .hm {{ border: 1px solid #8884; border-radius: 6px; padding: 10px; margin: 14px 0; }}
</style></head><body>
<h1>Single-layer quantization probe</h1>
<ul>{meta_html}</ul>
<p>Sub-layer output activations of the quantized decoder layer vs. an fp32 reference
fed the <em>identical</em> layer input. Sorted worst-first by relative L2 error.</p>
<h2>Relative L2 error</h2><div class="chart">{rel_svg}</div>
<h2>Cosine divergence</h2><div class="chart">{cos_svg}</div>
<h2>All metrics</h2>
<table>
<tr><th>sub-layer</th><th>rel_l2</th><th>cosine</th><th>mse</th><th>mae</th>
<th>max_abs</th><th>fp_norm</th><th>q_norm</th></tr>
{trows}
</table>
<h2>Where the error lives (worst sub-layers)</h2>
<p>Per sub-layer: downsampled |Δ| heatmap (token &times; hidden channel), plus
mean |Δ| profiles along the hidden dimension and along the sequence.</p>
{heatmap_html}
</body></html>"""
    path = Path(out_dir) / "report.html"
    with open(path, "w") as f:
        f.write(html)
    print(f"Wrote HTML report: {path}")


def generate_matplotlib_plots(comparisons, out_dir):
    """Optional PNG charts if matplotlib is installed in the image."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"matplotlib unavailable, skipping PNG plots ({e}). HTML report still written.")
        return

    rows = [(k, v) for k, v in comparisons.items() if "rel_l2_err" in v]
    rows.sort(key=lambda kv: kv[1]["rel_l2_err"], reverse=True)
    names = [n for n, _ in rows]
    y = range(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, 0.35 * len(names))), constrained_layout=True)
    axes[0].barh(list(y), [m["rel_l2_err"] for _, m in rows], color="#e4572e")
    axes[0].set_yticks(list(y)); axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis(); axes[0].set_xlabel("relative L2 error"); axes[0].set_title("Rel. L2 error")
    axes[1].barh(list(y), [1.0 - m["cosine_sim"] for _, m in rows], color="#4059ad")
    axes[1].set_yticks(list(y)); axes[1].set_yticklabels([]); axes[1].invert_yaxis()
    axes[1].set_xlabel("1 - cosine sim"); axes[1].set_title("Cosine divergence")
    fig.suptitle("Sub-layer activation divergence: quantized vs fp32")
    path = Path(out_dir) / "activation_comparison.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Wrote PNG plot: {path}")


def generate_matplotlib_heatmaps(comparisons, aligned, out_dir):
    """Optional full-resolution |Δ| heatmap grid (one panel per sub-layer)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"matplotlib unavailable, skipping PNG heatmaps ({e}).")
        return

    items = [(k, aligned[k]) for k, v in sorted(
        comparisons.items(), key=lambda kv: kv[1].get("rel_l2_err", -1), reverse=True)
        if "rel_l2_err" in v and k in aligned]
    maps = []
    for label, (a, b) in items:
        m = _error_map(a, b)
        if m is not None:
            maps.append((label, m[0]))  # full-res err [seq, feat]
    if not maps:
        return

    ncol = 3
    nrow = (len(maps) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.2 * nrow),
                             constrained_layout=True, squeeze=False)
    for idx, (label, err) in enumerate(maps):
        ax = axes[idx // ncol][idx % ncol]
        im = ax.imshow(err.numpy(), aspect="auto", cmap="viridis",
                       interpolation="nearest")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("hidden channel"); ax.set_ylabel("token")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for idx in range(len(maps), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")
    fig.suptitle("Absolute activation error |quant - fp32| per sub-layer")
    path = Path(out_dir) / "error_heatmaps.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote PNG heatmaps: {path}")


def print_comparison_table(comparisons):
    rows = [(k, v) for k, v in comparisons.items() if "rel_l2_err" in v]
    rows.sort(key=lambda kv: kv[1]["rel_l2_err"], reverse=True)
    print("\n" + "=" * 100)
    print("SUB-LAYER ACTIVATION DIVERGENCE (quantized vs fp32), sorted by relative L2 error")
    print("=" * 100)
    header = f"{'sub-layer':40s} {'rel_l2':>10s} {'cosine':>10s} {'mse':>12s} {'max_abs':>12s}"
    print(header)
    print("-" * 100)
    for name, m in rows:
        print(f"{name:40s} {m['rel_l2_err']:10.4e} {m['cosine_sim']:10.6f} "
              f"{m['mse']:12.4e} {m['max_abs_err']:12.4e}")
    print("=" * 100 + "\n")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Quant scope: --quant_layers wins; else fall back to the single --layer_index.
    quant_scope = args.quant_layers if args.quant_layers is not None else str(args.layer_index)

    print("=" * 63)
    print(" Single-layer quantization probe")
    print(f"   model_id     : {args.model_id}")
    print(f"   quant_layers : {quant_scope} (only these layers quantized)")
    print(f"   bits         : {args.bits}")
    if args.int4_layers:
        print(f"   int4_layers  : {args.int4_layers} "
              f"(group_size={args.int4_group_size}, method={args.int4_method})")
    print(f"   gsm8k        : limit={args.gsm8k_limit}, fewshot={args.gsm8k_fewshot}")
    print(f"   output_dir   : {out_dir}")
    print("=" * 63)

    # --- quantize the target layer(s) ---
    quant_config = NanoQuantConfigDataclass(
        model_id=args.model_id,
        bits=args.bits,
        seed=args.seed,
        num_calib_samples=args.num_calib_samples,
        calib_dataset=args.calib_dataset,
        seqlen=args.seqlen,
        device_map="cpu",
        quant_layers=quant_scope,  # quantize ONLY these indices
        quant_modules=args.quant_modules,  # all | attn | mlp
        int4_layers=args.int4_layers,  # these go to 4-bit instead of 1-bit
        int4_group_size=args.int4_group_size,
        int4_method=args.int4_method,
        tune_model=not args.no_tune_model,
    )

    nanoquant_model = NanoQuantModel.from_pretrained_quantize(
        model_id=args.model_id,
        qmodel_path=args.qmodel_path,
        quant_config=quant_config,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    # NanoQuantModel.from_pretrained_quantize double-wraps on the checkpoint-load
    # path (returns cls(cls(hf_model))), so unwrap until we reach the raw HF model.
    q_model = nanoquant_model.model
    while isinstance(q_model, NanoQuantModel):
        q_model = q_model.model

    # Measure the real stored size. With mixed precision this is not inferable from
    # --bits, which is a rank budget rather than a bit width.
    try:
        print(format_model_bits(compute_model_bits(q_model)))
    except Exception as e:  # noqa: BLE001 - accounting must never sink a run
        print(f"[WARN] size accounting failed (non-fatal): {e}")
    cleanup_memory()

    if args.qmodel_path and not os.path.exists(args.qmodel_path):
        nanoquant_model._save_checkpoint(q_model, args.qmodel_path)
        print(f"Saved quantized model to {args.qmodel_path}")

    q_model.eval().cuda()
    tokenizer = load_tokenizer(args.model_id)

    # Resolve which layer indices got quantized, and which to probe.
    num_layers = len(get_decoder_layers(q_model))
    quant_indices = sorted(resolve_layers_to_quantize(num_layers, quant_scope))
    if args.probe_layers is not None:
        probe_indices = [int(x) for x in args.probe_layers.split(",") if x.strip() != ""]
    else:
        probe_indices = quant_indices
    print(f"Quantized layers: {quant_indices}  |  probing: {probe_indices}")

    results = {
        "config": quant_config.to_dict(),
        "quant_layers": quant_scope,
        "quant_indices": quant_indices,
        "probe_indices": probe_indices,
    }

    # --- 1) GSM8K evaluation ---
    if not args.skip_gsm8k:
        print(f"\n[1/2] GSM8K eval: {args.gsm8k_limit} samples, {args.gsm8k_fewshot}-shot\n")
        gsm8k_results = evaluate_model(
            model=q_model,
            tokenizer=tokenizer,
            tasks_str="gsm8k",
            eval_ppl="",
            num_fewshot=args.gsm8k_fewshot,
            limit=args.gsm8k_limit,
            batch_size=args.gsm8k_batch_size,
        )
        results["gsm8k"] = gsm8k_results
        print(f"\nGSM8K results:\n{json.dumps(gsm8k_results, indent=2)}")
        with open(out_dir / "gsm8k_results.json", "w") as f:
            json.dump(gsm8k_results, f, indent=2)

    # --- 2) Sub-layer activation comparison vs fp32 (Option A: isolated) ---
    # Each probed layer is fed the fp32 layer input (force-fed), so its metrics
    # reflect ONLY that layer's own quantization -- independent of upstream
    # quantized layers -- keeping every probed layer apples-to-apples.
    if not args.skip_activations:
        print(f"\n[2/2] Activation probe on decoder layers {probe_indices} (quant vs fp32, isolated)\n")
        fp_device = args.fp_device if torch.cuda.is_available() or args.fp_device == "cpu" else "cpu"
        fp_model = load_fp32_reference(args.model_id, args.seqlen, fp_device)

        results["activation_comparison"] = {}
        for idx in probe_indices:
            print(f"\n--- probing layer {idx} ---")
            layer_dir = out_dir / f"layer{idx}"
            layer_dir.mkdir(parents=True, exist_ok=True)

            comparisons, aligned = run_activation_probe(
                q_model=q_model,
                fp_model=fp_model,
                tokenizer=tokenizer,
                layer_index=idx,
                probe_seqlen=args.probe_seqlen,
                fp_device=fp_device,
            )
            results["activation_comparison"][f"layer_{idx}"] = comparisons
            print_comparison_table(comparisons)
            with open(layer_dir / "activation_comparison.json", "w") as f:
                json.dump(comparisons, f, indent=2)

            # visualizations (per probed layer)
            viz_meta = {
                "model_id": args.model_id,
                "quant_layers": quant_scope,
                "probe_layer_index": idx,
                "bits": args.bits,
                "probe_seqlen": args.probe_seqlen,
            }
            generate_html_report(comparisons, layer_dir, viz_meta, aligned=aligned)
            generate_matplotlib_plots(comparisons, layer_dir)
            generate_matplotlib_heatmaps(comparisons, aligned, layer_dir)

        del fp_model
        cleanup_memory()

    # --- dump everything ---
    with open(out_dir / "experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone. Results written to {out_dir}/")


if __name__ == "__main__":
    main()

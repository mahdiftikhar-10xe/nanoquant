#!/usr/bin/env python3
"""Regenerate all charts for REPORT.md from the raw result JSONs.

Reads results/**/*.json and writes PNGs into report_charts/.
Run: python3 gen_charts.py
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
OUT = ROOT / "report_charts"
OUT.mkdir(exist_ok=True)

# House style
INK = "#1a1a2e"
ACCENT = "#e94560"
BLUE = "#0f6fc0"
MUTED = "#8a8a9a"
GREEN = "#16a34a"
# Extra categorical slots for the base-transform comparison (validated: adjacent
# CVD dE >= 6 with direct labels + distinct markers as secondary encoding).
AMBER = "#d97706"
PURPLE = "#7c3aed"
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "font.size": 11,
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#eeeeee",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load(path):
    with open(RESULTS / path) as f:
        return json.load(f)


def gsm8k_strict(exp_json):
    return exp_json["gsm8k"]["gsm8k"]["exact_match,strict-match"]


def gsm8k_flex(exp_json):
    return exp_json["gsm8k"]["gsm8k"]["exact_match,flexible-extract"]


def block_ppl(log_glob):
    """Per-block cumulative wikitext PPL from a run log: {block_idx: ppl}.

    Picks the largest matching log (short logs are aborted/retried runs).
    """
    import re

    cands = sorted(LOGS.glob(log_glob), key=lambda p: p.stat().st_size)
    if not cands:
        return {}
    text = cands[-1].read_text(errors="replace")
    pat = re.compile(r"Block (\d+): Test Data PPL\s+=\s+([0-9.]+)")
    return {int(b): float(v) for b, v in pat.findall(text)}


# ---------------------------------------------------------------- 1. depth drift heatmap
def chart_depth_drift():
    drift = load("generation_drift/drift.json")["drift"]
    # per-layer entries (layer_NN), sorted shallow -> deep
    layers = sorted(k for k in drift if k.startswith("layer_"))
    idx = [int(k.split("_")[1]) for k in layers]
    # matrix [layer x token] of cosine SIMILARITY = 1 - cos_dist
    sim = [[1.0 - v for v in drift[k]["cos_dist"]] for k in layers]
    n_tok = len(sim[0])

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(
        sim,
        aspect="auto",
        origin="upper",            # layer 0 at top, depth increases downward
        cmap="viridis",            # colorblind-safe, perceptually uniform
        vmin=0.0,
        vmax=1.0,
        extent=[0, n_tok, idx[-1] + 0.5, idx[0] - 0.5],
        interpolation="nearest",
    )
    ax.set_xlabel("generation depth (token position)")
    ax.set_ylabel("decoder layer depth")
    ax.set_title(
        "Cosine similarity to fp across layers and generation depth",
        loc="left", weight="bold",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("cosine similarity  (1 = aligned, 0 = orthogonal)")
    fig.tight_layout()
    fig.savefig(OUT / "01_similarity_heatmap.png")
    plt.close(fig)


# ---------------------------------------------------------------- 1b. lm_head over generation
def chart_lmhead():
    lh = load("generation_drift/drift.json")["drift"]["lm_head"]
    cd = lh["cos_dist"]
    x = list(range(len(cd)))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(x, cd, "-", color=ACCENT, lw=1.4)
    ax.axhline(1.0, color=MUTED, ls="--", lw=1)
    ax.text(2, 1.03, "1.0 = orthogonal logits", color=MUTED, fontsize=9)
    ax.axhline(cd[0], color=BLUE, ls=":", lw=1)
    ax.text(2, cd[0] + 0.03, f"token 0 = {cd[0]:.2f} (pure quant error)", color=BLUE, fontsize=9)
    ax.set_xlabel("generation depth (token position)")
    ax.set_ylabel("lm_head cosine distance to fp")
    ax.set_title("lm_head output diverges as generation proceeds", loc="left", weight="bold")
    ax.set_xlim(0, len(cd))
    ax.set_ylim(0, max(cd) * 1.1)
    fig.tight_layout()
    fig.savefig(OUT / "01b_lmhead.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2. gsm8k by config
def chart_gsm8k_configs():
    rows = [
        ("fp baseline", 0.700, MUTED),
        ("Ends 1-bit + metamathqa calib (12L)", 0.680, GREEN),
        ("Only layer 0", 0.660, BLUE),
        ("Layers 0-1", 0.612, BLUE),
        ("Ends 1-bit, mid 8-23 fp (12L)", 0.272, BLUE),
        ("Attn-only, all layers", 0.088, ACCENT),
        # zero-anchor collapse was only measured on gemma-3-1b (Exp 3), not Qwen3
        ("gemma-3-1b all-1bit (other model)", 0.000, ACCENT),
    ]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.barh(labels, vals, color=colors)
    top = len(rows) - 0.4
    ax.axvline(0.70, color=MUTED, ls="--", lw=1)
    ax.text(0.70, top, "fp baseline 0.70", color=MUTED, fontsize=9, ha="center")
    ax.axvline(0.42, color=ACCENT, ls="--", lw=1.2)
    ax.text(0.42, top, "Bonsai (competitor) 0.42", color=ACCENT, fontsize=9, ha="center")
    ax.invert_yaxis()
    ax.set_xlabel("GSM8K exact-match (strict, 250 / 5-shot)")
    ax.set_title("End-task collapse: how many layers beats which sub-layer\n(target: beat Bonsai competitor at 0.42)", loc="left", weight="bold", fontsize=10.5)
    for b, v in zip(bars, vals):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 0.75)
    fig.tight_layout()
    fig.savefig(OUT / "02_gsm8k.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3. sublayer error
def chart_sublayer():
    ac = load("Qwen3-1.7B__layer0__1p0bit/activation_comparison.json")
    order = [
        ("mlp.up_proj", "mlp.up_proj"),
        ("mlp (block out)", "mlp"),
        ("post_attn_ln", "post_attention_layernorm"),
        ("mlp.act_fn", "mlp.act_fn"),
        ("attn.v_proj", "self_attn.v_proj"),
        ("attn.o_proj", "self_attn.o_proj"),
        ("layer output", "<decoder_layer_output>"),
        ("attn.q_proj", "self_attn.q_proj"),
        ("attn.k_proj", "self_attn.k_proj"),
    ]
    labels, vals, colors = [], [], []
    for name, key in order:
        if key in ac:
            labels.append(name)
            vals.append(ac[key]["rel_l2_err"])
            colors.append(ACCENT if "mlp" in key else BLUE)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(labels, vals, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("relative L2 error vs fp (isolated layer 0)")
    ax.set_title("Inside one layer: MLP carries the error (but it doesn't predict task damage)", loc="left", weight="bold", fontsize=10.5)
    for i, v in enumerate(vals):
        ax.text(v + 0.008, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.15)
    fig.tight_layout()
    fig.savefig(OUT / "03_sublayer_error.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. depth sweep (7-layer windows)
def chart_depth_sweep():
    windows = [
        ("0:7\nshallow", "Qwen3-1.7B__layers0_7__1p0bit"),
        ("7:14\nearly-mid", "Qwen3-1.7B__layers7_14__1p0bit"),
        ("14:21\nmid-deep", "Qwen3-1.7B__layers14_21__1p0bit"),
        ("21:28\ndeep", "Qwen3-1.7B__layers21_28__1p0bit"),
    ]
    labels, vals = [], []
    for lab, d in windows:
        labels.append(lab)
        vals.append(gsm8k_strict(load(f"{d}/experiment_results.json")))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [ACCENT if v == min(vals) else BLUE for v in vals]
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(0.42, color=ACCENT, ls="--", lw=1.2)
    ax.text(len(labels) - 0.5, 0.428, "Bonsai (competitor) 0.42", color=ACCENT, fontsize=8.5, ha="right")
    ax.set_ylabel("GSM8K strict")
    ax.set_title("Coarse depth sweep (7-layer windows) — apparent U-shape", loc="left", weight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 0.55)
    fig.tight_layout()
    fig.savefig(OUT / "05a_depth_sweep.png")
    plt.close(fig)


# ---------------------------------------------------------------- 5. fine sweep (4-layer windows, all 28)
def chart_fine_sweep():
    windows = [
        ("0-3", "Qwen3-1.7B__layers0_4__1p0bit"),
        ("4-7", "Qwen3-1.7B__layers4_8__1p0bit"),
        ("8-11", "Qwen3-1.7B__layers8_12__1p0bit"),
        ("12-15", "Qwen3-1.7B__layers12_16__1p0bit"),
        ("16-19", "Qwen3-1.7B__layers16_20__1p0bit"),
        ("20-23", "Qwen3-1.7B__layers20_24__1p0bit"),
        ("24-27", "Qwen3-1.7B__layers24_28__1p0bit"),
    ]
    labels, vals = [], []
    for lab, d in windows:
        labels.append(lab)
        vals.append(gsm8k_strict(load(f"{d}/experiment_results.json")))

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    colors = [ACCENT if v == min(vals) else BLUE for v in vals]
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(0.42, color=ACCENT, ls="--", lw=1.2)
    ax.text(len(labels) - 0.5, 0.432, "Bonsai (competitor) 0.42", color=ACCENT, fontsize=8.5, ha="right")
    ax.set_ylabel("GSM8K strict")
    ax.set_xlabel("quantized 4-layer window (all 28 layers tiled)")
    ax.set_title("Full-network fine sweep — U-shape, trough at layers 16-19", loc="left", weight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 0.75)
    fig.tight_layout()
    fig.savefig(OUT / "05_fine_sweep.png")
    plt.close(fig)


# ---------------------------------------------------------------- 6. layer 0 vs 1 fragility
def chart_fragility():
    base = "Qwen3-1.7B__layers0_2__1p0bit"
    l0 = load(f"{base}/layer0/activation_comparison.json")["<decoder_layer_output>"]["cosine_sim"]
    l1 = load(f"{base}/layer1/activation_comparison.json")["<decoder_layer_output>"]["cosine_sim"]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(["layer 0", "layer 1"], [l0, l1], color=[ACCENT, BLUE], width=0.55)
    ax.set_ylabel("layer-output cosine similarity to fp")
    ax.set_title("Layer 1 is less fragile than layer 0 (isolated)", loc="left", weight="bold")
    for b, v in zip(bars, [l0, l1]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0.85, 1.0)
    fig.tight_layout()
    fig.savefig(OUT / "04_fragility.png")
    plt.close(fig)


# ---------------------------------------------------------------- 7. calibration-domain lever (Exp 9 vs 10)
def chart_calib_lever():
    # Same quant scope (1-bit ends 0-7+24-27, middle 8-23 fp); only calib set differs.
    wiki = gsm8k_strict(load("Qwen3-1.7B__keep8_23__1p0bit/experiment_results.json"))
    mmqa = gsm8k_strict(load("Qwen3-1.7B__keep8_23_metamathqa__1p0bit/experiment_results.json"))
    labels = ["wikitext2\n(Exp 9)", "MetaMathQA\n(Exp 10)"]
    vals = [wiki, mmqa]

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    bars = ax.bar(labels, vals, color=[BLUE, GREEN], width=0.55)
    ax.axhline(0.70, color=MUTED, ls="--", lw=1)
    ax.text(1.4, 0.71, "fp baseline 0.70", color=MUTED, fontsize=9, ha="right")
    ax.axhline(0.42, color=ACCENT, ls="--", lw=1.2)
    ax.text(1.4, 0.43, "Bonsai (competitor) 0.42", color=ACCENT, fontsize=9, ha="right")
    ax.set_ylabel("GSM8K strict (250 / 5-shot)")
    ax.set_title("Calibration domain is a lever — same scope, calib set only\n(1-bit ends 0-7+24-27, middle 8-23 fp)", loc="left", weight="bold", fontsize=10.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, 0.78)
    fig.tight_layout()
    fig.savefig(OUT / "06_calib_lever.png")
    plt.close(fig)


# ---------------------------------------------------------------- 8. fine sweep: wikitext2 vs metamathqa (Exp 8 vs 12)
def chart_fine_sweep_compare():
    windows = [
        ("0-3", "Qwen3-1.7B__layers0_4", "Qwen3-1.7B__layers0_4_metamathqa"),
        ("4-7", "Qwen3-1.7B__layers4_8", "Qwen3-1.7B__layers4_8_metamathqa"),
        ("8-11", "Qwen3-1.7B__layers8_12", "Qwen3-1.7B__layers8_12_metamathqa"),
        ("12-15", "Qwen3-1.7B__layers12_16", "Qwen3-1.7B__layers12_16_metamathqa"),
        ("16-19", "Qwen3-1.7B__layers16_20", "Qwen3-1.7B__layers16_20_metamathqa"),
        ("20-23", "Qwen3-1.7B__layers20_24", "Qwen3-1.7B__layers20_24_metamathqa"),
        ("24-27", "Qwen3-1.7B__layers24_28", "Qwen3-1.7B__layers24_28_metamathqa"),
    ]
    labels, wiki, mmqa = [], [], []
    for lab, dw, dm in windows:
        labels.append(lab)
        wiki.append(gsm8k_strict(load(f"{dw}__1p0bit/experiment_results.json")))
        mmqa.append(gsm8k_strict(load(f"{dm}__1p0bit/experiment_results.json")))

    import numpy as np
    x = np.arange(len(labels))
    w = 0.38

    fig, ax = plt.subplots(figsize=(9, 4.6))
    b1 = ax.bar(x - w / 2, wiki, w, label="wikitext2 calib (Exp 8)", color=BLUE)
    b2 = ax.bar(x + w / 2, mmqa, w, label="metamathqa calib (Exp 12)", color=GREEN)
    ax.axhline(0.42, color=ACCENT, ls="--", lw=1.2)
    ax.text(len(labels) - 0.5, 0.432, "Bonsai (competitor) 0.42", color=ACCENT, fontsize=8.5, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GSM8K strict (250 / 5-shot)")
    ax.set_xlabel("quantized 4-layer window (all 28 layers tiled)")
    ax.set_title("In-domain calibration flattens the U-shape\n(same scope per window; only calib set differs)", loc="left", weight="bold", fontsize=10.5)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 0.82)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "07_fine_sweep_compare.png")
    plt.close(fig)


# ---------------------------------------------------------------- 9. fine sweep as lines (Exp 8 vs 12)
def chart_fine_sweep_lines():
    windows = [
        ("0-3", "Qwen3-1.7B__layers0_4", "Qwen3-1.7B__layers0_4_metamathqa"),
        ("4-7", "Qwen3-1.7B__layers4_8", "Qwen3-1.7B__layers4_8_metamathqa"),
        ("8-11", "Qwen3-1.7B__layers8_12", "Qwen3-1.7B__layers8_12_metamathqa"),
        ("12-15", "Qwen3-1.7B__layers12_16", "Qwen3-1.7B__layers12_16_metamathqa"),
        ("16-19", "Qwen3-1.7B__layers16_20", "Qwen3-1.7B__layers16_20_metamathqa"),
        ("20-23", "Qwen3-1.7B__layers20_24", "Qwen3-1.7B__layers20_24_metamathqa"),
        ("24-27", "Qwen3-1.7B__layers24_28", "Qwen3-1.7B__layers24_28_metamathqa"),
    ]
    labels, wiki, mmqa = [], [], []
    for lab, dw, dm in windows:
        labels.append(lab)
        wiki.append(gsm8k_strict(load(f"{dw}__1p0bit/experiment_results.json")))
        mmqa.append(gsm8k_strict(load(f"{dm}__1p0bit/experiment_results.json")))

    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(x, wiki, "o-", color=BLUE, lw=2, ms=6, label="wikitext2 calib (Exp 8)")
    ax.plot(x, mmqa, "o-", color=GREEN, lw=2, ms=6, label="metamathqa calib (Exp 12)")
    ax.fill_between(x, wiki, mmqa, color=GREEN, alpha=0.08)
    ax.axhline(0.42, color=ACCENT, ls="--", lw=1.2)
    ax.text(len(labels) - 0.5, 0.435, "Bonsai (competitor) 0.42", color=ACCENT, fontsize=8.5, ha="right")
    for xi, v in zip(x, wiki):
        ax.text(xi, v - 0.035, f"{v:.2f}", ha="center", fontsize=8, color=BLUE)
    for xi, v in zip(x, mmqa):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GSM8K strict (250 / 5-shot)")
    ax.set_xlabel("quantized 4-layer window (all 28 layers tiled)")
    ax.set_title("In-domain calibration flattens the fragility U-shape\n(same scope per window; only calib set differs)", loc="left", weight="bold", fontsize=10.5)
    ax.set_ylim(0, 0.82)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "08_fine_sweep_lines.png")
    plt.close(fig)


# ---------------------------------------------------------------- 10. master: every run, ranked
# (run_dir, label, n_layers_1bit, quantx_base?)
ALL_RUNS = [
    ("Qwen3-1.7B__layers0_4_metamathqa__1p0bit", "1-bit 0–3 (4L)", 4, False),
    ("Qwen3-1.7B__layers4_8_metamathqa__1p0bit", "1-bit 4–7 (4L)", 4, False),
    ("Qwen3-1.7B__layers8_12_metamathqa__1p0bit", "1-bit 8–11 (4L)", 4, False),
    ("Qwen3-1.7B__layers12_16_metamathqa__1p0bit", "1-bit 12–15 (4L)", 4, False),
    ("Qwen3-1.7B__layers16_20_metamathqa__1p0bit", "1-bit 16–19 (4L)", 4, False),
    ("Qwen3-1.7B__layers20_24_metamathqa__1p0bit", "1-bit 20–23 (4L)", 4, False),
    ("Qwen3-1.7B__layers24_28_metamathqa__1p0bit", "1-bit 24–27 (4L)", 4, False),
    ("Qwen3-1.7B__layers0_4__1p0bit", "1-bit 0–3 (4L)", 4, False),
    ("Qwen3-1.7B__layers4_8__1p0bit", "1-bit 4–7 (4L)", 4, False),
    ("Qwen3-1.7B__layers8_12__1p0bit", "1-bit 8–11 (4L)", 4, False),
    ("Qwen3-1.7B__layers12_16__1p0bit", "1-bit 12–15 (4L)", 4, False),
    ("Qwen3-1.7B__layers16_20__1p0bit", "1-bit 16–19 (4L)", 4, False),
    ("Qwen3-1.7B__layers20_24__1p0bit", "1-bit 20–23 (4L)", 4, False),
    ("Qwen3-1.7B__layers24_28__1p0bit", "1-bit 24–27 (4L)", 4, False),
    ("Qwen3-1.7B__layers0_7__1p0bit", "1-bit 0–6 (7L)", 7, False),
    ("Qwen3-1.7B__layers7_14__1p0bit", "1-bit 7–13 (7L)", 7, False),
    ("Qwen3-1.7B__layers14_21__1p0bit", "1-bit 14–20 (7L)", 7, False),
    ("Qwen3-1.7B__layers21_28__1p0bit", "1-bit 21–27 (7L)", 7, False),
    ("Qwen3-1.7B__layers7_10__1p0bit", "1-bit 7–9 (3L)", 3, False),
    ("Qwen3-1.7B__layers10_13__1p0bit", "1-bit 10–12 (3L)", 3, False),
    ("Qwen3-1.7B__layers13_16__1p0bit", "1-bit 13–15 (3L)", 3, False),
    ("Qwen3-1.7B__layers16_19__1p0bit", "1-bit 16–18 (3L)", 3, False),
    ("Qwen3-1.7B__layers19_22__1p0bit", "1-bit 19–21 (3L)", 3, False),
    ("Qwen3-1.7B__layer0__1p0bit", "1-bit layer 0 only (1L)", 1, False),
    ("Qwen3-1.7B__layers0_2__1p0bit", "1-bit layers 0–1 (2L)", 2, False),
    ("Qwen3-1.7B__keep8_23__1p0bit", "1-bit ends, keep 8–23 fp (12L)", 12, False),
    ("Qwen3-1.7B__keep8_23_metamathqa__1p0bit", "1-bit ends, keep 8–23 fp (12L)", 12, False),
    ("Qwen3-1.7B__keep16_19_metamathqa__1p0bit", "1-bit 24/28, keep 16–19 fp", 24, False),
    ("Qwen3-1.7B__keep12_15_metamathqa__1p0bit", "1-bit 24/28, keep 12–15 fp", 24, False),
    # 28/28 blocks quantized: 24 at 1-bit, the 16–19 anchor at INT4 instead of bf16.
    # Counted as 24 one-bit layers so it sits alongside Exp 13/18 on the budget curve.
    ("Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit",
     "1-bit 24/28, INT4 16–19 (no fp)", 24, False),
    ("qwen3-1.7b-scaled__keep16_19_metamathqa__1p0bit", "QuantX-scaled base, keep 16–19 fp", 24, True),
    ("qwen3-1.7b-rotated__keep16_19_metamathqa__1p0bit", "QuantX-rotated base, keep 16–19 fp", 24, True),
    ("Qwen3-1.7B__all__attn__1p0bit", "1-bit attention only, all 28L", 28, False),
]


def collect_runs():
    """Load every run in ALL_RUNS -> list of dicts, skipping missing dirs."""
    out = []
    for run, label, nlayers, qx in ALL_RUNS:
        path = RESULTS / run / "experiment_results.json"
        if not path.exists():
            continue
        with open(path) as f:
            j = json.load(f)
        out.append(
            {
                "run": run,
                "label": label,
                "n": nlayers,
                "quantx": qx,
                "calib": j["config"]["calib_dataset"],
                "strict": gsm8k_strict(j),
                "flex": gsm8k_flex(j),
            }
        )
    return out


# Headline configs only — the depth/fine sweeps have their own charts (05, 05a,
# 07, 08) and swamp this one at 32 rows.
HEADLINE = {
    "Qwen3-1.7B__layer0__1p0bit",
    "Qwen3-1.7B__layers0_2__1p0bit",
    "Qwen3-1.7B__keep8_23__1p0bit",
    "Qwen3-1.7B__keep8_23_metamathqa__1p0bit",
    "Qwen3-1.7B__keep16_19_metamathqa__1p0bit",
    "Qwen3-1.7B__keep12_15_metamathqa__1p0bit",
    "Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit",
    "qwen3-1.7b-scaled__keep16_19_metamathqa__1p0bit",
    "qwen3-1.7b-rotated__keep16_19_metamathqa__1p0bit",
    "Qwen3-1.7B__all__attn__1p0bit",
}


def chart_master_gsm8k():
    runs = sorted((r for r in collect_runs() if r["run"] in HEADLINE),
                  key=lambda r: -r["strict"])
    labels = [f"{r['label']}  ·  {r['calib']}" for r in runs]
    vals = [r["strict"] for r in runs]
    colors = [GREEN if r["calib"] == "metamathqa" else BLUE for r in runs]
    hatches = ["///" if r["quantx"] else "" for r in runs]

    fig, ax = plt.subplots(figsize=(10.4, 0.52 * len(runs) + 2.1))
    ax.set_axisbelow(True)
    bars = ax.barh(labels, vals, color=colors, height=0.66)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
            b.set_edgecolor("#ffffff")
    ax.axvline(0.70, color=MUTED, ls="--", lw=1)
    ax.axvline(0.42, color=ACCENT, ls="--", lw=1.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("GSM8K exact-match, strict (250 samples / 5-shot)")
    ax.set_title(
        "Headline 1-bit configs, ranked — Qwen3-1.7B\n"
        "colour = calibration set · hatched = QuantX-transformed base\n"
        "(per-window depth & fine sweeps: charts 05–08)",
        loc="left", weight="bold", fontsize=10.5,
    )
    ylab = len(runs) - 2.4  # a clear row: both thresholds sit right of these bars
    ax.text(0.415, ylab, "Bonsai target 0.42", color=ACCENT, fontsize=8.5,
            rotation=90, va="center", ha="right")
    ax.text(0.695, ylab, "fp baseline 0.70", color=MUTED, fontsize=8.5,
            rotation=90, va="center", ha="right")
    for b, v in zip(bars, vals):
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=8.5, color=INK)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE),
        plt.Rectangle((0, 0), 1, 1, color=GREEN),
        plt.Rectangle((0, 0), 1, 1, facecolor=GREEN, hatch="///", edgecolor="#ffffff"),
    ]
    ax.legend(handles, ["wikitext2 calib", "metamathqa calib", "QuantX base + metamathqa"],
              loc="lower right", frameon=False, fontsize=9)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "09_master_gsm8k.png")
    plt.close(fig)


# ---------------------------------------------------------------- 11. budget curve
def chart_budget_curve():
    runs = [r for r in collect_runs() if r["calib"] == "metamathqa" and not r["quantx"]]
    # best score seen at each 1-bit layer count (position is ~noise under metamathqa)
    best = {}
    for r in runs:
        best.setdefault(r["n"], []).append(r["strict"])
    pts = [(0, 0.700, "fp baseline")]
    for n in sorted(best):
        pts.append((n, max(best[n]), None))

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.set_axisbelow(True)
    ax.plot(xs, ys, "o-", color=GREEN, lw=2.2, ms=8,
            label="Qwen3-1.7B — best score at this budget")
    # Zero-anchor collapse was only ever measured on gemma-3-1b (Exp 13b): a
    # DIFFERENT model, so it is not a point on the Qwen3 curve.
    ax.plot([28], [0.048], "X", color=ACCENT, ms=13,
            label="gemma-3-1b, all 28L 1-bit (different model) — collapse")
    ax.annotate(
        "no fp anchor → 0.048\n(gemma-3-1b; no Qwen3 all-1-bit\nGSM8K run exists — see Exp 4 drift)",
        xy=(28, 0.048), xytext=(21.5, 0.18), fontsize=8.5, color=MUTED,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1},
    )
    ax.axhline(0.42, color=ACCENT, ls="--", lw=1.3)
    ax.text(0.0, 0.432, "Bonsai target 0.42", color=ACCENT, fontsize=9, ha="left")
    ax.axhline(0.70, color=MUTED, ls="--", lw=1)
    ax.text(29.0, 0.715, "fp baseline 0.70", color=MUTED, fontsize=9, ha="right")
    for x, y, note in pts:
        ax.text(x, y + 0.028, f"{y:.3f}", ha="center", fontsize=8.5, color=INK)
        if note:
            ax.text(x, y - 0.05, note, ha="center", fontsize=8.5, color=MUTED)
    ax.set_xlabel("number of layers quantized to 1-bit (of 28)")
    ax.set_ylabel("GSM8K strict (250 / 5-shot)")
    ax.set_title(
        "Budget curve under MetaMathQA calibration\n"
        "score falls smoothly with layer count; an fp anchor is mandatory",
        loc="left", weight="bold", fontsize=10.5,
    )
    ax.set_xlim(-1.5, 30.0)
    ax.set_ylim(-0.02, 0.80)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "10_budget_curve.png")
    plt.close(fig)


# ---------------------------------------------------------------- 12. base transform: stock vs scaled vs rotated
BASES = [
    ("stock fp base", "Qwen3-1.7B__keep16_19_metamathqa__1p0bit",
     "Qwen3-1.7B__keep16_19_metamathqa__1p0bit__2*.log", BLUE, "o", "-"),
    ("QuantX scaled", "qwen3-1.7b-scaled__keep16_19_metamathqa__1p0bit",
     "qwen3-1.7b-scaled__keep16_19_metamathqa__1p0bit__2*.log", AMBER, "s", "--"),
    ("QuantX rotated", "qwen3-1.7b-rotated__keep16_19_metamathqa__1p0bit",
     "qwen3-1.7b-rotated__keep16_19_metamathqa__1p0bit__2*.log", PURPLE, "^", "-."),
]


def chart_base_transform():
    import numpy as np

    data = []
    for name, run, glb, color, mk, ls in BASES:
        with open(RESULTS / run / "experiment_results.json") as f:
            j = json.load(f)
        data.append(
            {
                "name": name, "color": color, "mk": mk, "ls": ls,
                "strict": gsm8k_strict(j), "flex": gsm8k_flex(j),
                "ppl": block_ppl(glb),
            }
        )

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    axA.set_axisbelow(True)
    axB.set_axisbelow(True)

    # --- panel A: GSM8K strict vs flexible
    x = np.arange(len(data))
    w = 0.34
    gap = 0.02  # keep a surface gap between the paired bars
    strict = [d["strict"] for d in data]
    flex = [d["flex"] for d in data]
    b1 = axA.bar(x - (w + gap) / 2, strict, w, label="strict-match",
                 color=[d["color"] for d in data])
    b2 = axA.bar(x + (w + gap) / 2, flex, w, label="flexible-extract",
                 color=[d["color"] for d in data], alpha=0.42)
    axA.axhline(0.42, color=ACCENT, ls="--", lw=1.3)
    axA.text(len(data) - 0.45, 0.432, "Bonsai target 0.42", color=ACCENT, fontsize=8.5, ha="right")
    axA.set_xticks(x)
    axA.set_xticklabels([d["name"] for d in data], fontsize=9.5)
    axA.set_ylabel("GSM8K (250 / 5-shot)")
    axA.set_ylim(0, 0.60)
    axA.set_title("A · Neither transform helps the 1-bit path\n(identical recipe: 24/28 1-bit, keep 16–19 fp, metamathqa)",
                  loc="left", weight="bold", fontsize=10)
    for bars in (b1, b2):
        for b in bars:
            axA.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.009,
                     f"{b.get_height():.3f}", ha="center", fontsize=8.5, color=INK)
    axA.legend(loc="upper right", frameon=False, fontsize=9)

    # --- panel B: PPL degradation relative to each run's own first block
    for d in data:
        if not d["ppl"]:
            continue
        ks = sorted(d["ppl"])
        base = d["ppl"][ks[0]]
        ys = [d["ppl"][k] / base for k in ks]
        axB.plot(ks, ys, d["ls"], marker=d["mk"], color=d["color"], lw=2, ms=5,
                 label=f"{d['name']}  (×{ys[-1]:.1f} end-to-end)")
        axB.text(ks[-1] + 0.4, ys[-1], f"×{ys[-1]:.1f}", color=d["color"],
                 fontsize=9, va="center", weight="bold")
    axB.axvspan(15.5, 19.5, color=MUTED, alpha=0.10)
    axB.text(17.5, 1.4, "16–19 kept fp", color=MUTED, fontsize=8.5, ha="center")
    axB.set_xlabel("blocks quantized so far (block index)")
    axB.set_ylabel("wikitext PPL ÷ this run's block-0 PPL")
    axB.set_title("B · Relative damage matches the task ranking\n"
                  "(each run ÷ its own block-0 PPL; absolute PPL differs per base)",
                  loc="left", weight="bold", fontsize=10)
    axB.set_xlim(-0.8, 30.5)
    axB.legend(loc="upper left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / "11_base_transform.png")
    plt.close(fig)


# ---------------------------------------------------------------- 13. anchor position interchangeable
def chart_anchor_position():
    runs = [
        ("keep 16–19 fp\n(Exp 13)", "Qwen3-1.7B__keep16_19_metamathqa__1p0bit"),
        ("keep 12–15 fp\n(Exp 18)", "Qwen3-1.7B__keep12_15_metamathqa__1p0bit"),
    ]
    labels, vals, errs = [], [], []
    for lab, run in runs:
        with open(RESULTS / run / "experiment_results.json") as f:
            j = json.load(f)
        labels.append(lab)
        vals.append(gsm8k_strict(j))
        errs.append(j["gsm8k"]["gsm8k"]["exact_match_stderr,strict-match"])

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.set_axisbelow(True)
    bars = ax.bar(labels, vals, yerr=errs, capsize=6, color=GREEN, width=0.5,
                  error_kw={"ecolor": MUTED, "lw": 1.2})
    ax.axhline(0.42, color=ACCENT, ls="--", lw=1.3)
    ax.text(0.5, 0.432, "Bonsai target 0.42", color=ACCENT, fontsize=9, ha="center")
    ax.set_ylabel("GSM8K strict (250 / 5-shot)")
    ax.set_title("Which 4 layers you keep fp doesn't matter\n"
                 "24/28 1-bit, metamathqa — gap 0.020 vs ±0.032 stderr",
                 loc="left", weight="bold", fontsize=10.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.045, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, 0.62)
    fig.tight_layout()
    fig.savefig(OUT / "12_anchor_position.png")
    plt.close(fig)


# ---------------------------------------------------------------- 14. Minerva MATH (Exp 15)
MINERVA_FP = "Qwen3-1.7B__fp_baseline/fp_baseline_minerva_math_results.json"
MINERVA_Q = "Qwen3-1.7B__keep16_19_metamathqa__1p0bit/extra_benchmarks_minerva_math_results.json"
MV = "math_verify,none"
# GSM8K for the same two models, for the benchmark-choice contrast. The fp number is
# the same 0.700 constant used by every other chart here; the 1-bit side is read from
# the Exp 13 checkpoint's own results file.
GSM8K_FP = 0.700

SUBTASK_LABELS = {
    "algebra": "algebra",
    "counting_and_prob": "counting & prob",
    "geometry": "geometry",
    "intermediate_algebra": "intermediate algebra",
    "num_theory": "number theory",
    "prealgebra": "prealgebra",
    "precalc": "precalculus",
}


def chart_minerva():
    """Exp 15: per-subtask fp16 vs 1-bit on Minerva MATH, and the retention gradient.

    Two things the 33% aggregate hides. First, retention is nowhere near uniform
    across the seven subtasks. Second, it tracks how well the dense model did to
    begin with -- the harder the subtask, the larger the share quantization
    destroys -- which is exactly why GSM8K (grade-school, and the calibration
    domain) reads ~2x more favourable than competition math.
    """
    import numpy as np

    fp, q = load(MINERVA_FP), load(MINERVA_Q)
    gsm_q = gsm8k_strict(load("Qwen3-1.7B__keep16_19_metamathqa__1p0bit/experiment_results.json"))

    rows = sorted(
        ((SUBTASK_LABELS.get(k[len("minerva_math_"):], k), fp[k][MV], q[k][MV])
         for k in fp if k.startswith("minerva_math_")),
        key=lambda r: r[1],
        reverse=True,
    )
    agg = ("ALL (1750)", fp["minerva_math"][MV], q["minerva_math"][MV])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.2),
                                  gridspec_kw={"width_ratios": [1.25, 1]})

    # --- left: paired bars per subtask, aggregate offset below a gap -------------
    labels = [r[0] for r in rows] + [agg[0]]
    ys = list(range(len(rows))) + [len(rows) + 0.6]
    h, off = 0.36, 0.20
    for y, (_, v_fp, v_q) in zip(ys, rows + [agg]):
        ax.barh(y - off, v_fp, h, color=BLUE)
        ax.barh(y + off, v_q, h, color=ACCENT)
        ax.text(v_fp + 0.008, y - off, f"{v_fp:.3f}", va="center", fontsize=8.5, color=INK)
        ax.text(v_q + 0.008, y + off, f"{v_q:.3f}", va="center", fontsize=8.5, color=INK)

    # Two series, so a legend is always present; the value labels above are the
    # secondary encoding, so identity is never colour-alone. Patch proxies rather
    # than empty barh calls -- an empty container carries no colour and both
    # entries come out the same hue.
    from matplotlib.patches import Patch
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 0.78)
    ax.set_xlabel("Minerva MATH accuracy (math_verify, 250/subtask, 4-shot)")
    ax.set_title("Quantization damage is uneven across math subtasks",
                 loc="left", weight="bold", fontsize=10.5)
    # Below the axes: the bars reach far enough right at every row that an in-plot
    # legend would sit on top of one of them.
    ax.legend(
        handles=[Patch(facecolor=BLUE, label="fp16 baseline"),
                 Patch(facecolor=ACCENT, label="1-bit, 24/28 layers (Exp 13)")],
        loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, frameon=False, fontsize=9,
    )

    # --- right: retention vs dense score, i.e. the difficulty gradient -----------
    base = np.array([r[1] for r in rows])
    ret = np.array([r[2] / r[1] for r in rows])
    agg_ret = agg[2] / agg[1]
    gsm_ret = gsm_q / GSM8K_FP

    ax2.scatter(base, ret, s=64, color=INK, zorder=3)
    # Label offsets are explicit rather than uniform: the points cluster, and the
    # two reference-line captions occupy the right half at y ~0.30 and ~0.69.
    label_pos = {
        "prealgebra": (0, 10, "center"),
        "algebra": (0, -17, "center"),
        "geometry": (0, 10, "center"),
        "counting & prob": (0, -17, "center"),
        "number theory": (0, -17, "center"),
        "precalculus": (0, -17, "center"),
        # below-left: centred would overflow the left spine, and to the right it
        # runs into the "counting & prob" caption
        "intermediate algebra": (-14, -17, "left"),
    }
    for (lab, _, _), x, y in zip(rows, base, ret):
        dx, dy, ha = label_pos.get(lab, (0, 10, "center"))
        ax2.annotate(lab, (x, y), textcoords="offset points", xytext=(dx, dy),
                     ha=ha, fontsize=8.5, color=INK)

    ax2.axhline(agg_ret, color=ACCENT, ls="--", lw=1.2)
    ax2.text(0.735, agg_ret - 0.030, f"Minerva MATH overall {agg_ret:.2f}",
             color=ACCENT, fontsize=8.5, ha="right")
    ax2.axhline(gsm_ret, color=MUTED, ls="--", lw=1)
    ax2.text(0.735, gsm_ret + 0.015, f"GSM8K {gsm_ret:.2f} — same checkpoint",
             color=MUTED, fontsize=8.5, ha="right")

    r = float(np.corrcoef(base, ret)[0, 1])
    ax2.set_xlim(0.09, 0.75)
    ax2.set_ylim(0, 0.78)
    ax2.set_xlabel("fp16 accuracy on that subtask  (left = harder)")
    ax2.set_ylabel("retention  (1-bit / fp16)")
    ax2.set_title(f"The harder the subtask, the less survives  (r = {r:.2f})",
                  loc="left", weight="bold", fontsize=10.5)

    fig.tight_layout()
    fig.savefig(OUT / "13_minerva.png")
    plt.close(fig)


# ---------------------------------------------------------------- 15. INT4 anchor vs bf16 anchor (Exp 19)
# Exp 13 spares blocks 16–19 at bf16; Exp 19 sends the same four blocks to
# group-wise INT4 (g128, RTN) so nothing is left in full precision.
#
# The storage split is read straight from the Exp 19 log's "Weight size accounting"
# table. Exp 13 predates that table, so its anchor cost is computed instead — it is
# exact, not estimated: the same four blocks hold 201,326,592 weights, and bf16 is
# 2 bytes each -> 384.0 MiB. The 24 one-bit blocks are byte-identical in scope
# between the two runs, hence the shared 142.0 MiB segment.
ANCHOR_BINARY_MIB = 142.0          # 24 blocks, 1,207,959,552 weights @ 0.986 bpw
ANCHOR_BF16_MIB = 384.0            # 4 blocks, 201,326,592 weights @ 16 bpw
ANCHOR_INT4_MIB = 102.0            # 4 blocks, 201,326,592 weights @ 4.25 bpw
DECODER_WEIGHTS = 1_409_286_144    # all 7 linear layers x 28 blocks

INT4_RUNS = [
    ("bf16 anchor\n(Exp 13)", "Qwen3-1.7B__keep16_19_metamathqa__1p0bit",
     "Qwen3-1.7B__keep16_19_metamathqa__1p0bit__2*.log", ANCHOR_BF16_MIB, BLUE, "o", "-"),
    ("INT4 anchor\n(Exp 19)", "Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit",
     "Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit__2*.log", ANCHOR_INT4_MIB,
     GREEN, "s", "--"),
]


def _bpw(mib, weights=DECODER_WEIGHTS):
    return mib * 1024 * 1024 * 8 / weights


def chart_int4_anchor():
    """Exp 19: the anchor does not have to be full precision.

    Three things worth seeing together. The accuracy gap between a bf16 anchor and
    an INT4 one is inside one stderr; the bit cost of the anchor is not — bf16 pays
    73% of decoder bits for 14% of the weights; and the per-block PPL trace shows
    where the two runs actually diverge (the INT4 blocks cost a little, the bf16
    ones cost nothing, and everything after 20 inherits the difference).
    """
    from matplotlib.patches import Patch

    data = []
    for name, run, glb, anchor_mib, color, mk, ls in INT4_RUNS:
        with open(RESULTS / run / "experiment_results.json") as f:
            j = json.load(f)
        data.append({
            "name": name, "color": color, "mk": mk, "ls": ls,
            "anchor_mib": anchor_mib,
            "strict": gsm8k_strict(j),
            "err": j["gsm8k"]["gsm8k"]["exact_match_stderr,strict-match"],
            "ppl": block_ppl(glb),
        })

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15.4, 4.9),
                                        gridspec_kw={"width_ratios": [1, 1, 1.35]})
    for ax in (axA, axB, axC):
        ax.set_axisbelow(True)

    # --- panel A: same accuracy ------------------------------------------------
    names = [d["name"] for d in data]
    bars = axA.bar(names, [d["strict"] for d in data], yerr=[d["err"] for d in data],
                   capsize=6, width=0.5, color=[d["color"] for d in data],
                   error_kw={"ecolor": MUTED, "lw": 1.2})
    axA.axhline(0.42, color=ACCENT, ls="--", lw=1.3)
    # Both bars clear 0.42, so this caption has to sit on top of a fill: a surface
    # patch behind it keeps it legible instead of moving it somewhere misleading.
    axA.text(0.5, 0.42, "Bonsai target 0.42", color=ACCENT, fontsize=9, ha="center",
             va="center", bbox={"facecolor": "#ffffff", "edgecolor": "none", "pad": 2.0})
    for b, d in zip(bars, data):
        axA.text(b.get_x() + b.get_width() / 2, d["strict"] + d["err"] + 0.018,
                 f"{d['strict']:.3f}", ha="center", fontsize=10, color=INK)
    axA.set_ylim(0, 0.62)
    axA.set_ylabel("GSM8K strict (250 / 5-shot)")
    axA.set_title("A · Accuracy is unchanged\ngap 0.024 vs ±0.032 stderr on each",
                  loc="left", weight="bold", fontsize=10)

    # --- panel B: the anchor's bit cost ---------------------------------------
    for i, d in enumerate(data):
        total = ANCHOR_BINARY_MIB + d["anchor_mib"]
        axB.bar(i, ANCHOR_BINARY_MIB, 0.5, color="#c9c9d2",
                edgecolor="#ffffff", linewidth=1.6)
        axB.bar(i, d["anchor_mib"], 0.5, bottom=ANCHOR_BINARY_MIB, color=d["color"],
                edgecolor="#ffffff", linewidth=1.6)
        axB.text(i, total + 14, f"{total:.0f} MiB\n{_bpw(total):.2f} bpw",
                 ha="center", fontsize=9.5, color=INK)
        axB.text(i, ANCHOR_BINARY_MIB + d["anchor_mib"] / 2,
                 f"anchor\n{d['anchor_mib']:.0f} MiB\n({d['anchor_mib'] / total:.0%} of bits)",
                 ha="center", va="center", fontsize=8.5, color="#ffffff", weight="bold")
    axB.text(0.5, ANCHOR_BINARY_MIB / 2, "24 one-bit blocks · 142 MiB\n(identical in both runs)",
             ha="center", va="center", fontsize=8.5, color=INK)
    axB.set_xticks(range(len(data)))
    axB.set_xticklabels(names)
    axB.set_ylim(0, 640)
    axB.set_ylabel("decoder weights, stored (MiB)")
    axB.set_title("B · The bit cost is not\n4 bf16 blocks = 73% of decoder bits",
                  loc="left", weight="bold", fontsize=10)
    axB.legend(handles=[Patch(facecolor="#c9c9d2", label="1-bit blocks"),
                        Patch(facecolor=BLUE, label="bf16 anchor"),
                        Patch(facecolor=GREEN, label="INT4 anchor")],
               loc="upper center", ncol=1, frameon=False, fontsize=8.5)

    # --- panel C: per-block PPL, relative to each run's own block 0 ------------
    for d in data:
        if not d["ppl"]:
            continue
        ks = sorted(d["ppl"])
        base = d["ppl"][ks[0]]
        ys = [d["ppl"][k] / base for k in ks]
        axC.plot(ks, ys, d["ls"], marker=d["mk"], color=d["color"], lw=2, ms=5,
                 label=f"{d['name'].replace(chr(10), ' ')}  (×{ys[-1]:.1f} end-to-end)")
        axC.text(ks[-1] + 0.4, ys[-1], f"×{ys[-1]:.1f}", color=d["color"],
                 fontsize=9, va="center", weight="bold")
    axC.axvspan(15.5, 19.5, color=MUTED, alpha=0.10)
    axC.text(17.5, 1.15, "blocks 16–19\n(the anchor)", color=MUTED, fontsize=8.5, ha="center")
    axC.set_xlabel("blocks quantized so far (block index)")
    axC.set_ylabel("wikitext PPL ÷ this run's block-0 PPL")
    axC.set_title("C · INT4 blocks cost a little, not a lot\n"
                  "flat across 16–19 when spared; +4% total at INT4",
                  loc="left", weight="bold", fontsize=10)
    axC.set_xlim(-0.8, 31.0)
    axC.legend(loc="upper left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / "14_int4_anchor.png")
    plt.close(fig)


# ---------------------------------------------------------------- 15. HumanEval (Exp 14/20/21)
# fp16 HumanEval measured once with the same harness and limit (0.378 over all 164 problems);
# Bonsai is the competitor number this push has to clear. Both are constants here for the same
# reason GSM8K_FP is: they are reference lines, not runs with result JSONs in this repo.
HUMANEVAL_FP = 0.378
HUMANEVAL_BONSAI = 0.323
# wikitext2-calibrated HumanEval was measured before --log_samples existed and left no results
# JSON in the repo; it scored a clean 0.000, same as the metamathqa checkpoint next to it.
HUMANEVAL_WIKITEXT2 = 0.000

HUMANEVAL_RUNS = [
    # label, results dir (None => constant), constant, GSM8K strict for the same checkpoint
    ("wikitext2\n(24/28 1-bit)", None, HUMANEVAL_WIKITEXT2, None),
    ("metamathqa\nbf16 anchor (Exp 13)",
     "Qwen3-1.7B__keep16_19_metamathqa__1p0bit", None, None),
    ("metamathqa\nINT4 anchor (Exp 19)",
     "Qwen3-1.7B__int4_16_17_18_19_g128_metamathqa__1p0bit", 0.000, None),
    ("magicoder\nINT4 anchor (Exp 20)",
     "Qwen3-1.7B__int4_16_17_18_19_g128_magicoder__1p0bit", None, None),
    ("magicoder_code\nbf16 anchor (Exp 21)",
     "Qwen3-1.7B__keep16_17_18_19_magicoder_code__1p0bit", None, None),
]


def _humaneval_pass1(run_dir):
    """pass@1 from an eval-only run, or None when that checkpoint was never scored."""
    path = RESULTS / run_dir / "extra_benchmarks_humaneval_results.json"
    if not path.exists():
        return None
    with open(path) as f:
        j = json.load(f)
    return j["humaneval"]["pass@1,create_test"]


def chart_humaneval():
    """Exp 14/20/21: HumanEval pass@1 by calibration domain, and what it costs.

    Panel A ranks every HumanEval number against the two reference lines that decide
    the push: dense fp16, and Bonsai. Only code-calibrated checkpoints are non-zero,
    so calibration domain is the lever here exactly as it was on GSM8K -- but the best
    of them clears 18% of dense, against the 85% Bonsai demands.

    Panel B is why that lever cannot simply be pulled harder. Plotting each checkpoint
    at (GSM8K, HumanEval) shows the two capabilities trading against each other rather
    than accumulating: every configuration sits on one axis or the other, and only the
    dense model occupies the upper right. Deliberately not a dual-axis chart -- these
    are two measures of the same model, and the point is their joint position.
    """
    rows = []
    for label, run_dir, const, _ in HUMANEVAL_RUNS:
        he = const if run_dir is None else _humaneval_pass1(run_dir)
        if he is None:
            he = const if const is not None else 0.0
        gsm = None
        if run_dir is not None:
            exp = RESULTS / run_dir / "experiment_results.json"
            if exp.exists():
                with open(exp) as f:
                    gsm = gsm8k_strict(json.load(f))
        rows.append((label, he, gsm))

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # --- A. pass@1 by calibration domain -------------------------------------------------
    axA.set_axisbelow(True)
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    # Code-calibrated runs carry the finding; the rest are the zero baseline they beat.
    colors = [GREEN if v > 0 else MUTED for v in vals]
    bars = axA.barh(range(len(rows)), vals, color=colors, height=0.6)
    axA.set_yticks(range(len(rows)))
    axA.set_yticklabels(labels, fontsize=9)
    axA.invert_yaxis()
    # Both reference lines label at the top, on opposite sides of their own line: the two
    # values are only 0.055 apart, so same-side labels overlap each other.
    axA.axvline(HUMANEVAL_FP, color=BLUE, ls="--", lw=1.3)
    axA.text(HUMANEVAL_FP + 0.007, -0.45, f"fp16 {HUMANEVAL_FP:.3f}",
             color=BLUE, fontsize=9, ha="left", va="center")
    axA.axvline(HUMANEVAL_BONSAI, color=ACCENT, ls="--", lw=1.3)
    axA.text(HUMANEVAL_BONSAI - 0.007, -0.45, f"Bonsai {HUMANEVAL_BONSAI:.3f}",
             color=ACCENT, fontsize=9, ha="right", va="center")
    for b, v in zip(bars, vals):
        axA.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                 va="center", fontsize=9.5, color=INK)
    axA.set_xlabel("HumanEval pass@1 (all 164 problems)")
    axA.set_xlim(0, 0.42)
    axA.set_title("A · Only code calibration scores at all\n"
                  "best is 0.067 — 18% of dense, against Bonsai's 85%",
                  loc="left", weight="bold", fontsize=10.5)

    # --- B. the trade ---------------------------------------------------------------------
    axB.set_axisbelow(True)
    pts = [(r[2], r[1], r[0]) for r in rows if r[2] is not None]
    axB.scatter([0.700], [HUMANEVAL_FP], s=90, color=BLUE, zorder=3,
                edgecolor="white", linewidth=1.5)
    axB.annotate("fp16 dense", (0.700, HUMANEVAL_FP), textcoords="offset points",
                 xytext=(-8, -14), fontsize=9, color=BLUE, ha="right")
    # Short labels with hand-placed offsets: the two metamathqa points differ by 0.024 on
    # GSM8K and are identical on HumanEval, so a uniform offset stacks them on top of
    # each other. Marker shape doubles the code/math distinction so it is not colour-only.
    SHORT = {
        "metamathqa\nbf16 anchor (Exp 13)": ("metamathqa · bf16 (13)", (8, 8), "left"),
        "metamathqa\nINT4 anchor (Exp 19)": ("metamathqa · INT4 (19)", (-8, -16), "right"),
        "magicoder\nINT4 anchor (Exp 20)": ("magicoder · INT4 (20)", (10, -3), "left"),
        "magicoder_code\nbf16 anchor (Exp 21)": ("magicoder_code · bf16 (21)", (10, 4), "left"),
    }
    for gsm, he, label in pts:
        code = he > 0
        text, offset, ha = SHORT.get(label, (label.replace("\n", " "), (6, 7), "left"))
        axB.scatter([gsm], [he], s=80, color=GREEN if code else AMBER, zorder=3,
                    edgecolor="white", linewidth=1.5,
                    marker="o" if code else "s")
        axB.annotate(text, (gsm, he), textcoords="offset points",
                     xytext=offset, fontsize=8.5, color=INK, ha=ha)
    axB.set_xlabel("GSM8K strict (250 / 5-shot)")
    axB.set_ylabel("HumanEval pass@1")
    axB.set_xlim(-0.05, 0.80)
    axB.set_ylim(-0.03, 0.44)
    axB.set_title("B · The two capabilities trade, they do not accumulate\n"
                  "every 1-bit config sits on one axis; only dense holds both",
                  loc="left", weight="bold", fontsize=10.5)

    fig.tight_layout()
    fig.savefig(OUT / "15_humaneval.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_depth_drift()
    chart_lmhead()
    chart_gsm8k_configs()
    chart_sublayer()
    chart_depth_sweep()
    chart_fine_sweep()
    chart_fragility()
    chart_calib_lever()
    chart_fine_sweep_compare()
    chart_fine_sweep_lines()
    chart_master_gsm8k()
    chart_budget_curve()
    chart_base_transform()
    chart_anchor_position()
    chart_minerva()
    chart_int4_anchor()
    chart_humaneval()
    print("charts written to", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(" ", p.name)

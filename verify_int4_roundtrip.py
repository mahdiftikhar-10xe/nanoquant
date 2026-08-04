#!/usr/bin/env python
"""Mixed-precision checkpoint round trip, on CPU with a tiny synthetic model.

This is step 4 of the INT4 plan's verification list and the single most important
check: it is the only one that catches missing-key silence, nibble-order mismatch
and group_size mis-derivation at the same time. It also exercises the one code path
where the two quantizers genuinely interact -- `_load_and_process_state_dict` sniffs
the format with `any(k.endswith("_packed"))` and then routes every `*_packed` key
through `binary_unpacker`, so INT4 tensors sharing a checkpoint with binary ones
must not be caught by that.

No GPU and no downloads: the model is built from an inline config, layer 0 is
genuinely INT4-quantized, and layer 1 is given synthetic binary factors so the
`_packed` branch is live without running ADMM (which is CUDA-only).

    python verify_int4_roundtrip.py
"""

import sys
import tempfile
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, LlamaConfig

# `nanoquant.modules` must be imported before `nanoquant.core`. The package has a
# pre-existing cycle (core/__init__ -> compress_block -> modules/__init__ -> hub ->
# core.compress_model -> core.compress_block), so importing core first hits a
# partially initialized module. Production entry points always come in via
# `modules`, which is why this never bites there.
from nanoquant.modules.int4_linear import NanoQuantInt4Linear
from nanoquant.modules.linear import NanoQuantLinear
from nanoquant.core.compress_block import quantize_int4_and_replace  # noqa: E402 - see above
from nanoquant.utils.load_utils import get_compressed_state_dict, load_compressed_model
from nanoquant.utils.utils import compute_model_bits, find_layers, format_model_bits

GROUP_SIZE = 128
SUBLAYERS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]

FAILURES = []
PASSES = []


def check(name, fn, *args):
    try:
        detail = fn(*args)
        PASSES.append(name)
        print(f"  PASS  {name}" + (f"  [{detail}]" if detail else ""))
    except Exception as e:  # noqa: BLE001 - a harness; report every failure
        FAILURES.append((name, e))
        print(f"  FAIL  {name}: {e}")
        traceback.print_exc()


def build_tiny_model(tmpdir):
    """A 2-layer Llama whose in_features are all divisible by GROUP_SIZE.

    hidden 256 and intermediate 512 keep every projection exactly groupable, so the
    per-channel fallback never fires and group_size recovery is exercised properly.
    """
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(tmpdir)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).eval()
    return model, cfg


def attach_calib_buffers(model):
    """Mimic importance.register_stats: non-persistent i_norm/o_norm on every linear."""
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in name:
            m.register_buffer("i_norm", torch.ones(m.in_features), persistent=False)
            m.register_buffer("o_norm", torch.ones(m.out_features), persistent=False)


def quantize_layer_int4(block):
    """Quantize via the real driver-called entry point, not by hand.

    `quantize_int4_and_replace` is what compress_block_recon calls, so going
    through it also covers the find_layers lookup, the class swap, and the
    recon-error reporting.
    """
    quant_config = {"seed": 0, "int4_group_size": GROUP_SIZE, "int4_method": "rtn",
                    "tune_fact": False}
    for name in SUBLAYERS:
        if name not in find_layers(block):
            continue
        quantize_int4_and_replace(block, name, quant_config)


def fake_binary_layer(block, rank=32):
    """Install synthetic binary factors so the `_packed` checkpoint branch is live.

    ADMM is CUDA-only, and this test does not care whether the factors are any
    good -- only that they serialize and reload through the packed path unchanged
    alongside the INT4 tensors.
    """
    torch.manual_seed(1)
    for name in SUBLAYERS:
        sub = find_layers(block).get(name)
        if sub is None:
            continue
        in_f, out_f = sub.in_features, sub.out_features
        sub.__class__ = NanoQuantLinear
        sub.init_for_inference(rank=rank, has_scale_mid=False)
        with torch.no_grad():
            sub.V.copy_(torch.randint(0, 2, (rank, in_f)).mul(2).sub(1).to(torch.bfloat16))
            sub.U.copy_(torch.randint(0, 2, (out_f, rank)).mul(2).sub(1).to(torch.bfloat16))
            sub.scale_pre.copy_(torch.rand(1, in_f, dtype=torch.bfloat16) * 0.02)
            sub.scale_post.copy_(torch.rand(1, out_f, dtype=torch.bfloat16) * 0.02)


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
def t_layer_types(model):
    layers = model.model.layers
    n_int4 = sum(1 for m in layers[0].modules() if isinstance(m, NanoQuantInt4Linear))
    n_bin = sum(1 for m in layers[1].modules() if isinstance(m, NanoQuantLinear))
    assert n_int4 == 7, f"layer 0 should hold 7 INT4 sublayers, got {n_int4}"
    assert n_bin == 7, f"layer 1 should hold 7 binary sublayers, got {n_bin}"
    return f"layer0={n_int4} int4, layer1={n_bin} binary"


def t_checkpoint_has_both_formats(sd):
    int4_keys = [k for k in sd if k.endswith("qweight")]
    packed_keys = [k for k in sd if k.endswith("_packed")]
    assert len(int4_keys) == 7, f"expected 7 qweight keys, got {len(int4_keys)}"
    assert len(packed_keys) == 14, f"expected 14 binary packed keys, got {len(packed_keys)}"
    # The whole reason INT4 avoids the _packed suffix.
    assert not any(k.endswith("qweight_packed") for k in sd), \
        "INT4 must not use the _packed suffix or binary_unpacker will mangle it"
    for k in int4_keys:
        assert sd[k].dtype == torch.uint8, f"{k} is {sd[k].dtype}, expected uint8"
    return f"{len(int4_keys)} qweight + {len(packed_keys)} packed keys coexist"


def t_logits_match(ref_logits, model2, x):
    with torch.no_grad():
        got = model2(x).logits
    assert got.shape == ref_logits.shape, f"{got.shape} vs {ref_logits.shape}"
    assert torch.equal(got, ref_logits), (
        f"logits differ after reload; max abs delta "
        f"{(got.float() - ref_logits.float()).abs().max().item():.3e}")
    return "bitwise identical"


def t_reloaded_types(model2):
    layers = model2.model.layers
    n_int4 = sum(1 for m in layers[0].modules() if isinstance(m, NanoQuantInt4Linear))
    n_bin = sum(1 for m in layers[1].modules() if isinstance(m, NanoQuantLinear))
    assert n_int4 == 7, f"reload produced {n_int4} INT4 sublayers, expected 7"
    assert n_bin == 7, f"reload produced {n_bin} binary sublayers, expected 7"
    gs = {m.group_size for m in layers[0].modules() if isinstance(m, NanoQuantInt4Linear)}
    assert gs == {GROUP_SIZE}, f"group_size mis-derived on reload: {gs}"
    return f"types preserved, group_size={gs.pop()} recovered from scales.shape[1]"


def t_size_prediction(stats, ckpt_path):
    predicted = stats["total_bits"] / 8
    actual = Path(ckpt_path).stat().st_size
    ratio = actual / predicted
    # torch.save adds pickle framing and the .pt also carries fp32/bf16 norms and
    # embeddings, so allow a few percent of overhead.
    assert 0.95 < ratio < 1.10, \
        f"checkpoint is {actual:,} B but accounting predicted {predicted:,.0f} B ({ratio:.3f}x)"
    return f"{actual:,} B vs predicted {predicted:,.0f} B ({ratio:.3f}x)"


def _expect_load_failure(config_dir, sd, tmpdir, drop_suffix, tag):
    broken = {k: v for k, v in sd.items() if not k.endswith(drop_suffix)}
    assert len(broken) == len(sd) - 1, f"test bug: {drop_suffix} matched {len(sd) - len(broken)} keys"
    path = Path(tmpdir) / f"broken_{tag}.pt"
    torch.save(broken, path)
    try:
        load_compressed_model(str(config_dir), str(path), seqlen=128, device="cpu",
                              has_mid_scale=False, dtype=torch.bfloat16)
    except RuntimeError as e:
        msg = str(e).split("\n")[0]
        return f"RuntimeError: {msg[:70]}"
    raise AssertionError(f"a checkpoint missing {drop_suffix} loaded silently")


def t_missing_qweight_raises(config_dir, sd, tmpdir):
    """A dropped qweight must fail loudly, not produce a live but wrong model.

    This is the worst failure mode in the design: loads use strict=False
    everywhere, so without a guard the model runs and emits plausible-looking
    logits out of an uninitialized buffer.
    """
    return _expect_load_failure(config_dir, sd, tmpdir, "self_attn.q_proj.qweight", "qw")


def t_missing_scales_raises(config_dir, sd, tmpdir):
    """The partial-tensor-set case: qweight present but scales gone.

    Worth its own test because it takes a different path -- the layer still gets
    detected as INT4, so this is caught by the explicit completeness check rather
    than by the leftover-meta guard.
    """
    return _expect_load_failure(config_dir, sd, tmpdir, "mlp.down_proj.scales", "sc")


def t_binary_only_still_loads(tmpdir):
    """Regression: a checkpoint with NO INT4 layers must load exactly as before.

    The INT4 work touched shared code -- the save-side isinstance gates, the
    convert_layers dispatch, and the leftover-meta guard (which was widened to
    include persistent buffers). Any of those could break existing 1-bit
    checkpoints, so this reloads a binary-only model end to end.
    """
    config_dir = Path(tmpdir) / "cfg_bin"
    config_dir.mkdir()
    model, _ = build_tiny_model(config_dir)
    attach_calib_buffers(model)
    fake_binary_layer(model.model.layers[0])
    fake_binary_layer(model.model.layers[1])

    torch.manual_seed(11)
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        ref = model(x).logits

    sd = get_compressed_state_dict(model)
    assert not any(k.endswith("qweight") for k in sd), "binary-only checkpoint has INT4 keys"
    ckpt = Path(tmpdir) / "binary_only.pt"
    torch.save(sd, ckpt)

    model2 = load_compressed_model(str(config_dir), str(ckpt), seqlen=128, device="cpu",
                                   has_mid_scale=False, dtype=torch.bfloat16)
    model2 = model2.to(torch.bfloat16).eval()
    n_bin = sum(1 for m in model2.modules() if isinstance(m, NanoQuantLinear))
    assert n_bin == 14, f"expected 14 binary sublayers after reload, got {n_bin}"
    with torch.no_grad():
        got = model2(x).logits
    assert torch.equal(got, ref), "binary-only reload changed the logits"
    return f"{n_bin} binary sublayers, logits bitwise identical"


def main():
    print(__doc__.split("\n")[0])
    print()

    with tempfile.TemporaryDirectory() as tmpdir:
        config_dir = Path(tmpdir) / "cfg"
        config_dir.mkdir()
        model, _ = build_tiny_model(config_dir)
        attach_calib_buffers(model)

        # Mixed precision: layer 0 INT4, layer 1 binary. Nothing left in bf16.
        quantize_layer_int4(model.model.layers[0])
        fake_binary_layer(model.model.layers[1])

        print("in-memory model:")
        check("layer_types", t_layer_types, model)

        torch.manual_seed(7)
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            ref_logits = model(x).logits

        stats = compute_model_bits(model)
        print(format_model_bits(stats))
        print()

        sd = get_compressed_state_dict(model)
        ckpt = Path(tmpdir) / "mixed.pt"
        torch.save(sd, ckpt)

        print("checkpoint:")
        check("checkpoint_has_both_formats", t_checkpoint_has_both_formats, sd)
        check("size_prediction", t_size_prediction, stats, ckpt)
        print()

        print("reload:")
        model2 = load_compressed_model(str(config_dir), str(ckpt), seqlen=128,
                                       device="cpu", has_mid_scale=False,
                                       dtype=torch.bfloat16)
        model2 = model2.to(torch.bfloat16).eval()
        check("reloaded_types", t_reloaded_types, model2)
        check("logits_match", t_logits_match, ref_logits, model2, x)
        print()

        print("negative tests:")
        check("missing_qweight_raises", t_missing_qweight_raises, config_dir, sd, tmpdir)
        check("missing_scales_raises", t_missing_scales_raises, config_dir, sd, tmpdir)
        print()

        print("backward compatibility:")
        check("binary_only_still_loads", t_binary_only_still_loads, tmpdir)
        print()

    print("=" * 68)
    print(f"{len(PASSES)} passed, {len(FAILURES)} failed")
    if FAILURES:
        for name, e in FAILURES:
            print(f"  FAILED: {name}: {e}")
        print("=" * 68)
        return 1
    print("Mixed-precision checkpoint round trip is clean.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())

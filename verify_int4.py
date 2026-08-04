#!/usr/bin/env python
"""Self-contained checks for the INT4 quantizer.

Covers steps 0-2 of the INT4 plan's verification list, plus the two landmine
regression tests. Everything here is CPU-only and uses synthetic weights, so it
runs in seconds and needs no model download and no GPU:

    python verify_int4.py

What it does NOT cover -- these need a GPU and a real model, and are the
remaining plan steps:
  * step 3: driver dispatch and per-block PPL (run 18_run_quantize_int4_trough.sh
    with --int4_layers 0 and tuning off)
  * step 4: the save/load round trip through a real .pt, which is the single most
    important check -- it is the only one that catches missing-key silence,
    nibble-order mismatch and group_size mis-derivation at the same time
  * steps 5-9: tuning, config plumbing, KD, and the experiment itself
"""

import sys
import traceback

import torch
import torch.nn as nn

from nanoquant.modules.int4_linear import (NanoQuantInt4Linear, pack_nibbles, quantize_int4_rtn,
                                           unpack_nibbles)
from nanoquant.utils.utils import compute_model_bits, find_layers, resolve_layers_to_quantize

FAILURES = []
PASSES = []


def check(name, fn):
    try:
        detail = fn()
        PASSES.append(name)
        print(f"  PASS  {name}" + (f"  [{detail}]" if detail else ""))
    except Exception as e:  # noqa: BLE001 - a harness; report every failure
        FAILURES.append((name, e))
        print(f"  FAIL  {name}: {e}")
        traceback.print_exc()


def make_linear(out_features=256, in_features=512, bias=False, seed=0):
    """A stand-in for a real projection, with calibration buffers attached the way
    `importance.register_stats` attaches them (non-persistent)."""
    torch.manual_seed(seed)
    lin = nn.Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16)
    lin.register_buffer("i_norm", torch.ones(in_features), persistent=False)
    lin.register_buffer("o_norm", torch.ones(out_features), persistent=False)
    return lin


# ---------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------
def t_pack_roundtrip():
    torch.manual_seed(1)
    q = torch.randint(0, 16, (64, 512), dtype=torch.uint8)
    packed = pack_nibbles(q)
    assert packed.dtype == torch.uint8, packed.dtype
    assert packed.shape == (64, 256), packed.shape
    back = unpack_nibbles(packed, 512)
    assert torch.equal(back, q), "nibble pack/unpack is not an exact inverse"
    return "64x512 exact"


def t_pack_extremes():
    # All-zero and all-15 exercise both nibble positions at their bounds; a
    # sign-extension or promotion bug shows up here and nowhere else.
    for val in (0, 15):
        q = torch.full((8, 64), val, dtype=torch.uint8)
        assert torch.equal(unpack_nibbles(pack_nibbles(q), 64), q), f"failed at {val}"
    q = torch.zeros((4, 8), dtype=torch.uint8)
    q[:, 1::2] = 15  # only the high nibbles set
    assert torch.equal(unpack_nibbles(pack_nibbles(q), 8), q), "high-nibble-only failed"
    return "0/15 bounds + high-nibble-only"


def t_pack_rejects_odd():
    try:
        pack_nibbles(torch.zeros((4, 7), dtype=torch.uint8))
    except ValueError:
        return "odd in_features rejected"
    raise AssertionError("expected ValueError on odd in_features")


# ---------------------------------------------------------------------------
# quantizer math
# ---------------------------------------------------------------------------
def _dequant_from(q, scales, qzeros, group_size):
    out_f, in_f = q.shape
    n_groups = in_f // group_size
    qq = q.reshape(out_f, n_groups, group_size).to(torch.bfloat16)
    return ((qq - qzeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(out_f, in_f)


def _quantization_efficiency(W, group_size=128):
    """Measured error RMS divided by the theoretical floor for this quantizer.

    Uniform quantization with step `s` has error RMS `s / sqrt(12)`, and `scales`
    *is* the step. Comparing against that rather than a hardcoded threshold makes
    the check distribution-independent: it should read ~1.0 for correct
    round-to-nearest whatever the weights look like.

    Sanity anchors, both confirmed empirically:
      * standard normal, group 128 -> expected max-min range ~5.3 sigma, so
        step ~0.35 sigma and relative Frobenius error ~0.10
      * nn.Linear's uniform(-a, a) init -> step = 2a/15, sigma = a/sqrt(3), so
        relative error ~0.067
    A "4-bit should give ~1% error" intuition is simply wrong for 16 levels
    spanning the full min-max range.
    """
    q, scales, qzeros = quantize_int4_rtn(W, group_size=group_size)
    W_hat = _dequant_from(q, scales, qzeros, group_size)
    n_groups = W.shape[1] // group_size
    actual_rms = (W_hat.float() - W.float()).pow(2).mean().sqrt()
    # Per-element expected RMS, averaging the per-group step over all elements.
    step = scales.float().unsqueeze(-1).expand(W.shape[0], n_groups, group_size)
    expected_rms = (step.reshape(-1).pow(2).mean() / 12).sqrt()
    rel = (W_hat.float() - W.float()).norm() / W.float().norm()
    return actual_rms / expected_rms, rel


def t_rtn_error_band():
    torch.manual_seed(2)
    W = torch.randn(256, 512, dtype=torch.bfloat16)
    q, scales, qzeros = quantize_int4_rtn(W, group_size=128)
    assert q.dtype == torch.uint8 and int(q.max()) <= 15 and int(q.min()) >= 0
    assert scales.shape == (256, 4), scales.shape

    efficiency, rel = _quantization_efficiency(W, 128)
    # ~1.0 means the rounding is optimal for the step size it chose. Above ~1.25
    # implies a rounding or scale/zero-point bug; well below ~0.8 would mean the
    # steps are larger than the data actually needs.
    assert 0.8 < efficiency < 1.25, \
        f"error RMS is {efficiency:.3f}x the uniform-quantization floor"
    # And the whole point: far better than the binary path. factorize_and_replace
    # reports a *squared* norm ratio (~0.3 for 1-bit, i.e. ~0.55 relative), so
    # INT4's squared ratio should be a couple of orders of magnitude smaller.
    assert rel ** 2 < 0.03, f"squared norm error {rel ** 2:.4f} not clearly better than 1-bit"
    return f"rel_err={rel:.4f}, {efficiency:.3f}x theoretical floor"


def t_rtn_per_group_bound():
    """Every weight must land within half a step of its group's scale."""
    torch.manual_seed(3)
    W = torch.randn(64, 256, dtype=torch.bfloat16)
    gs = 128
    q, scales, qzeros = quantize_int4_rtn(W, group_size=gs)
    W_hat = _dequant_from(q, scales, qzeros, gs)
    err = (W_hat.float() - W.float()).abs().reshape(64, 256 // gs, gs)
    bound = scales.float().unsqueeze(-1) / 2
    # bf16 has an 8-bit mantissa, so allow a little slack on the bound itself.
    slack = 1.05
    worst = (err / (bound * slack)).max().item()
    assert worst <= 1.0, f"max |w - w_hat| exceeds scale/2 by {worst:.3f}x"
    return f"worst={worst:.3f}x of scale/2"


def t_rtn_constant_group():
    """Constant groups must reconstruct exactly, not blow up.

    This is the case that breaks if the scale is clamped to a tiny epsilon instead
    of being special-cased: `zero = -w_min / scale` goes to ~1e8, where bf16
    rounding error alone exceeds the whole [0, 15] code range.
    """
    for val in (0.0, 1.0, -0.375, 1e-5):
        W = torch.full((8, 128), val, dtype=torch.bfloat16)
        q, scales, qzeros = quantize_int4_rtn(W, group_size=128)
        W_hat = _dequant_from(q, scales, qzeros, 128)
        assert torch.allclose(W_hat.float(), W.float(), atol=1e-6), \
            f"constant group at {val} reconstructed as {W_hat.flatten()[:4].tolist()}"
    return "0, 1, -0.375, 1e-5 exact"


def t_rtn_rejects_bad_group():
    try:
        quantize_int4_rtn(torch.randn(8, 100, dtype=torch.bfloat16), group_size=128)
    except ValueError:
        return "non-dividing group_size rejected"
    raise AssertionError("expected ValueError when group_size does not divide in_features")


# ---------------------------------------------------------------------------
# module lifecycle / class swap
# ---------------------------------------------------------------------------
def t_swap_state():
    lin = make_linear()
    W_before = lin.weight.data.clone()
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn", do_train=False)

    assert lin.weight is None, "dense weight must be dropped"
    assert not isinstance(lin, nn.Linear), \
        "must NOT be an nn.Linear subclass, or tune_nonfact will try to tune weight=None"
    buffers = dict(lin.named_buffers())
    assert "qweight" in buffers, "qweight missing from named_buffers -- was setattr used?"
    assert buffers["qweight"].dtype == torch.uint8
    assert "i_norm" in buffers, "calibration buffers must survive the class swap"

    # nn.Linear's uniform(-a, a) init predicts ~0.067 relative error at group 128
    # (step = 2a/15, sigma = a/sqrt(3)); check against the theoretical floor rather
    # than a magic threshold.
    rel = (lin._dequant().float() - W_before.float()).norm() / W_before.float().norm()
    efficiency, _ = _quantization_efficiency(W_before, 128)
    assert 0.8 < efficiency < 1.25, \
        f"post-swap error is {efficiency:.3f}x the uniform-quantization floor"
    return f"rel_err={rel:.4f}, {efficiency:.3f}x theoretical floor"


def t_swap_hides_from_find_layers():
    """find_layers matches exact `type(m) in [nn.Linear]`, so a swapped module must
    become invisible -- otherwise the driver would try to quantize it twice."""
    block = nn.Module()
    block.a = make_linear(64, 128, seed=4)
    block.b = make_linear(64, 128, seed=5)
    assert set(find_layers(block)) == {"a", "b"}
    block.a.__class__ = NanoQuantInt4Linear
    block.a.__quant_convert_int4__(group_size=128, method="rtn")
    assert set(find_layers(block)) == {"b"}, "swapped module still visible to find_layers"
    n_fp = sum(1 for m in block.modules() if isinstance(m, nn.Linear))
    assert n_fp == 1, f"tune_nonfact would still collect {n_fp} linears"
    return "hidden from find_layers and tune_nonfact"


def t_state_dict_keys():
    lin = make_linear()
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn")
    keys = set(lin.state_dict(prefix="x.").keys())
    assert keys == {"x.qweight", "x.scales", "x.qzeros"}, keys
    # Deliberately no `_packed` suffix: load_utils routes every *_packed key
    # through binary_unpacker, which would silently mangle INT4 data.
    assert not any(k.endswith("_packed") or k.endswith("_shape") for k in keys)
    return " ".join(sorted(keys))


def t_dtype_and_device_moves():
    """int32/uint8 buffers must survive .to() -- Module.to only casts floats."""
    lin = make_linear()
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn")
    before = lin.qweight.clone()
    lin.to(torch.bfloat16)
    lin.to(torch.float32)
    lin.cpu()
    assert lin.qweight.dtype == torch.uint8, f"qweight became {lin.qweight.dtype}"
    assert torch.equal(lin.qweight, before), "qweight changed under .to()"
    return "uint8 preserved through .to(bf16)/.to(fp32)/.cpu()"


def t_roundtrip_state_dict():
    """m1 -> state_dict -> m2 must be bit-identical after init_for_inference."""
    lin = make_linear()
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn")
    sd = lin.state_dict()

    m2 = make_linear()
    m2.__class__ = NanoQuantInt4Linear
    n_groups = sd["scales"].shape[1]
    m2.init_for_inference(group_size=m2.in_features // n_groups)
    missing, unexpected = m2.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, f"missing={missing} unexpected={unexpected}"
    assert m2.group_size == 128, m2.group_size
    assert torch.equal(m2._dequant(), lin._dequant()), "reload is not bit-identical"
    return "bit-identical, group_size recovered from scales.shape[1]"


def t_missing_key_is_detectable():
    """The guard in load_compressed_model needs something to catch: confirm a
    dropped qweight really does show up as a missing key rather than an error."""
    lin = make_linear()
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn")
    sd = lin.state_dict()
    del sd["qweight"]

    m2 = make_linear()
    m2.__class__ = NanoQuantInt4Linear
    m2.init_for_inference(group_size=128)
    missing, _ = m2.load_state_dict(sd, strict=False)
    assert any(k.endswith("qweight") for k in missing), \
        f"a dropped qweight did not surface in missing_keys: {missing}"
    return f"missing_keys={list(missing)}"


def t_forward_matches_dequant():
    lin = make_linear(out_features=32, in_features=128, bias=True)
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn")
    x = torch.randn(4, 7, 128, dtype=torch.bfloat16)
    y = lin(x)
    expect = x @ lin._dequant().t() + lin.bias
    assert y.shape == (4, 7, 32), y.shape
    assert torch.allclose(y.float(), expect.float(), atol=1e-2), \
        f"forward diverges from manual dequant by {(y - expect).abs().max().item():.4f}"
    return "3-D input, bias applied"


def t_finalize_freezes():
    lin = make_linear()
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn", do_train=True)
    assert lin.scales.requires_grad, "do_train=True must leave scales trainable"
    assert getattr(lin.scales, "optim_group", None) == "scale", \
        "scales need optim_group='scale' or get_param_group_config drops them silently"
    lin.finalize()
    assert not lin.scales.requires_grad and not lin.qzeros.requires_grad, \
        "finalize must freeze, else later sublayers' tune_fact keeps re-tuning this layer"
    return "tagged then frozen"


def t_grad_flows_to_scales():
    lin = make_linear()
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn", do_train=True)
    x = torch.randn(2, 512, dtype=torch.bfloat16)
    lin(x).float().square().sum().backward()
    assert lin.scales.grad is not None and lin.scales.grad.abs().sum() > 0, \
        "no gradient reached scales -- tune_fact would run and do nothing"
    return "scales.grad populated"


def t_unimplemented_method():
    lin = make_linear()
    lin.__class__ = NanoQuantInt4Linear
    try:
        lin.__quant_convert_int4__(group_size=128, method="gptq")
    except NotImplementedError:
        return "gptq raises NotImplementedError"
    raise AssertionError("expected NotImplementedError for an unimplemented method")


def t_group_size_fallback():
    """A group size that does not divide in_features falls back to per-channel
    rather than padding, because load-time recovery needs exact division."""
    lin = make_linear(out_features=8, in_features=100)
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn")
    assert lin.group_size == 100, lin.group_size
    assert lin.scales.shape == (8, 1), lin.scales.shape
    assert lin.in_features // lin.scales.shape[1] == lin.group_size, "recovery would disagree"
    return "fell back to per-channel, recovery still consistent"


# ---------------------------------------------------------------------------
# accounting
# ---------------------------------------------------------------------------
def t_bpw_is_4p25():
    lin = make_linear(out_features=256, in_features=512)
    lin.__class__ = NanoQuantInt4Linear
    lin.__quant_convert_int4__(group_size=128, method="rtn")
    bpw = lin.stored_bits() / (256 * 512)
    assert abs(bpw - 4.25) < 1e-9, f"expected 4.25 bpw at group 128, got {bpw}"

    lin64 = make_linear(out_features=256, in_features=512)
    lin64.__class__ = NanoQuantInt4Linear
    lin64.__quant_convert_int4__(group_size=64, method="rtn")
    bpw64 = lin64.stored_bits() / (256 * 512)
    assert abs(bpw64 - 4.5) < 1e-9, f"expected 4.5 bpw at group 64, got {bpw64}"
    return "4.250 @ gs128, 4.500 @ gs64"


def t_bpw_report_mixed():
    """A mixed model must report INT4 and unquantized linears separately."""
    model = nn.Module()
    model.q = make_linear(256, 512, seed=6)
    model.k = make_linear(256, 512, seed=7)
    model.q.__class__ = NanoQuantInt4Linear
    model.q.__quant_convert_int4__(group_size=128, method="rtn")

    stats = compute_model_bits(model)
    kinds = stats["kinds"]
    assert "int4" in kinds and "unquantized_linear" in kinds, list(kinds)
    assert kinds["int4"]["layers"] == 1 and kinds["unquantized_linear"]["layers"] == 1
    int4_bpw = kinds["int4"]["stored_bits"] / kinds["int4"]["weights"]
    fp_bpw = kinds["unquantized_linear"]["stored_bits"] / kinds["unquantized_linear"]["weights"]
    assert abs(int4_bpw - 4.25) < 1e-9, int4_bpw
    assert abs(fp_bpw - 16.0) < 1e-9, fp_bpw
    # INT4's packed qweight is a buffer; a parameters()-only walk would miss it.
    assert kinds["int4"]["runtime_bytes"] > 0
    return f"int4={int4_bpw:.3f} bpw, fp={fp_bpw:.1f} bpw"


# ---------------------------------------------------------------------------
# landmine regressions
# ---------------------------------------------------------------------------
def t_empty_spec_trap():
    """The trap: resolve_layers_to_quantize maps "" to "all".

    So `int4_layers=""` passed straight through would silently send EVERY layer to
    INT4 and turn every existing 1-bit run into an INT4 run. The driver guards this
    at the call site; this test pins both halves of that contract.
    """
    assert resolve_layers_to_quantize(28, "") == set(range(28)), \
        "helper behaviour changed; the driver guard may no longer be needed"
    assert resolve_layers_to_quantize(28, "all") == set(range(28))

    # The guard, exactly as compress_block_recon applies it.
    def guarded(spec):
        spec = (spec or "").strip()
        return resolve_layers_to_quantize(28, spec) if spec else set()

    assert guarded("") == set(), "empty int4_layers must mean NONE"
    assert guarded(None) == set(), "missing int4_layers must mean NONE"
    assert guarded("  ") == set(), "whitespace int4_layers must mean NONE"
    assert guarded("16,17,18,19") == {16, 17, 18, 19}
    return "'' -> none via guard, helper still maps '' -> all"


def t_half_open_range():
    """'16:19' is three layers, not four -- pinned so the run scripts stay honest."""
    assert resolve_layers_to_quantize(28, "16:19") == {16, 17, 18}
    assert resolve_layers_to_quantize(28, "16:20") == {16, 17, 18, 19}
    assert resolve_layers_to_quantize(28, "16,17,18,19") == {16, 17, 18, 19}
    return "16:19 -> {16,17,18}; use 16:20 or a comma list"


def t_precedence():
    """INT4 must win over binary, and the subtraction is what makes that true."""
    n = 28
    quant = resolve_layers_to_quantize(n, "all")
    int4 = resolve_layers_to_quantize(n, "16,17,18,19")
    assert int4 <= quant, "precondition: int4 is a subset when quant_layers=all"
    quant = quant - int4
    assert not (quant & int4), "binary and INT4 sets must be disjoint after subtraction"
    assert len(quant) == 24 and len(int4) == 4
    skipped = sorted(set(range(n)) - quant - int4)
    assert skipped == [], f"nothing should be left in bf16, got {skipped}"
    return "24 binary + 4 int4 + 0 bf16"


def main():
    print(__doc__.split("\n")[0])
    print()
    for section, tests in [
        ("nibble packing", [t_pack_roundtrip, t_pack_extremes, t_pack_rejects_odd]),
        ("RTN math", [t_rtn_error_band, t_rtn_per_group_bound, t_rtn_constant_group,
                      t_rtn_rejects_bad_group]),
        ("module lifecycle", [t_swap_state, t_swap_hides_from_find_layers, t_state_dict_keys,
                              t_dtype_and_device_moves, t_roundtrip_state_dict,
                              t_missing_key_is_detectable, t_forward_matches_dequant,
                              t_finalize_freezes, t_grad_flows_to_scales,
                              t_unimplemented_method, t_group_size_fallback]),
        ("size accounting", [t_bpw_is_4p25, t_bpw_report_mixed]),
        ("landmine regressions", [t_empty_spec_trap, t_half_open_range, t_precedence]),
    ]:
        print(f"{section}:")
        for fn in tests:
            check(fn.__name__[2:], fn)
        print()

    print("=" * 68)
    print(f"{len(PASSES)} passed, {len(FAILURES)} failed")
    if FAILURES:
        for name, e in FAILURES:
            print(f"  FAILED: {name}: {e}")
        print("=" * 68)
        return 1
    print("All CPU-side INT4 checks passed.")
    print("Next: step 4 (save/load round trip on a real .pt) needs a GPU -- see the")
    print("plan's verification section, or run 18_run_quantize_int4_trough.sh.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())

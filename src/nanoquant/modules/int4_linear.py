# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Group-wise INT4 quantization for NanoQuant.

A second quantizer that coexists with the 1-bit binary low-rank path in
``linear.py``. Decoder blocks named by ``--int4_layers`` are quantized to 4 bits
while every other block stays on binary factorization.

Why this exists: ``--bits`` is a *rank budget*, not a bit width, and rank is
clamped to ``min(in_features, out_features)``, so the binary path tops out near
1 bpw and cannot express 4 bpw at all.

Storage layout per linear layer (bits per weight at group_size=128):

    qweight   nibble-packed uint8, 2 values per byte      4.000
    scales    bf16, one per (row, group)                  0.125
    qzeros    bf16, one per (row, group)                  0.125
                                                         -----
                                                         4.250

Two invariants this module is responsible for:

1. The dequantization convention is fixed as ``w = (q - z) * s`` with ``q`` in
   [0, 15]. ``quantize_int4_rtn`` and ``NanoQuantInt4Linear._dequant`` are the
   only places that encode it and they must agree.
2. Checkpoint keys deliberately avoid the ``_packed`` / ``_shape`` suffixes.
   ``load_utils._load_and_process_state_dict`` routes *every* ``*_packed`` key
   through ``binary_unpacker``, which would silently expand INT4 data as if it
   were 1-bit. Plain ``qweight`` / ``scales`` / ``qzeros`` keys pass through
   untouched, preserving uint8.

This module depends on torch only — nothing else from the package — so it can be
imported from inside functions in ``load_utils`` without reintroducing the
``modules/__init__ -> hub -> core.compress_model -> utils.load_utils`` cycle.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

INT4_MIN = 0
INT4_MAX = 15

# A group whose weights span less than this is treated as constant. The bound is
# set well above bf16's smallest normal (1.18e-38) so that `range / 15` can never
# underflow to zero and turn dequantization into a divide-by-zero.
_RANGE_EPS = 1e-35


def pack_nibbles(q: torch.Tensor) -> torch.Tensor:
    """``(..., in_features)`` uint8 in [0, 15] -> ``(..., in_features // 2)`` uint8.

    The low nibble holds the even input index, the high nibble the odd one.
    Shifts go through int16 so the result cannot depend on uint8 promotion rules.
    """
    if q.dtype != torch.uint8:
        raise TypeError(f"pack_nibbles expects uint8, got {q.dtype}")
    if q.shape[-1] % 2 != 0:
        raise ValueError(f"in_features must be even to nibble-pack, got {q.shape[-1]}")
    pairs = q.reshape(*q.shape[:-1], q.shape[-1] // 2, 2).to(torch.int16)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    return packed.to(torch.uint8).contiguous()


def unpack_nibbles(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Inverse of :func:`pack_nibbles`. Returns ``(..., in_features)`` uint8."""
    p = packed.to(torch.int16)
    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    out = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], -1)
    return out[..., :in_features].to(torch.uint8).contiguous()


def quantize_int4_rtn(
    W: torch.Tensor,
    *,
    group_size: int,
    i_norm: torch.Tensor = None,
    o_norm: torch.Tensor = None,
    hessian: torch.Tensor = None,
):
    """Asymmetric round-to-nearest INT4, grouped along ``in_features``.

    ``i_norm`` / ``o_norm`` / ``hessian`` are accepted and ignored. They are the
    seam for a future activation-aware method. Note that the only activation
    statistics this repo collects are diagonal (``i_norm`` is literally
    ``diag(X^T X) / N``), and under a diagonal Hessian GPTQ reduces exactly to
    RTN — there are no off-diagonal terms, so there is no error to propagate to
    later columns. The realistic upgrade here is AWQ-style per-input-channel
    scaling, which needs no new calibration hooks.

    Returns ``(q, scales, qzeros)`` where ``q`` is ``(out, in)`` uint8 in
    [0, 15] and ``scales`` / ``qzeros`` are bf16 ``(out, in // group_size)``.
    """
    if W.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(W.shape)}")
    out_features, in_features = W.shape
    if group_size <= 0 or in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size})"
        )
    n_groups = in_features // group_size

    w = W.detach().float().reshape(out_features, n_groups, group_size)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)

    # Degenerate (constant) groups get scale=1 rather than a clamped-tiny scale.
    # Clamping the scale instead would send `zero = -w_min / scale` to ~1e8,
    # where bf16 rounding error alone exceeds the whole [0, 15] code range and
    # the group dequantizes to garbage.
    rng = w_max - w_min
    degenerate = rng <= _RANGE_EPS
    scale = torch.where(degenerate, torch.ones_like(rng), rng / INT4_MAX)
    zero = -w_min / scale

    # Round against the *stored* bf16 constants, not the fp32 ones. Rounding
    # against fp32 and then narrowing to bf16 means inference dequantizes with
    # different constants than we rounded against, which adds a systematic bias
    # on top of the quantization error.
    scales = scale.to(torch.bfloat16)
    qzeros = zero.to(torch.bfloat16)

    q = torch.clamp(
        torch.round(w / scales.float() + qzeros.float()), INT4_MIN, INT4_MAX
    ).to(torch.uint8)

    return (
        q.reshape(out_features, in_features),
        scales.squeeze(-1).contiguous(),
        qzeros.squeeze(-1).contiguous(),
    )


class NanoQuantInt4Linear(nn.Module):
    """Group-wise INT4 replacement for ``nn.Linear``.

    Installed by an in-place ``module.__class__ = NanoQuantInt4Linear`` swap on a
    live ``nn.Linear``, exactly as ``NanoQuantLinear`` is. That works because the
    instance keeps the ``_parameters`` / ``_buffers`` / ``_modules`` dicts created
    by ``nn.Linear.__init__``; ``register_buffer`` and ``register_parameter`` only
    need those dicts to exist and never consult the class.

    Subclassing ``nn.Module`` rather than ``nn.Linear`` is load-bearing, not
    stylistic. It is what makes instances invisible to ``find_layers`` (which
    matches on exact ``type(module) in [nn.Linear]``) and to ``tune_nonfact``
    (which collects ``isinstance(module, nn.Linear)`` and would otherwise hand our
    deleted ``weight`` — registered as ``None`` — to the optimizer and crash).

    Forward dequantizes to the activation dtype and calls ``F.linear``. There is
    no custom kernel, so the dequantized weight is materialized per call; the
    packed form is what stays resident.
    """

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    def __quant_convert_int4__(self, *, group_size: int, method: str = "rtn", do_train: bool = False):
        """Quantize ``self.weight`` in place and install the INT4 state.

        ``__class__`` reassignment does not run ``__init__``, so every attribute
        the other methods read has to be assigned here.
        """
        if not hasattr(self, "weight") or self.weight is None:
            raise RuntimeError("__quant_convert_int4__ called on a module with no weight")

        W = self.weight.data
        in_features = getattr(self, "in_features", W.shape[1])
        out_features = getattr(self, "out_features", W.shape[0])

        group_size = self._resolve_group_size(in_features, group_size)

        if method == "rtn":
            q, scales, qzeros = quantize_int4_rtn(W, group_size=group_size,
                                                  i_norm=getattr(self, "i_norm", None),
                                                  o_norm=getattr(self, "o_norm", None))
        else:
            raise NotImplementedError(
                f"int4_method '{method}' is not implemented (only 'rtn'). "
                "See quantize_int4_rtn's docstring on why GPTQ needs new calibration hooks."
            )

        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.dtype = torch.bfloat16
        self.do_train = do_train
        self._int4_method = method

        self._drop_weight()

        # register_buffer, never setattr: nn.Module.__setattr__ only special-cases
        # Parameter and Module, so a bare tensor would land in __dict__ as an
        # ordinary attribute -- absent from state_dict() and not moved by .to().
        self.register_buffer("qweight", pack_nibbles(q), persistent=True)

        self.scales = nn.Parameter(scales, requires_grad=do_train)
        self.qzeros = nn.Parameter(qzeros, requires_grad=do_train)
        if do_train:
            # get_param_group_config reads this attribute and silently drops any
            # 2-D param without it, so a missing tag means "tuning ran and did
            # nothing" with no error.
            self.scales.optim_group = "scale"
            self.qzeros.optim_group = "scale"

        return self

    def init_for_inference(self, group_size: int):
        """Create correctly shaped placeholders so the default load path works.

        Placeholders are allocated on the device the module already lives on,
        which is ``meta`` on the ``init_empty_weights`` path. That is deliberate:
        a checkpoint missing ``qweight`` then leaves a meta buffer behind, which
        the leftover-meta guard in ``load_compressed_model`` reports, instead of
        silently leaving uninitialized values that produce plausible-but-wrong
        logits.
        """
        device = self._current_device()

        self.group_size = self._resolve_group_size(self.in_features, group_size)
        self.dtype = torch.bfloat16
        self.do_train = False
        self._int4_method = "rtn"

        n_groups = self.in_features // self.group_size

        self._drop_weight()

        self.register_buffer(
            "qweight",
            torch.empty(self.out_features, self.in_features // 2, dtype=torch.uint8, device=device),
            persistent=True,
        )
        self.scales = nn.Parameter(
            torch.empty(self.out_features, n_groups, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.qzeros = nn.Parameter(
            torch.empty(self.out_features, n_groups, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        return self

    @staticmethod
    def _resolve_group_size(in_features: int, group_size: int) -> int:
        """Validate the group size, falling back to per-channel when it does not fit.

        Padding a ragged final group is deliberately not supported: `group_size`
        is recovered at load time as `in_features // scales.shape[1]`, and that
        inference is only correct when the division is exact.
        """
        if in_features % 2 != 0:
            raise ValueError(
                f"in_features ({in_features}) must be even for nibble packing"
            )
        if group_size <= 0 or group_size > in_features or in_features % group_size != 0:
            print(
                f"\t\tINT4: group_size {group_size} does not divide in_features "
                f"{in_features}; falling back to per-channel (group_size={in_features})."
            )
            return in_features
        return group_size

    def _current_device(self):
        for t in (getattr(self, "weight", None), getattr(self, "bias", None)):
            if t is not None:
                return t.device
        return torch.device("cpu")

    def _drop_weight(self):
        """Remove the dense weight, mirroring linear.py's NanoQuantLinear."""
        if "weight" in self._parameters:
            del self._parameters["weight"]
        elif hasattr(self, "weight"):
            del self.weight
        self.register_parameter("weight", None)

    # ------------------------------------------------------------------
    # math
    # ------------------------------------------------------------------
    def _dequant(self) -> torch.Tensor:
        """Reconstruct the bf16 weight as ``(q - z) * s``.

        Grouped rather than expanded: broadcasting over
        ``(out, n_groups, group_size)`` avoids materializing a full ``(out, in)``
        copy of the scales. Differentiable w.r.t. ``scales`` / ``qzeros`` so
        ``tune_fact`` can tune them.
        """
        n_groups = self.in_features // self.group_size
        q = unpack_nibbles(self.qweight, self.in_features)
        q = q.reshape(self.out_features, n_groups, self.group_size).to(self.scales.dtype)
        w = (q - self.qzeros.unsqueeze(-1)) * self.scales.unsqueeze(-1)
        return w.reshape(self.out_features, self.in_features)

    def forward(self, x):
        w = self._dequant()
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.linear(x, w, self.bias)

    def finalize(self):
        """Freeze the tuned constants.

        Not a no-op, and not optional: ``tune_fact`` builds its optimizer from
        ``get_param_group_config(block, ...)`` scoped to the whole *block*, so
        without freezing, every later sublayer's ``tune_fact`` would keep
        re-tuning this layer's scales.
        """
        self.do_train = False
        with torch.no_grad():
            for p in (self.scales, self.qzeros):
                p.requires_grad_(False)
                if hasattr(p, "optim_group"):
                    del p.optim_group

    # ------------------------------------------------------------------
    # accounting / repr
    # ------------------------------------------------------------------
    def stored_bits(self) -> int:
        """Bits this layer occupies in a checkpoint (excluding bias)."""
        n_groups = self.in_features // self.group_size
        return (
            4 * self.out_features * self.in_features          # qweight nibbles
            + 16 * self.out_features * n_groups               # scales  (bf16)
            + 16 * self.out_features * n_groups               # qzeros  (bf16)
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits=4, group_size={getattr(self, 'group_size', '?')}, "
            f"bias={self.bias is not None}"
        )

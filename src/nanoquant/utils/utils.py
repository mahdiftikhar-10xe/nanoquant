# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import gc
import inspect
import os
import random
from typing import List

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed, use_deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if use_deterministic:
        if torch.cuda.is_available():
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def cleanup_memory(verbose=False) -> None:
    caller_name = ""
    try:
        caller_name = f" (from {inspect.stack()[1].function})"
    except (ValueError, KeyError):
        pass

    def total_reserved_mem() -> int:
        return sum(torch.cuda.memory_reserved(device=i) for i in range(torch.cuda.device_count()))

    memory_before = total_reserved_mem()

    del_vars = [k for k in list(globals().keys()) if k.startswith("_tmp_")]
    for k in del_vars:
        globals().pop(k, None)
    gc.collect()

    if torch.cuda.is_available():
        # https://discuss.pytorch.org/t/how-to-delete-a-tensor-in-gpu-to-free-up-memory/48879/33
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        memory_after = total_reserved_mem()
        if verbose:
            print(f"GPU memory{caller_name}: {memory_before / (1024 ** 3):.2f} -> {memory_after / (1024 ** 3):.2f} GiB"
                  f" ({(memory_after - memory_before) / (1024 ** 3):.2f} GiB)")


def find_layers(module, layers=None, name=''):
    """
    Recursively finds all instances of specified layers in a module.
    """
    if layers is None:
        layers = [nn.Linear]

    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(child, layers=layers, name=name + '.' + name1 if name != '' else name1))
    return res


def get_layers_to_factorize(model_type: str) -> list[str]:
    """Returns a list of sublayers to factorize based on the model architecture."""
    if model_type in ["llama", "mistral", "mixtral", "mobilellm", "qwen3"] or model_type.startswith("gemma"):
        ret = [
            'self_attn.q_proj',
            'self_attn.v_proj',
            'self_attn.o_proj',
            'self_attn.k_proj',
            'mlp.gate_proj',
            'mlp.up_proj',
            'mlp.down_proj',
        ]
    elif model_type == "opt":
        ret = [
            'self_attn.q_proj',
            'self_attn.v_proj',
            'self_attn.out_proj',
            'self_attn.k_proj',
            'fc1',
            'fc2',
        ]
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return ret


def get_decoder_layers(model):
    """
    Returns the list of decoder layers based on the model architecture.
    """
    model_type = model.config.model_type
    if model_type in ["llama", "mistral", "mixtral", "mobilellm", "qwen3"] or model_type.startswith("gemma"):
        return model.model.layers
    elif model_type == "opt":
        return model.model.decoder.layers
    elif model_type == "gpt2":
        return model.transformer.h
    raise AttributeError(f"Could not find decoder layers for model architecture '{model_type}'.")


def resolve_layers_to_quantize(num_layers: int, spec: str = "all") -> set:
    """
    Resolve which decoder layer indices to quantize from a spec string.

    Supported specs:
        "all"          -> quantize every layer (default).
        "middle_half"  -> keep the first and last quarter in full precision,
                          quantize the middle half. Ends are floor(num_layers/4).
        "a:b"          -> quantize the half-open range [a, b) (Python slice semantics).
        "i,j,k"        -> quantize exactly the listed indices.

    Returns a set of layer indices (0-based) to quantize.
    """
    spec = (spec or "all").strip()
    if spec == "all":
        return set(range(num_layers))
    if spec == "middle_half":
        q = num_layers // 4
        return set(range(q, num_layers - q))
    if ":" in spec:
        a_str, b_str = spec.split(":", 1)
        a = int(a_str) if a_str.strip() else 0
        b = int(b_str) if b_str.strip() else num_layers
        # allow negative indices (e.g. "8:-8")
        if a < 0:
            a += num_layers
        if b < 0:
            b += num_layers
        return set(range(max(0, a), min(num_layers, b)))
    # comma-separated explicit indices
    idxs = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        i = int(tok)
        if i < 0:
            i += num_layers
        if 0 <= i < num_layers:
            idxs.add(i)
    return idxs


def get_decoder_layer_cls_name(model: nn.Module) -> List[str]:
    """Helper to get the class name of the decoder blocks (to prevent accelerate from splitting blocks)."""
    try:
        layers = get_decoder_layers(model)
        if layers:
            return [layers[0].__class__.__name__]
    except AttributeError:
        pass
    return []


def _tensor_bytes(mod) -> int:
    """Runtime bytes held by a module's own weight tensors.

    Excludes `i_norm` / `o_norm`, which are non-persistent calibration buffers
    rather than weights.
    """
    total = 0
    for _, p in mod.named_parameters(recurse=False):
        if p is not None:
            total += p.numel() * p.element_size()
    for bname, b in mod.named_buffers(recurse=False):
        if b is not None and bname not in ("i_norm", "o_norm"):
            total += b.numel() * b.element_size()
    return total


def compute_model_bits(model):
    """Measure the real stored size of a (possibly mixed-precision) model.

    Nothing else in the repo computes bits-per-weight, and with mixed precision it
    is not guessable: `--bits` is a *rank budget* rather than a bit width, INT4
    layers cost 4.25 bpw, and unquantized layers cost 16.

    This does its own accounting rather than reusing the size print in
    `load_compressed_model`, which sums `parameters()` only and is therefore blind
    to INT4's packed `qweight` buffer.

    Two distinctions the returned numbers keep separate, because collapsing either
    one produces a misleading headline:

    * **linear vs. whole model.** The tied embedding table is never quantized and
      is large enough to dominate any decoder-only comparison.
    * **stored vs. runtime.** Binary `V`/`U` factors are materialized as bf16 +/-1
      at load time, so the 1-bit path's compression is file-only until a kernel is
      prepared. INT4 keeps `qweight` packed in RAM, so its 4.25 bpw is real at
      runtime too.

    Returns a dict of per-kind and total counters; see `format_model_bits`.
    """
    from ..modules.int4_linear import NanoQuantInt4Linear
    from ..modules.linear import NanoQuantLinear

    kinds = {}

    def _bump(kind, n_weights, stored_bits, runtime_bytes):
        e = kinds.setdefault(kind, {"layers": 0, "weights": 0, "stored_bits": 0, "runtime_bytes": 0})
        e["layers"] += 1
        e["weights"] += n_weights
        e["stored_bits"] += stored_bits
        e["runtime_bytes"] += runtime_bytes

    # Tied weights must be counted once. `lm_head` shares storage with
    # `embed_tokens` on every model in use here, so without a storage-level dedup
    # the embedding table is counted twice and the prediction overshoots the real
    # checkpoint by its full size.
    counted_storage = set()

    def _claim(t) -> bool:
        """True if this tensor's storage has not been counted yet."""
        if t is None:
            return False
        ptr = t.data_ptr()
        if ptr in counted_storage:
            return False
        counted_storage.add(ptr)
        return True

    # Pass 1: quantized layers. Done first because their storage is never tied to
    # anything else, so claiming it early cannot mask a real weight elsewhere.
    seen = set()
    for _, mod in model.named_modules():
        if isinstance(mod, NanoQuantInt4Linear):
            n = mod.in_features * mod.out_features
            _claim(getattr(mod, "qweight", None))
            _bump("int4", n, mod.stored_bits(), _tensor_bytes(mod))
            seen.add(id(mod))
        elif isinstance(mod, NanoQuantLinear):
            n = mod.in_features * mod.out_features
            V = getattr(mod, "V", None)
            if V is None:
                V = getattr(mod, "V_latent", None)
            U = getattr(mod, "U", None)
            if U is None:
                U = getattr(mod, "U_latent", None)
            # V/U are +/-1 and are packed to one bit each on disk, whatever dtype
            # they happen to be sitting in right now.
            bits = 0
            if V is not None:
                bits += V.numel()
            if U is not None:
                bits += U.numel()
            for sname in ("scale_pre", "scale_mid", "scale_post"):
                s = getattr(mod, sname, None)
                if s is not None:
                    bits += 16 * s.numel()
            _bump("binary_1bit", n, bits, _tensor_bytes(mod))
            seen.add(id(mod))
    # Pass 2: everything outside a linear layer -- embeddings and norms. Runs before
    # the plain-linear pass so that a tied `lm_head` is attributed to the embedding
    # table it shares storage with, rather than being counted a second time.
    other_bits = 0
    other_weights = 0
    plain_linears = []
    for _, mod in model.named_modules():
        if id(mod) in seen:
            continue
        if type(mod) is nn.Linear:
            plain_linears.append(mod)
            continue
        for _, p in mod.named_parameters(recurse=False):
            if not _claim(p):
                continue
            other_weights += p.numel()
            other_bits += 8 * p.numel() * p.element_size()

    # Pass 3: linears left unquantized. A tied lm_head is skipped here because pass
    # 2 already claimed its storage.
    for mod in plain_linears:
        if not _claim(mod.weight):
            continue
        n = mod.in_features * mod.out_features
        bits = 8 * mod.weight.numel() * mod.weight.element_size()
        _bump("unquantized_linear", n, bits, _tensor_bytes(mod))

    linear_weights = sum(k["weights"] for k in kinds.values())
    linear_bits = sum(k["stored_bits"] for k in kinds.values())
    linear_runtime = sum(k["runtime_bytes"] for k in kinds.values())

    return {
        "kinds": kinds,
        "linear_weights": linear_weights,
        "linear_bits": linear_bits,
        "linear_runtime_bytes": linear_runtime,
        "other_weights": other_weights,
        "other_bits": other_bits,
        "total_weights": linear_weights + other_weights,
        "total_bits": linear_bits + other_bits,
    }


def format_model_bits(stats) -> str:
    """Render `compute_model_bits` output as a short table."""
    lines = ["", "=" * 72, "Weight size accounting", "=" * 72]
    lines.append(f"{'kind':<20}{'layers':>8}{'weights':>16}{'bpw':>8}{'stored MiB':>14}{'runtime MiB':>14}")
    for kind, k in sorted(stats["kinds"].items()):
        bpw = k["stored_bits"] / k["weights"] if k["weights"] else 0.0
        lines.append(
            f"{kind:<20}{k['layers']:>8}{k['weights']:>16,}{bpw:>8.3f}"
            f"{k['stored_bits'] / 8 / 1024 ** 2:>14.1f}{k['runtime_bytes'] / 1024 ** 2:>14.1f}"
        )
    lin_bpw = stats["linear_bits"] / stats["linear_weights"] if stats["linear_weights"] else 0.0
    tot_bpw = stats["total_bits"] / stats["total_weights"] if stats["total_weights"] else 0.0
    lines.append("-" * 72)
    lines.append(
        f"linear layers only : {lin_bpw:.3f} bpw over {stats['linear_weights']:,} weights "
        f"({stats['linear_bits'] / 8 / 1024 ** 2:.1f} MiB stored, "
        f"{stats['linear_runtime_bytes'] / 1024 ** 2:.1f} MiB resident)"
    )
    lines.append(
        f"embeddings / norms : {stats['other_bits'] / 8 / 1024 ** 2:.1f} MiB over "
        f"{stats['other_weights']:,} weights (never quantized)"
    )
    lines.append(
        f"whole model        : {tot_bpw:.3f} bpw, {stats['total_bits'] / 8 / 1024 ** 2:.1f} MiB stored"
    )
    lines.append("=" * 72)
    return "\n".join(lines)


def calculate_ranks(model, layers_to_analyze, quant_config):
    """
    Unified entry point for bit allocation.
    """
    def _get_rank(a, b, bits, num_scales=2):
        """
        Estimates split_dim based on bit target, accounting for scale overhead.

        Standard (2 scales: pre, post):
            Total Bits = Paths * [ Rank * (a + b) + 16 * (a + b) ]
        DBF (3 scales: pre, mid, post):
            Total Bits = Paths * [ Rank * (a + b) + 16 * (a + b + Rank) ]
        """
        if bits is None or a * b == 0:
            return None

        total_budget_bits = a * b * bits
        param_sum = a + b

        if num_scales == 3:
            # Rank = (Budget - 16*(a+b)) / (a+b+16)
            return (total_budget_bits - 16 * param_sum) / (param_sum + 16)
        else:
            # Standard: Rank = (Budget / (a+b)) - 16
            return (total_budget_bits / param_sum) - 16

    def _finalize_rank(rank, min_rank):
        curr_rank = int(rank) if rank is not None else 0
        curr_rank = (curr_rank // 32) * 32
        if curr_rank == 0:
            curr_rank = min_rank
        return max(curr_rank, min_rank)

    def _validate_rank(rank, in_features, out_features):
        """Validate that rank is reasonable for layer dimensions."""
        if rank <= 0:
            return max(min(in_features, out_features) // 32, 32)
        if rank > min(in_features, out_features):
            return min(in_features, out_features)
        return rank

    num_scales = 3 if quant_config['admm_type'] == 'dbf' else 2

    print(f"Rank calculation: Bits = ({quant_config['bits']:.2f}), Scales: {num_scales}")
    ranks = {}
    for i, layer in enumerate(get_decoder_layers(model)):
        subset = find_layers(layer)
        for name in layers_to_analyze:
            if name in subset:
                lx = subset[name]
                rank = _get_rank(lx.in_features, lx.out_features, quant_config['bits'], num_scales)
                final_rank = _finalize_rank(rank, 32)
                final_rank = _validate_rank(final_rank, lx.in_features, lx.out_features)
                ranks[f"{i}.{name}"] = final_rank
    return ranks

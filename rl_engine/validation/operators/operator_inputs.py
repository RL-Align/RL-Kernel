# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import argparse
from typing import Any

import torch

from rl_engine.validation.operators.rope_inputs import qwen_image_grid_prefix

DEFAULT_HIDDEN = 4096
DEFAULT_N_HEADS = 32
DEFAULT_N_KV_HEADS = 8
DEFAULT_HEAD_DIM = 128
DEFAULT_INTERMEDIATE = 12288
DEFAULT_VOCAB = 151936
DEFAULT_ROPE_THETA = 1.0e6
DEFAULT_RMS_EPS = 1.0e-6
DEFAULT_ATTN_OUT_DIM = 3072  # Qwen-Image MMDiT inner dim (24 heads x 128)
DEFAULT_TXT_IN_HIDDEN = 3584  # Qwen-Image text-patch hidden (contract-frozen)
DEFAULT_TXT_IN_OUT = 3072  # Qwen-Image text-patch out (contract-frozen)


def make_operator_inputs(
    op_name: str,
    args: argparse.Namespace,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    builders = {
        "latent_normalize": _make_latent_normalize_inputs,
        "latent_denormalize": _make_latent_normalize_inputs,
        "adaln_modulation": _make_adaln_modulation_inputs,
        "qwenimage_adaln_mod_projection": _make_qwenimage_projection_inputs,
        "qwenimage_final_adaln_out": _make_qwenimage_final_inputs,
        "timestep_embed_mlp": _make_timestep_embed_mlp_inputs,
        "rms_norm": _make_rms_norm_inputs,
        "qk_norm": _make_qk_norm_inputs,
        "pack": _make_pack_inputs,
        "matmul": _make_matmul_inputs,
        "det_gemm": _make_det_gemm_inputs,
        "mlp_down_gemm": _make_mlp_down_gemm_inputs,
        "attention": _make_attention_inputs,
        "joint_attn_softmax": _make_joint_attn_softmax_inputs,
        "prefix_shared_attention": _make_prefix_shared_attention_inputs,
        "cp_attention": _make_cp_attention_inputs,
        "logp": _make_logp_inputs,
        "linear_logp": _make_linear_logp_inputs,
        "batch_invariant_logp": _make_batch_invariant_logp_inputs,
        "rope": _make_rope_inputs,
        "multi_axis_rope": _make_multi_axis_rope_inputs,
        "silu": _make_silu_inputs,
        "swiglu": _make_swiglu_inputs,
        "embedding": _make_embedding_inputs,
        "lm_head": _make_lm_head_inputs,
        "mlp_up_gemm_gelu": _make_mlp_up_gemm_gelu_inputs,
        "attn_out_bias_gemm": _make_attn_out_bias_gemm_inputs,
        "txt_in_rmsnorm_linear": _make_txt_in_rmsnorm_linear_inputs,
        "kv_cache_attention": _make_kv_cache_attention_inputs,
    }
    try:
        return builders[op_name](args, dtype, device)
    except KeyError as exc:
        raise ValueError(f"unsupported operator inputs: {op_name}") from exc


def operator_shape_name(op_name: str, args: argparse.Namespace) -> str:
    batch, seq = _batch_seq(args)
    vocab = _arg_int(args, "vocab", DEFAULT_VOCAB)
    names = {
        "latent_normalize": f"{batch}x16x1x{seq}",
        "latent_denormalize": f"{batch}x16x1x{seq}",
        "adaln_modulation": f"{batch}x{seq}x{_normalized_dim(args)}",
        "qwenimage_adaln_mod_projection": f"{batch}x3072x18432",
        "qwenimage_final_adaln_out": f"{batch}x{seq}x3072",
        "timestep_embed_mlp": f"{batch * seq}x256x3072",
        "rms_norm": f"{batch}x{seq}x{_normalized_dim(args)}",
        "qk_norm": f"{batch}x{seq}x{_arg_int(args, 'n_heads', DEFAULT_N_HEADS)}x"
        f"{_arg_int(args, 'head_dim', DEFAULT_HEAD_DIM)}",
        "pack": f"{batch}x{seq}x{_normalized_dim(args)}",
        "matmul": f"{batch}x{seq}x{_matmul_k(args)}x{_matmul_n(args)}",
        "mlp_up_gemm_gelu": f"{batch}x{seq}x{_matmul_k(args)}x{_matmul_n(args)}",
        "det_gemm": f"{batch}x{seq}x{_matmul_k(args)}x{_matmul_n(args)}",
        "mlp_down_gemm": f"{batch}x{seq}x{_matmul_k(args)}x{_matmul_n(args)}",
        "attention": f"{batch}x{DEFAULT_N_HEADS}x{seq}x{DEFAULT_HEAD_DIM}",
        "joint_attn_softmax": f"{batch}x{seq}",
        "prefix_shared_attention": f"{batch}x{_arg_int(args, 'n_heads', DEFAULT_N_HEADS)}"
        f"x{seq}x{DEFAULT_HEAD_DIM}",
        "cp_attention": f"{batch}x{DEFAULT_N_HEADS}x{seq}x{DEFAULT_HEAD_DIM}xcp2",
        "logp": f"{batch}x{seq}x{vocab}",
        "linear_logp": f"{batch}x{seq}x{_normalized_dim(args)}x{vocab}",
        "batch_invariant_logp": f"{batch}x{seq}x{vocab}",
        "rope": f"{batch}x{DEFAULT_N_HEADS}x{seq}x{DEFAULT_HEAD_DIM}",
        "multi_axis_rope": f"{batch}x{seq}x{_arg_int(args, 'n_heads', 24)}x128",
        "silu": f"{batch}x{seq}x{DEFAULT_INTERMEDIATE}",
        "swiglu": f"{batch}x{seq}x{DEFAULT_INTERMEDIATE}",
        "embedding": f"{batch}x{seq}x{vocab}x{_normalized_dim(args)}",
        "lm_head": f"{batch}x{seq}x{_normalized_dim(args)}x{vocab}",
        "attn_out_bias_gemm": f"{batch}x{seq}x{_attn_out_dim(args)}",
        "txt_in_rmsnorm_linear": f"{batch}x{seq}x{DEFAULT_TXT_IN_HIDDEN}x{DEFAULT_TXT_IN_OUT}",
        "kv_cache_attention": f"{batch}x{DEFAULT_N_HEADS}x1x{seq + 1}x{DEFAULT_HEAD_DIM}",
    }
    try:
        return names[op_name]
    except KeyError as exc:
        raise ValueError(f"unsupported operator shape: {op_name}") from exc


def _make_adaln_modulation_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    hidden = _normalized_dim(args)
    return {
        "x": _floating_tensor((batch, seq, hidden), args, dtype, device, offset=0),
        "modulation": _floating_tensor((batch, 3 * hidden), args, dtype, device, offset=1),
        "eps": _arg_float(args, "eps", DEFAULT_RMS_EPS),
    }


def _make_latent_normalize_inputs(args, dtype, device):
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("latent_normalize/latent_denormalize support only float32 and bfloat16")
    batch, seq = _batch_seq(args)
    return {
        "x": _floating_tensor((batch, 16, 1, seq), args, dtype, device, offset=0),
        "mean": _floating_tensor((16,), args, torch.float32, device, offset=1),
        "std_inv": (_floating_tensor((16,), args, torch.float32, device, offset=2).abs() + 0.5),
    }


def _make_rms_norm_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    normalized_dim = _normalized_dim(args)
    return {
        "x": _floating_tensor((batch, seq, normalized_dim), args, dtype, device, offset=0),
        "weight": _floating_tensor((normalized_dim,), args, dtype, device, offset=1),
        "eps": _arg_float(args, "eps", DEFAULT_RMS_EPS),
    }


def _make_qk_norm_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    """Per-head RMSNorm: last dim is head_dim, not the full hidden width."""
    batch, seq = _batch_seq(args)
    n_heads = _arg_int(args, "n_heads", DEFAULT_N_HEADS)
    head_dim = _arg_int(args, "head_dim", DEFAULT_HEAD_DIM)
    return {
        "x": _floating_tensor((batch, seq * n_heads, head_dim), args, dtype, device, offset=0),
        "weight": _floating_tensor((head_dim,), args, dtype, device, offset=1),
        "eps": _arg_float(args, "eps", DEFAULT_RMS_EPS),
    }


def _make_joint_attn_softmax_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, key_length = _batch_seq(args)
    return {
        "scores": _floating_tensor((batch, key_length), args, dtype, device, offset=0),
    }


def _make_pack_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    hidden = _normalized_dim(args)
    x = _floating_tensor((batch, seq, hidden), args, dtype, device, offset=0)
    mode = _arg_str(args, "input_mode", "random")
    if mode == "constant":
        mask = torch.zeros(batch, seq, device=device, dtype=torch.bool)
        mask[:, : max(1, seq // 2)] = True
    else:
        generator = _generator(args, device, offset=17)
        mask = torch.randint(0, 2, (batch, seq), generator=generator, device=device) > 0
        mask[:, 0] = True
    return {"x": x, "mask": mask}


def _make_matmul_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    k_dim = _matmul_k(args)
    n_dim = _matmul_n(args)
    return {
        "a": _floating_tensor((batch, seq, k_dim), args, dtype, device, offset=0),
        "b": _floating_tensor((k_dim, n_dim), args, dtype, device, offset=1),
    }


def _make_det_gemm_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    k_dim = _matmul_k(args)
    n_dim = _matmul_n(args)
    m_dim = batch * seq
    return {
        "a": _floating_tensor((m_dim, k_dim), args, dtype, device, offset=0),
        "b": _floating_tensor((k_dim, n_dim), args, dtype, device, offset=1),
    }


def _make_mlp_up_gemm_gelu_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    """Qwen-Image MLP up projection + tanh GELU: [M, K] x [N, K] + bias -> [M, N]."""

    batch, seq = _batch_seq(args)
    k_dim = _matmul_k(args)
    n_dim = _matmul_n(args)
    rows = batch * seq
    return {
        "x": _floating_tensor((rows, k_dim), args, dtype, device, offset=0),
        "weight": _floating_tensor((n_dim, k_dim), args, dtype, device, offset=1),
        "bias": _floating_tensor((n_dim,), args, dtype, device, offset=2),
    }


def _make_mlp_down_gemm_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    """Qwen-Image MLP down projection: [M, K] x [N, K] + bias -> [M, N]."""

    batch, seq = _batch_seq(args)
    k_dim = _matmul_k(args)
    n_dim = _matmul_n(args)
    rows = batch * seq
    return {
        "x": _floating_tensor((rows, k_dim), args, dtype, device, offset=0),
        "weight": _floating_tensor((n_dim, k_dim), args, dtype, device, offset=1),
        "bias": _floating_tensor((n_dim,), args, dtype, device, offset=2),
    }


def _make_attention_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    skv = _arg_int(args, "skv", seq)
    n_heads = _arg_int(args, "n_heads", DEFAULT_N_HEADS)
    n_kv_heads = _arg_int(args, "n_kv_heads", DEFAULT_N_KV_HEADS)
    causal = bool(_arg_int(args, "causal", 1))
    use_padding = bool(_arg_int(args, "use_padding", 0))
    scale_mode = _arg_str(args, "scale_mode", "default")

    inputs: dict[str, Any] = {
        "q": _floating_tensor((batch, n_heads, seq, DEFAULT_HEAD_DIM), args, dtype, device, 0),
        "k": _floating_tensor((batch, n_kv_heads, skv, DEFAULT_HEAD_DIM), args, dtype, device, 1),
        "v": _floating_tensor((batch, n_kv_heads, skv, DEFAULT_HEAD_DIM), args, dtype, device, 2),
        "causal": causal,
    }

    if scale_mode == "zero":
        inputs["scale"] = 0.0
    elif scale_mode == "custom":
        inputs["scale"] = 0.05
    # else: scale_mode == "default" -> no scale kwarg (uses 1/sqrt(D))

    if use_padding:
        generator = _generator(args, device, offset=42)
        key_padding_mask = torch.rand((batch, skv), generator=generator, device=device) > 0.3
        key_padding_mask[:, 0] = True
        inputs["key_padding_mask"] = key_padding_mask

    return inputs


def _make_prefix_shared_attention_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    """Prefix-shared layout: k/v are 3-D [B, Skv, D] shared by all G groups."""
    batch, seq = _batch_seq(args)
    skv = _arg_int(args, "skv", seq)
    n_groups = _arg_int(args, "n_heads", DEFAULT_N_HEADS)
    return {
        "q": _floating_tensor((batch, n_groups, seq, DEFAULT_HEAD_DIM), args, dtype, device, 0),
        "k": _floating_tensor((batch, skv, DEFAULT_HEAD_DIM), args, dtype, device, 1),
        "v": _floating_tensor((batch, skv, DEFAULT_HEAD_DIM), args, dtype, device, 2),
    }


def _make_cp_attention_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    return {
        "q": _floating_tensor(
            (batch, DEFAULT_N_HEADS, seq, DEFAULT_HEAD_DIM), args, dtype, device, 0
        ),
        "k": _floating_tensor(
            (batch, DEFAULT_N_KV_HEADS, seq, DEFAULT_HEAD_DIM), args, dtype, device, 1
        ),
        "v": _floating_tensor(
            (batch, DEFAULT_N_KV_HEADS, seq, DEFAULT_HEAD_DIM), args, dtype, device, 2
        ),
        "causal": True,
        "cp_world_size": 2,
        "kv_chunk_size": max(1, seq // 2),
    }


def _make_logp_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    vocab = _arg_int(args, "vocab", DEFAULT_VOCAB)
    return {
        "logits": _floating_tensor((batch, seq, vocab), args, dtype, device, offset=0),
        "token_ids": _token_ids((batch, seq), vocab, args, device),
    }


def _make_linear_logp_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    hidden_dim = _normalized_dim(args)
    vocab = _arg_int(args, "vocab", DEFAULT_VOCAB)
    return {
        "hidden": _floating_tensor((batch, seq, hidden_dim), args, dtype, device, offset=0),
        "lm_head_weight": _floating_tensor((vocab, hidden_dim), args, dtype, device, offset=1),
        "target_ids": _token_ids((batch, seq), vocab, args, device),
        "bias": None,
    }


def _make_batch_invariant_logp_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    vocab = _arg_int(args, "vocab", DEFAULT_VOCAB)
    return {
        "logits": _floating_tensor((batch, seq, vocab), args, dtype, device, offset=0),
        "target_ids": _token_ids((batch, seq), vocab, args, device),
    }


def _make_multi_axis_rope_inputs(args, dtype, device):
    from rl_engine.ops.rope.multi_axis_rope import build_multi_axis_cos_sin

    batch, seq = _batch_seq(args)
    if _arg_int(args, "head_dim", 128) != 128:
        raise ValueError("multi_axis_rope requires head_dim=128")
    heads = _arg_int(args, "n_heads", 24)
    positions = qwen_image_grid_prefix(seq)
    cos, sin = build_multi_axis_cos_sin(positions, device=device)
    return {
        "x": _floating_tensor((batch, seq, heads, 128), args, dtype, device, offset=0),
        "cos": cos,
        "sin": sin,
    }


def _make_rope_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    return {
        "x": _floating_tensor(
            (batch, DEFAULT_N_HEADS, seq, DEFAULT_HEAD_DIM), args, dtype, device, 0
        ),
        "positions": torch.arange(seq, device=device, dtype=torch.long),
        "theta": _arg_float(args, "theta", DEFAULT_ROPE_THETA),
    }


def _make_silu_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    return {
        "x": _floating_tensor((batch, seq, DEFAULT_INTERMEDIATE), args, dtype, device, 0),
    }


def _make_swiglu_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    return {
        "gate": _floating_tensor((batch, seq, DEFAULT_INTERMEDIATE), args, dtype, device, 0),
        "up": _floating_tensor((batch, seq, DEFAULT_INTERMEDIATE), args, dtype, device, 1),
    }


def _make_embedding_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    vocab = _arg_int(args, "vocab", DEFAULT_VOCAB)
    hidden_dim = _normalized_dim(args)
    return {
        "token_ids": _token_ids((batch, seq), vocab, args, device),
        "weight": _floating_tensor((vocab, hidden_dim), args, dtype, device, 0),
    }


def _make_lm_head_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    vocab = _arg_int(args, "vocab", DEFAULT_VOCAB)
    hidden_dim = _normalized_dim(args)
    return {
        "hidden": _floating_tensor((batch, seq, hidden_dim), args, dtype, device, 0),
        "weight": _floating_tensor((vocab, hidden_dim), args, dtype, device, 1),
        "bias": None,
    }


def _make_attn_out_bias_gemm_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    """Qwen-Image attention output projection: [S, 3072] bias GEMM with bias."""
    batch, seq = _batch_seq(args)
    dim = _attn_out_dim(args)
    return {
        "x": _floating_tensor((batch, seq, dim), args, dtype, device, offset=0),
        "weight": _floating_tensor((dim, dim), args, dtype, device, offset=1),
        "bias": _floating_tensor((dim,), args, dtype, device, offset=2),
    }


def _attn_out_dim(args: argparse.Namespace) -> int:
    return _arg_int(args, "normalized_dim", DEFAULT_ATTN_OUT_DIM)


def _make_kv_cache_attention_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    batch, seq = _batch_seq(args)
    return {
        "q": _floating_tensor(
            (batch, DEFAULT_N_HEADS, 1, DEFAULT_HEAD_DIM), args, dtype, device, 0
        ),
        "k_cache": _floating_tensor(
            (batch, DEFAULT_N_KV_HEADS, seq, DEFAULT_HEAD_DIM), args, dtype, device, 1
        ),
        "v_cache": _floating_tensor(
            (batch, DEFAULT_N_KV_HEADS, seq, DEFAULT_HEAD_DIM), args, dtype, device, 2
        ),
        "k_new": _floating_tensor(
            (batch, DEFAULT_N_KV_HEADS, 1, DEFAULT_HEAD_DIM), args, dtype, device, 3
        ),
        "v_new": _floating_tensor(
            (batch, DEFAULT_N_KV_HEADS, 1, DEFAULT_HEAD_DIM), args, dtype, device, 4
        ),
        "causal": True,
    }


def _floating_tensor(
    shape: tuple[int, ...],
    args: argparse.Namespace,
    dtype: torch.dtype,
    device: torch.device,
    offset: int,
) -> torch.Tensor:
    # Example: torch.randn((B, S, V), device="cuda", dtype=torch.bfloat16)
    mode = _arg_str(args, "input_mode", "random")
    if mode == "constant":
        value = _arg_float(args, "constant_value", 0.25) + float(offset) * 0.01
        return torch.full(shape, value, device=device, dtype=dtype)
    if mode != "random":
        raise ValueError(f"unsupported input_mode: {mode}")
    generator = _generator(args, device, offset)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def _token_ids(
    shape: tuple[int, ...],
    vocab: int,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    mode = _arg_str(args, "input_mode", "random")
    if mode == "constant":
        value = _arg_int(args, "token_value", 0) % vocab
        return torch.full(shape, value, device=device, dtype=torch.long)
    generator = _generator(args, device, offset=13)
    return torch.randint(0, vocab, shape, generator=generator, device=device, dtype=torch.long)


def _generator(args: argparse.Namespace, device: torch.device, offset: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(_arg_int(args, "seed", 123) + offset)
    return generator


def _batch_seq(args: argparse.Namespace) -> tuple[int, int]:
    return _arg_int(args, "batch", 2), _arg_int(args, "seq", 16)


def _normalized_dim(args: argparse.Namespace) -> int:
    return _arg_int(args, "normalized_dim", DEFAULT_HIDDEN)


def _matmul_k(args: argparse.Namespace) -> int:
    return _arg_int(args, "k_dim", DEFAULT_HIDDEN)


def _matmul_n(args: argparse.Namespace) -> int:
    return _arg_int(args, "n_dim", DEFAULT_HIDDEN)


def _arg_float(args: argparse.Namespace, name: str, default: float) -> float:
    return float(getattr(args, name, default))


def _arg_int(args: argparse.Namespace, name: str, default: int) -> int:
    return int(getattr(args, name, default))


def _arg_str(args: argparse.Namespace, name: str, default: str) -> str:
    return str(getattr(args, name, default))


def _qwenimage_inputs(args, dtype, device, multiplier):
    batch, _ = _batch_seq(args)
    return {
        "temb": _floating_tensor((batch, 3072), args, dtype, device, offset=0),
        "weight": _floating_tensor((multiplier * 3072, 3072), args, dtype, device, offset=1)
        / 3072**0.5,
        "bias": _floating_tensor((multiplier * 3072,), args, dtype, device, offset=2) * 0.01,
    }


def _make_qwenimage_projection_inputs(args, dtype, device):
    return _qwenimage_inputs(args, dtype, device, 6)


def _make_qwenimage_final_inputs(args, dtype, device):
    inputs = _qwenimage_inputs(args, dtype, device, 2)
    batch, seq = _batch_seq(args)
    inputs["x"] = _floating_tensor((batch, seq, 3072), args, dtype, device, offset=3)
    return inputs


def _make_txt_in_rmsnorm_linear_inputs(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> dict[str, Any]:
    """Qwen-Image text-patch RMSNorm(3584)->Linear(3584->3072)+bias.

    Hidden/out dims are contract-frozen; only the leading batch/seq shape
    varies. Keys match the op signature (x, norm_weight, weight, bias).
    """
    batch, seq = _batch_seq(args)
    return {
        "x": _floating_tensor((batch, seq, DEFAULT_TXT_IN_HIDDEN), args, dtype, device, offset=0),
        "norm_weight": _floating_tensor((DEFAULT_TXT_IN_HIDDEN,), args, dtype, device, offset=1),
        "weight": _floating_tensor(
            (DEFAULT_TXT_IN_OUT, DEFAULT_TXT_IN_HIDDEN), args, dtype, device, offset=2
        ),
        "bias": _floating_tensor((DEFAULT_TXT_IN_OUT,), args, dtype, device, offset=3),
    }


def _make_timestep_embed_mlp_inputs(args, dtype, device):
    """Production Qwen-Image dimensions; FP32 module-boundary timesteps."""
    batch, seq = _batch_seq(args)
    return {
        "timestep": _floating_tensor((batch * seq,), args, torch.float32, device, 0),
        "weight1": _floating_tensor((3072, 256), args, dtype, device, 1) / 16,
        "bias1": _floating_tensor((3072,), args, dtype, device, 2) / 16,
        "weight2": _floating_tensor((3072, 3072), args, dtype, device, 3) / (3072**0.5),
        "bias2": _floating_tensor((3072,), args, dtype, device, 4) / (3072**0.5),
    }

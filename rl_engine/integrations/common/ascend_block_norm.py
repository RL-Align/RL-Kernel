# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend Qwen3 decoder norms and BF16 residuals for TP=PP=CP=1."""

from __future__ import annotations

from functools import cache, wraps
from types import MethodType

import torch


@cache
def _op():
    from rl_engine.backends.ascend.norm.rmsnorm import RMSNormAscendOp

    return RMSNormAscendOp()


def _add(x, residual):
    if (
        x.shape != residual.shape
        or x.device != residual.device
        or x.dtype != torch.bfloat16
        or residual.dtype != x.dtype
    ):
        raise RuntimeError("Ascend residual requires matching BF16 tensors")
    # One BF16 rounding before RMSNorm. Never mutate the incoming skip tensor.
    return x + residual


def rms(x, weight, eps):
    if (
        x.ndim < 2
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or weight.device != x.device
        or weight.shape != (x.shape[-1],)
    ):
        raise RuntimeError("Ascend block RMSNorm requires matching BF16 input and weight")
    if not x.numel():
        return x.clone()
    return _op()(x, weight, eps=eps)


# Opaque rollout nodes keep pybind out of Dynamo. Megatron uses rms() directly.
@torch.library.custom_op("rl_kernel::ascend_block_rms", mutates_args=())
def _plain(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return rms(x, weight, eps).contiguous()


@_plain.register_fake
def _fake_plain(x, weight, eps):
    return x.new_empty(x.shape)


@torch.library.custom_op("rl_kernel::ascend_block_add_rms", mutates_args=())
def _with_skip(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    updated = _add(x, residual).contiguous()
    return rms(updated, weight, eps).contiguous(), updated


@_with_skip.register_fake
def _fake_with_skip(x, residual, weight, eps):
    return x.new_empty(x.shape), x.new_empty(x.shape)


def _bind_norm(module, *, rollout, default_eps=None):
    if (
        getattr(module, "weight", None) is None
        or getattr(module, "bias", None) is not None
        or getattr(module, "zero_centered_gamma", False)
        or getattr(module, "variance_size_override", None) is not None
        or getattr(module, "return_layernorm_output", False)
    ):
        raise RuntimeError("Ascend block requires a standalone bias-free RMSNorm")
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", default_eps))
    if eps is None or eps <= 0:
        raise RuntimeError("invalid RMSNorm epsilon")
    eps = float(eps)

    def forward(instance, x, residual=None):
        if rollout and torch.compiler.is_compiling():
            if residual is None:
                return torch.ops.rl_kernel.ascend_block_rms(x, instance.weight, eps)
            return torch.ops.rl_kernel.ascend_block_add_rms(x, residual, instance.weight, eps)
        if residual is None:
            return rms(x, instance.weight, eps)
        if not rollout:
            raise RuntimeError("Megatron residual must be applied at the BDA boundary")
        updated = _add(x, residual)
        return rms(updated, instance.weight, eps), updated

    module.forward = MethodType(forward, module)


def bind_rollout(model):
    if getattr(model, "start_layer", 0) != 0 or getattr(
        model, "end_layer", len(model.layers)
    ) != len(model.layers):
        raise RuntimeError("Ascend block norms require PP=1")
    _op()
    for layer in model.layers:
        _bind_norm(layer.input_layernorm, rollout=True)
        _bind_norm(layer.post_attention_layernorm, rollout=True)
    # Qwen3Model inherits Qwen2Model.forward: the last MLP skip lives here.
    _bind_norm(model.norm, rollout=True)


def _residual_factory(training, fused):
    def add_with_bias(x_with_bias, residual, prob):
        x, bias = x_with_bias
        if bias is not None or prob != 0:
            raise RuntimeError("Ascend Qwen3 requires bias-free, dropout-free residuals")
        return _add(x, residual)

    return add_with_bias


def _train_input(norm, linear, eps):
    # TE LayerNormLinear is already decomposed by the strict projection adapter.
    if getattr(linear, "layer_norm_weight", None) is not None:
        if getattr(norm, "weight", None) is not None:
            raise RuntimeError("ambiguous standalone and fused RMSNorm weights")
        linear._rlk_ascend_block_rms = True
    else:
        _bind_norm(norm, rollout=False, default_eps=eps)


def bind_training(block):
    cfg = block.config
    if not getattr(cfg, "qk_layernorm", False):
        return
    if (
        cfg.normalization != "RMSNorm"
        or getattr(cfg, "fp32_residual_connection", False)
        or getattr(cfg, "apply_residual_connection_post_layernorm", False)
        or getattr(cfg, "layernorm_zero_centered_gamma", False)
        or getattr(cfg, "hidden_dropout", 0)
        or getattr(cfg, "num_moe_experts", None)
        or any(
            getattr(cfg, k, 1) != 1
            for k in (
                "tensor_model_parallel_size",
                "context_parallel_size",
                "pipeline_model_parallel_size",
            )
        )
    ):
        raise RuntimeError(
            "Ascend Qwen3 block requires BF16 residuals, zero dropout and TP=CP=PP=1"
        )
    _op()
    eps = cfg.layernorm_epsilon
    for layer in block.layers:
        if not callable(layer.self_attn_bda) or not callable(layer.mlp_bda):
            raise RuntimeError("unsupported Megatron bias-dropout-add interface")
        if getattr(layer, "hidden_dropout", 0):
            raise RuntimeError("Ascend Qwen3 requires zero hidden dropout")
        _train_input(layer.input_layernorm, layer.self_attention.linear_qkv, eps)
        _train_input(layer.pre_mlp_layernorm, layer.mlp.linear_fc1, eps)
        layer.self_attn_bda = _residual_factory
        layer.mlp_bda = _residual_factory
    _bind_norm(block.final_layernorm, rollout=False, default_eps=eps)


def install(cls, bind):
    """Bind only after child modules exist. Do not change the global RMSNorm class."""
    owned = "__init__" in vars(cls)
    prev_init = vars(cls).get("__init__")
    if getattr(prev_init, "_rlk_block_norm", False):
        raise RuntimeError("Ascend block norm already installed")
    original = cls.__init__

    @wraps(original)
    def init(instance, *args, **kwargs):
        original(instance, *args, **kwargs)
        bind(instance)

    init._rlk_block_norm = True

    def restore():
        if vars(cls).get("__init__") is init:
            if owned:
                cls.__init__ = prev_init
            else:
                delattr(cls, "__init__")

    try:
        cls.__init__ = init
    except BaseException as exc:
        try:
            restore()
        except BaseException as cleanup_exc:
            try:
                existing = getattr(exc, "_rlk_cleanup_errors", ())
                exc._rlk_cleanup_errors = (*existing, cleanup_exc)
            except BaseException:
                pass
            try:
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    try:
                        detail = f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                    except BaseException as fmt_exc:
                        detail = (
                            f"{type(cleanup_exc).__name__}: "
                            f"<__str__ failed with {type(fmt_exc).__name__}>"
                        )
                    add_note(f"Ascend block norm install rollback failed: {detail}")
            except BaseException:
                pass
        raise

    return restore

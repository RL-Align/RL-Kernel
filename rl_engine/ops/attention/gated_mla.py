# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public CUDA SM90 entry points for the Kimi-K3.1 gated MLA projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from rl_engine.contracts.operators.gated_mla import GatedMLAProjectionContract, GatedMLAQKV
from rl_engine.ops.autograd.canonical_backward import (
    CanonicalBackwardSession,
    CanonicalRowOrder,
    active_session,
)

if TYPE_CHECKING:
    from rl_engine.backends.cuda.attention.gated_mla import ParameterReduction

_DEFAULT_CONTRACT = GatedMLAProjectionContract.kimi_k31()


class _CanonicalQKVOutputs(torch.autograd.Function):
    """Materialize zero cotangents for unused outputs in a registered chunk."""

    @staticmethod
    def forward(ctx, q_lora, q_absorbed, kv_compressed):
        return q_lora, q_absorbed, kv_compressed

    @staticmethod
    def backward(ctx, dq_lora, dq_absorbed, dkv_compressed):
        return dq_lora, dq_absorbed, dkv_compressed


def gated_mla_provenance(
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
) -> dict[str, str | bool]:
    """Return the fixed execution profile of both public operators."""
    return {
        "operator": "gated_mla_projection_rope",
        "backend": "cuda_sm90",
        "linear": "triton_sm90_fixed_tile",
        "head_matmul": "triton_sm90_fixed_tile",
        "rmsnorm": "cuda_rmsnorm",
        "cast_profile": contract.cast_profile,
        "precision_profile": "ws1-c1-v2",
        "query_vjp": "pre_round_fp32_v1",
        "latent_out_cast": "bf16_rne_before_w_vc",
        "gate": "post_w_vc_bf16_sigmoid_bf16_product",
        "mla_use_nope": contract.mla_use_nope,
        "split_k": False,
    }


def _require_hopper(x: Tensor) -> None:
    if (
        torch.version.hip is not None
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        raise RuntimeError("strict gated MLA requires an NVIDIA Hopper SM90 CUDA tensor")


def _validate_keys(x: Tensor, keys: Tensor | None) -> Tensor | None:
    if keys is None:
        if active_session() is not None:
            raise ValueError("logical_keys are required in an active CanonicalBackwardSession")
        return None
    if keys.ndim != 2 or keys.shape[0] != x.shape[0] or keys.shape[1] not in (2, 3):
        raise ValueError("logical_keys must have shape [T, 2] or [T, 3]")
    if keys.dtype not in (torch.int32, torch.int64):
        raise ValueError("logical_keys must be int32 or int64")
    return keys.to(x.device)


def _register_chunk(
    session: CanonicalBackwardSession,
    parameter_ids: tuple[str, ...],
    keys: Tensor,
    *,
    check: bool,
) -> dict[str, int]:
    """Check before mutating the session. Fixed-size reductions also check on device."""
    if session.backward_started:
        raise RuntimeError("cannot register canonical rows after backward started")
    if not parameter_ids:
        return {}
    # Each projection shares a single owned key tensor across all its parameters.
    keys = keys.detach().clone()
    histories: dict[tuple[int, ...], list[Tensor]] = {}
    for name in parameter_ids:
        previous = session.uses.get(name)
        if not previous:
            continue
        first = previous[0].keys
        if first.shape[1] != keys.shape[1] or first.device != keys.device:
            raise ValueError("logical key width and device must match across chunks")
        if check:
            # register() detaches each view. Group identical histories by storage.
            histories[tuple(u.keys.data_ptr() for u in previous)] = [u.keys for u in previous]
    if check:
        _, within = CanonicalRowOrder.fixed_order(keys)
        status = within.int()
        for history in histories.values():
            _, repeated = CanonicalRowOrder.fixed_order(torch.cat([*history, keys]))
            status |= repeated.int() * 2
        flags = int(status)
        if flags & 1:
            raise ValueError("duplicate active logical keys within chunk")
        if flags & 2:
            raise ValueError("duplicate active logical keys across chunks")
    return {name: session.register(name, keys) for name in parameter_ids}


def _reductions(
    weights: dict[str, Tensor], keys: Tensor | None, *, check_logical_keys: bool
) -> dict[str, ParameterReduction]:
    from rl_engine.backends.cuda.attention.gated_mla import ParameterReduction

    if type(check_logical_keys) is not bool:
        raise TypeError("check_logical_keys must be a bool")
    session = active_session()
    if session is None and keys is not None:
        session = CanonicalBackwardSession()
    ids = {name: f"gated_mla.{name}:{id(weight)}" for name, weight in weights.items()}
    slots: dict[str, int] = {}
    if session is not None and torch.is_grad_enabled():
        assert keys is not None
        trainable_ids = tuple(ids[name] for name, weight in weights.items() if weight.requires_grad)
        slots = _register_chunk(session, trainable_ids, keys, check=check_logical_keys)
    return {
        name: ParameterReduction(session, parameter_id, slots.get(parameter_id))
        for name, parameter_id in ids.items()
    }


def gated_mla_qkv_proj(
    x: Tensor,
    q_a_proj: Tensor,
    q_a_layernorm: Tensor,
    q_b_proj: Tensor,
    kv_a_proj_with_mqa: Tensor,
    kv_a_layernorm: Tensor,
    kv_b_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
    position_ids: Tensor | None = None,
    logical_keys: Tensor | None = None,
    check_logical_keys: bool = True,
) -> GatedMLAQKV:
    """Return normalized Q, absorbed Q, and compressed KV in checkpoint layout.

    The extra Q and K channels are position-independent. Optional position IDs
    are accepted at the attention boundary and do not affect the projection.
    """
    weights = {
        "q_a_proj": q_a_proj,
        "q_a_layernorm": q_a_layernorm,
        "q_b_proj": q_b_proj,
        "kv_a_proj_with_mqa": kv_a_proj_with_mqa,
        "kv_a_layernorm": kv_a_layernorm,
        "kv_b_proj": kv_b_proj,
    }
    keys = _validate_keys(x, logical_keys)
    contract.validate_inputs(x, weights, position_ids=position_ids)
    _require_hopper(x)
    from rl_engine.backends.cuda.attention import gated_mla as cuda

    cuda.require_backend()
    # The kc and vc reductions occupy disjoint coordinates of the same parameter.
    weights["w_kc"] = weights.pop("kv_b_proj")
    reductions = _reductions(weights, keys, check_logical_keys=check_logical_keys)

    # The query VJPs use FP32 cotangents and saved rows before BF16 rounding.
    # RMSNorm and the head projection still consume the rounded forward values.
    grad_enabled = torch.is_grad_enabled()
    train_qb = grad_enabled and q_b_proj.requires_grad
    fp32_q_a = train_qb or (
        grad_enabled and (x.requires_grad or q_a_proj.requires_grad or q_a_layernorm.requires_grad)
    )
    fp32_q_full = fp32_q_a or (grad_enabled and kv_b_proj.requires_grad)
    q_a = cuda.linear(x, q_a_proj, reductions["q_a_proj"], fp32_output=fp32_q_a)
    q_lora, qb_weight_rows = cuda.rmsnorm(
        q_a,
        q_a_layernorm,
        contract.rms_norm_eps,
        reductions["q_a_layernorm"],
        return_fp32_rows=train_qb,
    )
    q_full = cuda.linear(
        q_lora,
        q_b_proj,
        reductions["q_b_proj"],
        fp32_output=fp32_q_full,
        weight_rows=qb_weight_rows,
    ).reshape(x.shape[0], contract.num_attention_heads, contract.q_head_dim)
    q_nope, q_extra = q_full.split((contract.qk_nope_head_dim, contract.qk_rope_head_dim), dim=-1)
    kv_a = cuda.linear(x, kv_a_proj_with_mqa, reductions["kv_a_proj_with_mqa"])
    kv_latent, k_extra = kv_a.split((contract.kv_lora_rank, contract.qk_rope_head_dim), dim=-1)
    kv_norm, _ = cuda.rmsnorm(
        kv_latent, kv_a_layernorm, contract.rms_norm_eps, reductions["kv_a_layernorm"]
    )
    w_kc = kv_b_proj.reshape(
        contract.num_attention_heads,
        contract.qk_nope_head_dim + contract.v_head_dim,
        contract.kv_lora_rank,
    )[:, : contract.qk_nope_head_dim]
    q_latent = cuda.head_linear(q_nope, w_kc.transpose(1, 2), reductions["w_kc"])
    q_absorbed = torch.cat((q_latent, q_extra.to(torch.bfloat16)), dim=-1)
    kv_compressed = torch.cat((kv_norm, k_extra), dim=-1)
    q_lora = q_lora.to(torch.bfloat16)
    if keys is not None and torch.is_grad_enabled():
        return GatedMLAQKV(*_CanonicalQKVOutputs.apply(q_lora, q_absorbed, kv_compressed))
    return GatedMLAQKV(q_lora, q_absorbed, kv_compressed)


def gated_mla_output_gate_proj(
    x: Tensor,
    latent_out: Tensor,
    kv_b_proj: Tensor,
    g_proj: Tensor,
    o_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
    logical_keys: Tensor | None = None,
    check_logical_keys: bool = True,
) -> Tensor:
    """Round BF16 or FP32 attention output to BF16 before the value projection."""
    weights = {"kv_b_proj": kv_b_proj, "g_proj": g_proj, "o_proj": o_proj}
    keys = _validate_keys(x, logical_keys)
    contract.validate_inputs(x, weights, latent_out=latent_out)
    _require_hopper(x)
    from rl_engine.backends.cuda.attention import gated_mla as cuda

    cuda.require_backend()
    weights["w_vc"] = weights.pop("kv_b_proj")
    reductions = _reductions(weights, keys, check_logical_keys=check_logical_keys)
    w_vc = kv_b_proj.reshape(
        contract.num_attention_heads,
        contract.qk_nope_head_dim + contract.v_head_dim,
        contract.kv_lora_rank,
    )[:, contract.qk_nope_head_dim :]
    # Item 17 retains its FP32 output for item 18. Round here so both the
    # forward dot and the saved input for dW_vc see the same BF16 values.
    latent_bf16 = latent_out.to(torch.bfloat16)
    values = cuda.head_linear(latent_bf16, w_vc, reductions["w_vc"]).flatten(1)
    logits = cuda.linear(x, g_proj, reductions["g_proj"])
    return cuda.linear(cuda.output_gate(values, logits), o_proj, reductions["o_proj"])


__all__ = [
    "GatedMLAQKV",
    "gated_mla_output_gate_proj",
    "gated_mla_provenance",
    "gated_mla_qkv_proj",
]

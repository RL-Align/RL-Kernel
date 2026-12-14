# SPDX-License-Identifier: Apache-2.0
"""Use the QW4-18 convolution and recurrent forward in one eager vLLM trajectory."""

from functools import partial

import torch
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.models.qwen4.spec import LAYER_TYPES


def _core(layer, native, run, contract, mixed_qkv, b, a, core_attn_out):
    metadata = get_forward_context().attn_metadata
    if metadata is None:
        # vLLM profiles before binding the cache. No request state exists yet.
        return native(mixed_qkv, b, a, core_attn_out)
    meta = metadata[layer.prefix]
    if meta.num_spec_decodes or meta.num_prefills + meta.num_decodes != 1:
        raise NotImplementedError("Qwen4 GDN requires one non-speculative request")
    conv, state = layer.kv_cache
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    if state.dtype != torch.float32:
        raise NotImplementedError("QW4-18 requires an FP32 recurrent bank")
    if meta.num_prefills:
        slot = meta.prefill_state_indices[:1].long()
    else:
        slot = meta.non_spec_state_indices_tensor[:1].long()
    # Gather only the live slot. A fresh request can inherit physical pages
    # with arbitrary contents, including after a prefix reset.
    history = conv.index_select(0, slot).float()
    bank = state.index_select(0, slot)
    if meta.num_prefills:
        clear = ~meta.prefill_has_initial_state[:1]
        history.masked_fill_(clear.view(-1, 1, 1), 0)
        bank.masked_fill_(clear.view(-1, 1, 1, 1), 0)

    n = meta.num_actual_tokens
    segments = [(n, slot)]
    if meta.checkpoint is not None:
        (offset,) = meta.checkpoint.offsets
        if offset:
            if not 0 < offset < n:
                raise NotImplementedError("expected an interior prefill checkpoint")
            segments.insert(0, (offset, meta.checkpoint.state_indices[:1].long()))

    local = slot.new_zeros(1)
    start = 0
    writes = []
    for end, target in segments:
        rows = slice(start, end)
        out, history, bank = run(
            mixed_qkv[rows],
            layer.conv1d.weight,
            history,
            a[rows],
            b[rows],
            layer.A_log.float(),
            layer.dt_bias.float(),
            bank,
            local,
            torch.tensor([0, end - start], dtype=torch.int32, device="cpu"),
            contract=contract,
        )
        core_attn_out[rows].copy_(out)
        writes.append((target, history.to(conv.dtype), bank))
        start = end

    # Defer writes until every segment has completed. The interior checkpoint
    # needs the raw convolution window and SSM state at the same token.
    for target, window, final in writes:
        conv.index_copy_(0, target, window)
        state.index_copy_(0, target, final)


def training_forward():
    """Resolve the optional operators before allocating the model."""
    try:
        from rl_engine.ops import linear_attn
        from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn_conv_training
    except ImportError as error:
        raise NotImplementedError("training GDN requires the QW4-18 CUDA operator") from error
    if not hasattr(linear_attn, "causal_conv1d_sequence"):
        raise NotImplementedError("training GDN requires QW4-14 causal convolution")
    return partial(qwen4_gdn_conv_training, gradient_policy=POLICY, checkpoint_interval=64)


def install_training_gdn(layers, run):
    for decoder, kind in zip(layers, LAYER_TYPES, strict=True):
        if kind != "linear_attention":
            continue
        layer = decoder.linear_attn
        if (
            layer.use_replayssm
            or layer.beta_scale != 1.0
            or layer.conv1d.bias is not None
            or layer.activation not in ("silu", "swish")
        ):
            raise NotImplementedError("expected Qwen4 SiLU convolution and standard GDN state")
        contract = GDNContract(
            layer.num_k_heads // layer.tp_size,
            layer.num_v_heads // layer.tp_size,
            layer.head_k_dim,
            layer.head_v_dim,
            scale=layer.head_k_dim**-0.5,
        )
        layer._forward_core = partial(_core, layer, layer._forward_core, run, contract)

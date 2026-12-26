# SPDX-License-Identifier: Apache-2.0
"""Use the QW4-18 convolution and recurrent forward on eager vLLM batches."""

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
    if meta.num_spec_decodes:
        raise NotImplementedError("Qwen4 GDN does not support speculative decode")
    conv, state = layer.kv_cache
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    if state.dtype != torch.float32:
        raise NotImplementedError("QW4-18 requires an FP32 recurrent bank")

    # In non-speculative vLLM batches, decode rows precede prefills. Ignore
    # trailing padding (including its NULL_BLOCK_ID) in the state table.
    decodes = meta.num_decodes
    count = decodes + meta.num_prefills
    if not count:
        return
    slots = meta.non_spec_state_indices_tensor[:count].long()
    history = conv.index_select(0, slots).float()
    bank = state.index_select(0, slots)
    if meta.num_prefills:
        clear = ~meta.prefill_has_initial_state[: meta.num_prefills]
        history[decodes:].masked_fill_(clear.view(-1, 1, 1), 0)
        bank[decodes:].masked_fill_(clear.view(-1, 1, 1, 1), 0)

    def forward(rows, window, initial, bounds):
        out, window, final = run(
            mixed_qkv[rows],
            layer.conv1d.weight,
            window,
            a[rows],
            b[rows],
            layer.A_log.float(),
            layer.dt_bias.float(),
            initial,
            torch.arange(len(initial), device=slots.device),
            bounds,
            contract=contract,
        )
        core_attn_out[rows].copy_(out)
        return window, final

    writes = []
    checkpoint = meta.checkpoint
    if checkpoint is None:
        n = meta.num_actual_tokens
        if not meta.num_prefills:
            bounds = torch.arange(count + 1, device="cpu", dtype=torch.int32)
        elif count == 1:
            bounds = torch.tensor([0, n], device="cpu", dtype=torch.int32)
        else:
            bounds = meta.non_spec_query_start_loc[: count + 1].cpu()
        window, final = forward(slice(0, n), history, bank, bounds)
        writes.append((slots, window, final))
    else:
        # Offsets are relative to each request. Keep both banks at the
        # interior prefix boundary before running that row's suffix.
        start = 0
        for i in range(count):
            length = meta.num_actual_tokens if count == 1 else checkpoint.query_lens[i]
            offset = checkpoint.offsets[i]
            window, initial = history[i : i + 1], bank[i : i + 1]
            if offset:
                if not 0 < offset < length:
                    raise NotImplementedError("expected an interior prefill checkpoint")
                window, initial = forward(
                    slice(start, start + offset),
                    window,
                    initial,
                    torch.tensor([0, offset], device="cpu", dtype=torch.int32),
                )
                writes.append((checkpoint.state_indices[i : i + 1].long(), window, initial))
            window, final = forward(
                slice(start + offset, start + length),
                window,
                initial,
                torch.tensor([0, length - offset], device="cpu", dtype=torch.int32),
            )
            writes.append((slots[i : i + 1], window, final))
            start += length

    # Do not publish a partial batch if a later segment fails.
    for target, window, final in writes:
        conv.index_copy_(0, target, window.to(conv.dtype))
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

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GDN rows of the Qwen3-Next ablation (A4 convolution + recurrence, A4b convolution).

Both rows keep the strict projections, gated norm (unless A8b/A11), output projection and
reduction; only the core inside ``shared_gdn_core`` changes.

- Rollout (vLLM): the layer's own vLLM core. ``SharedQwenGDN`` publishes its module and
  metadata with :func:`vllm_layer`; A4 calls ``QwenGatedDeltaNetAttention._forward_core``
  (``causal_conv1d_fn`` + the configured chunk prefill for prefill steps,
  ``causal_conv1d_update`` + the packed recurrent decode for decode steps), which reads and
  updates the vLLM cache in place. A4b runs only the convolution part of that core and
  then the strict recurrence.
- Replay / training (VIME): FLA 0.4.2 as VIME's ``Qwen3NextGatedDeltaNet``: ``causal_conv1d``
  (Triton) and, for A4, ``chunk_gated_delta_rule`` with in-kernel q/k L2 norm. Replay
  sequences start at position zero, so every active state slot must be zero.
"""

import contextlib
import inspect
import types

import torch
import torch.nn.functional as F

_LAYER = {"module": None, "metadata": None}


@contextlib.contextmanager
def vllm_layer(module, metadata):
    """Make the calling vLLM GDN layer and its metadata visible to ``rollout_gdn_core``."""
    if _LAYER["module"] is not None:
        raise RuntimeError("Nested vLLM GDN ablation layers")
    _LAYER.update(module=module, metadata=metadata)
    try:
        yield
    finally:
        _LAYER.update(module=None, metadata=None)


class _CoreView:
    """The vLLM layer with an FP32 ``A_log``, as upstream allocates it.

    ``SharedQwenGDN`` keeps the checkpoint's BF16 ``A_log``; the upstream layer widens it
    at allocation, so the values are the same. Methods are rebound to the view so that the
    core's own helper calls also see the FP32 parameter.
    """

    def __init__(self, module, **overrides):
        self.__dict__["_module"] = module
        self.__dict__["_overrides"] = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        attribute = inspect.getattr_static(type(self._module), name, None)
        if inspect.isfunction(attribute):
            return types.MethodType(attribute, self)
        return getattr(self._module, name)


def _rollout_conv(view, mixed_qkv, metadata):
    """The convolution part of vLLM's non-speculative ``_forward_core``, in place on the cache."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn,
        causal_conv1d_update,
    )

    conv_state = (
        view.kv_cache[0] if is_conv_state_dim_first() else view.kv_cache[0].transpose(-1, -2)
    )
    weights = view.conv1d.weight.view(view.conv1d.weight.size(0), view.conv1d.weight.size(2))
    if metadata.num_prefills > 0:
        return causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            weights,
            view.conv1d.bias,
            activation=view.activation,
            conv_states=conv_state,
            has_initial_state=metadata.has_initial_state,
            cache_indices=metadata.non_spec_state_indices_tensor,
            query_start_loc=metadata.non_spec_query_start_loc,
            metadata=metadata,
        ).transpose(0, 1)
    return causal_conv1d_update(
        mixed_qkv,
        conv_state,
        weights,
        view.conv1d.bias,
        view.activation,
        conv_state_indices=metadata.non_spec_state_indices_tensor[: metadata.num_actual_tokens],
        validate_data=True,
    )


def rollout_gdn_core(
    qkv,
    a,
    b,
    A_log,
    dt_bias,
    conv_weight,
    state,
    indices,
    cu_seqlens,
    *,
    num_k_heads,
    native_recurrence,
):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from rl_engine.integrations.engines.train.vllm.qwen3_next_gdn import packed_recurrent_sequence
    from rl_engine.integrations.engines.train.vllm.qwen3_next_provider import GDNState

    module, metadata = _LAYER["module"], _LAYER["metadata"]
    if module is None:
        raise RuntimeError("The vLLM GDN ablation runs only inside SharedQwenGDN")
    if metadata.spec_sequence_masks is not None or metadata.num_spec_decodes:
        raise ValueError("The GDN ablation does not cover speculative decoding")
    tokens = qkv.shape[0]
    if tokens != metadata.num_actual_tokens:
        raise ValueError("GDN ablation inputs must cover exactly the scheduled tokens")
    view = _CoreView(module, A_log=module.A_log.float())
    conv_cache = module.kv_cache[0]
    if not is_conv_state_dim_first():
        conv_cache = conv_cache.transpose(-1, -2)
    recurrent_cache = module.kv_cache[1]
    if native_recurrence:
        output = qkv.new_zeros((tokens, a.shape[1], 128))
        QwenGatedDeltaNetAttention._forward_core(
            view, qkv.contiguous(), b.contiguous(), a.contiguous(), output
        )
        return output, GDNState(conv_cache, recurrent_cache)
    convolved = _rollout_conv(view, qkv.contiguous(), metadata)
    # The strict recurrence over the clone (reset slots zeroed) the caller passed in.
    recurrent, recurrent_state = packed_recurrent_sequence(
        convolved,
        a,
        b,
        A_log,
        dt_bias,
        state.recurrent,
        indices,
        cu_seqlens,
        num_k_heads=num_k_heads,
    )
    return recurrent, GDNState(conv_cache, recurrent_state)


def replay_gdn_core(
    qkv,
    a,
    b,
    A_log,
    dt_bias,
    conv_weight,
    state,
    indices,
    cu_seqlens,
    *,
    num_k_heads,
    native_recurrence,
):
    from fla.modules.conv.causal_conv1d import causal_conv1d

    from rl_engine.integrations.engines.train.vllm.qwen3_next_gdn import packed_recurrent_sequence
    from rl_engine.integrations.engines.train.vllm.qwen3_next_provider import GDNState

    slots = indices.long()
    if bool(state.convolution.index_select(0, slots).any()) or bool(
        state.recurrent.index_select(0, slots).any()
    ):
        raise ValueError("FLA replay ablation covers sequences that start at position zero")
    cu = cu_seqlens.to(device=qkv.device, dtype=torch.long)
    convolved, conv_final = causal_conv1d(
        x=qkv.unsqueeze(0),
        weight=conv_weight,
        activation="silu",
        backend="triton",
        cu_seqlens=cu,
        output_final_state=True,
    )
    convolved = convolved.squeeze(0)
    # FLA keeps the last kernel-width inputs; the strict bank keeps the last three.
    conv_bank = state.convolution.index_copy(
        0, slots, conv_final[..., -state.convolution.shape[-1] :].to(state.convolution.dtype)
    )
    if not native_recurrence:
        recurrent, recurrent_state = packed_recurrent_sequence(
            convolved,
            a,
            b,
            A_log,
            dt_bias,
            state.recurrent,
            indices,
            cu_seqlens,
            num_k_heads=num_k_heads,
        )
        return recurrent, GDNState(conv_bank, recurrent_state)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    tokens, heads = qkv.shape[0], a.shape[1]
    width = num_k_heads * 128
    q = convolved[:, :width].reshape(1, tokens, num_k_heads, 128)
    k = convolved[:, width : 2 * width].reshape(1, tokens, num_k_heads, 128)
    v = convolved[:, 2 * width :].reshape(1, tokens, heads, 128)
    repeat = heads // num_k_heads
    q, k = q.repeat_interleave(repeat, dim=2), k.repeat_interleave(repeat, dim=2)
    beta = b.sigmoid().unsqueeze(0)
    g = (-A_log.float().exp() * F.softplus(a.float() + dt_bias)).unsqueeze(0)
    output, final = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        # vLLM's (and the strict bank's) [N, HV, V, K] state layout.
        transpose_state_layout=True,
    )
    recurrent_bank = state.recurrent.index_copy(0, slots, final.to(state.recurrent.dtype))
    return output.reshape(tokens, heads, 128), GDNState(conv_bank, recurrent_bank)

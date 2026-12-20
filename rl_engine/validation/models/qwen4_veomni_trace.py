# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Observe a single eager, unpadded Qwen4-Exp text forward without changing its arithmetic."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial

import torch

from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT
from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.validation.models.qwen4_ws1_forward_chain import (
    check_forward_coverage,
    check_trace_depth,
    forward_boundaries,
    record_activation,
)


@torch.no_grad()
def trace_veomni_forward(api, text_model, lm_head, token_ids, *, header, metadata):
    """Return a QW4-02 trace and T-1 FP32 next-token logprobs on CPU.

    Supply a loaded text decoder and its untied head in eval mode, plus an
    unpadded [T] long tensor. The model owns attention, routing and positions.
    metadata(module, zero_based_index, sublayer) supplies actual QW4-02 kernel,
    backend, precision, scheduling, weight and available state fields per call.
    No VeOmni import, global hook or persistent activation cache is required.
    """
    if token_ids.ndim != 1 or token_ids.numel() < 2 or token_ids.dtype != torch.long:
        raise ValueError("expected one unpadded int64 sequence of at least two tokens")
    if text_model.training or lm_head.training:
        raise ValueError("set the decoder and LM head to eval mode before tracing")
    auto = header.requested_backend in getattr(api, "AUTO_BACKEND_REQUESTS", ())
    if header.fallback_state or (not auto and header.actual_backend != header.requested_backend):
        raise ValueError("cannot run a substituted backend as the requested reference")
    topology = header.topology
    if (topology.tp, topology.sp, topology.ep, topology.fsdp, topology.ple_parallel) != (1,) * 5:
        raise ValueError("only unsharded text passes are supported")

    config = text_model.config
    depth = len(text_model.layers)
    required = forward_boundaries(depth)
    check_trace_depth(header, depth)
    if config.num_hidden_layers != depth or tuple(config.layer_types) != LAYER_TYPES[:depth]:
        raise ValueError("decoder depth or layer types differ from the Qwen4 text schedule")
    if config.hc_count != OFFICIAL_FINGERPRINT["hc_count"]:
        raise ValueError("expected four HC streams")
    tokens, hidden = token_ids.numel(), config.hidden_size
    records = []
    history = {}
    # QW4-02 now checks tensor roles and disallows duplicate sites. Keep
    # the original role names when replaying traces with the older API.
    roles = getattr(api, "TensorRole", None)

    def emit(module, i, kind, stage, value, *, role="output", **state):
        records.append(
            record_activation(
                api,
                value,
                layer_index=i,
                layer_type=kind,
                sublayer=stage,
                hc_stream=None,
                tensor_role=role,
                **metadata(module, i, stage),
                **state,
            )
        )

    def observe(i, kind, stage, role, module, args, output):
        if stage in ("hc_combine", "qsa_out_proj"):
            arity = 3 if stage == "hc_combine" else 2
            if not isinstance(output, tuple) or len(output) != arity:
                raise ValueError(f"layer {i} {stage} expected a {arity}-tuple")
            output = output[0]
        if not isinstance(output, torch.Tensor) or output.shape != (1, tokens, hidden):
            raise ValueError(f"layer {i} {stage} expected [1, T, H]")
        if stage == "token_embedding":
            emit(module, i, kind, stage, args[0][0], role=roles.INPUT if roles else "input_ids")
        emit(module, i, kind, stage, output[0], role=role)

    def save_history(i, conv, args):
        # A dilated, left-padded depthwise conv sees [1, 4H, reach + T].
        # Snapshot the outgoing history now, before scratch storage is reused.
        reach = (conv.kernel_size[0] - 1) * conv.dilation[0]
        x = args[0]
        if x.shape != (1, config.hc_count * hidden, reach + tokens):
            raise ValueError(f"unexpected PLE convolution layout at layer {i}")
        if i in history:
            raise ValueError("multiple PLE convolution calls in one layer")
        tail = x[0, :, -reach:]
        if not torch.isfinite(tail).all():
            raise ValueError(f"non-finite PLE history at layer {i}")
        history[i] = api.hash_tensor(tail)

    def save_ple(i, ple, _hc, args):
        # VeOmni's PLE returns a delta. The next HC receives the actual sum,
        # including the caller's cast and rounding. Do not reconstruct it.
        residual = args[0]
        if residual.shape != (1, tokens, config.hc_count * hidden) or i not in history:
            raise ValueError(f"missing PLE history or invalid residual at layer {i}")
        emit(
            ple,
            i,
            "ple",
            "ple_conv",
            residual[0].unflatten(-1, (config.hc_count, hidden)),
            ple_conv_state_hash=history.pop(i),
        )

    with ExitStack() as hooks:

        def watch(module, i, kind, stage, role="output"):
            handle = module.register_forward_hook(partial(observe, i, kind, stage, role))
            hooks.callback(handle.remove)

        watch(text_model.embed_tokens, 0, "embedding", "token_embedding")
        for i, layer in enumerate(text_model.layers):
            expected_ple = i + 1 in OFFICIAL_FINGERPRINT["ple_layer_ids"]
            if (layer.ple is not None) != expected_ple:
                raise ValueError(f"unexpected PLE placement at layer {i}")
            if expected_ple:
                conv = layer.ple.conv1d
                if conv.kernel_size != (4,) or conv.dilation != (3,):
                    raise ValueError("expected PLE kernel size 4 and dilation 3")
                hc = layer.attn_hyper_connection
                hooks.callback(conv.register_forward_pre_hook(partial(save_history, i)).remove)
                callback = partial(save_ple, i, layer.ple)
                hooks.callback(hc.register_forward_pre_hook(callback).remove)

            linear = LAYER_TYPES[i] == "linear_attention"
            kind = "gdn" if linear else "qsa"
            watch(layer.attn_hyper_connection, i, kind, "hc_combine")
            watch(layer.linear_attn if linear else layer.self_attn, i, kind, f"{kind}_out_proj")
            # Both calls combine all streams at the same token position.
            # The second produces the hidden input to the MoE.
            moe_role = roles.HC_HIDDEN if roles else "output"
            watch(layer.mlp_hyper_connection, i, kind, "hc_combine", role=moe_role)
            watch(layer.mlp, i, kind, "moe_combine")

        result = text_model(input_ids=token_ids.unsqueeze(0), use_cache=False)
        logits = lm_head(result.last_hidden_state)

    if logits.shape != (1, tokens, config.vocab_size):
        raise ValueError("expected full unsliced LM-head output [1, T, vocab_size]")
    emit(lm_head, depth - 1, "output", "lm_head", logits[0])
    scorer = NativeLogpOp()
    selected = scorer.forward_fp32(logits[0, :-1], token_ids[1:])
    emit(scorer, depth - 1, "output", "selected_token_logprob", selected)

    trace = api.OperatorTrace(header, tuple(records))
    api.assert_strict_provenance(trace)
    failure = check_forward_coverage(records, required, "capture")
    if failure is not None:
        raise ValueError(f"invalid VeOmni forward trace: {failure}")
    if history:
        raise ValueError("unconsumed PLE history")
    return trace, selected.cpu()

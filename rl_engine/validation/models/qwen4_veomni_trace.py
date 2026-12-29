# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Observe a single eager, unpadded Qwen4-Exp text forward without changing its arithmetic."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial

import torch

from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT
from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.validation.models.qwen4_ws1_forward_chain import (
    check_forward_coverage,
    check_trace_depth,
    compare_forward_chains,
    forward_boundaries,
    record_activation,
)


def _veomni_blocks(selection, tokens, contract):
    """Recover ordered QSA block IDs from one unpadded VeOmni indexer output."""
    if (
        not isinstance(selection, torch.Tensor)
        or selection.dtype != torch.int32
        or selection.shape != (1, tokens, contract.selection_width)
    ):
        raise ValueError("expected int32 VeOmni QSA selection [1, T, selection_width]")
    ratio, budget = contract.compress_ratio, contract.block_topk
    # VeOmni puts the tail after the topk columns allocated for the *whole*
    # sequence. Its offset is neither the per-query count nor always the budget.
    slots = min(tokens // ratio, budget)
    split = slots * ratio
    rows = selection[0]
    groups = rows[:, :split].reshape(tokens, slots, ratio)
    ids = groups[:, :, 0] // ratio
    lengths = torch.arange(1, tokens + 1, device=rows.device, dtype=rows.dtype)
    complete = lengths[:, None] // ratio
    used = torch.arange(slots, device=rows.device) < complete
    valid = (ids >= 0) & (ids < complete)
    if not torch.equal(valid, used):
        raise ValueError("missing or non-causal QSA block")
    # Sort a copy only for the uniqueness check. Ranking is part of the hash.
    ordered = ids.sort(dim=1).values
    if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
        raise ValueError("duplicate QSA block")
    offsets = torch.arange(ratio, device=rows.device, dtype=rows.dtype)
    expanded = ids.unsqueeze(-1) * ratio + offsets
    if not torch.equal(groups, expanded.masked_fill_(~used.unsqueeze(-1), -1)):
        raise ValueError("malformed QSA block tokens or padding")
    tail = complete * ratio + offsets[:-1]
    tail.masked_fill_(tail >= lengths[:, None], -1)
    if not torch.equal(rows[:, split : split + ratio - 1], tail):
        raise ValueError("invalid partial QSA block")
    if (rows[:, split + ratio - 1 :] != -1).any():
        raise ValueError("unexpected tokens after QSA tail")
    return torch.nn.functional.pad(ids, (0, budget - slots), value=-1)


def _watch_qsa(hooks, attention, tokens, api, header, backend):
    """Read a fresh QW4-07 scale digest and its preceding VeOmni selection."""
    indexer = getattr(attention, "indexer", None)
    quant = getattr(attention, "kv_fp4_fake_quant", None)
    if indexer is None or quant is None:
        raise ValueError("expected VeOmni QSA indexer and QW4-07 K/V hook")
    contract = QSABlockSelectContract(indexer.block_topk, indexer.compress_ratio)
    initial_calls = quant.call_count
    block_hash = None

    def save_blocks(module, args, output):
        nonlocal block_hash
        if block_hash is not None or quant.call_count != initial_calls:
            raise ValueError("expected one QSA selection before K/V quantization")
        block_hash = api.hash_tensor(_veomni_blocks(output, tokens, contract))

    hooks.callback(indexer.register_forward_hook(save_blocks).remove)

    def read_state():
        info = quant.last_provenance
        if block_hash is None or quant.call_count != initial_calls + 1 or info is None:
            raise ValueError("expected fresh QSA selection and one QW4-07 K/V call")
        shape = info.k_shape
        if len(shape) != 4 or shape[0] != 1 or shape[2] != tokens or shape != info.v_shape:
            raise ValueError("expected QW4-07 K/V shapes [1, heads, T, head_dim]")
        if (
            not info.kv_fp4_enabled
            or info.stage != "post_qk_norm_post_rope"
            or info.backend != backend
            or info.kv_recipe_id != header.quant_scale_rounding_id
            or not info.kv_fp4_scale_hash
        ):
            raise ValueError("QW4-07 K/V backend, stage, recipe or scale digest mismatch")
        return dict(qsa_selected_block_hash=block_hash, kv_fp4_scale_hash=info.kv_fp4_scale_hash)

    return read_state


def _watch_eager_gdn(hooks, layer, api):
    """Expose the FP32 state the eager chunk kernel otherwise discards."""
    name = "veomni_chunk_gated_delta_rule"
    # VeomniOp handles may be shared across layers. Replace only this
    # instance's reference and always put the original handle back.
    op = vars(layer).get(name)
    if (
        not callable(op)
        or getattr(op, "op", None) != "chunk_gated_delta_rule"
        or getattr(op, "variant", None) != "standard"
        or getattr(op, "impl", None) != "eager"
    ):
        raise ValueError("expected the standard eager VeOmni GDN handle")
    digest = None

    def observe(*args, output_final_state, **kwargs):
        nonlocal digest
        if digest is not None or output_final_state is not False:
            raise ValueError("expected one uncached GDN scan per layer")
        output, state = op(*args, output_final_state=True, **kwargs)
        expected = (1, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
        if (
            not isinstance(state, torch.Tensor)
            or state.shape != expected
            or state.dtype != torch.float32
            or not torch.isfinite(state).all()
        ):
            raise ValueError("expected finite FP32 GDN state [1, HV, K, V]")
        # Match the request-local V-major layout of gated_delta_rule_sequence.
        digest = api.hash_tensor(state[0].transpose(-1, -2).contiguous())
        return output, None

    def read_state():
        if digest is None:
            raise ValueError("missing eager GDN scan")
        return digest

    observe.impl = op.impl
    setattr(layer, name, observe)
    hooks.callback(setattr, layer, name, op)
    return read_state


@torch.no_grad()
def trace_veomni_forward(
    api,
    text_model,
    lm_head,
    token_ids,
    *,
    header,
    metadata,
    qsa_kv_backend=None,
    route_digest=None,
    capture_eager_gdn=False,
):
    """Return a QW4-02 trace and T-1 FP32 next-token logprobs on CPU.

    Supply a loaded text decoder and its untied head in eval mode, plus an
    unpadded [T] long tensor. The model owns attention, routing and positions.
    metadata(module, zero_based_index, sublayer) supplies actual QW4-02 kernel,
    backend, precision, scheduling, weight and available state fields per call.
    Set qsa_kv_backend to the expected QW4-07 backend to read QSA state
    from the indexer and quantizer instead of supplying it in metadata.
    Pass route_digest(layer_index, ids) to trace the int32 expert IDs and
    weights consumed after replay. The callback supplies the route record hash.
    On an exclusive model instance, capture_eager_gdn requests the final
    state of the standard eager chunk operator for the duration of this pass.
    No VeOmni import, global hook or persistent activation cache is required.
    """
    if token_ids.ndim != 1 or token_ids.numel() < 2 or token_ids.dtype != torch.long:
        raise ValueError("expected one unpadded int64 sequence of at least two tokens")
    if text_model.training or lm_head.training:
        raise ValueError("set the decoder and LM head to eval mode before tracing")
    auto = header.requested_backend in getattr(api, "AUTO_BACKEND_REQUESTS", ())
    if (
        header.fallback_state
        or header.actual_backend in getattr(api, "DISALLOWED_ACTUAL_BACKENDS", ())
        or (not auto and header.actual_backend != header.requested_backend)
    ):
        raise ValueError("cannot run a substituted backend as the requested reference")
    topology = header.topology
    if (topology.tp, topology.sp, topology.ep, topology.fsdp, topology.ple_parallel) != (1,) * 5:
        raise ValueError("only unsharded text passes are supported")

    config = text_model.config
    depth = len(text_model.layers)
    required = forward_boundaries(depth, api=api)
    check_trace_depth(header, depth)
    if config.num_hidden_layers != depth or tuple(config.layer_types) != LAYER_TYPES[:depth]:
        raise ValueError("decoder depth or layer types differ from the Qwen4 text schedule")
    if config.hc_count != OFFICIAL_FINGERPRINT["hc_count"]:
        raise ValueError("expected four HC streams")
    if capture_eager_gdn and getattr(header, "gdn_state_dtype", None) != "float32":
        raise ValueError("eager GDN capture requires an FP32 state profile")
    if route_digest is not None:
        count = getattr(config, "num_experts", None)
        width = getattr(config, "num_experts_per_tok", None)
        if (
            not callable(route_digest)
            or type(count) is not int
            or type(width) is not int
            or not 1 <= width <= count <= torch.iinfo(torch.int32).max
        ):
            raise ValueError("expected route digest callback and valid expert counts")
    tokens, hidden = token_ids.numel(), config.hidden_size
    records = []
    history = {}
    qsa_state = {}
    gdn_state = {}
    routes = {}
    # QW4-02 now checks tensor roles and disallows duplicate sites. Keep
    # the original role names when replaying traces with the older API.
    roles = getattr(api, "TensorRole", None)

    def emit(module, i, kind, stage, value, *, role="output", **state):
        if stage == "gdn_out_proj" and capture_eager_gdn:
            state = {"gdn_state_hash": gdn_state[i]()}
        if stage == "qsa_out_proj" and qsa_kv_backend is not None:
            state = qsa_state[i]()
        supplied = metadata(module, i, stage)
        if state.keys() & supplied.keys():
            raise ValueError(f"duplicate provider state at layer {i} {stage}")
        records.append(
            record_activation(
                api,
                value,
                layer_index=i,
                layer_type=kind,
                sublayer=stage,
                hc_stream=None,
                tensor_role=role,
                **supplied,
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
        if stage == "moe_combine" and route_digest is not None and i not in routes:
            raise ValueError(f"missing expert dispatch at layer {i}")
        emit(module, i, kind, stage, output[0], role=role)

    def save_route(i, kind, experts, args):
        # VeOmni can replace the gate's IDs and recompute the weights before
        # calling experts. Observe the actual arguments before buffer reuse.
        if i in routes or len(args) != 3:
            raise ValueError(f"expected one positional expert dispatch at layer {i}")
        x, ids, weights = args
        shape = (tokens, config.num_experts_per_tok)
        if (
            not all(isinstance(t, torch.Tensor) for t in args)
            or x.shape != (tokens, hidden)
            or ids.shape != shape
            or weights.shape != shape
            or ids.dtype not in (torch.int32, torch.int64)
            or not weights.is_floating_point()
            or ids.device != x.device
            or weights.device != x.device
        ):
            raise ValueError(f"invalid expert dispatch layout at layer {i}")
        if ((ids < 0) | (ids >= config.num_experts)).any():
            raise ValueError(f"expert ID outside configured range at layer {i}")
        ordered = ids.sort(dim=-1).values
        if (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError(f"duplicate expert ID at layer {i}")
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError(f"invalid routing weights at layer {i}")
        ids = ids.to(torch.int32)
        digest = route_digest(i, ids.clone())
        if not isinstance(digest, str) or not digest.strip():
            raise ValueError(f"missing route digest at layer {i}")
        routes[i] = digest
        # QW4-27 hashes the expert set. Preserve slot order and the actual
        # weight dtype separately, even if the shared expert hides a difference.
        for role, value in (("routed", ids), ("weights", weights)):
            emit(experts, i, kind, "moe_router", value, role=role, route_replay_hash=digest)

    def save_experts(i, kind, experts, args, output):
        if not isinstance(output, torch.Tensor) or output.shape != (tokens, hidden):
            raise ValueError(f"invalid routed expert output at layer {i}")
        emit(experts, i, kind, "moe_routed_experts", output, route_replay_hash=routes[i])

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
            if linear and capture_eager_gdn:
                gdn_state[i] = _watch_eager_gdn(hooks, layer.linear_attn, api)
            if not linear and qsa_kv_backend is not None:
                qsa_state[i] = _watch_qsa(
                    hooks, layer.self_attn, tokens, api, header, qsa_kv_backend
                )
            watch(layer.attn_hyper_connection, i, kind, "hc_combine")
            watch(layer.linear_attn if linear else layer.self_attn, i, kind, f"{kind}_out_proj")
            # Both calls combine all streams at the same token position.
            # The second produces the hidden input to the MoE.
            moe_role = roles.HC_HIDDEN if roles else "output"
            watch(layer.mlp_hyper_connection, i, kind, "hc_combine", role=moe_role)
            if route_digest is not None:
                experts = getattr(layer.mlp, "experts", None)
                if experts is None:
                    raise ValueError(f"missing VeOmni experts at layer {i}")
                before = partial(save_route, i, kind)
                after = partial(save_experts, i, kind)
                hooks.callback(experts.register_forward_pre_hook(before).remove)
                hooks.callback(experts.register_forward_hook(after).remove)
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


@torch.no_grad()
def capture_repeatable_forward(
    api, text_model, lm_head, token_ids, *, header, metadata, route_digest, **options
):
    """Check an uncached pass between two dispatch captures on the same loaded model.

    A repeatable trace is a provisional baseline, not an independent model oracle.
    Providers must be deterministic and reset any request-local state on each call.
    """
    depth = len(text_model.layers)
    if getattr(header, "num_layers", None) != depth or not callable(route_digest):
        raise ValueError("expected versioned header matching decoder depth and route digest")

    def capture():
        trace, scores = trace_veomni_forward(
            api,
            text_model,
            lm_head,
            token_ids.clone(),
            header=header,
            metadata=metadata,
            route_digest=route_digest,
            **options,
        )
        if trace.records[0].tensor_hash != api.hash_tensor(token_ids):
            raise ValueError("captured prompt differs from requested token IDs")
        return trace, scores

    first, scores = capture()
    # No trace hooks or state requests on this pass. Read the actual model
    # output and select next-token scores independently of NativeLogpOp.
    hidden = text_model(input_ids=token_ids.clone().unsqueeze(0), use_cache=False).last_hidden_state
    logits = lm_head(hidden)
    if logits.shape != (1, token_ids.numel(), text_model.config.vocab_size):
        raise ValueError("unexpected untraced logits shape")
    if api.hash_tensor(logits[0]) != first.records[-2].tensor_hash:
        raise ValueError("untraced logits differ from captured LM head")
    positions = torch.arange(token_ids.numel() - 1, device=logits.device)
    plain = logits[0, :-1].float().log_softmax(-1)[positions, token_ids[1:]]
    if api.hash_tensor(plain) != first.records[-1].tensor_hash:
        raise ValueError("untraced selected-token log probabilities differ")
    del hidden, logits, plain

    repeat, _ = capture()
    diff = compare_forward_chains(first, repeat, depth=depth, api=api)
    if diff is not None:
        raise ValueError(f"non-repeatable forward: {diff}")
    # Cross-provider comparisons permit different kernels. A repeat on one
    # model must keep its recorded implementation and backend as well.
    if first != repeat:
        raise ValueError("execution annotations changed on repeat")
    return first, scores

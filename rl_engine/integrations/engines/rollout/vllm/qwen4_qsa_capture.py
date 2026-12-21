# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One-layer observation of vLLM's NVIDIA Qwen4Exp indexer during eager prefill."""

from __future__ import annotations

from contextlib import contextmanager
from uuid import uuid4

import torch

from rl_engine.contracts.operators.qsa_block_select import qwen4_qsa_block_select_contract
from rl_engine.contracts.profiles.precision.qwen4 import Endpoint
from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT

_QSA = qwen4_qsa_block_select_contract(OFFICIAL_FINGERPRINT)


def _snapshot(indexer, selected, length):
    # The indexer returns compressed IDs in the same buffer at every layer.
    # Use logical positions from its forward context, not multi-axis RoPE positions.
    expected_shape = (length, _QSA.block_topk)
    if indexer.skip_topk or selected.dtype != torch.int32 or selected.shape != expected_shape:
        raise ValueError("expected fresh QSA block IDs for the entire prompt")
    if selected.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("cannot snapshot QSA blocks during CUDA graph capture")
    metadata = indexer._metadata()
    if metadata is None:
        raise ValueError("missing QSA indexer metadata")
    raw, compressed = metadata
    if raw.num_actual_tokens != length or compressed.num_decode_tokens:
        raise ValueError("expected one unchunked QSA prefill")
    requests = raw.token_to_req[:length]
    positions = raw.logical_positions[:length]
    if (
        requests.shape != (length,)
        or requests.any()
        or not torch.equal(positions.cpu(), torch.arange(length, device="cpu"))
    ):
        raise ValueError("expected one QSA request in prompt order")
    return selected.detach().to(device="cpu", copy=True)


@contextmanager
def observe_qsa(engine, layer: int, length: int, rollout: Endpoint):
    """Collect one layer on an otherwise idle offline engine. Remove only our hook."""
    config = engine.llm_engine.vllm_config
    scheduler = config.scheduler_config
    batched = getattr(scheduler, "max_num_batched_tokens", None)
    scheduled = getattr(scheduler, "max_num_scheduled_tokens", None)
    if (
        engine.get_world_size() != 1
        or not engine.llm_engine.model_config.enforce_eager
        or config.speculative_config is not None
        or engine.llm_engine.has_unfinished_requests()
        or (batched is not None and batched < length)
        or (scheduled is not None and scheduled < length)
    ):
        raise ValueError("QSA capture needs one idle eager worker, no MTP and one prefill batch")

    # apply_model may run in another process. Keep the handle and the snapshot
    # together on the worker until the second RPC, including on generation failure.
    owner = uuid4().hex
    expected_indexer = "bf16" if rollout.qsa_indexer_dtype == "bfloat16" else "fp8"
    expected_main = ("nvfp4",) if rollout.kv_fp4 else ("auto", "bfloat16")

    def install(model):
        if hasattr(model, "_qw4_67_capture"):
            return "QSA capture already active"
        try:
            # A per-layer skip can silently override global NVFP4. Every QSA
            # layer affects the scores even though we copy just one selection.
            layers = model.language_model.model.layers
            for i, kind in enumerate(LAYER_TYPES):
                if kind != "full_attention":
                    continue
                attn = layers[i].self_attn
                if attn.kv_cache_dtype not in expected_main:
                    return f"main KV cache differs from the requested profile at layer {i}"
                if (attn.indexer.layer_id, attn.indexer.indexer_kv_dtype) != (i, expected_indexer):
                    return f"QSA layer or indexer KV dtype differs from the profile at layer {i}"
            indexer = layers[layer].self_attn.indexer
        except (AttributeError, IndexError, KeyError, TypeError):
            return "expected the NVIDIA Qwen4Exp indexer on the worker"
        result = []

        def observe(module, args, output):
            # An exception escaping a forward hook could terminate the worker.
            try:
                if result:
                    raise ValueError("expected a single QSA indexer call")
                result.append(_snapshot(module, output[0], length))
            except Exception as exc:
                result[:] = [f"QSA capture failed: {exc}"]

        handle = indexer.register_forward_hook(observe)
        model._qw4_67_capture = owner, handle, result
        return None

    def remove(model):
        state = getattr(model, "_qw4_67_capture", None)
        if state is None or state[0] != owner:
            return "missing QSA capture"
        _, handle, result = state
        handle.remove()
        del model._qw4_67_capture
        return result[0] if result else "QSA indexer did not run"

    try:
        (error,) = engine.apply_model(install)
    except TypeError as exc:
        if "type <class 'function'> is not serializable" not in str(exc):
            raise
        raise RuntimeError(
            "QSA capture needs apply_model callbacks. Start a dedicated offline engine "
            "with VLLM_ENABLE_V1_MULTIPROCESSING=0 before importing vLLM."
        ) from exc
    if error is not None:
        raise ValueError(error)
    blocks = {}
    try:
        yield blocks
    except BaseException as failure:
        # A failed generation can also make the worker unreachable.
        try:
            engine.apply_model(remove)
        except Exception as cleanup_error:
            raise failure from cleanup_error
        raise
    (snapshot,) = engine.apply_model(remove)
    if isinstance(snapshot, str):
        raise ValueError(snapshot)
    blocks[layer] = snapshot

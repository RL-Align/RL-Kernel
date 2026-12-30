# SPDX-License-Identifier: Apache-2.0
"""Debug helper: describe one ForwardBatch and the KV / conv-state pools it uses.

Enabled with ``RL_KERNEL_INKLING2_SGLANG_INSPECT=<dir>``; writes one JSON per forward mode.
"""

import json
import os
from typing import Any

import torch


def _describe(x):
    if isinstance(x, torch.Tensor):
        d = {
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "device": str(x.device),
            "stride": list(x.stride()),
        }
        if x.numel() and x.numel() <= 64 and x.dtype in (torch.int32, torch.int64, torch.bool):
            d["values"] = x.tolist()
        return d
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    if (
        isinstance(x, (list, tuple))
        and len(x) <= 64
        and all(isinstance(v, (int, float, bool)) for v in x)
    ):
        return list(x)
    return type(x).__module__ + "." + type(x).__qualname__


def describe_batch(forward_batch, model) -> dict:
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_req_to_token_pool,
        get_token_to_kv_pool,
    )

    out: dict[str, Any] = {"forward_mode": str(forward_batch.forward_mode)}
    for name in sorted(vars(forward_batch)):
        out[name] = _describe(getattr(forward_batch, name))
    pool = get_token_to_kv_pool()
    out["kv_pool"] = {"type": _describe(pool)}
    text = model.llm.config
    layers: dict[int, Any] = {}
    for layer in range(text.num_attention_layers):
        try:
            layers[layer] = {
                "key": _describe(pool.get_key_buffer(layer)),
                "value": _describe(pool.get_value_buffer(layer)),
                "mapping": list(getattr(pool, "layers_mapping", {}).get(layer, ())),
            }
        except Exception as exc:  # report, do not fail the forward
            layers[layer] = repr(exc)
    out["kv_pool"]["layers"] = layers
    for attr in ("full_to_swa_index_mapping", "swa_kv_pool", "full_kv_pool", "page_size"):
        out["kv_pool"][attr] = _describe(getattr(pool, attr, None))
    req_to_token = get_req_to_token_pool().req_to_token
    out["req_to_token"] = _describe(req_to_token)
    rows = []
    for i, req in enumerate(forward_batch.req_pool_indices.tolist()):
        n = int(forward_batch.seq_lens[i])
        rows.append(
            {
                "req": req,
                "seq_len": n,
                "locs_head": req_to_token[req, :4].tolist(),
                "locs_tail": req_to_token[req, max(0, n - 4) : n].tolist(),
            }
        )
    out["requests"] = rows[:8]
    backend = get_attn_backend()
    out["attn_backend"] = _describe(backend)
    try:
        meta = backend.conv_state_metadata(0, forward_batch)
        out["conv_meta"] = {
            k: _describe(getattr(meta, k))
            for k in ("cache_indices", "query_start_loc", "has_initial_state")
        }
        out["conv_state"] = {
            f"{layer}:{stream}": _describe(backend.sconv_state(layer_id=layer, stream=stream))
            for layer in (0, 5, 6, 24, 47)
            for stream in range(6)
        }
    except Exception as exc:
        out["conv_meta"] = repr(exc)
    return out


_SEEN: set = set()


def maybe_inspect(forward_batch, model) -> None:
    """Never raises: a failed description is written instead."""
    target = os.environ.get("RL_KERNEL_INKLING2_SGLANG_INSPECT")
    if not target or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        return
    mode = getattr(forward_batch.forward_mode, "name", str(forward_batch.forward_mode))
    if mode in _SEEN or forward_batch.batch_size < 2:
        return
    _SEEN.add(mode)
    os.makedirs(target, exist_ok=True)
    try:
        text = json.dumps(describe_batch(forward_batch, model), indent=1, default=str)
    except Exception as exc:  # debug aid only
        text = json.dumps({"forward_mode": mode, "error": repr(exc)})
    with open(os.path.join(target, f"batch_{mode}.json"), "w") as f:
        f.write(text)

# SPDX-License-Identifier: Apache-2.0
"""Real paged-cache decode operands into the shared fixed sparse attention math."""

import ast
import inspect
import os
import textwrap
import time
import types

import torch

from rl_engine.backends.rocm.attention.decode_rows import decode_rows
from rl_engine.backends.rocm.attention.native_sparse import NativeSparseAttention
from rl_engine.backends.rocm.fp8 import fp8_dtype


class _DecodeBoundary(ast.NodeTransformer):
    def __init__(self):
        self.calls = 0

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "rocm_sparse_attn_decode":
            self.calls += 1
            node.func = ast.Attribute(
                ast.Name("self", ast.Load()), "_rlk_decode_sparse", ast.Load()
            )
            node.keywords += [
                ast.keyword("rlk_metadata", ast.Name("attn_metadata", ast.Load())),
                ast.keyword("rlk_swa_metadata", ast.Name("swa_metadata", ast.Load())),
            ]
        return self.generic_visit(node)


def bind_rollout_decode(attention, observer=None, record_if=None):
    if attention._use_aiter_sparse_mla_decode or attention._wo_a_fp8_weight is not None:
        raise ValueError("fixed decode requires the pinned ordinary cache path")
    original = type(attention)._forward_decode
    native = original.__globals__["rocm_sparse_attn_decode"]
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    transform = _DecodeBoundary()
    tree = transform.visit(tree)
    if transform.calls != 1:
        raise ValueError("unsupported pinned vLLM decode ABI")
    operator = NativeSparseAttention()
    recorded = [False]
    # Opt-in (off by default): synchronizes around each phase, so it perturbs timing.
    timed = os.environ.get("RLK_DECODE_STEP_TIMING") == "1"
    timer = {"calls": 0, "build": 0.0, "attn": 0.0}

    def decode(*, rlk_metadata, rlk_swa_metadata, **kwargs):
        q = kwargs["q"]
        output = kwargs["output"]
        if q.shape[0] != rlk_swa_metadata.num_decodes:
            raise ValueError("ordinary one-token-per-request decode only")
        recording = observer is not None and not recorded[0] and (record_if is None or record_if())
        if recording:
            legacy = torch.empty_like(output)
            native(**dict(kwargs, output=legacy))
            observer("sparse_decode.legacy_fused_output", legacy)
        timing = timed and not torch.cuda.is_current_stream_capturing()
        if timing:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        width = attention.window_size
        if attention.compress_ratio == 4:
            width += attention.topk_indices_buffer.shape[-1]
        elif not kwargs["swa_only"]:  # ratio 128: all entries, not a Top-K
            width += kwargs["topk_indices"].shape[-1]
        kv, indices = decode_rows(
            width,
            kwargs["swa_k_cache"],
            kwargs["swa_ragged_indices"],
            kwargs["swa_ragged_indptr"],
            kwargs["kv_cache"],
            kwargs["topk_ragged_indices"],
            kwargs["topk_ragged_indptr"],
            None if kwargs["swa_only"] else rlk_metadata.block_table,
            fp8_dtype(q.device) == torch.float8_e4m3fnuz,
        )
        if timing:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        sink = kwargs["attn_sink"][: q.shape[1]].contiguous()
        result = operator(q, kv, sink, indices, kwargs["scale"])
        if timing:
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            timer["calls"] += 1
            timer["build"] += t1 - t0
            timer["attn"] += t2 - t1
            if timer["calls"] % 100 == 0:
                print(
                    "RLK_DECODE_STEP_TIMING",
                    f"calls={timer['calls']} B={q.shape[0]}",
                    f"build_ms_avg={1e3 * timer['build'] / 100:.3f}",
                    f"attn_ms_avg={1e3 * timer['attn'] / 100:.3f}",
                    "(last 100 layer-calls)",
                    flush=True,
                )
                timer["build"] = timer["attn"] = 0.0
        if recording:
            observer(
                "sparse_decode.operands",
                dict(q=q, kv=kv, indices=indices, sink=sink, scale=kwargs["scale"]),
            )
            observer("sparse_decode.unrotated_output", result)
            recorded[0] = True
        output.copy_(result)
        # The native prefill profile has a BF16 attention boundary. Report zero
        # rotated rows so forward_mqa applies its original standalone inverse
        # exactly once, preserving that same boundary for decode.
        return 0

    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    attention._rlk_decode_sparse = decode
    attention._forward_decode = types.MethodType(namespace[original.__name__], attention)
    return attention

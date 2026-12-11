# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Host (Python) cost of the strict vLLM wrapper layers in one eager forward.

vLLM runs every step that admits a request eagerly under
``cudagraph_mode=FULL_DECODE_ONLY``; in that step each decoder layer goes
through RL-Kernel's wrappers: RMSNorm, the QKV and output projections, the
attention operator, the output-projection all-reduce and the FFN operator,
three of them through ``FrameworkOperatorIntegration.execute``. This
benchmark drives the real wrapper code for one decoder layer with every GPU
kernel replaced by a stub (the strict GEMM and RoPE kernels are SM90-only),
so it measures only the per-layer host cost that the wrappers add. The GPU
tensors are tiny, so the remaining launches are a negligible floor.

Example:

    python benchmarks/integrations/benchmark_vllm_strict_host_overhead.py \
        --layers 36 --iterations 50 --output host_overhead.json
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch

import rl_engine.integrations.engines.rollout.vllm.operators as vllm_operators
import rl_engine.integrations.engines.rollout.vllm.runtime as vllm_runtime
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.rollout.vllm.operators import (
    VllmAttentionOperator,
    VllmFFNOperator,
)
from rl_engine.runtime.plan import IntegrationPlan

_HIDDEN = 64
_HEADS = 4
_KV_HEADS = 2
_HEAD = 16
_INTERMEDIATE = 128


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--tokens", type=int, default=65, help="rows in the eager batch")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--profile", action="store_true", help="print a cProfile summary")
    parser.add_argument(
        "--dispatch", action="store_true", help="also time custom-op dispatch per strict op"
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


class _Runtime:
    def forward_paged_with_lse(self, q, k, v, *, out=None, **kwargs):
        del k, v, kwargs
        return SimpleNamespace(
            out=q if out is None else out,
            lse=None,
            provenance={
                "actual_backend": "rlkernel.cuda.attention.fa4_paged",
                "fallback": False,
                "runtime_platform": "cuda",
            },
        )


class _AttentionBackend:
    backend_id = "rlkernel.attention.stub"

    def bind_accelerator_runtime(self, tensor, *, process_group=None):
        del tensor, process_group
        return _RUNTIME


class _FFNBackend:
    def packed_inference(self, hidden_states, gate_up, down, *, collective_handle, tp_world_size):
        del gate_up, down, collective_handle, tp_world_size
        return hidden_states


class _Handle:
    def __init__(self, operator: Any) -> None:
        self._operator = operator
        self.provenance = {"backend_id": "stub", "factory": "stub"}

    def get(self, tensor, *, topology, factory_kwargs=None):
        del tensor, topology, factory_kwargs
        return self._operator


_RUNTIME = _Runtime()


def _install_fake_vllm(tp_world: int) -> None:
    coordinator = SimpleNamespace(device_group=object(), rank_in_group=0, world_size=tp_world)
    vllm_module = ModuleType("vllm")
    distributed_module = ModuleType("vllm.distributed")
    parallel_state_module = ModuleType("vllm.distributed.parallel_state")
    parallel_state_module.get_tp_group = lambda: coordinator  # type: ignore[attr-defined]
    distributed_module.parallel_state = parallel_state_module  # type: ignore[attr-defined]
    vllm_module.distributed = distributed_module  # type: ignore[attr-defined]
    sys.modules.setdefault("vllm", vllm_module)
    sys.modules.setdefault("vllm.distributed", distributed_module)
    sys.modules.setdefault("vllm.distributed.parallel_state", parallel_state_module)


def build_layer(device: torch.device, tokens: int) -> dict[str, Any]:
    """One decoder layer's wrapper stack with stub kernels."""

    tp_world = 4
    _install_fake_vllm(tp_world)
    os.environ.setdefault("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", "128")
    dtype = torch.bfloat16

    class RMSNorm:
        def __init__(self, size: int) -> None:
            self.variance_size_override = None
            self.has_weight = True
            self.weight = torch.ones(size, device=device, dtype=dtype)
            self.variance_epsilon = 1e-6

        def forward_cuda(self, x, residual=None):
            raise AssertionError("replaced by the strict patch")

        def forward_native(self, x, residual=None):
            raise AssertionError("not used")

    class LinearMethod:
        def apply(self, layer, x, bias=None):
            raise AssertionError("replaced by the strict patch")

    class QKV:
        tp_size = tp_world
        output_partition_sizes = [_HEADS * _HEAD, _KV_HEADS * _HEAD, _KV_HEADS * _HEAD]

        def __init__(self) -> None:
            self.weight = torch.randn(
                (_HEADS + 2 * _KV_HEADS) * _HEAD, _HIDDEN, device=device, dtype=dtype
            )
            self.quant_method = LinearMethod()

    class RowParallel:
        tp_size = tp_world
        tp_rank = 0
        input_is_parallel = True
        reduce_results = True
        skip_bias_add = False
        return_bias = True
        bias = None

        def __init__(self) -> None:
            self.weight = torch.randn(_HIDDEN, _HEADS * _HEAD, device=device, dtype=dtype)
            self.quant_method = LinearMethod()

        def forward(self, input_):
            raise AssertionError("replaced by the strict patch")

    class Attention:
        def __init__(self) -> None:
            self.qkv_proj = QKV()
            self.o_proj = RowParallel()

    class DeterministicGemm:
        @staticmethod
        def linear(lhs, weight, out=None):
            if out is None:
                out = torch.empty(lhs.size(0), weight.size(0), device=device, dtype=dtype)
            return out

    class Collective:
        backend_id = "cuda_ipc_fixed_tree"
        _handle = 1

        @staticmethod
        def prepare_direct_staging_views(shapes, dtype):
            list(shapes)

        @staticmethod
        def direct_staging_view(shape, dtype):
            return None

    vllm_runtime.collective_for_group = lambda group: Collective()  # type: ignore[assignment]
    vllm_runtime.deterministic_all_reduce_inplace = (  # type: ignore[assignment]
        lambda tensor, *, collective_handle: tensor
    )
    vllm_runtime._patch_qwen3_strict_model(
        rms_norm_cls=RMSNorm,
        rotary_cls=None,
        linear_method_cls=LinearMethod,
        attention_cls=Attention,
        row_parallel_cls=RowParallel,
        det_gemm=DeterministicGemm(),
    )
    vllm_operators._require_attention_accelerator = lambda tensor: "cuda"  # type: ignore

    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    attention_operator = VllmAttentionOperator(handle=_Handle(_AttentionBackend()))
    ffn_operator = VllmFFNOperator(handle=_Handle(_FFNBackend()))
    ffn_operator._tp_coordinates = (tp_world, 0, object())
    ffn_operator._packed_inference_binding = (1, tp_world, "cuda_ipc_fixed_tree")
    attention_operator._tp_coordinates = (tp_world, 0, object())
    integration.install_operator("attention", attention_operator)
    integration.install_operator("ffn", ffn_operator)

    mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            weight=torch.randn(2 * _INTERMEDIATE, _HIDDEN, device=device, dtype=dtype)
        ),
        down_proj=SimpleNamespace(
            weight=torch.randn(_HIDDEN, _INTERMEDIATE, device=device, dtype=dtype)
        ),
    )
    attention = Attention()
    input_norm = RMSNorm(_HIDDEN)
    post_norm = RMSNorm(_HIDDEN)
    q_norm = RMSNorm(_HEAD)
    k_norm = RMSNorm(_HEAD)
    hidden = torch.randn(tokens, _HIDDEN, device=device, dtype=dtype)
    residual = torch.randn(tokens, _HIDDEN, device=device, dtype=dtype)
    blocks = 8
    kv_cache = torch.zeros(2, blocks, 16, _KV_HEADS, _HEAD, device=device, dtype=dtype)
    requests = tokens - 1 if tokens > 1 else 1
    query_start = list(range(requests)) + [tokens]
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor(query_start, dtype=torch.int32, device=device),
        seq_lens=torch.full((requests,), 40, dtype=torch.int32, device=device),
        block_table=torch.zeros(requests, blocks, dtype=torch.int32, device=device),
        num_actual_tokens=tokens,
        max_seq_len=40,
        num_decodes=requests - 1,
    )
    impl = SimpleNamespace(
        head_size=_HEAD, num_heads=_HEADS, num_kv_heads=_KV_HEADS, scale=_HEAD**-0.5
    )
    attention_output = torch.empty(tokens, _HEADS * _HEAD, device=device, dtype=dtype)
    method = LinearMethod()
    layer_tokens = [object() for _ in range(64)]
    return {
        "integration": integration,
        "attention": attention,
        "method": method,
        "norms": (input_norm, post_norm, q_norm, k_norm),
        "mlp": mlp,
        "hidden": hidden,
        "residual": residual,
        "kv_cache": kv_cache,
        "metadata": metadata,
        "impl": impl,
        "attention_output": attention_output,
        "layer_tokens": layer_tokens,
    }


def run_layer(state: dict[str, Any], layer_index: int) -> torch.Tensor:
    integration = state["integration"]
    attention = state["attention"]
    method = state["method"]
    input_norm, post_norm, q_norm, k_norm = state["norms"]
    hidden, residual = input_norm.forward_cuda(state["hidden"], state["residual"])
    qkv = method.apply(attention.qkv_proj, hidden)
    q, k, v = qkv.split([_HEADS * _HEAD, _KV_HEADS * _HEAD, _KV_HEADS * _HEAD], dim=-1)
    q = q_norm.forward_cuda(q.reshape(-1, _HEADS, _HEAD))
    k = k_norm.forward_cuda(k.reshape(-1, _KV_HEADS, _HEAD))
    v = v.reshape(-1, _KV_HEADS, _HEAD)

    def native_attention(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("strict attention must not run natively")

    attended = integration.execute(
        "attention",
        native_attention,
        state["impl"],
        state["layer_tokens"][layer_index % len(state["layer_tokens"])],
        q,
        k,
        v,
        state["kv_cache"],
        state["metadata"],
        state["attention_output"],
    )
    projected, _ = attention.o_proj.forward(attended)
    hidden, residual = post_norm.forward_cuda(projected, residual)

    def native_ffn(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("strict FFN must not run natively")

    return integration.execute("ffn", native_ffn, state["mlp"], hidden)


def _per_call_us(call: Any, iterations: int = 3000) -> float:
    for _ in range(100):
        call()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e6 / iterations


def dispatch_rows(device: torch.device) -> dict[str, dict[str, float]]:
    """Per-call host time of each strict custom op: dispatcher vs eager body.

    ``custom_op`` calls the registered ``torch.ops.rl_kernel`` op (what every
    eager call paid before the fast path); ``wrapper`` calls the public entry
    point, which skips the dispatcher when it is safe to.
    """

    from rl_engine.reference.norm import rms_norm

    rows: dict[str, dict[str, float]] = {}
    dtype = torch.bfloat16
    tokens = 65
    x = torch.randn(tokens, 4096, device=device, dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.ones(4096, device=device, dtype=dtype)
    q = torch.randn(tokens, 32, 128, device=device, dtype=dtype)
    q_weight = torch.ones(128, device=device, dtype=dtype)
    with torch.inference_mode():
        rows["add_rms_norm"] = {
            "custom_op": _per_call_us(
                lambda: torch.ops.rl_kernel.strict_add_rms_norm(x, residual, weight, 1e-6)
            ),
            "wrapper": _per_call_us(
                lambda: rms_norm.strict_add_rms_norm(x, residual, weight, eps=1e-6)
            ),
        }
        rows["rms_norm_qk"] = {
            "custom_op": _per_call_us(
                lambda: torch.ops.rl_kernel.strict_rms_norm(q, q_weight, 1e-6)
            ),
            "wrapper": _per_call_us(lambda: rms_norm.strict_rms_norm(q, q_weight, eps=1e-6)),
        }

        # The packed FFN and SM90 GEMM bodies need SM90 kernels; time the
        # dispatcher alone with an op of the packed-FFN signature.
        def body(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(a)

        op = torch.library.custom_op(
            "rl_kernel_bench::three_tensor_op", body, mutates_args=(), device_types="cuda"
        )
        op.register_fake(lambda a, b, c: torch.empty_like(a))
        rows["three_tensor_op_dispatch"] = {
            "custom_op": _per_call_us(lambda: op(x, weight, weight)),
            "wrapper": _per_call_us(lambda: body(x, weight, weight)),
        }
    for name, row in rows.items():
        row["saved_us"] = row["custom_op"] - row["wrapper"]
        print(
            f"{name:26s} custom_op {row['custom_op']:6.1f} us  "
            f"fast path {row['wrapper']:6.1f} us  saved {row['saved_us']:5.1f} us"
        )
    return rows


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    device = torch.device("cuda", torch.cuda.current_device())
    state = build_layer(device, args.tokens)

    def forward() -> None:
        # vLLM executes the model under inference mode.
        with torch.inference_mode():
            for layer in range(args.layers):
                run_layer(state, layer)

    for _ in range(args.warmup):
        forward()
    torch.cuda.synchronize()
    samples = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        forward()
        samples.append((time.perf_counter() - start) * 1e3)
        torch.cuda.synchronize()
    result = {
        "layers": args.layers,
        "tokens": args.tokens,
        "forward_host_ms_median": statistics.median(samples),
        "per_layer_host_us_median": statistics.median(samples) * 1e3 / args.layers,
        "samples_ms": samples,
    }
    print(
        f"host cost of the strict wrappers: {result['forward_host_ms_median']:.3f} ms per "
        f"{args.layers}-layer eager forward, {result['per_layer_host_us_median']:.1f} us per layer"
    )
    if args.dispatch:
        result["dispatch_us"] = dispatch_rows(device)
    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(10):
            forward()
        profiler.disable()
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("tottime").print_stats(30)
        print(stream.getvalue())
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()

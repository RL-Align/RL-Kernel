# MoE Router

## Summary

Picks the `top_k` experts for each token from its router logits and computes their FP32 weights,
following [the MoE router contract](../contracts/moe-router-contract.md) (`moe.router.v1`). Built
for Qwen3.6-35B-A3B (256 experts, top 8), RFC #642 task 29.

## Entry Point

```python
from rl_engine.runtime.registry import kernel_registry

router = kernel_registry.get_op("moe_router", device="cuda")
result = router.route(logits, top_k=8)   # result.expert_ids [T, 8] int64, result.weights [T, 8] fp32
dense = router(logits, top_k=8)          # [T, 256] fp32, zero for experts not picked
replay = router.route(logits, top_k=8, expert_ids=result.expert_ids)  # R3: reuse the expert choice
```

`route` returns weights per slot, the layout SGLang uses. Calling the op returns a dense
`[num_tokens, num_experts]` tensor, the layout Megatron's router returns. Both are differentiable
with respect to `logits`.

## Backends

| Backend | Class | Platforms |
| --- | --- | --- |
| CUDA | `rl_engine.backends.cuda.moe.router.MoERouterCudaOp` | CUDA, tested on H200 |
| Reference | `rl_engine.reference.moe.router.NativeMoERouterOp` | any device; computes on the CPU |

The CUDA kernel is in `csrc/cuda/moe/moe_router.cu`. It is not built for ROCm, because it assumes
32-thread warps.

## Tensor Contract

| Tensor | Shape | Dtype |
| --- | --- | --- |
| `logits` | `[num_tokens, num_experts]` | fp32, bf16 or fp16; converted to fp32 |
| `expert_ids` (output, or input for replay) | `[num_tokens, top_k]` | int64, distinct per token |
| `weights` | `[num_tokens, top_k]` | fp32 |

The CUDA kernel supports `num_experts` up to 1024 and `top_k` up to 32.

## Dispatch Behavior

`kernel_registry.get_op("moe_router")` picks the CUDA backend on CUDA devices when the extension
contains it, and the reference otherwise. ROCm, MUSA, Ascend and CPU use the reference.

## Accuracy

Expert IDs and slots equal the reference exactly. Weights equal the reference within the shared
FP32 `reduction` tolerance; every step except `exp` rounds the same way on both. Gradients equal
the reference bit for bit when given the same weights. A build with `KERNEL_ALIGN_USE_FAST_MATH`
changes `exp` and flushes small values, so the CUDA backend refuses to run in such a build.

## Performance Notes

One warp per token. Not tuned.

```bash
python benchmarks/operators/moe/benchmark_moe_router.py \
  --tokens 1 256 8192 65536 --num-experts 256 --top-k 8 --output-dir artifacts/benchmarks/moe-router
```

The benchmark compares `route` with the plain PyTorch router: `torch.softmax`, `torch.topk`, then
renormalize. `cuda_kernel_only` calls the kernel without the input checks in `route`, which wait for
the GPU once per call. Before timing, `route` must match the reference on the first 256 tokens.

Median latency in microseconds on one NVIDIA H200 (PyTorch 2.13.0+cu130, CUDA 13.2 toolkit, random
FP32 logits, 30 warmup and 100 measured calls):

| Tokens | Mode | PyTorch | `route` | PyTorch / `route` | Kernel only | PyTorch extra MiB | `route` extra MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Forward | 47.5 | 76.4 | 0.62x | 16.7 | 0.002 | 0.002 |
| 1 | Forward + backward | 174.9 | 159.7 | 1.09x | | 0.005 | 0.002 |
| 256 | Forward | 48.1 | 85.6 | 0.56x | 16.9 | 0.27 | 0.44 |
| 256 | Forward + backward | 174.2 | 167.4 | 1.04x | | 1.02 | 0.44 |
| 8192 | Forward | 129.7 | 101.9 | 1.27x | 37.1 | 8.75 | 14 |
| 8192 | Forward + backward | 178.8 | 168.8 | 1.06x | | 32.75 | 14 |
| 65536 | Forward | 867.7 | 337.2 | 2.57x | 193.1 | 70 | 112 |
| 65536 | Forward + backward | 1037.7 | 490.0 | 2.12x | | 262 | 112 |

With 256 tokens or fewer, forward `route` is slower than PyTorch. The kernel alone is faster at every
size; most of the `route` time there is input checks and wrapper code. A second run gave medians
within 7%.

## Tests

```bash
python -m pytest tests/contracts/operators/test_moe_router_contract.py tests/reference/test_moe_router_reference.py -q
python -m pytest tests/ops/moe/test_moe_router.py tests/benchmarks/test_moe_router_benchmark.py -q
python tools/validation/operators/check_operator.py --op moe_router --candidate cuda --device cuda --dtype fp32 --check-grad
```

## Known Limitations

- Hopper only; MUSA is not covered yet.
- The gate projection that produces the logits is not part of this operator (tasks 12 and 13).
- Not registered in the C3/C4 invariance harness; batch invariance is checked in
  `tests/ops/moe/test_moe_router.py`.

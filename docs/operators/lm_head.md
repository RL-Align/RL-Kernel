# LM Head

The lm_head operator projects hidden states back to vocabulary logits, the final
layer of the Qwen3/Llama stack. It is a WS1 ground-truth reference for issue #108:
a pure-PyTorch definition of the correct answer that downstream fused CUDA/Triton
kernels are validated against.

- **LM Head** (`NativeLMHeadOp`): mathematically `out = hidden @ weight.t() (+ bias)`.
  The native reference implements this as row-wise fixed-K GEMV projections so the
  reference path is batch-invariant.

For Qwen3-8B the weight is the output projection `[vocab=151936, hidden=4096]` in the
HF `nn.Linear` `[out, in]` convention. It is independent from the embedding table
(`tie_word_embeddings=false`), and Qwen3 has no bias (`bias=None`).

Qwen3.6-35B-A3B uses `[vocab=248320, hidden=2048]` in `bfloat16`, with
`tie_word_embeddings=false` and `bias=None`.
With Megatron vocabulary padding enabled and a multiple of `128 * TP`, TP8
rounds this vocabulary to 248832 (31104 rows per leaf). The tests also use
248328 as a synthetic boundary case. Its 31041 rows per leaf require independent
zero padding to 31072 for the SM90 canonical input gradient. When the output
width is a multiple of 64, this path pads the weight directly into the transposed
layout consumed by SM90 TMA. Each leaf still rounds independently to BF16.

## Entry Point

```python
from rl_engine.runtime.registry import kernel_registry

lm_head = kernel_registry.get_op("lm_head")

logits = lm_head(hidden, weight)          # [B, S, hidden], [vocab, hidden] -> [B, S, vocab]
logits = lm_head(hidden, weight, bias=b)  # optional [vocab] bias
```

The op exposes the WS1 dual-path contract:

- `forward(...)` returns the hidden dtype. The native reference projects in that
  dtype, while SM90 and Triton accumulate in fp32 before casting the result.
- `forward_fp32(...)` accumulates in fp32 and returns fp32. The native reference
  upcasts the inputs and runs the fixed-K projection with autocast disabled and
  CUDA TF32 turned off, regardless of the caller's ambient precision context.

## Backends

| Backend | Wrapper | Native symbol / module | Status |
| --- | --- | --- | --- |
| PyTorch fallback | `NativeLMHeadOp` | None | Fixed-K, row-wise fp32 ground-truth reference and native fallback on CPU and GPU. |
| CUDA SM90 (H200/Hopper) | `SM90LMHeadOp` | `_C.lm_head_sm90_forward` / `_C.lm_head_sm90_forward_fp32` | Single-card batch-invariant forward with 16×16×16 BF16 WMMA tiles for BF16 hidden and weight with `H % 16 == 0`, or scalar `Dot2` for fp16, fp32, or non-16-aligned `H`. Both paths use Neumaier/FastTwoSum FP32 compensation and a 64-bit grid-stride launch without an `INT_MAX` work limit or Split-K. Backward uses rowwise GEMM with FP32 accumulation for `dX` and `dW`, preserves FP32 `dY` in `forward_fp32()` backward, and uses `lm_head_bias_gradient` for deterministic pairwise FP32 bias reduction on device. |
| Shared Triton (Hopper) | `TritonLMHeadOp` | `rl_engine.backends.shared.triton.embedding.lm_head` | Batch-invariant BF16-input forward with bf16 or fp32 output. The LM head opts into compensated FP32 accumulation for logits and gradients with 64-bit stride addressing. Backward preserves FP32 `dY` from `forward_fp32()` and uses `lm_head_bias_gradient` for bias. |
| Ascend NPU | `AscendLMHeadOp` | `_C_npu.lm_head_ascend` | Single-card batch-invariant forward with one output element per block iteration and full K reduction in fp32 over a fixed tile order. Backward uses the fp32 VJP formula. |
| ROCm | `NativeLMHeadOp` | None | ROCm dispatch uses the PyTorch native fallback. The shared Triton LM head has not been validated on ROCm hardware. |

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `hidden` | `[B, S, hidden]` or any leading dims | fp16/bf16/fp32 | Hidden states. |
| `weight` | `[vocab, hidden]` | fp16/bf16/fp32 | Output projection in HF `[out, in]` layout. |
| `bias` | `[vocab]` or `None` | fp16/bf16/fp32 | Optional; Qwen3 uses `None`. |
| output | `hidden.shape[:-1] + (vocab,)` | `forward`: hidden dtype; `forward_fp32`: fp32 | Logits. |

Triton requires BF16 `hidden` and `weight`, and BF16 `bias` when supplied.
The op is pure: no randomness and no in-place mutation.

## Accuracy

Reference semantics (`forward_fp32`):

```python
flat_hidden = hidden.float().reshape(-1, hidden.size(-1))
if flat_hidden.size(0) == 0:
    flat_out = flat_hidden @ weight.float().t()
else:
    rows = [torch.mv(weight.float(), row) for row in flat_hidden]
    flat_out = torch.stack(rows)
out = flat_out.reshape(*hidden.shape[:-1], weight.size(0))
if bias is not None:
    out = out + bias.float()
```

- **Ground truth**: native `forward_fp32` accumulates in and returns fp32, with autocast and
  CUDA TF32 disabled.
- **Dtype path**: `forward` returns logits in the hidden dtype. Low-precision logits
  are checked against the fp32 reference with tolerance.
- **Axis-A batch invariance**: a row's logits are bitwise-identical regardless of batch
  size or padding. The native reference enforces this by flattening leading dimensions
  and projecting each row through the same GEMV-shaped K reduction instead of relying on
  batched GEMM, whose reduction tree can change with `M = batch * seq`.

## Dispatch Behavior

`kernel_registry.get_op("lm_head")` resolves through the `OpBackend` priority map. On
CPU, ROCm, and CUDA devices without the SM90 extension, dispatch uses the PyTorch native op
(`PYTORCH_NATIVE_LM_HEAD`). On H200/Hopper-class builds that expose `_C.lm_head_sm90_forward`,
the CUDA SM90 single-card batch-invariant backend is prepended.

For BF16 hidden and weight with `H % 16 == 0`, each warp owns a 16×16 output tile
and traverses `H` in 16-element steps. It combines the FP32 WMMA partials in fixed
order with Neumaier/FastTwoSum compensation. The scalar `Dot2` fallback recovers
product roundoff and uses the same FP32 summation compensation, with a fixed
compensated warp/block reduction for `H > 32`. For `H <= 32`, one thread completes
each logit. Both paths perform the full hidden-dimension reduction without Split-K,
add bias in FP32, and cast once to the output dtype. A bounded CUDA grid loops over
tiles or logits with 64-bit indices and offsets, so the work size can exceed `INT_MAX`.
A partial final tile reads the last 16 rows or columns and stores only the
uncovered region. Operands shorter than one tile still need zero padding,
and misaligned base pointers can require a copy.

The Hopper-validated Triton entry point is `TritonLMHeadOp` in
`rl_engine.backends.shared.triton.embedding.lm_head`. Instantiate it directly to use
its BF16 `forward()` or FP32 `forward_fp32()` output path.

On `npu` the priority is:

1. `ASCEND_LM_HEAD` — `AscendLMHeadOp` (batch-invariant Ascend C forward; fp32/bf16/fp16).
2. `PYTORCH_NATIVE_LM_HEAD` — `NativeLMHeadOp` (fallback).

The Ascend kernel computes one output element per block iteration, with the full
hidden-dimension reduction inside that block over a fixed tile order (products ->
per-tile sum -> sequential scalar accumulation), bias added in fp32, and a final cast
to the output dtype. With the full reduction in each block, a row's logits depend
only on H and are bitwise identical across batch sizes, row positions, and block
assignments on the NPU. The per-tile sums use the Ascend vector unit's fixed hardware
tree. The comparison against the PyTorch reference (`torch.mv`) is tolerance-based
per the reduction contract.

## Backward

`SM90LMHeadOp` backward flattens the leading dimensions of `hidden` and the output
gradient `dY`. It computes `dX = dY @ weight` and `dW = dY.T @ hidden_rows` with
a compensated FP32 reduction, preserving FP32 `dY` from `forward_fp32()`.
For BF16 hidden states and weights, `_C.det_gemm_rowwise_fwd_bf16` rounds
directly into the gradient tensor. Other supported dtypes and older rowwise
builds use `_C.det_gemm_rowwise_fwd_fp32` followed by a cast to the input dtype.

For aligned BF16 projections, WMMA reads the original weight layout for `dX`
and can consume a transposed `dY` view for `dW`. For FP32 `dY` and aligned BF16
weights, the scalar kernel converts the weights in registers. Each column
keeps its original thread assignment and reduction order.

In strict mode (the default), a missing row-wise FP32 symbol raises an error
when either gradient needs GEMM. Rebuild
the extension with `KERNEL_ALIGN_FORCE_SM90=1` to provide the required symbol.
Only explicit `RL_KERNEL_MODE=auto` permits older extensions to use
`_C.det_gemm_fwd` for ordinary `forward()` with BF16 `dY`, `hidden`, and `weight`.
That tree rounds intermediate reductions to BF16 and can change gradient bits.

An empty flattened batch (`M=0`) or vocabulary (`V=0`) returns the requested zero
gradients without invoking GEMM. For `grad_bias`, `lm_head_bias_gradient` sums adjacent
rows in a deterministic pairwise FP32 reduction on device and casts to the bias dtype.
Bias-only backward records `lm_head_bias_gradient` as the executed kernel in backward
provenance. `TritonLMHeadOp` uses the same bias reduction and preserves FP32 `dY`
from `forward_fp32()`. Both `matmul_fp32` for logits and `matmul_grad` for
gradients opt into the Triton kernel's `COMPENSATE` specialization. Compiled
CUDA kernels round gradients to BF16 at the final store. The interpreter and
other backends retain the PyTorch cast. General FP32 GEMM, canonical Triton
linear layers, and ROCm GEMM keep the original accumulation order.

`canonical_cuda_lm_head_fp32` and `canonical_row_lm_head` in
`rl_engine/ops/embedding/canonical_lm_head.py` provide bias-free LM-head projections
for an active canonical backward session, which reduces weight gradients in logical
row order across microbatches. The CUDA helper uses the SM90 FP32 forward and the same
rowwise gradient kernels as standalone backward. For Triton, pass the operator's
`forward_fp32` as `forward_op` and `TritonLMHeadOp.matmul_grad` as `matmul_op` so the
canonical backward uses the same compensation as the standalone LM head.

## Tests

```bash
python -m pytest -v \
  tests/ops/embedding/test_lm_head.py \
  tests/ops/embedding/test_qwen36_lm_head.py \
  tests/backends/ascend/test_lm_head_ascend.py
```

Covers fp32 correctness vs the fixed-K reference, precision-context safety, bf16/fp16
accuracy, output shape, bias semantics, Axis-A batch invariance, input purity, gradient
flow to `hidden` and `weight`, registry dispatch, and a GPU-only smoke test at the real
Qwen3-8B dimensions. The Ascend suite adds: contract-tolerance correctness vs the
reference (fp32/bf16/fp16, with and without bias), fp32-formula VJP backward, bitwise
batch invariance (batch sizes 1 vs {2,4,16,300}, row positions, multi-tile H=10000,
repeated runs), and NPU registry dispatch.

The Qwen3.6 suite covers H200 SM90 and Triton forward accuracy and batch invariance,
large output offsets, FP32 backward precision, empty dimensions, and canonical
gradient invariance. `benchmarks/operators/embedding/benchmark_qwen36_lm_head.py`
measures BF16 decode, prefill, and backward latency and GPU memory for full and
sharded vocabularies on Hopper.

## Implementation Files

- `rl_engine/reference/embedding/lm_head.py`
- `rl_engine/backends/cuda/embedding/lm_head.py`
- `csrc/cuda/embedding/embedding_lm_head_sm90.cu`
- `rl_engine/backends/shared/triton/embedding/lm_head.py`
- `rl_engine/backends/ascend/embedding/lm_head.py` — Ascend deterministic op
- `csrc/ascend/lm_head_ascend.asc` — Ascend C forward kernel
- `csrc/ascend/npu_module.cpp` — shared pybind entry for `rl_engine._C_npu`
- `rl_engine/ops/embedding/bias_gradient.py`
- `rl_engine/ops/embedding/canonical_lm_head.py`
- `rl_engine/runtime/registry.py`
- `tests/ops/embedding/test_lm_head.py`
- `tests/ops/embedding/test_qwen36_lm_head.py`
- `tests/backends/ascend/test_lm_head_ascend.py`
- `benchmarks/operators/embedding/benchmark_qwen36_lm_head.py`

# Fused LogP

Fused LogP computes selected token log probabilities from model logits. It targets RL
post-training workloads where repeated `log_softmax + gather` operations create memory
pressure at large group sizes.

## Entry Point

```python
from rl_engine.runtime.registry import kernel_registry

logp_op = kernel_registry.get_op("logp")
output = logp_op(logits, token_ids)

# Ascend extension: optional explicit active mask and row-chunk setting
output = logp_op(logits, token_ids, mask=mask, chunk_rows=chunk_rows)
```

The PyTorch native reference also exposes the Issue #108 interface:

```python
from rl_engine.reference.logprob.logp import NativeLogpOp

logp_ref = NativeLogpOp()
output = logp_ref.forward(logits, token_ids)
reference = logp_ref.forward_fp32(logits, token_ids)
```

`apply(...)` and `apply_fp32(...)` remain available as backward-compatible aliases.

## Backends

| Backend | Wrapper | Native symbol | Notes |
| --- | --- | --- | --- |
| CUDA SM90 | `FusedLogpSM90Op` | `_C.fused_logp_sm90` | Experimental TMA-oriented path for 2D contiguous bf16 logits on Hopper-class GPUs. It is disabled by default and requires `RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP=1`; otherwise the wrapper delegates to the CUDA generic fallback. |
| CUDA generic | `FusedLogpGenericOp` | `_C.fused_logp` | Generic compiled extension fallback. |
| ROCm generic | `FusedLogpGenericOp` | `_C.fused_logp` | Shared forward; backward uses the bounded row-chunked PyTorch path until the fused backward is validated on ROCm. |
| Ascend NPU | `FusedLogpAscendOp` | `_C_npu.fused_logp_ascend` / `_C_npu.fused_logp_ascend_with_lse` / `_C_npu.logprob_backward_ascend` | Batch-invariant Ascend C forward: two-pass (row max, then sum-exp) fp32 reduction with a fixed tile order, mirroring the CUDA deterministic kernel. Output is fp32; out-of-range targets yield 0.0. Backward is the deterministic fused Ascend C kernel (`logprob_backward_ascend` with `require_target_range=True`) reusing the saved per-row FP32 LSE: no full `[T, V]` FP32 logits workspace, out-of-range targets have zero VJP, ignored/masked rows are zero-filled without reading logits. Optional `mask` and `chunk_rows` on the wrapper. |
| PyTorch native | `NativeLogpOp` | None | PyTorch baseline/reference path. |

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `logits` | `[N, V]` | `bfloat16` for the experimental SM90 fast path; fp16/fp32 use generic fallback | Contiguous, on the target device for the experimental SM90 fast path. |
| `token_ids` / `labels` | `[N]` | `int32` on CUDA SM90, `int64` on CUDA generic and Ascend | Ascend moves labels to the logits device. |
| `mask` | same shape as `logits.shape[:-1]` | `torch.bool` | Optional Ascend active-token mask; inactive rows output `0` and receive zero gradient regardless of target/logits; broadcast masks are rejected. |
| `chunk_rows` | scalar int or `None` | Python int | Optional Ascend row-chunk setting for forward/backward; full vs chunked is bitwise identical. |
| Output | `[N]` | Backend-defined tensor dtype | One selected log probability per row. |

### Ascend deterministic backward

When gradients are disabled or logits do not require gradients, the wrapper
calls `fused_logp_ascend` directly for each row chunk without allocating LSE.
The native fallback applies the same mask and range checks before gathering.

The previous Ascend backward ran `torch.softmax(logits.float(), dim=-1)` on
the full `[N, V]` tensor (multiple full FP32 intermediates). It now uses the
shared deterministic fused Ascend C kernel `_C_npu.logprob_backward_ascend`
with the per-row FP32 LSE saved by `fused_logp_ascend_with_lse`.
Forward subtracts the row maximum before the log of the shifted sum.
For `abs(lse) >= 16`, backward recovers the centered normalizer with two extra
fixed-order row scans to avoid cancellation in the following formula.

```text
valid(n) = target[n] in [0, V) and target[n] != ignore_index (fused op uses
           require_target_range=True; the ignored sentinel is outside vocab)
dlogits[n, v] = valid(n) * grad_out[n] * (onehot(v == target[n]) - exp(logits[n, v] - lse[n]))
```

The kernel scans fixed ascending `TILE_LENGTH = 4096` vocab tiles in FP32 per
row, writes dLogits directly in the logits dtype with one RNE cast, uses
49,280 B (BF16) / 65,664 B (FP32) static UB per block and 0 B GM workspace.
Out-of-range targets follow the forward's constant-0 semantics (zero gradient);
ignored/masked rows are zero-filled without reading logits/LSE/upstream grad,
so non-finite ignored rows cannot contaminate dLogits. Full vs chunked rows
and batch/layout changes are raw-bit identical. First-order backward (grad
disabled) runs this kernel; with `create_graph=True` the wrapper saves the
original inputs, recomputes a differentiable FP32 softmax from the original logits
and evaluates `grad_out * (onehot - softmax)` in PyTorch so both `logits` and
`grad_out` dependencies survive for second-order derivatives (provenance
`backward_kernel = "torch_autograd_recompute"`). `last_run` tracks the latest call
on each thread. Earlier backward passes update only their own records.
The fallback records `native_fallback` without stale backward
fields. Zero-width vocab (`[*lead, 0]`) is rejected explicitly. The shared
vocabulary reduction and mask semantics are documented in
[Batch-Invariant LogP](batch-invariant-logp.md#target-logprob-chunkedfused-backward).

## Reference Semantics

```python
ref = torch.log_softmax(logits.float(), dim=-1)
ref = torch.gather(ref, dim=-1, index=token_ids.unsqueeze(-1).long()).squeeze(-1)
```

## Generic backward

The CUDA autograd path uses `_C.fused_logp_backward` when available. It computes
`dlogits = grad * (one_hot(target) - softmax(logits))` directly in the logits dtype,
without allocating a full FP32 softmax workspace. Invalid targets receive an exactly
zero gradient, including when their logits are fully masked.

The binding guards the logits device before making contiguous copies, allocating output,
and launching on that device's current stream. It restores the caller's selected device
on return. Vocabulary traversal uses 64-bit loop arithmetic, including the unrolled tail,
so a vocabulary up to the accepted `INT_MAX` limit cannot overflow the loop counter.

ROCm builds exclude the fused backward kernel and binding. The Python dispatch also
rejects that path on ROCm, including with an older extension that still exports the symbol.
ROCm and CUDA builds without the symbol use `fused_logp_backward_chunked`, with at most
`2**27` FP32 elements per workspace chunk (or one vocabulary row when larger). No ROCm
fused-backward build or runtime validation is claimed.

## Backward evidence (generic CUDA op)

[`report.json`](https://github.com/fusheng-ji/RL-Kernel/blob/6d6193d94a83266d5f5f62bb9d90fb3215716ee3/pr495/docs/usage/evidence/fused-logp-backward-b200/report.json) was written by
`benchmarks/fused_logp_backward_evidence.py --flash-attn-src <flash-attention checkout>` (now
`benchmarks/operators/logprob/fused_logp_backward_evidence.py`) from a clean tree at `f6d3a24`, on an otherwise idle B200 (torch 2.13.0+cu130, triton 3.7.1,
liger-kernel 0.8.4, fla-core 0.5.2, flash-attention `94e22c9`). V = 151936, BF16 logits.
These historical timing and memory measurements predate the device/indexing fixes.
The accuracy comparison in that report used different effective upstream gradients for
BF16-output and FP32-output candidates and is superseded by the review rerun below.

| 32768 rows | torch `log_softmax` + gather | chunked fallback | fused kernel | Liger CE | FLA CE | flash-attn CE (verl) |
|---|---|---|---|---|---|---|
| forward + backward | 44.0 ms | 59.4 ms | 27.2 ms | 15.8 ms | 7.1 ms | **6.2 ms** |
| backward only | 19.3 ms | 44.8 ms | 12.5 ms | 11.3 ms | 3.7 ms | **3.7 ms** |
| peak memory (incl. returned grad) | 55.6 GiB | 10.3 GiB | **9.3 GiB** | **9.3 GiB** | **9.3 GiB** | **9.3 GiB** |
| batch-size sweep, logp / `dlogits` differing (of 2232) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **92 / 92** | 0 / 0 |

- The CE columns are existing implementations of the same computation (logp = -loss of a
  per-token cross entropy). flash-attn's Triton `cross_entropy_loss` is the kernel verl's
  `logprobs_from_logits` calls when flash-attn is installed.
- flash-attn's and Liger's kernels are batch-invariant, need the same memory as the fused
  kernel, and are faster: flash-attn's by 4.4× forward + backward and 3.4× on the backward
  alone. FLA's is not batch-invariant: a few percent of rows change by one FP32 ulp with the
  batch size.
- The fused kernel requires no Triton or flash-attn dependency. The generic op's forward
  (`_C.fused_logp`) returns BF16 logp for BF16 logits, as does Liger CE; FLA and
  flash-attn CE return FP32.
- The batch-size sweep compares eight rows alone with the same rows at the front, middle and
  back of batches of every size 1..9 and 2^k-1 / 2^k / 2^k+1 up to 2048, over three seeds;
  `row_invariance` in the report (256 rows of a 4096-row batch) agrees.
- The corrected runner quantizes the upstream gradient to BF16 once, promotes it losslessly
  to FP32, and passes those same effective values to every candidate and one FP64 reference.
  It checks the effective gradient at each output boundary rather than changing the reference
  for each candidate. See the [review rerun](https://github.com/fusheng-ji/RL-Kernel/blob/6d6193d94a83266d5f5f62bb9d90fb3215716ee3/pr495/docs/usage/evidence/fused-logp-backward-b200/README.md)
  for corrected accuracy, train/rollout comparisons, and the reuse decision.

The [actual provider follow-up](https://github.com/fusheng-ji/RL-Kernel/blob/6d6193d94a83266d5f5f62bb9d90fb3215716ee3/pr495/docs/usage/evidence/fused-logp-backward-b200/provider-validation/README.md)
also compares the Vime training provider with the real vLLM sampler/WS2 adapter at
physical TP=1/2. A coordinated flash-attn CE scorer agrees at TP=1 but changes logp
and LSE at TP=2. The report separately records an existing chunk-invariance failure
in the WS2 PyTorch reference provider; same-batch training/rollout agreement does
not establish invariance under a change of chunking.

## Ascend input and device checks

Use integer target IDs. Both wrappers reject boolean, floating-point and
complex IDs before masking or conversion. The wrappers accept CPU IDs and
move them to the logits device. Direct extension calls require inputs and
any supplied output buffer on the same NPU. Each call selects the logits
device and restores the caller's device on return.

Unsupported NPU dtypes raise in strict mode. Otherwise the wrapper records
the native fallback and respects `chunk_rows`. Inactive rows with non-finite
logits contribute zero to the selected log probability and its gradient.

## Tests

```bash
python -m pytest tests/ops/logprob/test_logp.py -q
python -m pytest tests/backends/cuda/test_fused_logp_chunked_backward.py -q
python -m pytest tests/benchmarks/test_fused_logp_provider_evidence.py -q
python -m pytest tests/ops/test_op_accuracy.py -q
```

`tests/ops/logprob/test_logp.py` covers the PyTorch reference contract, dtype behavior,
backward-compatible aliases, batch invariance, and registry dispatch. The existing
operator accuracy tests continue to validate native/CUDA fused API compatibility.
`tests/backends/cuda/test_fused_logp_chunked_backward.py` covers the fused backward,
bounded fallback workspace, invalid targets, batch invariance, multi-GPU device/stream
handling, `INT_MAX` loop arithmetic, and ROCm fallback dispatch.

## Implementation Files

- `rl_engine/runtime/registry.py`
- `rl_engine/reference/logprob/logp.py` — PyTorch native reference
- `rl_engine/backends/cuda/logprob/logp.py` — CUDA fused LogP (SM90 + generic)
- `rl_engine/backends/ascend/logprob/logp.py` — Ascend deterministic op
- `csrc/bindings/ops.cpp`
- `csrc/cuda/logprob/fused_logp_kernel.cu`
- `csrc/cuda/logprob/fused_logp_sm90.cu`
- `csrc/cuda/logprob/deterministic_logp_kernel.cu` — CUDA deterministic kernel (reference reduction)
- `csrc/ascend/fused_logp_ascend.asc` — Ascend C forward kernel (optional LSE output)
- `csrc/ascend/batch_invariant_logp_ascend.asc` — shared deterministic fused backward kernel
- `csrc/ascend/npu_module.cpp` — shared pybind entry for `rl_engine._C_npu`
- `tests/ops/logprob/test_logp.py`
- `tests/backends/ascend/test_logp_ascend.py` — Ascend correctness + batch-invariance tests
- `tests/backends/ascend/test_target_logprob_ascend.py` — Ascend backward/mask/chunk tests

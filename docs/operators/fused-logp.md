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

## Tests

```bash
python -m pytest tests/ops/logprob/test_logp.py -q
python -m pytest tests/ops/test_op_accuracy.py -q
```

`tests/ops/logprob/test_logp.py` covers the PyTorch reference contract, dtype behavior,
backward-compatible aliases, batch invariance, and registry dispatch. The existing
operator accuracy tests continue to validate native/CUDA fused API compatibility.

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

# Fused LogP

Fused LogP computes selected token log probabilities from model logits. It targets RL
post-training workloads where repeated `log_softmax + gather` operations create memory
pressure at large group sizes.

## Entry Point

```python
from rl_engine.runtime.registry import kernel_registry

logp_op = kernel_registry.get_op("logp")
output = logp_op(logits, token_ids)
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
| Ascend NPU | `FusedLogpAscendOp` | `_C_npu.fused_logp_ascend` | Batch-invariant Ascend C forward: two-pass (row max, then sum-exp) fp32 reduction with a fixed tile order, mirroring the CUDA deterministic kernel. Output is fp32, matching `DeterministicLogpCUDAOp`'s contract; out-of-range targets yield 0.0. |
| PyTorch native | `NativeLogpOp` | None | PyTorch baseline/reference path. |

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `logits` | `[N, V]` | `bfloat16` for the experimental SM90 fast path; fp16/fp32 use generic fallback | Contiguous, on the target device for the experimental SM90 fast path. |
| `token_ids` / `labels` | `[N]` | Converted to `int32` | Same logical device as `logits`. |
| Output | `[N]` | Backend-defined tensor dtype | One selected log probability per row. |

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

## Sequence-parallel (SP/CP) wrapper

`SPLogpOp` (`rl_engine/reference/logprob/sp.py`) adapts any fused logp backend to
long-sequence token sharding without changing its kernel, dtype or backend selection:

```python
from rl_engine.reference.logprob import SPLogpOp

wrapper = SPLogpOp(
    op,  # any fused logp backend instance
    sp_group=cp_group,
    token_shard_bounds=((0, s0), (s0, S)),  # half-open per-rank token ranges
    seq_dim=-2,
)
logp = wrapper(local_logits, local_ids)  # [B, local_S, V], [B, local_S] -> [B, local_S]
```

- The wrapper returns the local shard only (`[..., local_S]`); it launches no
  collective and preserves the leading shape for
  `sp_masked_mean(..., token_shard_bounds=..., seq_dim=1)`, which gathers shards
  in rank order and keeps only the local shard connected to autograd.
- `token_shard_bounds` is optional (rank-indexed contiguous half-open ranges,
  as in #1253): when provided, the local sequence length is checked against
  the declared range; when omitted, the wrapper launches no collective and
  leaves cross-rank shape validation to `sp_masked_mean`. `sp_group=None` is a
  transparent passthrough.
- Numerical contract (issue #110): for a given backend, local-shard results and
  their autograd gradients must match the corresponding rows of the single-GPU
  result bitwise. Parameters shared across SP ranks must be SUM-reduced by the
  engine, matching the #1253 convention.
- No loss-mask / `ignore_index` handling is added; padded rows remain the loss
  side's responsibility. Cross-rank error propagation follows
  `_propagate_sp_error` at the caller.

## Tests

```bash
python -m pytest tests/ops/logprob/test_logp.py -q
python -m pytest tests/backends/cuda/test_fused_logp_chunked_backward.py -q
python -m pytest tests/benchmarks/test_fused_logp_provider_evidence.py -q
python -m pytest tests/ops/test_op_accuracy.py -q
python -m pytest tests/distributed/cp/test_sp_logp.py -q
```

`tests/ops/logprob/test_logp.py` covers the PyTorch reference contract, dtype behavior,
backward-compatible aliases, batch invariance, and registry dispatch. The existing
operator accuracy tests continue to validate native/CUDA fused API compatibility.
`tests/backends/cuda/test_fused_logp_chunked_backward.py` covers the fused backward,
bounded fallback workspace, invalid targets, batch invariance, multi-GPU device/stream
handling, `INT_MAX` loop arithmetic, and ROCm fallback dispatch.
`tests/distributed/cp/test_sp_logp.py` covers `SPLogpOp` shard validation (CPU plus
2-rank gloo) and, on GPU hosts with NCCL, SP=2/SP=4 forward + backward bitwise
equivalence against the single-GPU result, the shared-weight gradient SUM contract,
and the end-to-end `sp_masked_mean` loss.

## Implementation Files

- `rl_engine/runtime/registry.py`
- `rl_engine/reference/logprob/logp.py` — PyTorch native reference
- `rl_engine/reference/logprob/sp.py` — SP/CP wrapper for fused logp backends (issue #110)
- `rl_engine/backends/cuda/logprob/logp.py` — CUDA fused LogP (SM90 + generic)
- `rl_engine/backends/ascend/logprob/logp.py` — Ascend deterministic op
- `csrc/bindings/ops.cpp`
- `csrc/cuda/logprob/fused_logp_kernel.cu`
- `csrc/cuda/logprob/fused_logp_sm90.cu`
- `csrc/cuda/logprob/deterministic_logp_kernel.cu` — CUDA deterministic kernel (reference reduction)
- `csrc/ascend/fused_logp_ascend.asc` — Ascend C forward kernel
- `csrc/ascend/npu_module.cpp` — shared pybind entry for `rl_engine._C_npu`
- `tests/ops/logprob/test_logp.py`
- `tests/backends/ascend/test_logp_ascend.py` — Ascend correctness + batch-invariance tests

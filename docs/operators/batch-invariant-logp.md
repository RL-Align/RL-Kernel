# Batch-Invariant LogP

Batch-Invariant LogP computes selected token log-probabilities from already
materialized logits:

```text
out[row] = logits[row, target_ids[row]] - logsumexp(logits[row, :])
```

It targets RL post-training paths where policy log-probs are compared across
different packing, padding, and batch layouts. The key contract is
batch-invariance: for a fixed row of logits and target id, the result must not
change when that row is evaluated alone, at a different batch position, or with
different neighboring rows.

Unlike `linear_logp`, this operator does not fuse the LM-head projection. It
takes `[*, V]` logits as input and returns one selected log-probability per row.

## Entry Point

```python
from rl_engine.runtime.registry import kernel_registry

batch_invariant_logp = kernel_registry.get_op("batch_invariant_logp")

logp = batch_invariant_logp(
    logits,       # [B, T, V] or [N, V], differentiable
    target_ids,   # [B, T] or [N], int
    ignore_index=-100,
    validate=False,  # Triton fast path; use True to debug-check target range
    mask=None,    # optional explicit bool active-token mask, same shape as logits[:-1]
    chunk_rows=None,  # optional row-chunk size for forward/backward (None = full)
)                # -> [B, T] or [N], float32

logp.sum().backward()  # gradients flow into logits only

# Ascend diagnostics / direct chunked backward:
logp, lse = batch_invariant_logp.forward_with_lse(logits, target_ids, mask=mask, chunk_rows=chunk_rows)
dlogits = batch_invariant_logp.backward_chunked(logits, target_ids, grad_logp, mask=mask, chunk_rows=chunk_rows)
```

## Backends

| Backend | Wrapper | Status |
| --- | --- | --- |
| CUDA (SM90 TMA) | `BatchInvariantLogpSM90Op` | Hopper TMA online-softmax forward. |
| CUDA / ROCm (Triton) | `TritonBatchInvariantLogpOp` | Triton online-softmax forward and tile-wise backward. Requires a GPU tensor. |
| Ascend NPU | `BatchInvariantLogpAscendOp` | Ascend C two-pass forward (fixed ascending `TILE_LENGTH=4096` fp32 vocab tiles) + deterministic fused Ascend C backward (`_C_npu.logprob_backward_ascend`), optional row chunks and explicit mask; BF16/FP32 (FP16 falls back to native). Output and LSE are FP32. |
| PyTorch native | `NativeBatchInvariantLogpOp` | FP32 reference path; CPU fallback and Triton-less fallback. |

Current dispatch:

```text
CUDA (Hopper, SM90 kernel compiled): CUDA (SM90 TMA) -> Triton -> PyTorch
CUDA / ROCm (otherwise):             Triton -> PyTorch
Ascend NPU:                          Ascend C kernel -> PyTorch native
CPU:                                 PyTorch
```

The SM90 backend is hardware-gated: it is only inserted at the front of the
CUDA priority list when the extension exposes `_C.batch_invariant_logp_sm90`
(built with `KERNEL_ALIGN_FORCE_SM90=1`) on an SM90 device. On any other build
or device, dispatch is unchanged (Triton -> PyTorch).

## Tensor Parallel

`VocabParallelLogprobOp`
(`rl_engine/reference/logprob/vocab_parallel_logp.py`)
**TP=1, TP=2, and TP=4 produce bit-identical results.**

The backends above are single-shard (TP=1) references and do not yet export vocab-domain
LSE or carry vocab-shard metadata, so they are declared incompatible with strict WS2
requests instead of being selected as a silent fallback. The contract objects are
documented in `rl_engine.contracts.operators.logprob`.

The TP-aware implementation uses the following fixed-order construction:

1. Split the padded vocabulary into `num_vocab_tiles` fixed tiles.
2. Each rank computes fp32 `(max, sumexp)` for the tiles it owns. Every tile
   is reduced as the same contiguous `[n, tile]` shape, on any rank.
3. All tile partials are shared with `all_gather`. The collective only moves
   bytes; it never does math, so it cannot round anything.
4. Every rank merges all tiles in the same fixed order, over the same
   `[n, num_vocab_tiles]` shape. `LSE = M + log(sum(s_t * exp(m_t - M)))`.
5. The target logit is copied from the rank that owns it (never summed).
6. `logp = target_logit - LSE`. Inactive rows become `0.0`.

Usage goes through the contract-aware entry point:

```python
from rl_engine.runtime.registry import kernel_registry

result = kernel_registry.get_logprob_op(contract)   # LogprobContract from
op = result.op                                      # rl_engine.contracts.operators.logprob
logp, lse = op(local_logits, target_ids, contract=contract, tp_group=tp_group)
```

### Vime CP=2 runtime provider

The optional Vime adapter is owned by RL-Kernel and can be selected without
patching Megatron or vLLM:

```text
--linear-logp-provider rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider.provider
--linear-logp-provider-mode strict
```

Vime passes the local `[T, V_local]` logits, shifted targets, TP subgroup,
and CP row-ownership metadata. The provider builds the same `LogprobContract`
used by the distributed report, dispatches the explicit
`pytorch-vocab-parallel-logp-ws2` backend, and returns selected logp as `[T, 1]`.
When entropy is requested, it uses the same fixed TP-rank order and returns
full-vocabulary entropy for the existing loss surface. CP rank/layout are
recorded in provenance and never participate in the vocabulary LSE merge.

The provider fails closed for undeclared real/padded vocabulary sizes, TP/CP
metadata mismatches, unsupported top-p replay masks, and backend fallback.
`auto` mode may then use Vime's native path; `strict` mode reports the
configuration error. This adapter does not import Vime.

## Benchmarks

`benchmarks/operators/logprob/benchmark_batch_invariant_logp.py` compares Native, Triton, and the
CUDA SM90 backend (forward latency and peak VRAM across a vocab sweep, bf16):

```bash
python benchmarks/operators/logprob/benchmark_batch_invariant_logp.py
python benchmarks/operators/logprob/benchmark_batch_invariant_logp.py --configs "4096,128256;8192,151936"
```

The CUDA column is only shown when the SM90 kernel is compiled in; otherwise the
benchmark reports Native vs Triton only.

### Measured results

Environment: NVIDIA H200 (Hopper, SM90, cc 9.0), CUDA 12.8 / `nvcc` 12.8.93,
PyTorch 2.11.0+cu128, `KERNEL_ALIGN_FORCE_SM90=1`. dtype bf16, 20 iters + 5
warmup. "MB" is peak extra device memory above baseline. Both tables are
reproduced by `benchmarks/operators/logprob/benchmark_batch_invariant_logp.py --backward`.

**Forward**

| shape (N x V) | native ms | triton ms | cuda ms | cuda vs native | cuda vs triton | native MB | triton MB | cuda MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 x 32768 | 1.355 | 0.148 | 0.091 | 14.9x | 1.63x | 1536 | 0 | 0 |
| 4096 x 128256 | 5.011 | 0.567 | 0.324 | 15.5x | 1.75x | 6012 | 0 | 0 |
| 4096 x 151936 | 5.961 | 0.669 | 0.384 | 15.5x | 1.74x | 7122 | 0 | 0 |
| 8192 x 128256 | 9.991 | 1.056 | 0.597 | 16.7x | 1.77x | 12024 | 0 | 0 |

**Forward + backward**

| shape (N x V) | native ms | triton ms | cuda ms | cuda vs native | cuda vs triton | native MB | triton MB | cuda MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 x 32768 | 3.400 | 0.305 | 0.242 | 14.1x | 1.26x | 1536 | 256 | 256 |
| 4096 x 128256 | 12.581 | 1.117 | 0.871 | 14.5x | 1.28x | 6012 | 1002 | 1002 |
| 4096 x 151936 | 14.943 | 1.319 | 1.032 | 14.5x | 1.28x | 7122 | 1188 | 1188 |
| 8192 x 128256 | 25.036 | 2.144 | 1.684 | 14.9x | 1.27x | 12024 | 2004 | 2004 |

- Forward: ~1.7x vs Triton, ~15x vs native, with ~0 extra VRAM — the vocab is
  reduced to per-row scalars, so no `[N, V]` intermediate is materialized.
- Forward + backward: ~1.27x vs Triton, ~14x vs native, with memory equal to
  Triton. The backward's `[N, V]` cost is `grad_logits` itself (one gradient per
  input logit, unavoidable for any backend); the streamed backends avoid native's
  extra `[N, V]` `softmax` / `log_softmax` intermediates by recomputing from the
  saved per-row `lse`.

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `logits` | `[N, V]` / `[B, T, V]` / `[*lead, V]` | fp32 / fp16 / bf16 | Differentiable input; last dimension is vocab. |
| `target_ids` | `[N]` / `[B, T]` / `[*lead]` | int | Same leading shape as `logits`; non-ignored values in `[0, V)`. |
| `ignore_index` | scalar int | Python int | Default `-100`. Ignored rows output zero and receive zero gradient. |
| `mask` | `[*lead]` | `torch.bool` | Optional Ascend extension. Same shape as `target_ids`, on the logits device; broadcast masks are rejected. Inactive rows are the authority and may hold arbitrary targets; they output exact `0` and receive exact zero gradient. Active rows must not equal `ignore_index` (checked with `validate=True`; with `validate=False` any row whose target equals `ignore_index` is still treated as ignored by the kernel sentinel) and must lie in `[0, V)`. |
| `chunk_rows` | scalar int or `None` | Python int | Optional Ascend extension. Splits rows into ascending chunks for forward/backward; `None` uses one full launch. Each row keeps its fixed vocab tile sequence, so full and chunked results are bitwise identical. |
| Output | `[N]` / `[B, T]` / `[*lead]` | float32 | Selected log-probability per row. |

`target_ids` is integer and non-differentiable. Gradients flow only into
`logits`.

### Target-logprob chunked/fused backward

The previous Ascend backward (`_batch_invariant_logp_backward`) allocated a
full-size `[T, V]` FP32 workspace (`torch.empty_like(logits_2d, dtype=torch.float32)`)
and evaluated `exp(logits - lse)` across the whole tensor. The Ascend NPU path
now calls `_C_npu.logprob_backward_ascend` instead:

```text
dlogits[n, v] = valid(n) * grad_out[n] * (onehot(v == target[n]) - exp(logits[n, v] - lse[n]))
```

- **Fixed vocabulary rule**: forward accumulates row max
  and `sum(exp(x - max))` in FP32 over fixed ascending vocab tiles of
  `TILE_LENGTH = 4096` elements, with the tile-local hardware reduction tree
  fixed per tile and `lse = max + log(sum)`. Backward consumes the saved FP32
  per-row `lse`; each element is evaluated in FP32 in the same fixed ascending
  tile order and cast once with round-to-nearest-even to the logits dtype.
  Forward computes `(selected - max) - log(sum)` before rounding the absolute
  LSE. When `abs(lse) >= 16`, FP32 spacing reaches 2^-19. Backward then repeats
  the two fixed-order scans in UB to recover the centered normalizer. If the
  recomputed absolute LSE matches the saved value, it uses
  `exp((x - max) - log(sum))`. A different supplied LSE overrides the statistic.
  The ordinary path for smaller LSE values requires only one backward scan.
  A vocab-chunked / TP implementation
  must merge `(max, sumexp)` partials in fixed ascending global tile/shard
  order (`M = max(m); S = sum(s * exp(m - M)); LSE = M + log(S)`), never average
  per-shard LSE; padding/ignored columns contribute `-inf`/`0`, and the active
  mask is per token, never per vocabulary column.
- **Memory**: each row is processed end-to-end by one AI-core block inside UB
  (static UB per block: 49,280 B for BF16, 65,664 B for FP32) and the output
  dLogits is written directly in the logits dtype. GM workspace is 0 bytes
  beyond the required output gradient; no persistent full `[T, V]` FP32 logits
  workspace exists. `chunk_rows` additionally feeds row slices into the same
  kernel with an `out=` slice, so chunked mode adds no chunk output buffer.
  The binding rejects output overlap with logits, target, LSE or upstream grad.
  The backward UB budget includes 16,384 bytes of reduction scratch and
  a 32-byte scalar buffer even when the centered path is inactive.
- **Direct backward** works under `torch.no_grad()` on the native fallback.
  A detached LSE supplies the value while the gradient through the row
  normalizer is recomputed. A differentiable LSE keeps its own graph.
- **Ignored/masked rows**: zero-filled without reading logits, `lse`, or the
  upstream gradient, so non-finite logits with NaN/Inf upstream on ignored rows
  cannot contaminate dLogits. This is stronger than the legacy PyTorch formula,
  where `0 * NaN` could leak. Active rows with non-finite logits yield non-finite
  LSE and must be rejected by the caller (`ws1.json`
  `chain_logprob_aggregates.nan_inf_policy = hard_fail`).
- **Higher-order autograd**: ordinary first-order backward (grad disabled) runs
  `logprob_backward_ascend` on the saved per-row LSE. The autograd wrapper saves
  the original input tensors; when backward runs with grad enabled
  (`create_graph=True`), it recomputes a differentiable softmax from the
  original logits (`torch.softmax` over active rows) and evaluates
  `grad_out * (onehot - softmax(logits))` in FP32 with PyTorch ops, preserving
  graph edges to both `logits` and `grad_out` for second-order derivatives.
  `backward_chunked` takes the same differentiable path when grad is enabled
  and any of `logits`, `grad_logp` or an explicit `lse` requires grad; otherwise
  the plain direct/kernel fast path is used. Provenance records
  `backward_kernel = "torch_autograd_recompute"` for this path.
- **Provenance**: `last_run` refers to the latest call on the current thread.
  Each backward updates only its own forward record, even if a later call
  has replaced `last_run`. Forward records `forward_kernel`, `forward_rows`,
  `forward_chunk_rows`, `forward_chunks`, `forward_dtype` (also from
  `forward_with_lse`, which clears stale backward fields); backward records
  `backward_kernel`, `backward_rows`, `backward_chunk_rows`, `backward_chunks`,
  `backward_dtype`, `backward_require_target_range`. Fallback paths record
  `native_fallback` and never retain another path's fields.
- **Determinism**: every row is independent and processed with a fixed tile
  sequence; rows are strided over `MAX_BLOCKS = 128` blocks with per-pipe
  `SetFlag`/`WaitFlag` (no `SyncAll`, no atomics). Repeated runs, batch
  position/size (including >128 rows), padding/permutation (restored by logical
  token), and `chunk_rows` settings produce raw-bit `bit_mismatch_count = 0`
  for selected logp, LSE, and dLogits (see the Ascend regression tests).
- **Semantics and loss denominator**: the op returns per-token logp and accepts
  per-token `grad_logp`; it defines no loss reduction denominator. Repository
  callers divide by the active-token count with a zero-count guard
  (`rl_engine/models/qwen3/reference.py::_masked_loss` uses
  `mask.sum().clamp_min(1)`; `rl_engine/reference/definitions.py::masked_mean`
  uses `active_token_count.clamp_min(1e-8)`), while
  `ws1.json chain_logprob_aggregates.empty_active_token_set = hard_fail` for
  chain-level aggregate metrics. All-ignored input is valid for the op:
  selected logp and dLogits are exact `0`, LSE is still computed for finite
  logits, and the valid-token count is `0`. The caller supplies per-token upstream gradients
  and must guard against zero active tokens when averaging the loss.
- **Validation**: shape/dtype/device checks raise explicit `ValueError`; mask
  broadcast is unsupported and rejected; `validate=True` rejects active targets
  outside `[0, V)` and active `target == ignore_index` (inactive targets are
  never validated). `ignore_index` colliding with the real vocabulary is
  rejected by the WS2 `LogprobContract`; the WS1 op uses the value only as the
  ignore sentinel. `chunk_rows` must be a positive integer or `None`. Zero-width
  vocab (`[*lead, 0]`) is rejected with `ValueError` in Python and
  `TORCH_CHECK` in the C++ backward (zero rows with `V > 0` remain legal).
  `backward_chunked` validates an explicit `lse` shape before selecting the NPU
  or fallback path, and the native fallback applies the same
  `grad * (onehot - exp(logits - lse))` formula with the supplied `lse`.


## Reference Semantics

For non-ignored rows:

```python
logits_2d = logits.reshape(-1, logits.size(-1)).float()
target_1d = target_ids.reshape(-1).long()

log_probs = torch.log_softmax(logits_2d, dim=-1)
selected = torch.gather(
    log_probs,
    dim=-1,
    index=target_1d.unsqueeze(-1),
).squeeze(-1)

out = selected.reshape(target_ids.shape)
```

For ignored rows:

```text
target_ids[row] == ignore_index
out[row] = 0.0
grad_logits[row, :] = 0.0
```

Non-ignored target ids outside `[0, V)` are invalid. In particular,
`target=-1` is invalid unless `ignore_index=-1`.

The PyTorch native backend validates target ranges by default. The Triton
backend defaults to `validate=False` to avoid CUDA stream synchronization in
training hot paths. Use `validate=True` during debugging or in tests when
calling the Triton backend with untrusted targets.

## Batch-Invariance

The operator is designed so each row is computed independently:

- The PyTorch path reshapes to `[N, V]` and applies row-wise reductions.
- The Triton forward uses `grid=(num_tokens,)`, so one program owns exactly one
  row.
- Triton vocab traversal uses a fixed `_BLOCK_V=1024` and does not autotune by
  batch size.
- Triton forward scans vocab tiles left-to-right using online logsumexp.
- Triton backward uses `grid=(num_tokens, vocab_tiles)` and writes one row tile
  per program. It reuses the forward-saved per-row `lse`, so no backward
  reduction crosses row boundaries.
- No atomic writes are used.

These constraints ensure the result for a row depends only on that row's logits
and target id, not on batch size, row position, or neighboring rows.

## Accuracy

Both backends accumulate reductions in float32 and return float32 outputs. Tests
compare against `torch.log_softmax(...).gather(...)` with dtype-appropriate
tolerances:

```text
fp32 forward: atol around 1e-5
fp16/bf16 forward: atol around 1e-4
fp16/bf16 backward: checked against fp32 reference with relaxed tolerance
```

CPU-vs-CUDA comparisons use tolerance-based checks; batch-invariance checks
within the same backend use exact equality where appropriate.

## Minimal Example

```python
import torch

from rl_engine.runtime.registry import kernel_registry

op = kernel_registry.get_op("batch_invariant_logp")

logits = torch.randn(2, 4, 300, device="cuda", dtype=torch.bfloat16)
target_ids = torch.randint(0, 300, (2, 4), device="cuda")
target_ids[0, 0] = -100

out = op(logits, target_ids, ignore_index=-100)
assert out.shape == target_ids.shape
assert out.dtype == torch.float32
assert out[0, 0].item() == 0.0

out.sum().backward()
```

## Ascend input and device checks

Use integer target IDs. Both wrappers reject boolean, floating-point and
complex IDs before masking or conversion. The wrappers accept CPU IDs and
move them to the logits device. Direct extension calls require inputs and
any supplied output buffer on the same NPU. Each call selects the logits
device and restores the caller's device on return.

Unsupported NPU dtypes raise in strict mode. Otherwise the wrapper records
the native fallback and respects `chunk_rows`. Inactive rows with non-finite
logits contribute zero to the selected log probability and its gradient.
The diagnostic LSE still reports the original row's normalizer.

## Tests

```bash
python -m pytest tests/ops/logprob/test_batch_invariant_logp.py -q -rs
python -m pytest tests/backends/ascend/test_target_logprob_ascend.py -q
```

The Ascend suite compares output/LSE/dLogits with an independent CPU
FP64 oracle over the same input bits, covers mixed/all-ignored and explicit-mask
semantics, target edge/duplicate/out-of-range cases, non-finite ignored rows,
explicit validation errors, repeated-run/batch/permutation/chunk raw-bit
invariance, full-vs-chunked bitwise equality, new-vs-legacy full-workspace
contract accuracy, and real-vocab `V=248320` `T=1/7/128` coverage.

All backends (Native, Triton) are tested in a single file. Coverage includes:
correctness, leading-shape preservation, batch-invariance (bitwise), validation,
ignore-index behavior, backward correctness, CUDA smoke cases, registry
dispatch, and Triton-specific fp32/fp16/bf16 correctness, large vocab, backward
gradient batch-invariance, and ignored-row zero gradients.

Triton tests skip when Triton or CUDA is unavailable. On Windows, run via
WSL/Linux with CUDA.

## Implementation Files

- `rl_engine/reference/logprob/batch_invariant_logp.py`
- `rl_engine/backends/shared/triton/logprob/batch_invariant_logp.py`
- `rl_engine/backends/cuda/logprob/batch_invariant_logp.py`
- `csrc/cuda/logprob/batch_invariant_logp_kernel_sm90.cu`
- `rl_engine/runtime/registry.py`
- `tests/ops/logprob/test_batch_invariant_logp.py`
- `benchmarks/operators/logprob/benchmark_batch_invariant_logp.py`
- `rl_engine/reference/logprob/vocab_parallel_logp.py`
- `rl_engine/contracts/operators/logprob.py`
- `tests/distributed/tp/test_vocab_parallel_logp.py`
- `rl_engine/backends/ascend/logprob/batch_invariant_logp.py` — Ascend wrapper, mask/chunk API
- `csrc/ascend/batch_invariant_logp_ascend.asc` — Ascend C forward + deterministic fused backward
- `csrc/ascend/fused_logp_ascend.asc` — Ascend C fused logp forward with optional LSE
- `csrc/ascend/npu_module.cpp` — shared pybind entry for `rl_engine._C_npu`
- `rl_engine/_C_npu.pyi` — extension type stubs
- `tests/backends/ascend/test_target_logprob_ascend.py` — Ascend regression suite

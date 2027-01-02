# Standard Softmax Attention

The attention operator is the reduction core of the Qwen3/Llama transformer block. It is a
**WS1 ground-truth reference** (issue #108): a pure-PyTorch, fp32-accumulating definition of
the "correct answer" that downstream fused CUDA/Triton attention kernels (FlashAttention and
friends) are validated against.

- **`NativeAttentionOp`**: `out = softmax(Q Kᵀ · scale + masks) @ V` — a hand-written naive
  softmax with a **fixed reduction order**, deliberately **not**
  `F.scaled_dot_product_attention` / flash / mem-efficient attention (whose reduction order
  is unspecified and would break the batch-invariance contract).

This op covers **only** the softmax attention. Qwen3's QK-Norm and RoPE are applied *before*
the call (see the chain), so the `q`, `k` passed in are already normalized and rotated.

```text
q --\
k ----softmax(QKᵀ/√d + mask)·V--> out
v --/
```

## Entry Point
```python
from rl_engine.runtime.registry import kernel_registry

attn = kernel_registry.get_op("attention")

# Prefill: Sq == Skv ; Decode: Sq < Skv (one/few new queries against the full cache)
out = attn(q, k, v, causal=True)                          # [B, 32, Sq, 128]
out = attn(q, k, v, causal=True, scale=1.0 / 128 ** 0.5)  # explicit scale
out = attn(q, k, v, causal=False, key_padding_mask=mask)  # mask: [B, Skv] bool, True = keep
```

The op exposes the WS1 dual-path contract:

- `forward(...)` — computes in the input dtype, returns the input dtype (Axis-B accuracy
  candidate / dtype-behavior path).
- `forward_fp32(...)` — upcasts to fp32, accumulates in fp32, returns fp32 (the ground-truth
  golden path). It disables autocast and TF32 so it stays a true fp32 reference regardless of
  the caller's ambient precision context.

> **Not the same as `"attn"`.** `kernel_registry.get_op("attn")` resolves to the production
> SDPA fallback (`PYTORCH_ATTN`); this ground-truth op is registered separately under
> `"attention"` (`PYTORCH_NATIVE_ATTENTION`). The two do not overlap.

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| PyTorch fallback | `NativeAttentionOp` | None | fp32 ground-truth reference; CPU and any GPU. |
| CUDA deterministic | `DeterministicAttentionOp` | `_C.deterministic_attention_forward/backward` | Batch-invariant CUDA implementation (issue #147). |
| Ascend NPU deterministic | `DeterministicAttentionAscendOp` | `_C_npu.deterministic_attention_ascend` | Batch-invariant Ascend C implementation (issue #147). |

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `q` | `[B, Hq, Sq, D]` | float (fp16/bf16/fp32) | Qwen3-8B: `Hq=32`, `D=128`. |
| `k` | `[B, Hkv, Skv, D]` | float | Qwen3-8B: `Hkv=8` (GQA). `Hq` must be divisible by `Hkv`. |
| `v` | `[B, Hkv, Skv, D]` | float | Same head/seq layout as `k`. |
| `causal` | — | bool (kw, default `True`) | Upper-triangular mask at offset `Skv - Sq + 1`. |
| `scale` | — | float or `None` (kw) | `None` → `1/sqrt(D)` = `1/√128`. An explicit value (incl. `0.0`) is used verbatim. |
| `key_padding_mask` | `[B, Skv]` | bool or `None` (kw) | `True` = valid / keep, `False` = padding → that key column set to `-inf`. |
| output | `[B, Hq, Sq, D]` | `forward`: input dtype · `forward_fp32`: float32 | Heads precede seq (`[B, H, S, D]`). |

**GQA** (`Hq=32`, `Hkv=8`, group `g=4`): each KV head is replicated `g` times with
`repeat_interleave(g, dim=1)` (not `repeat`), so query head `h` maps to KV head `h // g`.

**Causal offset** `Skv - Sq + 1` anchors the queries to the end of the sequence, so a single
expression is correct for both prefill (`Sq == Skv`) and decode (`Sq < Skv`, one query sees
the whole cache).

Pure function — no randomness, no in-place mutation; device follows the inputs. `forward(...)`
preserves the input dtype, while `forward_fp32(...)` always returns fp32. Masks are built on
the inputs' device.

## Dispatch Behavior

`kernel_registry.get_op("attention")` resolves through the `OpBackend` priority map. On
`cuda` the priority is:

1. `CUDA_DETERMINISTIC_ATTENTION` — `DeterministicAttentionOp` (batch-invariant, fixed-order).
2. `PYTORCH_NATIVE_ATTENTION` — `NativeAttentionOp` (fallback).

On `npu` the priority is:

1. `ASCEND_DETERMINISTIC_ATTENTION` — `DeterministicAttentionAscendOp` (batch-invariant,
   fixed-order Ascend C forward; bf16/fp16 inputs, head dim 128).
2. `PYTORCH_NATIVE_ATTENTION` — `NativeAttentionOp` (fallback).

The Ascend kernel implements the same algorithm as the Triton reference and the CUDA op:
every `(b, q_head, row)` is processed end-to-end by exactly one AI-core block, streaming the
keys in a fixed 64-key tile order with a two-pass (max, then sum-exp + P·V) reduction. There
is **no split-K** and no second-pass merge of per-split `(m, l, u)` summaries, so the
reduction tree for a row depends only on `Skv`, `D` and the masks — never on batch size or
block assignment. The backward recomputes the native reference forward under autograd
(Triton is unavailable on NPU), matching the Triton op's portable backward.

Calling it (`__call__` -> `forward(...)`) computes in the input dtype; `forward_fp32(...)` is
the explicit fp32 golden path (NativeAttentionOp only). The production `"attn"` op_type
(SDPA-based `PYTORCH_ATTN`, FlashAttention, etc.) is a separate dispatch chain and is unaffected.

### WS2 CP-aware dispatch

WS2 distributed callers use a separate contract-aware entry point,
`kernel_registry.get_attention_op(contract)`. It validates explicit TP/CP ownership, fixed
`(out, lse)` merge semantics, causal or packed-sequence offsets, and decode KV-cache identity
before selecting a backend. Legacy `get_op("attention")` behavior remains unchanged.

Existing WS1 implementations do not yet export attention-domain LSE or implement deterministic
CP merge, so they are declared incompatible with strict WS2 requests instead of being selected as
a silent fallback. See [WS2 CP-aware Attention contract](../contracts/ws2-cp-attention-contract.md).

Split-KV is part of that contract rather than a recorded backend extra. Strict runs allow
`disabled` or a fixed logical KV chunk size, and must export the actual per-CP-owner block
boundaries, FP32 `(out, lse)` merge order, final downcast point, backend, and fallback reason.
Runtime-selected `auto` plans are diagnostic only unless both training and rollout export and
validate the same actual plan.

The rank-aware drift benchmark can emit a CPU smoke artifact or a torchrun-friendly GPU report:

```bash
python benchmarks/distributed/benchmark_ws2_cp_attention_drift.py --smoke --json
python benchmarks/distributed/benchmark_ws2_cp_attention_drift.py --smoke --tp-world-sizes 2 \
  --cp-world-sizes 2 --kv-chunk-sizes none,1 --include-backward \
  --output artifacts/ws2-cp-attention-drift.json
```

## Accuracy

Reference semantics (`forward_fp32`, fp32 accumulation, TF32/autocast disabled):

```python
qf, kf, vf = q.float(), k.float(), v.float()
if Hkv != Hq:                                # GQA: replicate KV, 32 Q / 8 KV, r = 4
    r = Hq // Hkv
    kf = kf.repeat_interleave(r, dim=1)
    vf = vf.repeat_interleave(r, dim=1)
scale = scale if scale is not None else 1.0 / math.sqrt(D)   # D=128 → 1/√128
scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale      # [B, Hq, Sq, Skv]
if causal:                                   # offset covers prefill + decode
    m = torch.triu(torch.ones(Sq, Skv, dtype=torch.bool), diagonal=Skv - Sq + 1)
    scores = scores.masked_fill(m, float("-inf"))
if key_padding_mask is not None:             # True = keep ; False columns → -inf
    scores = scores.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))
probs = torch.softmax(scores, dim=-1)        # subtracts per-row max internally
out = torch.matmul(probs, vf)                # [B, Hq, Sq, D]
```

- **Ground truth**: `forward_fp32` always accumulates in and returns fp32, with TF32 and
  autocast disabled so it is not silently downcast by the caller's ambient context.
- **Dtype path**: `forward` runs the same math in the input dtype, so low-precision reductions
  over the key dimension drift from the fp32 reference — Axis-B accuracy therefore uses a
  tolerance, not bitwise equality.
- **Axis A — batch invariance**: each query row reduces over the keys independently of how many
  sequences share the batch, so a row's output is bitwise-identical (`torch.equal`, `atol=0`)
  across batch slicing **and chunked** (chunked-prefill) configurations — these keep the softmax
  reduction width fixed. `key_padding_mask` is the exception: padding changes the reduction width
  (e.g. Skv=10 vs 6), so the masked result only matches the valid-only result up to a small
  tolerance (`atol=2e-6`), not bitwise, in IEEE 754.
- **Axis B — tolerance**: as a `reduction` op, low-precision tolerance follows the `reduction`
  row of the WS1 numerical contract. Measured drift vs the fp32 golden path (rel-peak):

  | dtype | max_abs / peak | threshold (rel-peak) |
  | --- | --- | --- |
  | bfloat16 | ~0.56 % | 3 % |
  | float16 | ~0.07 % | 0.5 % |

## Performance Notes

Reference operator — no fused kernel or benchmark yet. Downstream fused attention kernels carry
their own benchmarks and are measured against this reference for correctness. At the LARGE
Qwen3-8B load point (`B=8`, `Skv=4096`, `Hq=32`) the fp32 scores tensor alone is ~17 GB and the
naive path peaks at ~3× that, so the LARGE smoke test is GPU-only and skips without enough
memory.

## Tests

```bash
python -m pytest tests/ops/attention/test_attention.py -v
python -m pytest tests/distributed/cp/test_cp_attention.py -v
```

Covers: `forward_fp32` vs an independent fp32 reference (bitwise), strict-fp32 under hostile
autocast/TF32, closed-form causal/decode checks, GQA replication and the divisibility guard,
scale defaults, key-padding masking, dtype-path accuracy (Axis-B), output shape, Axis-A batch
invariance (slice + chunked, bitwise; padding is near-equality only, see below), input purity,
gradient flow, registry dispatch, and a
GPU-only LARGE Qwen3-8B real-shape smoke test.

## Implementation Files

- `rl_engine/reference/attention/standard_attn.py` — ground-truth reference
- `rl_engine/backends/cuda/attention/deterministic_attn.py` — CUDA deterministic op
- `csrc/cuda/attention/deterministic_attention.cu` — CUDA kernels
- `rl_engine/runtime/registry.py`
- `tests/ops/attention/test_attention.py`
- `tests/ops/attention/test_deterministic_attention_cuda.py`

## Fixed Reduction Order (CUDA Deterministic Backend)

The CUDA `DeterministicAttentionOp` pins reduction order for batch-invariance:

**QK kernel**: D-dimension FP32 accumulation, `d = 0 .. D-1`. Each `scores[b,hq,q,k]` has
exactly one writer thread.

**Softmax + LSE kernel**: Each `(b, hq, q)` row processed by one CTA with fixed 256 threads.
Max and sum-exp use a fixed shared-memory tree reduction (power-of-two stride). No split by
batch size, sequence length, or SM count.

**PV kernel**: K-dimension FP32 accumulation, `k = 0 .. Skv-1`. Each `out[b,hq,q,d]` has
exactly one writer thread.

**Backward dK/dV**: Per `(b, hkv, k, d)` output element, a single thread accumulates over
query heads in group order then query positions:
```text
for local = 0 .. g-1:       # g = Hq / Hkv
  hq = hkv * g + local
  for q = 0 .. Sq-1:
    acc += ...
```
No cross-CTA atomics. No launch-order dependent accumulation.

## Prefill / Decode / KV-cache Shared Contract

All inference modes use **the same standard attention kernels** (only Sq/Skv differ):

- **Prefill**: `Sq == Skv`. Causal mask `key_index <= Skv - Sq + query_index`.
- **Chunked-prefill**: each chunk uses `Sq = chunk_size`, `Skv = past + chunk_size`.
  Same causal offset formula produces identical results to full prefill at matching positions.
- **Decode**: `Sq = 1` (or few), `Skv = full_context`. Same kernel, same offset.
- **KV-cache**: caller does `k_full = cat([k_cache, k_new], dim=2)` then calls this op.
  No separate KV-cache softmax implementation allowed.

Hooks:
- `forward(q, k, v, ...)` — main path (registry, #108 harness). Differentiable.
- `forward_with_lse(q, k, v, ...)` — returns `(out, lse)` for LSE verification, debugging,
  and future KV-cache / training integration.
- `save_forward_state(q, k, v, ...)` captures FP32 `out/lse`, masks, position metadata,
  topology, Split-KV boundaries, and content fingerprints for the exact forward invocation.
- `backward_reference(q, k, v, dout, ..., saved_forward_state=state)` consumes that saved
  state in canonical global KV-block order. It fails closed if Q/K/V, saved tensors, masks,
  offsets, topology, or Split-KV metadata changed, and returns `dq`, `dk`, `dv`, `out`, `lse`,
  and provenance.
- `compare_cp_attention_backward(q, k, v, dout, ...)` — compares CP=1 backward against
  CP/chunked-prefill backward and emits whole-tensor plus per-logical-rank drift stats.

## Tolerance

| Scenario | Comparison | Tolerance |
| --- | --- | --- |
| Same physical shape, varying batch position/size/chunk | bitwise | `batch_invariance` (atol=0, rtol=0) |
| Chunked-prefill on/off at same position | bitwise | `batch_invariance` |
| Prefill tail vs decode slice | bitwise | `batch_invariance` |
| CUDA vs `forward_fp32` output/grad | tolerance | `accuracy.default.attention` |
| Valid-only vs padded (reduction width differs) | near-equal | accuracy tolerance (NOT bitwise) |

## Memory Tradeoff (First Version)

The first version materializes full FP32 `scores [B, Hq, Sq, Skv]` and `P [B, Hq, Sq, Skv]`.
Memory cost: `4 * B * Hq * Sq * Skv` bytes per tensor. For Qwen3-8B at B=8, Sq=Skv=4096,
Hq=32: each tensor is ~17 GB. This is acceptable for correctness verification and moderate
sequence lengths but OOM-prone for long sequences. See `benchmarks/operators/attention/benchmark_deterministic_attention.py`
for measured peak memory at representative shapes.

## Per-head Q/K RMSNorm at D256 (Qwen3.8-27B, RFC #954 row 12)

`rl_engine.ops.attention.preprocess.qk_rmsnorm_per_head(q, k, q_weight, k_weight, eps=1e-6, zero_centered=...,
backend="cuda" | "triton")` normalizes every `(token, head)` row of `q` and `k` over the head dimension with
the strict row-local RMSNorm kernels (the CUDA kernel, or its Triton port). The same entry works on
`[T, H, D]`, `[B, H, S, D]` and a strided query slice of the packed `q_proj` output; query and KV heads may
differ in count (24 and 4 at D256). `zero_centered` is a required keyword. `H100AttentionPreprocessor` and `RocmAttentionPreprocessor` take the same
`zero_centered` flag (default `False`, the plain `w` of Qwen3-8B) and pass it to Transformer Engine's
`zero_centered_gamma` for the bitwise probe.

* **Weight form (pinned here, for the maintainers to confirm).** `zero_centered=True` is `x * rstd * (1 + w)`
  with the `1 + w` add in FP32 before the multiply, the form row 02 pins for Qwen3.8 RMSNorm; the stored
  weight is `w`. Row 02's text does not name the Q/K norm separately, so this applies the row 09 form to it.
* **Forward** bits depend only on the row: invariant to token count, token and head position, the head count and
  the layout. **dX** is row-local. **dW** of this entry is the ascending-row FP32 left fold over the flattened
  rows, `(token, head)` for `[T, H, D]` and `(batch, head, position)` for `[B, H, S, D]`, so its bits change
  with the layout and packing order. Trainer dW must go through the canonical backward session
  (`canonical_cuda_rmsnorm` with logical keys), which is independent of chunking and order
  (RFC #954 section 4 item 17); dW still follows the token set.
* No new kernel: the row 09 kernels are used at hidden size 256, so the Triton port is row 09's.

Tests: `tests/ops/attention/test_qk_rmsnorm_d256.py`.

## Strict D256 paged core (Qwen3.8-27B, RFC #954 row 14)

Q24 / KV4 (GQA 6), head dim 256, causal, BF16. A new backend ID next to the D128 core, which is unchanged:

| Path | Backend ID | Entry |
| --- | --- | --- |
| CUDA | `rlkernel.cuda.deterministic_attention_d256` | `DeterministicAttentionD256Op`, `OpBackend.CUDA_DETERMINISTIC_ATTENTION_D256` |
| Triton port | `rlkernel.triton.deterministic_attention_d256` | `TritonDeterministicAttentionD256Op` |

Core ID `rlkernel.attention.deterministic_core.d256_block64.v1`.

### Call

```python
from rl_engine.backends.cuda.attention.deterministic_attn_d256 import (
    DeterministicAttentionD256Op,
    PagedKVLayout,
)

op = DeterministicAttentionD256Op()
# Paged KV (rollout): q [T, 24, 256] packed request by request, pages [P, 4, S, 256].
out = op(q, k_pages, v_pages, PagedKVLayout(page_table, query_lens, seq_lens))
# Packed training tokens [T, 4, 256]: every token is a page of one slot.
out = op(q, k.unsqueeze(2), v.unsqueeze(2), PagedKVLayout.packed(lengths, device=q.device))
# Padded training view [B, H, S, 256] with left or right padding.
out = op.forward_padded(q, k, v, key_padding_mask=mask)
```

A request's `query_len` queries are the trailing positions of its `seq_len` keys, so a full prefill, a prefill chunk
and a decode step are the same call. `q` and `k` arrive normalized (row 12) and rotated (row 13). The scale is fixed
at `1/16`. Page tensors may be strided views of an engine cache; head rows must be 16-byte aligned.

### Arithmetic contract

Each output row depends only on its q row and on its request's K and V up to its position.

1. Accumulators are FP32. BF16 inputs widen exactly; each output is rounded to BF16 once, at the write.
2. `s_k = (sum_{d=0..255} q_d k_kd) / 16`, one accumulator, `d` ascending.
3. Keys are visited by ascending logical position in fixed blocks of 64. Per block: `m' = max(m, max s_k)`,
   `alpha = exp(m - m')`, `Z *= alpha`, `O *= alpha`; then for ascending `k`: `e_k = exp(s_k - m')`,
   `Z += e_k`, `O = fma(e_k, v_k, O)`. `out = O / Z`, `lse = m + log Z`.
4. Backward recomputes `P_qk = exp(s_qk - m_q) / Z_q` from the saved `(m, Z)`; `delta_q = sum_k P_qk (dO_q . v_k)`;
   `dQ_q = (sum_k P_qk (dO_q . v_k) k_k - delta_q sum_k P_qk k_k) / 16`, `k` ascending.
5. `dK_k = sum_q sum_h dS_qhk q_qh / 16` and `dV_k = sum_q sum_h P_qhk dO_qh`, queries then heads ascending,
   with `dS = P (dP - delta)`.
6. One CTA owns each output element for all its keys or queries. No split-KV, no atomics.

Page size, physical page order, padding, batch composition and chunking decide only where a value is read from, so
they do not change bits. The block size of 64 is part of the contract.

The Triton port follows the same contract and is bit-stable against itself. Its bits differ from CUDA's (another
`exp`, and the compiler may contract the rescaled sums), so compare CUDA with CUDA and Triton with Triton, on the
same GPU architecture.

### Limits

* BF16 only; `Hq == 6 * Hkv` (the full 24 / 4, or whole groups of it for TP).
* Backward needs disjoint KV pages per request (no shared-prefix gradients).
* No scores matrix is stored: memory is `q`, KV, output and two FP32 values per query head. The kernels use scalar
  FP32 arithmetic, not tensor cores, so they are far slower than FlashAttention.
* One logical sequence per request on one rank; context parallelism is row 32.
* ROCm is deferred (Phase A-ROCm); the CUDA kernel is not built there.
* The vLLM binding is row 39.

Tests: `tests/ops/attention/test_attention_core_d256.py`. CPU spec of the forward:
`rl_engine/reference/attention/d256_paged.py`.

## Known Limitations

- `DeterministicAttentionOp`: `D=128` only (Qwen3-8B alignment). `D=256` is the paged core above.
- Supported dtypes: BF16, FP16.
- Full materialization of scores/P limits practical sequence length.
- `Hq` must be divisible by `Hkv` (raises `ValueError` otherwise).
- CUDA KV-cache op wrapper is not in scope (caller does cat + calls this op).
- No FP8, no multi-GPU / sequence-parallel.

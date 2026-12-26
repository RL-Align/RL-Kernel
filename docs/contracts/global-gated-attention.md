# Muse Glimmer F4: global gated attention strict contract

Contract id `rlkernel.museglimmer.gated_attention.v1`, mode `global`, for RFC #501 row
`global_gated_attention` (F4). The local row (F3) will reuse the same core and add the window;
this document covers `window=None` only. Constants live in
`rl_engine/contracts/operators/gated_attention.py`; changing any of them changes output bytes
and requires re-running the full correctness, CUDA == Triton and invariance suites.

## 1. Scope

Full causal grouped-query attention without positional encoding for the 13 global layers
(3, 7, ..., 51) of `meta-models/Muse-Glimmer-30B`, fused with the elementwise sigmoid output
gate, in three roles that agree byte for byte per token:

| Role | Q | K / V | Entry point |
| --- | --- | --- | --- |
| Training | packed `[T, 32, 128]` with `cu_seqlens` | the same tokens | `global_gated_attention` |
| Prefill, chunked prefill | packed new tokens | paged cache `[pages, 16, 2, 128]` | `global_gated_attention_paged` |
| Decode | one token per sequence | paged cache | `global_gated_attention_paged` |

`write_kv_cache` copies new K/V rows into the cache by slot (a byte copy). Operator-trace node
kinds covered (#558): `attention_global`, `output_gate_global`.

Not covered: Q/K/V/gate projections, Q/K norm and Q scale (F2, #589), O projection, the
sliding window (F3), distributed merges and communication (WS2).

## 2. Inputs and geometry

| Tensor | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `q` | `[T, 32, 128]` | BF16 | F2 output: normalized and multiplied by 3.87 |
| `k`, `v` | `[T, 2, 128]` | BF16 | `k` normalized (F2), `v` the raw `v_proj` output |
| `gate` | `[T, 4096]` | BF16 | `gate_proj(input_layernorm(x))` |
| `cu_seqlens` | `[B + 1]` | int32 | packed sequence boundaries |
| `k_cache`, `v_cache` | `[P, 16, 2, 128]` | BF16 | vLLM token-major pages, page size 16 only |
| `block_table` | `[B, max_pages]` | int32 | page ids per sequence |
| `seq_lens` | `[B]` | int32 | KV length after this step's tokens are written |
| `y` | `[T, 4096]` | BF16 | input of `o_proj` |

Q head `h` reads KV head `h // 16`. Query `i` of a sequence with `q_len` new tokens and
`kv_len` keys sits at absolute position `kv_len - q_len + i` and sees keys `0 ..= pos`.

## 3. Notation and constants

`B(x)`: FP32 to BF16, round to nearest even. `F(x)`: exact BF16 to FP32. Every other FP32
operation rounds separately to nearest even; no fused multiply-add is formed
(`enable_fp_fusion=False` in Triton, `__f*_rn` intrinsics in CUDA). `ex2`, `lg2` and `div` are
the PTX instructions `ex2.approx.ftz.f32`, `lg2.approx.ftz.f32` and `div.rn.ftz.f32`: the first
and last are what Triton emits for `tl.exp2` and `tl.div_rn`; the Triton kernels emit `lg2`
through inline PTX on NVIDIA because `tl.log2` lowers to a libdevice polynomial there.
`MMA(A, B, C)` is a chain of `mma.sync.m16n8k16` over the reduction axis in ascending 16-wide
steps, starting from `C`. When Triton selects `wgmma` on SM90, check byte parity with
CUDA using [`test_cuda_equals_triton`](https://github.com/RL-Align/RL-Kernel/blob/9cedcde023acb4c23364afcf813f75b5df0fb673/tests/ops/attention/test_global_gated_attention_gpu.py).

| Name | Value |
| --- | --- |
| `BLOCK_N` | 64 keys, aligned to absolute key 0 |
| `CHUNK_KV` | 512 keys, aligned to absolute key 0 |
| `SCALE_LOG2` = `fp32(128**-0.5 · log2 e)` | `0x3E0293EE` |
| `SM_SCALE` = `fp32(128**-0.5)` | `0x3DB504F3` |
| `LOG2E` = `fp32(log2 e)` | `0x3FB8AA3B` |
| Canonical Q-head group | 4 heads; group `j` of KV head `g` is heads `16g + 4j ... 16g + 4j + 3` |
| Canonical query chunks | 8 per sequence (section 6) |
| Backward query tile | 64 rows, aligned to the chunk start |

Launch schedules (query tile and warps per role) are fixed in `SCHEDULES`. The forward
schedules do not change bytes by construction (section 4); they are fixed so the tested
configuration is the shipped one.

## 4. Forward

For one query row (token `t`, head `h`, position `pos`):

1. Per key block `n` (keys `64n ... 64n + 63`): `x = MMA(q, kᵀ, 0) * SCALE_LOG2`; keys with
   index `> pos` or `>= kv_len` get `x = -inf`.
2. Online softmax inside each 512-key chunk, starting from `(m, l, acc) = (-inf, 0, 0)`:
   - `r = max_j x_j`, `m' = max(m, r)`, `m_s = (m' == -inf) ? 0 : m'`;
   - `alpha = ex2(m - m_s)`, `p_j = ex2(x_j - m_s)`;
   - `l_blk = fold64(p)`: adjacent-pair binary tree over the 64 FP32 values,
     `(p0 + p1), (p2 + p3), ...`, then pairs of those, six levels;
   - `acc' = MMA(B(p), v, acc * alpha)`, `l' = l * alpha + l_blk`;
   - if `r == -inf` (no visible key in the block) the state is unchanged; otherwise
     `(m, l, acc) = (m', l', acc')`.
3. Chunk states merge in ascending order into the running state:
   - chunk empty (`m_c == -inf`): running state unchanged;
   - running state empty: the chunk state is copied;
   - otherwise `m* = max(m, m_c)`, `a = ex2(m - m*)`, `b = ex2(m_c - m*)`,
     `acc = acc * a + acc_c * b`, `l = l * a + l_c * b`, `m = m*`.
4. `o = (l == 0) ? 0 : div(acc, l) + 0`; the `+ 0` makes an exact zero positive, so its sign
   does not depend on masked keys one role loads and another does not. `O_b = B(o)`,
   `lse2 = (l == 0) ? -inf : m + lg2(l)`.
5. Gate: `s = div(1, 1 + ex2(-F(g) * LOG2E))`, `y = B(F(O_b) * s)`.

Saved for the backward: `q, k, v, gate, O_b, lse2` (`lse2` FP32 `[32, T]`).

Each row is a function of its own `q`, the absolute key blocks and chunks it sees, and the
constants: MMA rows are independent, the maximum is exact, a fully masked block or chunk is
skipped by selection, and loaded-but-masked keys contribute exact zeros. See
[`test_training_prefill_decode_agree`](https://github.com/RL-Align/RL-Kernel/blob/9cedcde023acb4c23364afcf813f75b5df0fb673/tests/ops/attention/test_global_gated_attention_gpu.py).
Which rows share a tile, how many rows a program owns, and whether chunks run in one program
(training, prefill) or in separate programs merged by a second kernel (decode) do not change
the bytes.

## 5. Backward

1. Per element, compute `s` as in the forward, `u = F(dy) * s`,
   `dO_hi = B(u)`, `dO_lo = B(u - F(dO_hi))`,
   `dg = B((F(dy) * F(O_b)) * (s * (1 - s)))`.
2. Per key block, for visible keys of live rows (`lse2 > -inf`): `p = ex2(x - lse2)` (`0`
   otherwise) and `dP = MMA(dO_lo, vᵀ, MMA(dO_hi, vᵀ, 0))`. Continue the FP32 accumulator
   across both terms. The same order applies in the center pass, dQ and transposed dK.
   If two keys have nearly equal dP, rounding dO once can reverse the sign of their
   difference. The low term preserves this difference before the softmax derivative.
3. Represent the probability-weighted mean of `dP` as a center and a residual. If a key
   has `p > 0.75`, its `dP` is the center `a`. Otherwise `a = 0`. Compute
   `a = Σ where(p > 0.75, dP, 0)`, `w = where(p > 0.75, 0, p)`, and
   `r = Σ(w * dP) - a * Σw`. Each sum uses `fold64` per block, then ascending block order
   from zero. Save `a, r` separately in FP32. A dominant key contributes zero to the
   centered sum. Its tiny gradient survives even when its own probability rounds to one.
4. `ds = p * ((dP - a) - r)`, used as two BF16 halves `ds_hi = B(ds)`, `ds_lo = B(ds - F(ds_hi))`
   (about 16 mantissa bits; `ds - F(ds_hi)` is exact).
5. dQ: per row, key blocks ascending,
   `dq = MMA(ds_lo, k, MMA(ds_hi, k, dq))`; `dq = B(dq * SM_SCALE)`.
6. dK/dV partials, one FP32 partial per (key block, KV head, canonical group, canonical query
   chunk): the group's heads ascending, and for each head the 64-row query tiles of the chunk
   ascending from the chunk start, on one accumulation chain each for
   `dv = MMA(B(p)ᵀ, dO_hi, dv)` and `dk = MMA(ds_loᵀ, q, MMA(ds_hiᵀ, q, dk))`. Tiles whose last
   query precedes the key block are skipped.
7. Combine: per group the pairwise tree over the 8 chunk partials
   `((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))`, then over the 4 groups
   `(g0 + g1) + (g2 + g3)`; `dv = B(total_v)`, `dk = B(total_k * SM_SCALE)`.

The dV product uses the high term alone. It does not form the difference of two dP values.
There are no atomic additions or split-K products.

For a single sequence, dK and dV reuse FP32 partial buffers across stripes of
at most 16384 keys. The two buffers together use 64 KiB per key (1 GiB at the
cap). This only changes storage. Each key still reduces all eight query chunks
and four head groups in the same order. Packed batches keep full-size buffers.

## 6. Canonical query chunks

For a sequence of length `L`, `chunk_len = ceil(L / 8)` and chunk `c` covers query rows
`[min(c * chunk_len, L), min((c + 1) * chunk_len, L))`. Empty chunks contribute zero.
For L = 513 the boundaries are `[0, 65, 130, 195, 260, 325, 390, 455, 513]`.

These boundaries and the tree in section 5 define the WS1 single-device result.
To match it, WS2 must preserve the same logical leaves, operand order and rounding
points across physical partitions. A CP split at token 257 in the example above cuts a
leaf. Summing arbitrary per-rank gradients would change the order. A compatible mapping
can merge contiguous FP32 subtrees of query chunks within each group, then merge the
four group roots in order of increasing Q head within each KV replica set. Scaling dK
and rounding the results happen only at the root. Forward chunk states instead follow
the ascending merge in section 4. Multi-rank execution and validation belong to WS2.

## 7. Fail-closed rules

The strict entry points raise, never fall back, on: a dtype other than BF16; head dim other
than 128; head counts other than 32 / 2; a window, softcap, RoPE request or `sliding_attention`
layer kind; a scale other than `128**-0.5`; non-contiguous inputs; malformed `cu_seqlens`,
`seq_lens`, `block_table` or `slot_mapping`, or one that points outside the cache; page size
other than 16; the split schedule for more than one query per sequence; a missing CUDA
extension symbol or a build with `KERNEL_ALIGN_USE_FAST_MATH=1`; Triton unavailable.

The batch dimension is limited to 65,535 sequences. Backward packs query chunks with head
groups in grid.y. All chunk and group offsets use 64-bit products, including the split decode
workspace. CUDA requires 16-byte K/V and cache alignment, 4-byte gate alignment, and 16-byte Q
alignment when saving backward state (4 bytes for forward-only calls).

Paged attention and cache writes reject autograd inputs while gradients are enabled.
Negative slots skip the write. Nonnegative destinations must be unique and in bounds.
The two write buffers must be disjoint from each other and from K, V and the slot map.

## 8. Deviations from the pinned eager model (`transformers==5.17.0`)

| Item | Eager | Strict |
| --- | --- | --- |
| Softmax | FP32 softmax normalized before `P·V`, `B(P)`, BF16 matmul | online softmax over 64-key blocks and 512-key chunks, `B(p)` unnormalized, one division |
| Gate | `B(sigmoid(g))`, then `B(O_b * B(sigmoid))` | sigmoid in FP32, one rounding of the product |
| Backward | BF16 matmuls with BF16 `dP`, FP32 softmax backward | FP32 `dP` from two BF16 terms of `dO`, center and residual, `ds` as BF16 hi + lo |

## 9. Correctness criteria

### 9.1 Formal criteria

FP64 references are evaluated on the candidate's own BF16 inputs (`q, k, v, gate, dy` upcast
exactly). Per tensor (`y`, `dq`, `dk`, `dv`, `dgate`):

1. **Elementwise:** `|c - r| <= 5e-2 + 2e-2 |r|` (WS1 attention BF16 row), every element.
2. **Normalized:** per (tensor, sequence, head) `‖c - r‖₂ / ‖r‖₂ <= τ`. The limits are
   `y 0.034, dq 1.72, dk 0.036, dv 0.033, dgate 0.035`. For dQ, also require the floored ratio in section 9.3.
3. **Zero references:** a slice with `‖r‖₂ <= 1e-8 · max(‖R‖₂, ‖C‖₂)` (zero in exact
   arithmetic, e.g. dq of a one-token sequence; `R`, `C` the whole tensors) is judged by
   criterion 1 only; structurally empty rows (padding, empty sequences) must be exactly zero.
4. **Finiteness:** no NaN; no infinity except `lse2 = -inf` on structurally empty rows.

### 9.2 Validation on H20 (SM90)

On PyTorch 2.9.1+cu128 and Triton 3.5.1, all 24 cases passed the formal
criteria. We used the GPU test generator with lengths 1, 2+3, 64, 65+127+1,
513+40, 1100, 2048 and 700 and seeds 0, 1 and 2. CUDA and Triton agreed
byte for byte on outputs, saved tensors and gradients. Errors are shown to six decimal places.

| Tensor | Elements beyond the bound | Worst normalized error | Worst absolute error |
| --- | ---: | ---: | ---: |
| `y` | 0 | 0.002631 | 0.017081 |
| `dq` | 0 | 0.002012 | 0.007809 |
| `dk` | 0 | 0.001813 | 0.062515 |
| `dv` | 0 | 0.002855 | 0.062252 |
| `dgate` | 0 | 0.003005 | 0.010633 |

The `[2, 3]`, seed 2 regression has a row with a maximum probability near 0.9999995.
Subtracting the FP32 mean directly produced a worst normalized dQ error of 4.26.
Centering the residual reduced it to 0.121. Including the low term of dO reduces the
worst error in this case to 0.002012 with the original thresholds.

For L = 2, seeds 49, 67 and 91 had worst normalized dQ errors of 5.939, 2.388 and
2.072 with a single BF16 dO. With both terms the errors are 0.01330, 0.01964 and
0.00231. The tests also cover seed 49 packed with a second sequence of length 3.

### 9.3 Additional checks

A saturated softmax can yield a tiny dQ reference norm, making the raw ratio
large even for a small absolute error. Keep the raw limit of 1.72 for these
slices and require `‖c - r‖₂ / max(‖r‖₂, 0.1 · rms) <= 0.088` as well. Here
`rms` is the root mean square of the nonempty sequence/head reference norms
for dQ. For norms above the floor the tighter limit applies directly. Both
ratios use the zero-reference rule in section 9.1.

A fresh H20 run over the seven shapes in `ACCURACY_SHAPES` gave worst dQ
ratios of 0.562031 raw and 0.036099 floored for eager BF16 against FP64.
The strict backends reached 0.002012 on both metrics. In the first sequence
of `[2, 3]`, seed 2, head 12, the reference norm was only 1.36e-7. For this
head the eager raw ratio was 0.562031 and the floored ratio was 4.90e-7.
These measurements do not reproduce the historical thresholds by doubling
the maxima. The limits above remain fixed.

To repeat this comparison, use the
[GPU test helpers](https://github.com/RL-Align/RL-Kernel/blob/9cedcde023acb4c23364afcf813f75b5df0fb673/tests/ops/attention/test_global_gated_attention_gpu.py)
with each `lengths` in `ACCURACY_SHAPES` and each seed in `(0, 1, 2)`. Pass
`*_inputs(lengths, seed)` to `_eager` and `_reference`, then compare their dQ
with `_worst` using 32 heads and floor fractions 0 and 0.1. The regression
test `test_accuracy_against_fp64` separately uses `seed=sum(lengths)`.

## 10. SM100 schedules

An SM100 build (`KERNEL_ALIGN_SM100=1`) serves the `gated_attn` overlay op with the kernels of
`csrc/cuda/attention/gated_attention_sm100.cuh`. They follow sections 3 to 7 step by step and, for
finite inputs, return the bytes of the `mma.sync` kernels of the pinned source. Only the schedule
differs:

| Path | Work of one CTA | Products |
| --- | --- | --- |
| Prefill, training forward | 128 query rows of one Q head | `tcgen05.mma`, state in tensor memory |
| Backward `delta`, `dQ` | 128 query rows of one Q head | `tcgen05.mma` |
| Backward `dK`, `dV` partials | 128 keys, one head group and query chunk | `tcgen05.mma` |
| Decode, chunk states | one (sequence, 512-key chunk, KV head); chunks that hold keys only | `tcgen05.mma` for S, `mma.sync` for PV |
| Decode, merge | one (sequence, Q head) with more than one chunk | none |

* Tiles without a visible key are skipped. The pinned kernels multiply their zero weights with V, so
  an infinite or NaN V entry behind the mask reaches the output there and does not here.
* Key rows past the end of a sequence are read as zero, whatever their page holds.
* `div.rn` is evaluated as a reciprocal with one correction step where that is exactly the rounded
  quotient, and with `div.rn` elsewhere.

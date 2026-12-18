# Kimi-K3.1 KDA q/k/v short convolution contract

[RFC #924][rfc] item 27, under the KDA items 11-13. Profile `k31-kda-short-conv-v1`; CUDA only
(sm_90, validated on H20); no ROCm build, no multi-GPU.

Each KDA layer applies a depthwise causal conv1d (K=4, no bias in the checkpoint, SiLU) to the
q, k and v projections (12288 channels each = 96 heads x 128). The kernel
`csrc/cuda/linear_attn/k31_kda_short_conv.cu` serves prefill, decode and the training backward
with one frozen FP32 arithmetic.

## Public boundary (`rl_engine.ops.linear_attn.k31_short_conv`)

| Symbol | Role |
| --- | --- |
| `kda_short_conv(x, weight, cu_seqlens, initial_state=None) -> (y, final_state)` | packed prefill, autograd (dX, dW) |
| `kda_short_conv_fused(x, (wq, wk, wv), cu_seqlens, initial_state)` | one launch over `[q\|k\|v]` channels |
| `kda_short_conv_decode_(x, weight, state_pool, slots, check_slots=True) -> y` | one token per sequence, in-place pool |
| `conv_weight_from_checkpoint(w)` | `[C,1,K]` -> `[C,K]` |

`x` BF16 `[T, C]` (`C % 8 == 0`); `weight` `[C, K]` BF16 or FP32 (the checkpoint stores FP32),
K in 2..8; `cu_seqlens` int32/int64 `[N+1]`; states BF16 `[N or S, C, K-1]`, index K-2 = most
recent raw input. Everything else (dtype, shape, device, contiguity, 16-byte alignment, offsets,
slot range/uniqueness) raises `ValueError`; a missing extension raises `RuntimeError`, no fallback.
`initial_state`/`final_state` are cache tensors without gradient. No bias input (K3.1 has none).

## Arithmetic (frozen)

`acc = 0; acc += w[j] * window[j]` for j = 0..K-1 (window = raw inputs, earlier positions from the
state, zero without one); `e = exp2f(acc * -log2e)`; `y = bf16_rn(acc / (1 + e))` (IEEE division).
For BF16 weights the product is exact so the kernel uses `fmaf`; FP32 weights use `__fmul_rn` +
`__fadd_rn`. Backward: `dacc = dy * s*(1 + acc*(1-s))`, `s = 1/(1+e)`; `dx[t] = sum_k w[k] *
dacc[t+K-1-k]` (nothing past the sequence end, so no gradient crosses sequences); `dW` is summed
per 256-token tile (tiles restart per sequence, tokens ascending), tiles then reduced in order by
an in-place adjacent-pair tree (odd tail carried), one rounding to the weight dtype. No atomics.
The torch golden with the identical order is `rl_engine/reference/linear_attn/k31_short_conv.py`.

## Evidence

`tests/ops/linear_attn/test_k31_kda_short_conv.py` (76 tests on H20, all `torch.equal` vs golden):
forward/decode/backward, K in 2..8, BF16 and FP32 weights, packed lengths incl. 0, 1, 63..65 and
>256, initial state, chunked prefill (chunks 1, 2, 3, 7, 64, 100, T with T=333) and prefill+decode
parity, batch invariance (y, dX), no gradient leak, run-to-run, fused vs separate, real layer-0
weights, fail-closed. Numbers: `docs/assets/validation/kimi-k31-kda-short-conv/summary.md`
(consistency, perf vs torch, roofline; regenerate with
`PYTHONPATH=. python benchmarks/benchmark_kimi_k31_kda_short_conv.py`).

## Scope and limits

- Prefill reaches ~44% of the measured copy bandwidth, not the HBM roof: the IEEE division and
  exp2f dominate on the H20's FP32 rate (removing the division alone gave ~35% faster, but a
  non-IEEE division cannot be reproduced bitwise by torch). The backward is ~4x slower than the
  forward (register-heavy, 24% of copy bandwidth).
- dW partials need `(T/256 + N) * C * K * 4` bytes of scratch.
- The checkpoint stores FP32 conv weights; BF16 weights are a cast whose rounding is the caller's.
- Not covered: initial/final state gradients, bias, TP/CP partitioning, multi-GPU.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924

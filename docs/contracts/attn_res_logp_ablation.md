# AttnRes / norm / LM-head / logp ablation and fused AttnRes+norm kernel

[RFC #924][rfc] work item 51 (`ablation_attnres_logp`, depends on 24 and 26) for
`moonshotai/Kimi-K3.1-Pro`. It qualifies, on one H20 (sm_90), the output chain of NeMo AutoModel `kimi_k3`

```text
out    = attn_res_mix(h, blocks, output_attn_res_norm, output_attn_res_proj)
x      = RMSNorm(out) * norm_weight
logits = lm_head(x)
logp   = log_softmax(logits)[token]
```

with the #230 taxonomy (fixed replay, one factor at a time), and adds one new kernel: the strict
AttnRes output mix fused with the strict RMSNorm, bit-identical to the unfused pair.
Pinned config: hidden 7168, vocab 163840, `rms_norm_eps` 1e-5, `attn_res_block_size` 12 (k <= 8).

## Rows

Every row compares **train** (one full packed batch, autograd on) with **rollout** (no grad, slices
of 1/7/64 tokens cycled) on the same tokens. Axes live in
`rl_engine/contracts/diagnostics/k31_attnres_logp.py` (a new file; `modules.py` is untouched).

| Row | Train config | Rollout config | Expected |
|---|---|---|---|
| A0 | all strict | all strict | bitwise 0 |
| A1 / A1t | AttnRes native: NeMo eager / NeMo Triton | strict | drift |
| A2 | `torch.nn.functional.rms_norm` | strict norm | drift |
| A3 | LM head cuBLAS (`F.linear`, bf16 out) | `lm_head_sm90_forward_fp32` | drift |
| A4 | native `log_softmax` + gather | `batch_invariant_logp_sm90` | drift |
| A5a | unfused strict mix + strict norm | **new fused kernel** | bitwise 0 |
| A5b | strict `lm_head` then strict logp | fused `linear_logp` (`fused_linear_logp_sm90`) | report |
| A5c | fully unfused strict | both fused | report |
| C0 | strict, one batch / train on first 1, 7, 64, 512 tokens | strict rollout chunks 1, 7, 64, 256, 1/7/64 | bitwise 0 |
| C1 | strict | same tokens permuted, and shifted behind 37 unrelated tokens | bitwise 0 |
| C2 | strict fwd+bwd | three more identical runs | bitwise 0 |

Per row and tensor the report holds `max_abs`, the fraction of elements with different bit
patterns, the first divergent token per operator boundary (`out < x < logits < logp`) and the first
divergent boundary. Tensors: `out`, `x`, `logits` (where materialised), `logp`, and the gradients
`d_prefix`, `d_block`, `d_norm_weight` of `loss = sum(coef * logp)`. Gradient columns compare the
train and the rollout configuration, both differentiated on the full batch (rollout itself has no
grad); `d_norm_weight` sums over tokens so it is only compared between runs with the same token set
(A rows, C2). C0/C1 additionally compare slice-trained and permuted-trained per-token gradients.

## Results (H20, T = 1024, k = 8, H = 7168, V = 163840, bf16)

Cell = `max_abs / mismatch fraction`. Full table, per-boundary first tokens, JSON and figures are in
`docs/assets/validation/kimi-k31-abl-attnres-logp/`.

| Row | first boundary / token | out | x | logits | logp | d_prefix |
|---|---|---|---|---|---|---|
| A0 | none | 0 | 0 | 0 | 0 | 0 |
| A1 | out / 2 | 1.6e-2 / 2.3e-4 | 1.6e-2 / 2.3e-4 | 5.3e-3 / 7.7e-2 | 1.4e-3 / 7.3e-2 | 3.1e-2 / 1.0e-1 |
| A1t | out / 2 | 1.6e-2 / 2.3e-4 | 1.6e-2 / 2.3e-4 | 5.9e-3 / 6.9e-2 | 1.3e-3 / 6.5e-2 | 3.1e-2 / 9.2e-2 |
| A2 | x / 11 | 0 | 7.8e-3 / 4.5e-6 | 1.1e-3 / 1.5e-2 | 3.7e-4 / 1.5e-2 | 7.8e-3 / 2.0e-3 |
| A3 | logits / 0 | 0 | 0 | 3.1e-2 / 1.0 | 1.5e-2 / 1.0 | 6.3e-2 / 2.5e-1 |
| A4 | logp / 1 | 0 | 0 | 0 | 1.9e-6 / 3.6e-1 | 7.8e-3 / 6.3e-3 |
| A5a | none (**bitwise**) | n/a | 0 | 0 | 0 | 0 |
| A5b | logp / 0 | 0 | 0 | n/a | 8.4e-5 / 1.0 | 6.3e-2 / 2.6e-1 |
| A5c | logp / 0 | n/a | 0 | n/a | 8.4e-5 / 1.0 | 6.3e-2 / 2.6e-1 |
| C0, C1, C2 | none | 0 | 0 | 0 | 0 | 0 (also `d_block`; C2 also `d_norm_weight`) |

Reading the drift rows: A1 is the AttnRes score-factoring / rounding-order difference of
`attn_res.md` (first at token 2, then it propagates through every later boundary); A2 is one bf16
ulp class differences of `rms_norm` vs the frozen tree; A3 is cuBLAS bf16-rounded logits against the
FP32-output deterministic kernel (every logit differs); A4 differs only in the final LSE reduction
order (1.9e-6 on a unchanged `logits`).

### A5: fused vs unfused

* **A5a (new fused AttnRes+norm) is bitwise** equal to unfused strict in `x`, `logits`, `logp` and all
  three gradients (and over k = 1..8, T = 1..4096, dtypes, hidden sizes, misaligned storage in
  `tests/ops/norm/test_attn_res_norm_fused.py`).
* **A5b/A5c (fused `linear_logp`) are not bitwise** vs `lm_head_sm90_forward_fp32` then
  `batch_invariant_logp_sm90`: signature `logp` max_abs 8.4e-5 with ~100% of elements differing, first at
  token 0. Cause (measured on the same inputs): the fused kernel's own logits already differ from the
  LM-head kernel's in ~99.8% of elements (max 7e-5), because its GEMM tiles/accumulates the K = 7168
  reduction in a different order than the one-CTA-per-logit LM-head kernel; and feeding the fused
  kernel's own logits to the strict logp kernel does not reproduce its LSE (online tile merge vs the
  logp kernel's merge). Both paths are individually frozen and batch invariant (the fused path is
  checked batch invariant in the tests: slices 1/7/64 equal one batch), so a deployment must use the
  *same* path on the train and rollout side; the two are not interchangeable. This is item 26's operator
  and was not changed here.

## The fused kernel `attn_res_norm_fwd` (`csrc/cuda/norm/attn_res_norm.cu`)

`prefix [T, H]`, `blocks [T, k, H]`, `sw`, norm weight -> `normed [T, H]` in one pass; `out` stays in
shared memory (FP32 holding the dtype-rounded mix result) and never touches HBM.

**Bit identity by construction.** The mix half is the `attn_res.cu` forward (same 512-thread
8-column-group reduction, warp butterfly + tree16, softmax, ascending weighted sum, explicit `__f*_rn`).
The norm half replays `rmsnorm_fwd_kernel` exactly: `choose_threads(H)` threads, thread `t` owns
columns `t, t+NT, ...` (scalar), `local = fmaf(x, x, local)` (nvcc contracts that kernel's
`+= x * x`), the shared-memory halving tree, `rstd = rsqrtf(sum / H + eps)`, `y = (x * rstd) * w`.
The different thread-to-column mapping of the two halves is why `out` goes through shared memory.
The register-staged persistent variant (cp.async prefetch of the next token; BF16/FP32, 16-byte
aligned, `H % 8 == 0`, `H <= 8192`, k <= 8) and the generic variant (any H up to 32768, k <= 16, FP16,
misaligned) are bit-equal to each other as well. Fails closed (`ValueError` in Python, `TORCH_CHECK`
in the kernel) on dtype/shape/device/stride/eps/`k`/`H` violations.

**Backward.** Forward-only fusion. `attn_res_norm_fused` has autograd whose backward replays the unfused
strict pair and differentiates through it, so gradients are bitwise the unfused path's (tested and
measured in A5a). It costs a recompute, so for training the fused op is slower (fwd+bwd 0.39 vs 0.22 ms
at k = 8, T = 64; 2.80 vs 2.28 ms at T = 4096): use it for rollout, the unfused strict path for training.

### Performance (forward, no_grad, ms; H20)

| k | T | native-eager | native-triton | unfused strict | **fused** | fused vs unfused | fused vs native-eager |
|---|---|---|---|---|---|---|---|
| 1 | 64 | 0.126 | 0.124 | 0.0203 | 0.0162 | 1.25x | 7.8x |
| 1 | 16384 | 9.26 | 2.69 | 0.812 | 0.749 | 1.08x | 12.4x |
| 4 | 4096 | 4.75 | 0.828 | 0.335 | 0.324 | 1.04x | 14.7x |
| 8 | 64 | 0.190 | 0.100 | 0.0292 | 0.0230 | 1.27x | 8.3x |
| 8 | 4096 | 7.81 | 1.01 | 0.510 | 0.509 | 1.00x | 15.4x |
| 8 | 16384 | 30.9 | 3.87 | 1.975 | 1.955 | 1.01x | 15.8x |

(native = NeMo eager / NeMo Triton mix + `torch` RMSNorm; full grid T = 1, 64, 4096, 16384 and k = 1, 4, 8
in `summary.md`.)

**Roofline.** Compulsory HBM bytes of the fused kernel are `(k+2)*T*H*2` (+ FP32 weights). Measured
copy bandwidth on this H20 is 3.35 TB/s (datasheet 4.0). The fused kernel reaches 0.89-1.20 TB/s, i.e.
**22-30 % of the datasheet roof (26-36 % of the measured copy roof)**, best at k = 8, T = 16384 (30.0 % /
35.8 %). The unfused pair reports a higher *achieved* rate (1.3-1.5 TB/s, 33-37 %) because it moves
`2*T*H*2` more bytes, but takes about the same wall time. The fused kernel is bound by the latency
of the frozen per-token reduction chain (512 threads, one persistent block per SM because of the
147 KB staging buffer, ~10 sequential reductions/syncs per token), not by HBM: a non-staged variant
with more resident blocks was measured slower (0.60 vs 0.50 ms at k = 8, T = 4096). Removing the
`out` round trip therefore gives only 1.0-1.37x; larger gains need a different reduction mapping, which
would change the bits of `attn-res-cuda-v1` and is out of scope.

### End-to-end chain (forward, no_grad, ms; V = 163840)

| config | T = 1 | T = 64 | T = 1024 |
|---|---|---|---|
| all strict (A0) | 8.8 | 214 | 3341 |
| A1 / A1t / A2 / A4 (one native stage) | 8.7-8.8 | 214 | 3341-3343 |
| A3 LM head cuBLAS | 0.75 | 1.24 | 18.2 |
| A5a fused AttnRes+norm | 8.8 | 214 | 3341 |
| A5b fused `linear_logp` | 13.9 | 14.0 | 33.5 |
| A5c both fused | 13.9 | 14.0 | 33.5 |
| all native | 0.76 | 1.38 | 20.6 |

The chain is dominated by the strict LM-head kernel (`lm_head_sm90_forward_fp32`, one CTA per output
logit: 214 ms at T = 64 and 3.3 s at T = 1024, i.e. ~100x cuBLAS), which is outside this item; the
AttnRes/norm/logp stages are < 1 ms each. The fused `linear_logp` path is 100x faster at T = 1024 but is not
bitwise with the LM-head-then-logp path (A5b). Training backward through the strict LM head also uses
the deterministic GEMM of `SM90LMHeadOp`.

## Reused vs new

| Reused (unchanged) | New |
|---|---|
| `attn_res_mix` / `attn_res_fwd|bwd` / `attn_res_reduce_rows` (item 24); `_C.rmsnorm_forward` / `rmsnorm_backward_dx` (strict norm); `SM90LMHeadOp` (`lm_head_sm90_forward_fp32`, det-GEMM backward); `BatchInvariantLogpSM90Op`; `sm90_deterministic_linear_logp`; NeMo eager and Triton AttnRes baselines; `benchmarks/common/roofline.py` | `csrc/cuda/norm/attn_res_norm.cu` (fused kernel, helper code copied from `attn_res.cu` so the two files stay independent), loader `backends/cuda/norm/attn_res_norm.py`, `ops/norm/attn_res_logp_chain.py` (`ChainConfig`, `strict_rmsnorm` autograd wrapper, fused op), `ops/norm/attn_res_logp_ablation.py` (harness), `contracts/diagnostics/k31_attnres_logp.py` (axes/rows), tests, benchmark |

## Known gaps

* The fused kernel is forward-only (backward replays the unfused pair); no fused backward.
* Fused kernel reaches ~30 % of the HBM roof (latency-bound frozen reduction order); speedup over the
  unfused strict pair is 1.0-1.4x.
* A5b/A5c are not bitwise (different frozen GEMM/LSE orders in the two strict logp paths).
* The strict LM-head kernel is the end-to-end bottleneck (item 26's scope).
* The ablation runs on one GPU (no TP/vocab-parallel rows); ROCm is not covered; the norm weight is
  FP32/BF16/FP16 but the strict norm has no logical-row parameter-gradient session (the repo's
  `canonical_cuda_rmsnorm` needs one); `d_norm_weight` here is the left fold of per-token rows.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924

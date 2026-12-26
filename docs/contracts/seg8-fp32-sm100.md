# GEMM contracts `seg8_fp32_sm100.v1` and `seg8_lora_fp32_sm100.v1` (SM100, opt-in)

The Blackwell (B200) versions of [`seg8_fp32_sm90.v1`](seg8-fp32-sm90.md) and
[`seg8_lora_fp32_sm90.v1`](seg8-lora-fp32-sm90.md). The expression is the same; the k-step
instruction is `tcgen05.mma` instead of `wgmma`. An SM100 run compares its trainer and its rollout,
both on this contract.

Equality between H100 and B200 is not part of either contract, and no gate relies on it. It was
observed: on the 4-layer cuts of preflight check P14, all 121 digests (hidden states, logprobs,
every LoRA gradient, decode) have the same SHA-256 on both, for Muse-Glimmer 1.0 and 1.5.

Build: `KERNEL_ALIGN_SM100=1` (compute capability 10.0 only; it cannot be combined with the SM90
switches). `rl_engine.backends.extension.sm100_build()` reads the choice back from `_C`.

| Part | File |
| --- | --- |
| Kernel template, launch | `csrc/cuda/gemm/seg8_sm100.cuh`, `csrc/cuda/gemm/seg8_sm100_host.cuh` |
| GEMM, LoRA, probe | `csrc/cuda/gemm/seg8_gemm_sm100.cu` |
| q / k / v / gate + F2 | `csrc/cuda/gemm/seg8_qkvg_f2_sm100.cu` |
| gate / up + SwiGLU | `csrc/cuda/gemm/seg8_gateup_swiglu_sm100.cu` |
| LM head forward, dH, dW | `csrc/cuda/logprob/softcap_linear_logp_sm100.cu` |
| Launch wrappers | `rl_engine/backends/cuda/gemm/seg8_sm100.py` |
| Constants, source digest | `rl_engine/contracts/operators/seg8_sm100.py` |
| Simulated reference | `rl_engine/reference/gemm/seg8_fp32.py`, `seg8_lora_fp32.py` |

## Arithmetic

`C = A @ W.T`, `A [M, K]` and `W [N, K]` BF16.

1. **Segments.** K is cut into 8 contiguous segments of `L = K / 8`, `L % 64 == 0`.
2. **Segment partial.** `p_s[m, n]` is one FP32 accumulation of `L / 16` k-steps of
   `tcgen05.mma.kind::f16` (BF16 x BF16, 16 K per step) in ascending k. The first step of a segment
   starts the accumulator.
3. **Canonical tree.** `root = ((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))` in FP32, round to nearest even.
4. **LoRA.** `y = bf16(root + fl32(s * l))` with `l` one more accumulation over the rank, zero-padded
   to 64. `u = bf16(R(x, A))` and `v = bf16(fl32(s * R(g, B^T)))` use the 8-segment rule.
5. **Rounding.** The FP32 root rounds to BF16 once, or goes to the fused epilogue in BF16.

An element depends on row `m` of A, row `n` of W, K and nothing else.

**The k-step.** The summation order inside `tcgen05.mma` is not documented. On B200 its bits equal
those of `mma.sync.m16n8k16` on the same operands, for every tile position, N and `cta_group`, with
subnormal, signed-zero, infinite, NaN and cancelling inputs. The simulated reference
(`_C.seg8_gemm_probe_sm100`) therefore runs `mma.sync`, one k-step at a time and without TMA, tensor
memory or pipelining, and folds the partials in PyTorch.

**dW token tail.** As on SM90: T tokens are zero-padded to a multiple of 512 (`k_total`).

**LM head.** Reduction contract `lm-head-softcap-logprob-bf16-target-excluded-v3`, one segment per
product; dW folds one accumulation per 256 token rows in ascending order.

**Input gradient (dX) of the trainer.** It stays on cuBLASLt without split-K, as on SM90. No forward
uses it, so it needs run-to-run determinism only.

## Schedule (never changes a byte)

* One CTA covers 128 rows x 256 columns; `cta_group::2` pairs two CTAs for 256 rows when M > 128.
* Tensor memory holds two FP32 accumulators, which consecutive segments use in turn.
* Decode splits a tile's segments over several CTAs. Each stores an FP32 subtree root, and the last
  to arrive (one 32-bit ticket per tile) folds them. Eight streams per device get a ticket array;
  a further stream folds whole trees in one CTA.
* As on SM90, CUDA graphs captured on one stream must not be replayed concurrently on several.

## Fail-closed rules

* Launches refuse any device other than SM100, unaligned rows, and shapes outside the segment rule.
* An SM100 build never routes a strict gen-2 op to a gen-1 kernel. The LM head has the overlay
  kernels only: with the overlay off, a bias, or a hidden size that is not a multiple of 32, it raises.
* The strict contract id reads `+gen2.sm100.<ops>` and each kernel id names its SM100 kernel and the
  digest of the SM100 sources (`SOURCE_ID`), so an H100 marker and a B200 marker never match.
* Gated attention runs the `mma.sync` schedule of the overlay source
  (`gated_attention_ov_attn.cu`, build id suffix `;sm100a=1`); there is no `tcgen05` version.
* Tensor parallelism above 1 is not qualified on SM100.

## Gates

`tests/ops/gemm/test_seg8_*.py`, `tests/ops/logprob/test_softcap_linear_logp.py` and
`tests/models/muse_glimmer/` run on an SM100 build as on SM90: equality with the simulated reference,
batch, chunk and decode invariance, run-to-run determinism, FP64 accuracy, and CUDA-graph replay equal
to eager.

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

**Sampled step.** The engine needs the logits before it knows the target. `softcap_sample_sm100` runs
the one projection of the step and returns its softcapped values (FP32 to sample from, BF16 to keep)
and the partials of every canonical 128-column tile without a target. A target changes only its own
tile, so `softcap_sampled_logp_sm100` folds that tile again from the kept values, in the order of the
forward, and merges. The result has the bits of `softcap_linear_logp_sm100` for the same row and id,
and the sampled distribution is the reported one. The trainer keeps the one-shot forward. This is
path `lmhead_logp.sample` of the overlay switch; without it the logits take a second, 8-segment
projection, whose bits can differ from the reported one.

**Input gradient (dX) of the trainer.** It stays on cuBLASLt without split-K, as on SM90. No forward
uses it, so it needs run-to-run determinism only.

## Schedule (never changes a byte)

* More than 128 rows: one CTA covers 128 rows x 256 columns of a whole tree; `cta_group::2` pairs two
  CTAs for 256 rows. Tensor memory holds two FP32 accumulators, which consecutive segments use in turn.
* Up to 128 rows (decode): W is cut into (128 columns, segment) items and every SM streams its share
  of them, storing FP32 roots of aligned subtrees in a workspace. A second kernel folds them and runs
  the epilogue on all SMs. Up to 64 rows the MMA is 64 rows high instead of 128: a decode step runs at
  the power limit of the GPU, so products of rows that do not exist cost time.
* gate / up with 9 to 64 rows, when the output columns divide evenly over the SMs in multiples of 8:
  every SM computes its own columns of both halves and folds their trees itself. No partial sum goes
  through global memory; the sum of the first segments waits in tensor memory. Other shapes, LoRA and
  training use the schedules above.
* A decode step runs under a promise that no kernel in flight writes a weight (`constant_weights()`):
  the kernels above then load their first boxes of W before the previous kernel is done. Without the
  promise they wait.
* The launch picks between the two with a cost model of B200; `per_cta` and `cta_group` force one.
* MMAs, commits and TMA loads are issued by a whole warp and predicated by one `elect.sync`. Issued
  under `if (lane == 0)`, the compiler wraps each of them in a loop of 70 to 100 cycles.
* As on SM90, CUDA graphs captured on one stream must not be replayed concurrently on several.

## Fail-closed rules

* Launches refuse any device other than SM100, unaligned rows, and shapes outside the segment rule.
* An SM100 build never routes a strict gen-2 op to a gen-1 kernel. The LM head has the overlay
  kernels only: with the overlay off, a bias, or a hidden size that is not a multiple of 32, it raises.
* The strict contract id reads `+gen2.sm100.<ops>` and each kernel id names its SM100 kernel and the
  digest of the SM100 sources (`SOURCE_ID`), so an H100 marker and a B200 marker never match.
* Gated attention has its own SM100 schedules (`csrc/cuda/attention/gated_attention_sm100.cuh`, build
  id suffix `;sm100a=2`). They return the bytes of the `mma.sync` kernels of the pinned overlay
  source; see [global-gated-attention](global-gated-attention.md#10-sm100-schedules).
* Tensor parallelism above 1 is not qualified on SM100.

## Gates

`tests/ops/gemm/test_seg8_*.py`, `tests/ops/logprob/test_softcap_linear_logp.py` and
`tests/models/muse_glimmer/` run on an SM100 build as on SM90: equality with the simulated reference,
batch, chunk and decode invariance, run-to-run determinism, FP64 accuracy, and CUDA-graph replay equal
to eager. `test_column_schedule_gives_the_bytes_of_the_runs` checks the gate / up decode schedule
against the simulated reference and the runs. `tests/ops/logprob/test_softcap_sample_sm100.py` compares the sampled step with the one-shot
forward at every kind of target position.

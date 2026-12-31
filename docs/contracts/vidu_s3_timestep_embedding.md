# Vidu S3 timestep embedding and pinned table (RFC #1015 item 25)

Profile `vidu-s3-temb-cuda-v1`. Files: `csrc/cuda/embedding/vidu_s3_timestep_embedding.cu`,
`rl_engine/backends/cuda/embedding/vidu_s3_timestep_embedding.py`,
`rl_engine/ops/embedding/vidu_s3_timestep_embedding.py`,
`tests/ops/embedding/test_vidu_s3_timestep_embedding.py`,
`benchmarks/benchmark_vidu_s3_timestep_embedding.py`
(evidence in `docs/assets/validation/vidu-s3-timestep-embedding/`).

Upstream semantics were read from the released inference code, GensPI/Vidu-S3 commit `8bbc0e7f`:
`engine/transformer/modules/layers.py` (`TimestepEmbedding`) and the load-time precompute in
`engine/transformer/models/dense_backbone.py` / `moe_backbone.py`. The implementation here is
clean-room; no upstream code is copied. Weights pinned `GensPI/Vidu-S3@7c4b7ba8` (tensors
`timestep_embed.{linear1,linear2}.{weight,bias}`, BF16, hidden 4096, identical shapes for Mini
and Pro, Avatar and Editing).

## 1. Semantics and cast points

```
tm      = bf16(t_bf16 * 1000)              # t is a bf16 tensor; the product is rounded to bf16
freq[i] = expf(((-ln 10000 as fp32) * i) / 128), i = 0..127          (fp32)
phase   = float(tm) * freq[i]                                          (fp32)
feat    = bf16([cos(phase), sin(phase)])   # 256 = 128 cos then 128 sin
pre     = bf16(feat @ W1^T + b1)           # W1 [H,256]
hid     = bf16(silu(float(pre)))           # fp32 evaluation, one rounding
out     = bf16(hid @ W2^T + b2)            # W2 [H,H]
```

* The `fp32_silu` flag (Avatar dense: True; Editing dense and Pro: False) selects
  `silu(h.float()).to(bf16)` vs `silu(h)` on a bf16 tensor. Both evaluate `x / (1 + exp(-x))` in
  fp32 and round once, so they are bit-identical on CUDA and on CPU (verified on all four released
  weight sets: 0 differing elements, CPU table and CUDA). The flag is therefore validated and recorded in the
  table identity but does not change the kernel.
* Pro (`moe_backbone.py`) uses the same `TimestepEmbedding` class (bf16, `fp32_silu=False`); there
  is no exp-vs-exp2 mode in the released code. The only difference from Avatar is the SiLU flag, which is
  numerically a no-op.
* `t` must be a bf16 tensor (fail-closed otherwise): the released path creates the time tensor
  with dtype bf16 before the `* 1000`, so e.g. `0.953125` is exact but `0.953125 * 1000` becomes `952`.

## 2. The released table is computed once, on the CPU, in BF16

At model load the released code evaluates the module for `schedule = timesteps (+ i0_renoise_t if
nonzero)` with autocast disabled, on the CPU, one time per call (batch of 1). Avatar:
`(0, 0.75, 0.953125, 1.0)`; Editing `(0, 0.75, 1.0)`. These rows feed the AdaLN precompute of
every block (row 15) and the FinalLayer scale.
`rl_engine.ops.embedding.vidu_s3_timestep_embedding.build_released_table` reproduces exactly that
path; `PinnedTimestepTable.build` wraps it and records a `TableIdentity` (task, schedule,
dtype/shape, `fp32_silu`, **sha256 of the table bytes computed at runtime**, producer
`cpu-bf16-torch`, torch version, `torch.backends.cpu.get_cpu_capability()`). Hashes of real-weight
tables are never committed.

## 3. Strict-mode contract: look the table up, do not recompute

Measured on the H20 box (AMD EPYC 9K84, torch 2.8.0, `AVX512` CPU capability), real released
weights (counts = bitwise differing bf16 elements of the 4 x 4096 (Avatar) / 3 x 4096 (Editing)
table, vs the pinned batch-of-1 CPU table; full matrix in `summary.md` / `temb-consistency.png`):

| recompute path | Avatar Mini | Editing Mini | Avatar Pro | Editing Pro |
|---|---|---|---|---|
| CPU, one batched call instead of batch-1 | 3 | 2 | 18 | 6 |
| CPU, oneDNN/mkldnn off | 23 | 83 | 49 | 6 |
| CUDA torch (batched or M=1, same result) | 100 | 104 | 93 | 52 |
| CUDA temb `fused` profile | 71 | 83 | 71 | 13 |
| CUDA temb `det` profile | 100 | 104 | 93 | 52 |

Component causes (same machine): `exp` CPU vs CUDA differs in 35 of 128 frequencies, which after
the bf16 rounding of cos/sin flips 1 of ~1000 feature elements; the CPU and CUDA bf16 `linear1`
differ in 2-7 elements and `linear2` in 43-75 elements even for *identical* inputs (different
reduction orders). SiLU is identical. Consequences:

1. A GPU recomputation of the table is **not** bitwise equal to the released CPU table with any
   kernel, including the strict one. Differences are 1-2 bf16 ulp on 0.3-0.6 % of elements.
2. The CPU table itself depends on the batch composition (batched vs batch-of-1) and on the
   oneDNN code path, i.e. on the CPU ISA. The sha256 in the identity is evidence of *which* table
   was used, and two hosts may legitimately produce different tables.
3. Therefore **strict mode: training consumes the same table tensor as rollout, by step index**
   (`PinnedTimestepTable.lookup(i)`, rows of the pinned tensor, `to(device)` keeps the bytes).
   The table (bytes + `TableIdentity`) must be shipped from the rollout/export side or built once
   with `build_released_table` and its sha256 compared. Recomputing it on a GPU is a *perf/audit*
   profile whose measured mismatch above is the evidence, not a pass.

## 4. The CUDA op (`vidu_s3_timestep_embedding`)

For callers that need embeddings for arbitrary per-sample `t` (training with continuous
timesteps) or want to fine-tune the time MLP. Two GEMM profiles; **each is batch invariant and
deterministic by itself, they are not bitwise equal to each other, and a process must not mix
them for one comparison** (the profile is an explicit argument, `gemm="det"` is the default):

* Features (both profiles): `expf/cosf/sinf`, IEEE division, no fast math (`#error` on
  `__USE_FAST_MATH__`, the build rejects `KERNEL_ALIGN_USE_FAST_MATH`). **Bitwise equal to torch
  CUDA** (tests: `test_features_*`, 0 mismatching elements; also the SiLU).
* `gemm="det"` (default; training / any M): features kernel, then `torch.addmm` on the repo's
  det_gemm cuBLASLt no-split-K contract (`CUBLAS_WORKSPACE_CONFIG=:16:8`,
  `CUBLASLT_WORKSPACE_SIZE=1` at process start, sm_90; otherwise the op raises, fail closed),
  bias in the cuBLASLt epilogue (single rounding, as the released `nn.Linear`), SiLU kernel,
  second `addmm`. Batch invariance is the det_gemm contract (no split-K, fixed kernel
  selection) and is tested for M = 1..1100, tails and permutations.
* `gemm="fused"` (latency, M <= ~16): one tensor-core kernel per linear
  (`mma.sync.m16n8k16`, bf16 in / fp32 accumulate, W as the A operand). K is split in 8
  contiguous slices (one warp each); each slice is a fixed sequence of mma steps from a zero
  accumulator, the slice partials are summed in order 0..7, then bias in fp32 and one rounding.
  The instruction sequence an element sees depends only on (n, K), never on M. Bit-stable per GPU
  architecture (the fp32 accumulation inside one mma is a hardware property). A shared-memory
  tiled variant of the same arithmetic (4-stage cp.async, 128x128 tiles) was built and verified
  bitwise identical to the skinny kernel for M = 1..4096, but at ~50 TFLOP/s (mma.sync) it stays
  2.2x behind cuBLAS (wgmma); it was dropped in favour of the det profile for large M.
* The two profiles are within bf16 rounding of torch and of each other, not bitwise equal to the
  CPU table (section 3).
* Supported hidden sizes (fused): 256, 512, 1024, 2048k (4096 is the released size). bf16
  weights only, contiguous, CUDA, 1-D bf16 `t`; anything else raises.
* Backward (autograd for `w1, b1, w2, b2`, both profiles): `dH = dOut @ W2` and
  `dW2 = dOut^T hid`, `dW1 = dpre^T feat` through the repo `det_gemm_linear_input_gradient` /
  `det_gemm_linear_weight_gradient` (raise when its contract is unavailable), a fixed-order
  SiLU-backward kernel (torch's `silu_backward` expression in fp32) and a fixed-order column sum
  for `db1, db2` (8 row phases, ascending rows inside, phases summed in order). Deterministic run
  to run. A weight gradient reduces over the batch, so it depends on the batch *composition* by
  nature. `t` carries no gradient.
* Out of scope: ROCm build (row marked "ROCm next"); a duplicate-time fast path (the released
  schedule has <= 5 distinct times; use the table).

### Performance (H20, torch 2.8, hidden 4096; `summary.md` has the full tables)

Forward, cold HBM, microseconds: det 28.8 / 35.0 / 89.5 / 301 / 1199 at M = 1 / 64 / 256 / 1024 /
4096 versus torch eager 50.9 / 56.6 / 112 / 318 / 1177 (1.77x faster at M=1, 1.25x at 256, 1.06x
at 1024, 0.98x at 4096). The fused profile is the fastest at M <= 8 (37 us, 1.4x faster than
eager) but 2-5x slower than eager for M >= 64. Forward+backward: det 0.99 ms vs torch autograd
0.98 ms at M=1024 and 3.68 vs 3.48 ms at M=4096 (0.95x); at M=64 the python/launch overhead of the
det path dominates (0.55 vs 0.42 ms). At M <= 8 the det profile costs two no-split-K GEMMs
(~15 us each) and stays at 29 us; the fused profile's advantage there is that it is one
launch per linear with no cuBLAS dependency and works without the det env. Warm back-to-back
latency of det/torch is CPU launch bound (about 115-135 us per call).

## 5. Fail-closed conditions

Non-bf16 `t` or weights, wrong shapes, non-CUDA tensors for `impl="cuda"`, unsupported hidden
size, `t.requires_grad`, unknown `impl`, non-bool `fp32_silu`, a schedule time not in the pinned
table (`KeyError`), a table whose bytes do not match the recorded sha256, an out-of-range step
index, `i0_renoise_t` for Editing.

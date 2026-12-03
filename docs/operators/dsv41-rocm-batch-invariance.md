# DSv4.1 ROCm model: batch invariance gaps (hand-off to the model operator line)

Status (2026-12-03): **open**, owned by the model operator line (roadmap M1 / M2). Found
while starting M4 on `dsv4.1-rocm`.

## Why it matters

M4 follows the CUDA release: rollout (vLLM), actor log-prob and training must give the
same bytes for a request, which is what makes the verl rollout / actor log-prob mismatch
zero. The three sides batch a request with different neighbours (continuous batching,
packed micro-batches), so every op must be **batch-invariant**: a row's bytes depend only
on that row. The CUDA release achieves this with batch-invariant GEMMs everywhere (main's
`docs/architecture/dsv41-design.md`, sections 6 and 9; its layerwise gate checks it).

## What fails

`scripts/check_dsv41_batch_invariance_rocm.py` runs the toy model
(`rl_engine/models/deepseek_v41/toy_rocm.py`, 7 layers, one of every layer role) on a batch
of 2 and on each request alone, and compares every trace point bitwise. First differences
(CUDA development path, RTX 4070 Ti; the same call sites go through hipBLASLt on ROCm, which
also picks kernels by row count):

```
DIFF request 0 layers.0.attention.residual (2, 24, 4, 1024): max |diff| 1.53e-05
DIFF request 0 layers.0.next_pre (2, 24, 4): max |diff| 5.96e-08
DIFF request 0 layers.1.attention.compressor_latent (2, 12, 512): max |diff| 0.000122
DIFF request 0 layers.1.attention.residual (2, 24, 4, 1024): max |diff| 0.0156
...
DIFF request 0 logits
NOT_BATCH_INVARIANT
```

Everything else checked is already byte-equal: embedding, attention input, q, raw KV,
indices, the sparse attention output, the MoE (router, experts, combine; M3) and the Engram
output.

## The call sites

Each is a library GEMM (`F.linear` / `torch.einsum`, hence hipBLASLt or rocBLAS on ROCm),
whose kernel choice, and therefore reduction order, depends on the number of rows.

| Site | What | CUDA release counterpart |
| :--- | :--- | :--- |
| `rl_engine/models/deepseek_v41/model.py:92` `F.linear(flat, hc_{kind}_fn)` | mHC mixes, FP32, K = hc_mult x H | batch-invariant `tf32_hc_prenorm_gemm` |
| `rl_engine/models/deepseek_v41/model.py:282` `F.linear(hidden.float(), self.head)` | LM head logits, FP32: the log-probs come from here | batch-invariant head GEMM (`head_logits`, `dsv4-logprob-v1`) |
| `rl_engine/models/deepseek_v41/attention.py:219` `einsum("bshd,btd->bsht", ...)` | indexer scores | DeepGEMM MQA logits (batch-invariant) |
| `rl_engine/models/deepseek_v41/attention.py:277` `einsum(...)` | grouped `wo_a` output projection | `Bf16OutputProjection`, per group on the BF16 GEMM |
| `rl_engine/models/deepseek_v41/compressor.py:70` `F.linear(x, self.wkv)` | compressor KV (ratio 1) | DeepGEMM BF16 GEMM |
| `rl_engine/models/deepseek_v41/compressor.py:72-73` `F.linear(x.float(), wkv / wgate)` | compressor KV and gate (ratio 2), FP32 | batch-invariant GEMM, fixed reduction order |

## Suggested fix

- Replace each site with a fixed-tile Triton GEMM: no split-K, no atomics, the K loop in a
  fixed order, `enable_fp_fusion=False`; tiles may depend on the architecture but never on M.
- BF16 operands: `rl_engine/backends/rocm/gemm/dsv41_bf16_linear.py::gemm` (M3; FP32 or BF16
  out, batch-invariant, tested in `tests/ops/moe/test_dsv41_moe_kernels_rocm.py`).
- FP32 operands (mHC mixes, head, ratio-2 compressor): the same kernel shape with FP32 inputs
  and `tl.dot(..., input_precision="ieee")` (not TF32), or keep TF32 deliberately, as CUDA
  does for the mHC pre-norm GEMM, and record the choice in the numeric profile.
- The einsums become plain 2-D GEMMs after a reshape (`wo_a` per group).
- Add a model-level test: the toy model's trace and logits byte-equal between a batch and
  each request alone, for prefill, chunked prefill and decode. The script above can become
  that test once it passes.

This changes the ROCm model's output bytes (hipBLASLt results are replaced), so any recorded
ROCm evidence that pins those bytes needs regenerating.

## M4 in the meantime

The layerwise gate and the end-to-end zero-mismatch check wait for this fix. The rest of M4
(serving-engine cache layout, decode graphs, the vLLM / verl integration code) also needs a
varlen, paged model interface first: see
[`dsv41-rocm-model-serving-interface.md`](dsv41-rocm-model-serving-interface.md).

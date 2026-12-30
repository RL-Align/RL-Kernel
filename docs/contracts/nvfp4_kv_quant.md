# QSA NVFP4 K/V round-trip contract (QW4-21)

This contract covers [RFC #923][rfc] work item **QW4-21** (`qwen4_qsa_kv_fp4_roundtrip`) for
`Qwen/Qwen4-35B-A3B`. It specifies the post-QK-norm, post-RoPE NVFP4 (E2M1 + per-16 E4M3FN scale)
K/V quantization, dequantization, and fused fake-quant round-trip operators used to keep training
and rollout K/V representations bit-identical.

## Reference rollout writer and scope

- **Reference rollout writer:** vLLM's Triton `_store_qat_row` (the SM89/SM90 path) in
  `vllm-project/vllm#71659` at commit `90d317c06a31765c1ab8326ac1afe60533be01a4`
  (`vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`) and its paged KV cache reader.
- **Not yet compared:** SM100/SM103 rollouts use FlashInfer NVFP4 quantisers, which typically
  compute `x * rcp(s)` and may use a swizzled scale layout. Byte parity against the FlashInfer
  writer is out of scope until that path is compared directly.
- **Platforms:** CUDA SM80+ kernels (`csrc/cuda/quant/nvfp4_kv_quant.{cuh,cu}`) use explicit
  IEEE-754 FP32 <-> E4M3FN integer bit math (no SM89-only FP8 instructions, no `--use_fast_math`).
  ROCm is not covered.

## Forward numerical contract

For every group of `GROUP_SIZE = 16` consecutive values along the last dimension (e.g. Qwen4
`head_dim = 256`, 16 groups per head):

```text
abs_x       = |x_fp32|
amax        = max(where(abs_x == abs_x, abs_x, +inf))        # NaN -> +inf
scale_fp8   = clamp(amax * fp32(1 / 6), 2^-9, 448).to(e4m3fn)
scale_byte  = where(amax < +inf, scale_fp8.view(uint8), 0x7F)
s           = scale_fp8.float()                              # 448.0 when non-finite
code        = round_to_nearest_even_e2m1(abs_x, s)           # scaled midpoints
nibble      = (signbit(x_fp32) << 3) | code                  # preserves -0.0
packed_byte = lo_nibble | (hi_nibble << 4)
```

Key arithmetic invariants:

- **Scale multiplication, not division:** `amax * fp32(1 / 6)` (`0x3e2aaaab`) matches vLLM's
  `_store_qat_row`. Replacing it with `amax / 6.0f` changes scale bytes near E4M3FN midpoints (for
  example, `amax = 0x44e3ffff` produces `304.0 -> 0x7A (320.0)` with `* fp32(1/6)`, versus
  `303.99997 -> 0x79 (288.0)` with `/ 6.0f`).
- **Scaled-midpoint RNE:** Comparing `abs_x` against exact products `{0.25, 0.75, 1.25, 1.75, 2.5,
  3.5, 5.0} * s` with alternating `>` / `>=` breaks ties to even E2M1 codes without division
  rounding error.
- **Non-finite isolation and signed zero:** Any group containing NaN or `±inf` receives scale byte
  `0x7F` (dequantizing to NaN) without affecting neighboring groups; `-0.0` preserves its sign bit.
- **Batch invariance:** Each 16-element group reduces within 2 lanes (BF16/FP16) or 4 lanes (FP32)
  with intra-group warp shuffles, so a row's bytes are independent of batch size or padding.
- **vLLM row layout:** `pack_vllm_nvfp4_row` concatenates `packed [..., D // 2]` and
  `scales.view(uint8) [..., D // 16]` into `uint8 [..., D // 2 + D // 16]` (`144` bytes per
  `head_dim = 256` row).

## Backward contract (pinned identity STE)

`nvfp4_kv_roundtrip` and `nvfp4_kv_roundtrip_cuda` use a pinned **identity straight-through
estimator (STE)**:

```text
dX = dY.to(x.dtype)
```

with zero saved tensors. This matches VeOmni's `kv_round/fp4` backward (`ByteDance-Seed/VeOmni`
`veomni/ops/kernels/kv_round/fp4/{eager,triton}.py` at `main` `5b845a97`, wired to Qwen4-Exp QSA
K/V in the open PR `ByteDance-Seed/VeOmni#1559`), which passes `grad_output` straight through
without range clamping.

## Entry points and shared constants

| Symbol | Module | Role |
| --- | --- | --- |
| `nvfp4_kv_quantize`, `nvfp4_kv_dequantize`, `nvfp4_kv_roundtrip`, `Nvfp4KvQuantOp` | `rl_engine.reference.quant` | PyTorch golden reference (CPU/CUDA) |
| `pack_vllm_nvfp4_row`, `unpack_vllm_nvfp4_row` | `rl_engine.reference.quant` | vLLM 144-byte row layout helpers |
| `NVFP4_GROUP_SIZE`, `NVFP4_SCALE_MIN`, `NVFP4_SCALE_MAX`, `NVFP4_E4M3_NAN_BYTE`, `NVFP4_E2M1_GRID`, `NVFP4_ROW_BYTES_PER_GROUP`, `VLLM_NVFP4_PR_COMMIT` | `rl_engine.reference.quant` | Shared spec constants (reused by QW4-25) |
| `nvfp4_kv_quantize_cuda`, `nvfp4_kv_dequantize_cuda`, `nvfp4_kv_roundtrip_cuda`, `Nvfp4KvQuantCudaOp` | `rl_engine.backends.cuda.quant` | Fail-closed SM80+ CUDA wrappers around `csrc/cuda/quant/nvfp4_kv_quant.cu` |

## Tests

- CPU golden and regression tests (including `amax = 0x44e3ffff` and identity STE):
  `tests/ops/quant/test_nvfp4_kv_quant.py`
- CUDA parity, batch invariance, `amax = 0x44e3ffff`, and optional 147,456-byte comparison against
  vLLM's `_store_qat_row` (`qsa_store_nvfp4_cache`, gated on vLLM + SM89+ CUDA):
  `tests/ops/quant/test_nvfp4_kv_quant_cuda.py`

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/923

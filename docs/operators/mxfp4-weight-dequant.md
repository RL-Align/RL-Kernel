# MXFP4 Weight Dequantization and Epilogue (Kimi K3.1)

## Summary

Deterministic MXFP4 (E2M1 with block-32 E8M0 scales) weight packing, BF16/FP32
dequantization, and staged FP32 epilogue operators for the frozen routed-expert
weights of `moonshotai/Kimi-K3.1-Pro` (RFC #924 work item 10).

- Matches the pinned `compressed-tensors` `0.17.0` layout (`w1`, `w2`, `w3`, and
  fused `w13`; low nibble first, block size 32) with zero raw-bit difference
  against the scalar oracle and existing `rl_engine.moe.mx_format` codec across
  all 4,080 valid `(nibble, E8M0 code)` pairs.
- Provides a staged, non-FMA FP32 epilogue aligned with unmerged LoRA deltas and
  optional MXFP8 E4M3 requantization.
- Supports zero-sync CUDA Graph replay over clone-first owned static handles and
  opt-in dynamic routing with a sticky device-side non-finite fault flag for
  downstream grouped expert GEMMs (work item 22).

## Entry Point

```python
import torch

from rl_engine.ops.moe.mxfp4_weight_dequant import (
    mxfp4_apply_epilogue,
    mxfp4_dequant_provenance,
    mxfp4_dequant_weight,
    stack_k31_expert_mxfp4_weights,
    validate_k31_mxfp4_weight_pair,
)

# 1. Validate and own packed MXFP4 expert weights ahead of CUDA Graph capture.
packed = torch.randint(0, 256, (3072, 1792), dtype=torch.uint8, device="cuda")
scales = torch.full((3072, 112), 127, dtype=torch.uint8, device="cuda")
handle = validate_k31_mxfp4_weight_pair(packed, scales)

# 2. Dequantize to BF16 (default) or FP32 on Hopper SM90.
weight_bf16 = mxfp4_dequant_weight(handle, dtype=torch.bfloat16)

# 3. The input accumulator already includes all block scales.
acc = torch.randn(4, 3072, dtype=torch.float32, device="cuda")
delta = torch.randn(4, 3072, dtype=torch.float32, device="cuda")

out_bf16 = mxfp4_apply_epilogue(
    acc,
    delta=delta,
    lora_scale=0.5,
    out_scale=1.0,
    requant=False,
)

print(mxfp4_dequant_provenance())
```

Checkpoint dictionaries and Item 07 fixtures can be stacked into an owned handle
directly with `stack_k31_expert_mxfp4_weights(source, projection="w13", layer=1)`.

### Indexed experts

`_C.k31_mxfp4_dequant_indexed(packed, scales, index, out=None)` dequantizes the experts
`index` of a `[E, R, C/2]` stack to BF16 `[G, R, C]` with the same elementwise decode,
without a gathered copy of the packed bytes. A negative index leaves its block unwritten.
It backs the strict Kimi-K3.1 experts and also runs on SM100; the operators above stay
SM90 only.

### Repeated calls and synchronization

For training and rollout, validate packed weights once during checkpoint load.
Keep the owned handle across batches. A raw weight pair forces a CUDA-to-host
check for scale code 255 on **every** call. Raw scale vectors also synchronize
in eager mode. Use `validate_e8m0_scale` and `validate_finite_scale` for static
vectors. Construction clones the buffers and fingerprints them in chunks of at most 64 MiB. Reusing those
handles avoids the checks. Requantization still checks output finiteness.

### When row and column scales apply

A single-block diagnostic GEMM with K=32 can produce an unscaled FP32 dot
matrix. Its activation block has one E8M0 scale per row, and its weight block
has one scale per output column. The epilogue can apply exactly these two
vectors before adding a LoRA delta. The test `test_single_block_epilogue_scales` exercises this case.

For the routed projections with K=3584 or K=3072, scales can differ every 32
elements. Apply each scale to its own block during decoding or inside the GEMM main loop. Leave
`row_scale` and `col_scale` unset on the final accumulator. The routed MLP
applies the route weight inside SiTU, so it also leaves `out_scale_vec` unset.

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| CUDA (Hopper SM90) | `rl_engine.backends.cuda.moe.mxfp4_weight_dequant` | `_C.k31_mxfp4_dequant_bf16`, `_C.k31_mxfp4_dequant_fp32`, `_C.k31_mxfp4_epilogue` (`csrc/cuda/moe/k31_mxfp4_dequant.cu`) | Supported on SM90 (`sm_90a`); fails closed on non-SM90 GPUs |
| ROCm | — | — | Not implemented; tracked under RFC #924 |
| PyTorch reference | `rl_engine.reference.moe.mxfp4_weight_dequant` | Pure PyTorch (CPU / CUDA) | Reference oracle only; not used as an implicit fallback from the CUDA public API |

## Tensor Contract

### Dequantization (`mxfp4_dequant_weight`)

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `packed` | `[..., N, K // 2]` or `ValidatedK31MXFP4Weight` | `uint8` | CUDA SM90; exact rank and leading dimensions must match `scales` (broadcasting is rejected); lazy negative views (`is_neg()`) are resolved before native dispatch |
| `scales` | `[..., N, K // 32]` (omitted when `packed` is a validated handle) | `uint8` | Same device and leading shape as `packed`; `K` must be a multiple of 32; E8M0 code `255` (NaN) is rejected fail-closed |
| Return | `[..., N, K]` | `bfloat16` or `float32` | Contiguous output on the same CUDA device |

The native CUDA kernels guard 128-bit vector loads on 16-byte address alignment
and fall back to a byte-load scalar path for unaligned contiguous views. Global
byte offsets use 64-bit indexing (`> INT32_MAX`).

### Epilogue (`mxfp4_apply_epilogue`)

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `acc` | `[M, N]` (`N > 0`) | `float32` or `bfloat16` | CUDA SM90; contiguous after wrapper normalization (`N % 32 == 0` when `requant=True`) |
| `row_scale` | `[M]` or `ValidatedE8M0Scale` | `uint8` | Optional; same device as `acc`; E8M0 code `255` rejected before launch |
| `col_scale` | `[N]` or `ValidatedE8M0Scale` | `uint8` | Optional; same device as `acc`; E8M0 code `255` rejected before launch |
| `delta` | `[M, N]` | `float32` or `bfloat16` | Optional unmerged LoRA delta promoted to FP32 before scaling and addition |
| `lora_scale`, `out_scale` | Scalar `float` | `float` | Must be finite FP32 scalars |
| `out_scale_vec` | `[M]` or `ValidatedFiniteScale` | `float32` | Optional per-row routing scale; validated finite in eager mode. During active CUDA Graph capture with `allow_dynamic_routing_in_graph=True` and `requant=False`, requires a raw tensor and `out_nonfinite_flag` |
| `out_nonfinite_flag` | `[1]` | `uint8` or `int32` | Optional sticky device fault flag (requires `out_scale_vec`, mandatory when `allow_dynamic_routing_in_graph=True`). Zero the flag once before each check window. The kernel only sets it and never clears it. |
| `requant` | `bool` | `bool` | `False` returns `bfloat16`; `True` returns an `MXTensor` (`e4m3`, block 32) and rejects non-finite outputs |

## Dispatch Behavior

The public entry points in `rl_engine.ops.moe.mxfp4_weight_dequant` dispatch
directly to `rl_engine.backends.cuda.moe.mxfp4_weight_dequant` and report
execution metadata via `mxfp4_dequant_provenance()` (`k31-mxfp4-dequant-cuda-v1`
and `k31-mxfp4-epilogue-cuda-v1`).

- Non-CUDA, HIP/ROCm, and non-SM90 CUDA devices raise `MXFP4ContractError` fail-closed.
- Missing compiled `_C` symbols raise `RuntimeError` fail-closed.
- Validated handles (`ValidatedK31MXFP4Weight`, `ValidatedE8M0Scale`,
  `ValidatedFiniteScale`) clone caller buffers before checking values and
  recording SHA-256 fingerprints, allowing zero-sync CUDA Graph replay even if
  caller aliases are mutated after capture.
- When `allow_dynamic_routing_in_graph=True` is set outside CUDA Graph capture,
  eager execution still checks `out_scale_vec` for finiteness. Inside active
  graph capture, callers zero `out_nonfinite_flag` once before a replay window
  and check it after synchronization; kernel launches only set the flag so
  earlier faults are preserved across replays.

## Accuracy

Reference implementations live in `rl_engine.reference.moe.mxfp4_weight_dequant`:

- **Dequantization**: 0 raw-bit difference against the scalar oracle and
  `rl_engine.moe.mx_format.mx_dequantize` across all 4,080 valid E2M1 × E8M0
  pairs in both FP32 and BF16, preserving `-0.0` (`0x80000000`), code-0
  subnormals (`0x00400000` / `0x0040`), and the 12 IEEE `±inf` overflow pairs at
  E8M0 codes `253` and `254`.
- **Staged epilogue**: executes strictly non-FMA FP32 steps in order:
  `acc -> row_scale -> col_scale -> + lora_scale * fp32(delta) -> out_scale_vec -> out_scale -> bf16_rne`
  (with canonical BF16 quiet NaN `0x7fff` when `requant=False`, and exact
  `mx_quantize(..., "e4m3")` parity when `requant=True`). Matches the staged
  FP32 reference with 0 raw-bit difference and is audited alongside a wide-FP64
  reference.
- **Checkpoint parity**: 0 raw-bit difference on 10,240 committed first-row
  weights from pinned `Kimi-K3.1-Pro` Shard #2 (`layer 1, expert 0` `w1/w2/w3`),
  plus optional full-shard verification when `RLK_KIMI_K31_SHARD_PATH` is set.

## Performance Notes

Exclusive NVIDIA H200 measurements (`sm_90a`, measured D2D copy roof `4.133 TB/s`,
5 warmups, 20 CUDA-event samples preceded by a 256 MiB D2D L2 cache flush,
incremental peak memory above resident inputs/handle/copy buffers):

| Projection | Experts | CUDA median (ms) | Effective TB/s | Copy roof | CUDA inc. peak (MiB) | PyTorch median (ms) | PyTorch inc. peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w1/w3` | 1 | 0.0151 | 1.843 | 44.6% | 22 | 0.3489 | 136.5 |
| `w1/w3` | 16 | 0.1496 | 2.981 | 72.1% | 336 | 3.7467 | 2,184.0 |
| `w1/w3` | 64 | 0.5105 | 3.494 | 84.5% | 1,344 | 14.6743 | 8,736.0 |
| `w1/w3` | 112 | 0.8792 | 3.550 | 85.9% | 2,352 | 25.6146 | 15,288.0 |
| `w2` | 1 | 0.0153 | 1.822 | 44.1% | 22 | 0.3614 | 136.5 |
| `w2` | 16 | 0.1492 | 2.989 | 72.3% | 336 | 3.7434 | 2,184.0 |
| `w2` | 64 | 0.5104 | 3.495 | 84.5% | 1,344 | 14.6732 | 8,736.0 |
| `w2` | 112 | 0.8783 | 3.554 | 86.0% | 2,352 | 25.6288 | 15,288.0 |

The [validation report](../assets/validation/kimi-k31-mxfp4-dequant/README.md)
links to the H100 and H200 measurements and the first-row checkpoint fixtures.
Run the following from the repository root on Hopper SM90.

```bash
export PYTHONPATH="$PWD"
export RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1
TORCH_CUDA_ARCH_LIST=9.0a python setup.py build_ext --inplace
python benchmarks/benchmark_kimi_k31_mxfp4_dequant.py \
  --output artifacts/kimi-k31-mxfp4-dequant/benchmark.json
```

## Tests

```bash
# Hopper SM90 CUDA + contract/reference suite
python -m pytest -q tests/ops/moe/test_mxfp4_weight_dequant_k31.py tests/ops/moe/test_mx_format.py

# CPU-only contract/reference suite
CUDA_VISIBLE_DEVICES="" python -m pytest -q \
  tests/ops/moe/test_mxfp4_weight_dequant_k31.py tests/ops/moe/test_mx_format.py

# Optional full Shard #2 checkpoint verification (2 tests skipped unless set)
RLK_KIMI_K31_SHARD_PATH="$CHECKPOINT_DIR/model-00002-of-000096.safetensors" \
  python -m pytest -q tests/ops/moe/test_mxfp4_weight_dequant_k31.py
```

## Known Limitations

- **Hardware**: NVIDIA Hopper SM90 only; ROCm, MUSA, Ascend, and non-SM90 CUDA
  devices fail closed.
- **No backward pass**: Kimi K3.1 routed-expert MXFP4 base weights are frozen
  (trainable updates use unmerged LoRA deltas), so no weight gradient is defined.
- **Checkpoint layout**: Only contiguous block-32 MXFP4 weights without
  `actorder`, `block_structure`, or `weight_g_idx` are supported; non-`None`
  group-reordering metadata is rejected fail-closed.
- **Runtime registry**: Uses direct module dispatch rather than the legacy
  `rl_engine.runtime.registry` table (which currently covers attention and
  logprob backends).

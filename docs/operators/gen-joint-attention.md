# BAGEL generation joint attention

`gen_joint_attention` implements BF16 grouped-query attention for BAGEL-7B-MoT
generation and cached prefill. Each packed CFG branch attends to its own KV
span. The canonical BAGEL geometry is 28 query heads, 4 KV heads, and head
dimension 128. Other positive head counts with `Hq % Hkv == 0` are supported
(`Hq <= 65,535` on the strict materializing backends).

## Inputs and outputs

- `q` is `[total_q, Hq, 128]`. `k` and `v` are `[total_k, Hkv, 128]`.
  All three tensors must be BF16 on the same NVIDIA CUDA device.
- `cu_seqlens_q` and `cu_seqlens_k` are 1-D int32 cumulative offsets on CPU
  or the input GPU. Both start at zero and end at the corresponding token
  total. Each branch must satisfy `Skv >= Sq > 0`. CPU offsets avoid copying
  device offsets to the host for validation. FA4 copies offsets to the input GPU.
- `out` has the query shape and dtype. `return_lse=True` also returns detached
  FP32 log-sum-exp values in `[Hq, total_q]` order. First-order gradients for
  `q`, `k`, and `v` have their respective input shape and dtype.
- The default scale is `128 ** -0.5`. A custom `softmax_scale` must be finite
  and positive. Split-KV is disabled (`num_splits=1`).

Generation uses `causal=False`. Queries contain the generation markers and
latents, and KV also includes the prompt. With `causal=True`, cached prefill uses
the bottom-right boundary `j <= Skv - Sq + i`, where `i` is the local query
index and `j` is the local key index.

```python
from rl_engine.ops.attention import gen_joint_attention, pack_bagel_joint_branches

packed = pack_bagel_joint_branches([
    (prompt_k, prompt_v, gen_q, gen_k, gen_v),
    (None, None, uncond_q, uncond_k, uncond_v),
])
out, lse = gen_joint_attention(*packed, return_lse=True)
```

For padded inputs, `unpad_bagel_joint_attention(q, k, v, key_padding_mask)`
accepts `[B, H, S, 128]` tensors with a dense query sequence per branch and a
Boolean `[B, Skv]` mask. Keep entries are `True`. The adapter strips exterior
padding and rejects holes or empty spans. Both helpers preserve autograd
through the packed tensors.

## CUDA profiles

| Backend | Selection and hardware | Arithmetic |
| --- | --- | --- |
| `cuda_det_varlen_ref` | Auto on Hopper SM90 or explicit on SM90 | Native deterministic attention, no fast math |
| `triton_det_varlen` | Auto on other CUDA SM80+ GPUs or explicit on any SM80+ GPU | Shared deterministic Triton reductions with precise CUDA softmax and no native extension calls |
| `fa4_cute_varlen` | Explicit on SM90 with `allow_fa4_fastmath=True` | FA4 CuTe varlen with one split, GQA packing disabled, deterministic backward, and fast-math `exp2`, reciprocal and `log2` |

Unavailable backends or unsupported requests raise an error. ROCm remains
open. CPU execution is provided by the independent FP64 reference for
validation. The validation candidate `cuda-sm90` requires Hopper and a Hopper
backend.

The strict materializing profiles save FP32 probabilities for backward. At
`Sq=4098` and prompt lengths `[128, 32, 0]`, this requires 5.32 GiB per layer.
Use per-layer activation checkpointing or recomputation for 28-layer training
with these profiles. Because both strict materializing backends map `Hq`
to CUDA `grid.z` (limit 65,535), they validate `Hq <= 65,535` before launch.
Because the native `cuda_det_varlen_ref` backward kernel maps `ceil(Skv / 16)`
to CUDA `grid.y` (limit 65,535), its training path also validates
`Skv <= 1,048,560` per branch before launch.

## Validation

The [WS1 precision policy](../contracts/ws1-numerical-precision-standard.md) defines
separate accuracy and invariance gates. Tests compare output, LSE, and
`dQ/dK/dV` against independent FP64 math. On BF16, forward output and gradients
use `atol=0.05, rtol=0.02`. FP32 LSE uses `atol=1e-4, rtol=1e-4`.
Invariance compares raw integer bit patterns within a pinned backend across
CFG packing and reordering, causal chunking, padding removal, and local TP2
and TP4 head partitions. The local partitions require no distributed runtime.
For CFG branch reordering, the bitwise gradient guarantee covers the packed
`q`, `k`, `v` inputs and their corresponding packed `dQ`, `dK`, `dV` gradients;
if multiple branches share a single trainable upstream prompt K/V leaf tensor,
PyTorch autograd accumulates each branch's gradient onto that shared leaf in
branch order, so callers training shared prompts should keep branch order fixed
or accumulate externally in fixed FP32 order.

```bash
pytest -v tests/ops/attention/test_gen_joint_attention.py
python tools/validation/operators/check_operator.py \
  --op gen_joint_attention --candidate cuda --dtype bf16 --device cuda --check-grad
python benchmarks/operators/attention/benchmark_gen_joint_attention.py
```

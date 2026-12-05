# BAGEL Latent Embedding I/O

BAGEL's latent bridge packs VAE grids into tokens, creates the decoder input
embedding and projects the decoder hidden state back into a packed velocity
field. The strict execution path supports NVIDIA CUDA SM80+ GPUs (Ampere/Ada/Hopper+)
with BF16 activations, weights, and biases. On Hopper it reuses the deterministic
GEMM and CUDA SiLU kernels; on non-SM90 SM80+ GPUs (such as A100) or when
`RL_KERNEL_BAGEL_GEMM_BACKEND=triton` is selected, it runs a self-contained
Triton no-split-K GEMM, `libdevice.exp`-backed Triton SiLU (matching the CUDA
multiplication order), and Triton FP32 left-fold bias reduction with no `_C`
extension requirement.

## Packing and unpacking

`bagel_latent_pack(latents)` maps `[B, 16, 2h, 2w]` to `[B, h*w, 64]`.
Token `ih*w + iw` takes its feature at offset `(ip*2 + iq)*16 + ic` from
`latents[b, ic, ih*2 + ip, iw*2 + iq]`. This is the `chpwq → hwpqc`
layout. Qwen-Image uses the distinct `hwcpq` layout.

`bagel_latent_unpack(tokens, h, w)` reverses the mapping. Each Triton
permutation has an autograd backward that applies the inverse permutation.
The permutation APIs also accept FP32 tensors. For mixed resolutions, use
`bagel_latent_pack_varlen(images)` with a sequence of CHW tensors and pass the
corresponding patch grids to `bagel_latent_unpack_varlen(tokens, grid_shapes)`.

## Embedding and projection

`bagel_latent_embed_in` consumes packed rows `[T, 64]` and returns
`[T, 3584]`. It projects the packed rows through `vae2llm`, then adds the
timestep and position embeddings.

- **Timesteps** must be a finite FP32 vector in `[0, 1]` with one value per
  row. The timestep feature vector contains 128 cosines followed by 128 sines.
  The frequencies use the unscaled timestep and a maximum period of 10,000.
  Features cast to BF16 at the input of the `256 → 3584 → 3584` SiLU MLP.
- **Positions** come from a frozen `[4096, 3584]` checkpoint table. The
  operator derives the stride of 64 from the square row count.
  `grid_shapes=[(h, w), …]` describes the packed image order and resets
  position IDs at each image. If supplied, `position_ids` must match the
  derived IDs. A stale `max_latent_size=32` or stride-32 IDs raise
  `ValueError`. The standalone `bagel_latent_pos_embed` checks bounds.
  Callers of that helper own the stride.
- **Summation** is `((proj.float() + time.float()) + pos.float()).to(torch.bfloat16)`.
  The BF16 triple `[1.0, 2^-8, -1.0]` yields `0.00390625` with this rule
  and `0.0` with native sequential BF16 addition.

`bagel_latent_embed_out` consumes decoder rows `[T, 3584]` and returns
packed velocity rows `[T, 64]`. Pass `grid_shape=(h, w)` to unpack a batch
with uniform grids in the same call.

```python
from rl_engine.ops.packing.bagel_latent_io import (
    bagel_latent_embed_in,
    bagel_latent_embed_out,
    bagel_latent_pack,
)

batch, _, height, width = latents.shape
h, w = height // 2, width // 2
packed = bagel_latent_pack(latents).flatten(0, 1)
embedded = bagel_latent_embed_in(
    packed,
    timesteps_fp32,
    vae2llm.weight,
    vae2llm.bias,
    time_fc1.weight,
    time_fc1.bias,
    time_fc2.weight,
    time_fc2.bias,
    pos_embed_table,
    grid_shapes=[(h, w)] * batch,
)
hidden = decoder(embedded)
velocity = bagel_latent_embed_out(
    hidden, llm2vae.weight, llm2vae.bias, grid_shape=(h, w)
)
```

## Determinism and validation

Pin the backend to the same profile in rollout and training, and use the strict
bridge in both. On Hopper, `RL_KERNEL_DET_GEMM_BACKEND=sm90` rounds across its
BF16 tile merge tree, and `cublaslt_nosplitk` uses FP32 full-K accumulation
with `CUBLAS_WORKSPACE_CONFIG=:16:8` and `CUBLASLT_WORKSPACE_SIZE=1` at process
startup. For SM80+ CUDA GPUs (including A100), set
`RL_KERNEL_BAGEL_GEMM_BACKEND=triton` (`rlkernel.det_gemm.triton_nosplitk_cuda.v1`)
to select the pinned 64x64x32 no-split-K FP32-accumulating Triton GEMM,
`libdevice.exp`-backed Triton SiLU, and Triton FP32 left-fold bias gradient
without conflicting with the shared `det_gemm` resolver; it is selected
automatically on non-SM90 SM80+ GPUs when both variables are unset (`auto`),
while explicitly requesting `sm90`/`cublaslt_nosplitk` on non-SM90 GPUs or
setting `RL_KERNEL_DET_GEMM_BACKEND=triton` fails closed. The bridge disables
reduced-precision reduction and Split-K after the base GEMM initializes and
before the first GEMM runs.

Every linear layer adds its bias in FP32 after GEMM writes its BF16 result,
then casts back to BF16. Backward uses deterministic GEMMs for activation
and weight gradients, the CUDA SiLU VJP for the timestep MLP, and an FP32
row-order left fold for bias gradients. The position table remains frozen.

Acceptance uses the repository's [WS1 precision profile](../contracts/ws1-numerical-precision-standard.md).
The FP64 comparison uses fan-in-scaled weights and a token-mean loss cotangent.
Forward and input-gradient invariance use integer bit views across singleton,
3-CFG and mixed-grid packing within each pinned backend. ROCm is open.

### Shapes and dispatch

| Argument | Shape | Dtype |
| --- | --- | --- |
| Packed latent | `[T, 64]` | BF16 |
| Timesteps | `[T]` | FP32 |
| `vae2llm` weight and bias | `[3584, 64]`, `[3584]` | BF16 |
| Timestep FC1 weight and bias | `[3584, 256]`, `[3584]` | BF16 |
| Timestep FC2 weight and bias | `[3584, 3584]`, `[3584]` | BF16 |
| Checkpoint position table | `[4096, 3584]` | BF16 or FP32 |
| External position IDs | `[T]` | INT32 or INT64 |
| Decoder hidden rows | `[T, 3584]` | BF16 |
| `llm2vae` weight and bias | `[64, 3584]`, `[64]` | BF16 |

All tensors for the strict embedding and projection must reside on the same
NVIDIA CUDA SM80+ GPU. The operator makes contiguous copies where the kernels require
them. The runtime registry entry `bagel_latent_embed_io` resolves the input
embedding on CUDA and raises on platforms without a registered backend.
The public projection and packing functions dispatch directly to their kernels.

### Accuracy and benchmark

The `ws1-c1-v2` profile uses `(atol, rtol) = (1e-5, 1e-5)` for FP32 timestep
features, `(0.05, 0.02)` for BF16 embedding and projection outputs, and
`(0.10, 0.02)` for BF16 gradients. Permutations preserve every input bit.

```bash
python -m pytest -v tests/models/bagel/test_latent_embed_io.py
python benchmarks/operators/embedding/benchmark_bagel_latent_embed_io.py
```

The benchmark measures the strict bridge and a native PyTorch einsum and
`nn.Linear` baseline with the decoder bypassed. It covers 512px and 1024px
images with one row group and with three CFG branches. It reports forward
and forward-plus-backward latency and peak allocated memory.

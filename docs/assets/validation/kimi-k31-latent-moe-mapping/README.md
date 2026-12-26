# Kimi K3.1 latent MoE mapping validation

RFC #924 item 21 targets NVIDIA Hopper SM90. This run uses one H100 NVL,
CUDA 13.0 and PyTorch 2.14.0+cu130. The operator calls the same CUDA
SiTU-GLU profile as the routed expert path. It also uses the existing CUDA
slot combine for the gather VJP. See the
[operator guide](../../../operators/latent-expert-mapping.md) for the tensor
layouts and the EP ownership rules.

## Correctness

The mapping suite passed **100 tests** on SM90. The shared activation suite
passed **214 tests**. The mapping suite on CPU passed 33 and skipped 67.
Three of the SM90 tests compare the full-tile loads against masked loads
bitwise for contiguous and transposed operands. These loads remove redundant
bounds checks while keeping the same 64 × 128 × 64 reduction tiles.

- The four full-width projections are checked against FP32 with TF32 disabled
  and an independent FP64 reference under the WS1 tolerances.
- Latent RMSNorm rounds the normalized value to BF16 before scaling by
  gamma. The HF-order rounding witnesses are `0.64453125` and `0x0000`.
  Tests check the BF16 products for both input and gamma gradients before
  the respective FP32 reductions.
- The CUDA profile `situ-glu-cuda-v1` is required for both dense and shared
  MLPs. A missing implementation raises an error. The separate shared
  activation suite checks the ABI and numerical behavior.
- The row-local outputs and input gradients are checked bitwise under
  permutations and singleton versus packed inputs. Logical keys determine
  parameter reductions across microbatches, including all-padding calls and
  reused buffers. Eager duplicate detection reads a scalar status. A test
  rejects any conversion of the key vectors to Python lists.
- The dispatch map is checked against a tuple-sort oracle. The EP cases
  simulate multiple owners on one GPU. EP=1 gather backward uses FP32
  addition in ascending slot order and one BF16 output cast. EP>1 requires
  returning all slots to the source before the fold. No physical multi-rank
  communication was measured.
- Graph tests vary keys, row order and active counts at fixed physical shapes.
  Misaligned, zero-stride and lazy negative gradients are covered separately.

## Performance

The [benchmark summary](perf.json) lists CUDA-event and wall-clock
medians and incremental memory peaks for all 30 forward cases and the
gather backward comparison. Forward arrays follow `tokens` order (1, 8,
64, 512, 2,048 and 4,096). Each case used five warmups and 20 synchronized
samples. The table shows CUDA-event times at 4,096 tokens and peak
PyTorch allocations above resident inputs.

| Operation | Strict ms | Native ms | Strict MiB | Native MiB |
| --- | ---: | ---: | ---: | ---: |
| Latent down | 0.678 | 0.446 | 28 | 28 |
| RMSNorm and up | 0.780 | 0.669 | 84 | 168 |
| Shared experts | 3.519 | 3.233 | 200 | 576 |
| Dense layer | 24.477 | 17.590 | 1,056 | 3,168 |
| Dispatch | 0.559 | 0.317 | 4.037 | 2.761 |

For the **gather backward** measurement, 16,384 tokens produce 262,144
expert rows of width 3,584. The incoming BF16 gradient and the retained
forward graph are resident before timing. The CUDA result matches the old
ascending-slot scatter and fold bit for bit. The old path allocates both a
3,584 MiB FP32 conversion and a 3,584 MiB zero-initialized slot tensor.
The new path allocates the inverse permutation and the BF16 output.

| Gather backward | Median ms | Incremental MiB |
| --- | ---: | ---: |
| Previous FP32 scatter and fold | 11.133 | 7,170 |
| Shared CUDA combine | 0.722 | 114 |

## Reproduction

Run from a checkout of this branch on SM90. The extra long-context comparison
allocates both the input gradients and the previous FP32 scatter buffers.
The benchmark writes individual samples to the specified output file.

```bash
export PYTHONPATH="$PWD"
export RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1
TORCH_CUDA_ARCH_LIST=9.0a python setup.py build_ext --inplace
python -m pytest -q -ra tests/ops/moe/test_latent_expert_mapping_k31.py
python -m pytest -q -ra tests/ops/activation/test_situ_glu*.py
python benchmarks/benchmark_kimi_k31_latent_moe_mapping.py \
    --gather-backward-tokens 16384 \
    --json artifacts/kimi-k31-latent-moe-mapping/benchmark.json
```

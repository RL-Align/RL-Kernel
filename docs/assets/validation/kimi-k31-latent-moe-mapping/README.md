# Kimi-K3.1 latent MoE mapping validation

RFC #924 WS1 item 21, based on `upstream/test-kimi-k31` at `8990c226`. The Hopper run used one NVIDIA H200 (SM90) on `cn275`, Slurm allocation `19840214`, driver `580.105.08`, Python `3.12.16`, PyTorch `2.14.0+cu130`, and Triton `3.8.0`. Python loaded `rl_engine` and the prebuilt `rl_engine/_C.cpython-312-x86_64-linux-gnu.so` from the main checkout. The run used the standalone FP32 SiTU-GLU, the existing CUDA RMSNorm extension, and fixed `64 × 128 × 64` GEMM tiles with up to eight row tiles grouped for weight reuse.

## Correctness

| Run | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| CPU-only scoped pytest | 24 | 33 | 0 |
| H200 scoped pytest | 57 | 0 | 0 |

- The dense and shared MLPs, routed down-projection, and post-combine RMSNorm/up-projection pass the `ws1-c1-v2` BF16 tolerances against TF32-disabled FP32 and independent FP64 forward and backward references at full K3.1 widths. The routed/shared add matches PyTorch BF16 add bit for bit.
- RMSNorm matches the extension and the staged FP32-scale-then-BF16-cast formula bit for bit. The cast-before-scale HF reference passes the same tolerance profile. The fixtures distinguish the normal rounding case (0.640625 strict, 0.64453125 HF) and subnormal case (`0x0004` strict, `0x0000` HF).
- Every tested row-local forward and input-gradient tensor matches bit for bit after row permutation and when comparing a singleton with packed `T=17, 64, 512, 2048`. Every BF16 parameter gradient matches bit for bit across permutations and microbatch partitions of the same five logical rows, including five singleton microbatches, with two- and three-column logical keys.
- The dispatch map matches an independent Python tuple-sort oracle for all supported EP sizes, empty owners, empty experts, and explicit non-monotonic global IDs. The owner rejects duplicate keys even across different local experts. The EP-group range validator rejects overlapping source intervals even when sources route to different owners. IDs `0` and `2^59 - 1` round-trip bit for bit through owner regrouping, including `INT64_MAX` at slot 15. Input-contract tests cover invalid IDs, slot rows, layer roles, key shapes, and EP sizes.
- CUDA Graph replay matches eager execution for EP=1 and fixed-count EP=2 dispatch, including regroup, gather, scatter, and changed replay inputs. It also matches eager forward and first-order backward for all four projection entry points. The eager canonical session uses logical keys to coordinate parameter reductions across microbatches.
- Black, isort, flake8, Ruff, mypy, and Git whitespace checks pass for the change.

The EP tests model multiple source ranks and owners with tensors on a single device. EP collectives and ROCm execution are outside this validation. The packed SiTU-GLU test exercises the PR #931 signature through both import paths and checks the standalone formula. [SiTU-GLU PR](https://github.com/RL-Align/RL-Kernel/pull/931)

## Forward latency and memory

The benchmark used five warmups and 20 synchronized samples per backend and case at `T=1, 8, 64, 512, 2048, 4096`. It records median CUDA-event and synchronized wall times, along with peak allocated PyTorch memory above resident inputs. The native baseline uses PyTorch BF16 linears, eager SiTU-GLU, HF-order RMSNorm, and stable PyTorch sort with a histogram for dispatch. The native dispatch uses valid precomputed routes. The strict dispatch includes contract validation. [Per-sample data](h200-benchmark.json)

| Operator | T | Strict ms | Native ms | Strict peak MiB | Native peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Latent down | 1 | 0.386 | 0.079 | 0.007 | 0.007 |
| Latent down | 8 | 0.383 | 0.079 | 0.055 | 0.055 |
| Latent down | 64 | 0.383 | 0.080 | 0.438 | 0.438 |
| Latent down | 512 | 0.437 | 0.080 | 3.500 | 3.500 |
| Latent down | 2048 | 1.336 | 0.195 | 14.000 | 14.000 |
| Latent down | 4096 | 2.099 | 0.327 | 28.000 | 28.000 |
| Latent RMSNorm + up | 1 | 0.335 | 0.281 | 0.021 | 0.041 |
| Latent RMSNorm + up | 8 | 0.331 | 0.282 | 0.164 | 0.328 |
| Latent RMSNorm + up | 64 | 0.330 | 0.281 | 1.312 | 2.625 |
| Latent RMSNorm + up | 512 | 0.556 | 0.286 | 10.500 | 21.000 |
| Latent RMSNorm + up | 2048 | 1.202 | 0.399 | 42.000 | 84.000 |
| Latent RMSNorm + up | 4096 | 2.128 | 0.523 | 84.000 | 168.000 |
| Shared MLP | 1 | 1.227 | 0.451 | 0.176 | 0.141 |
| Shared MLP | 8 | 1.226 | 0.455 | 1.406 | 1.125 |
| Shared MLP | 64 | 1.233 | 0.451 | 11.250 | 9.000 |
| Shared MLP | 512 | 1.761 | 0.482 | 91.000 | 73.000 |
| Shared MLP | 2048 | 5.364 | 1.145 | 360.000 | 288.000 |
| Shared MLP | 4096 | 10.363 | 2.199 | 720.000 | 576.000 |
| Dispatch | 1 | 1.225 | 0.579 | 0.013 | 0.017 |
| Dispatch | 8 | 1.264 | 0.587 | 0.014 | 0.018 |
| Dispatch | 64 | 1.245 | 0.553 | 0.069 | 0.054 |
| Dispatch | 512 | 1.398 | 0.664 | 0.510 | 0.354 |
| Dispatch | 2048 | 1.410 | 0.675 | 2.021 | 1.386 |
| Dispatch | 4096 | 1.426 | 0.684 | 4.037 | 2.761 |
| Dense MLP | 1 | 2.089 | 0.542 | 0.967 | 0.773 |
| Dense MLP | 8 | 2.082 | 0.550 | 7.734 | 6.188 |
| Dense MLP | 64 | 2.095 | 0.561 | 61.875 | 49.500 |
| Dense MLP | 512 | 8.841 | 1.559 | 495.000 | 396.000 |
| Dense MLP | 2048 | 27.530 | 5.975 | 1980.000 | 1584.000 |
| Dense MLP | 4096 | 54.883 | 12.133 | 3960.000 | 3168.000 |

## Reproduce

Run the following from the main checkout inside the Hopper Slurm step. Use `CUDA_VISIBLE_DEVICES=""` with pytest for the CPU run.

```bash
source /scratch/jw10301/rl-kernel-setup/activate.sh
export PYTHONPATH="/scratch/jw10301/RL-Kernel"
export TMPDIR="/tmp/jw10301-kimi-k31-21"
export TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
python -c 'import rl_engine, rl_engine._C as ext; print(rl_engine.__file__, ext.__file__)'
python -m pytest -q -ra tests/ops/moe/test_latent_expert_mapping_k31.py
python benchmarks/benchmark_kimi_k31_latent_moe_mapping.py \
  --json docs/assets/validation/kimi-k31-latent-moe-mapping/h200-benchmark.json
```

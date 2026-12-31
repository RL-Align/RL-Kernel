# Qwen3.6 MoE projection evidence

Run from a Git checkout. The benchmark uses the pinned Qwen3.6-35B-A3B text
dimensions and synthetic BF16 weights. It measures the router projection,
one expert's fused gate/up projection and its down projection separately.
No checkpoint or tokenizer is needed.

## Reproduce

Use Python 3.10+ with PyTorch, NumPy and pytest. From the repository root:

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/models/qwen3_moe
python -m benchmarks.operators.moe.benchmark_projections \
  --device cpu --ranks 2 --output artifacts/moe/cpu.json
```

On Ascend, use a matching torch_npu installation and source the CANN
environment so that `bisheng` is on PATH. Build the extension at the revision
being tested. For one visible 910B device:

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
KERNEL_ALIGN_FORCE_ASCEND=1 python setup.py build_ext --inplace
python -m benchmarks.operators.moe.benchmark_projections \
  --device npu --ranks 1 --output artifacts/moe/ascend.json
```

Launch once. Each local rank runs the same independent inputs on CPU or on
logical `npu:<rank>`. Set `--ranks` to the number of visible devices to check
replicas across one node. No process group or inter-device collective is used.
The Ascend path requires the native BF16 deterministic GEMM extension.

## Interpret a record

- The default [configuration](../../../configs/benchmarks/qwen3_moe.json)
  defines the CPU generator seed, token counts, warmups and iterations. Override
  with `--config PATH`. Keep the same case order to replay the random draws.
- Before timing each case, the runner checks a forward pass against FP64
  with the shared WS1 reduction tolerance and compares two BF16 results
  bit for bit. It records a SHA-256 digest of the first output for comparison
  across replicas. A failed numerical check suppresses timing for that case.
- `mean_ms` is host wall time per forward call averaged over the measured loop,
  with device synchronization at both ends. Reference work, data transfer,
  process startup and warmup are outside the timed region.
- Exit code 1 indicates failed validation or execution. Inspect `errors` and
  `ranks` for missing workers, exceptions, partial cases and differences.
  Use a fresh output path for each run. The JSON records the revision, dirty
  flag, command, configuration, software and device details. Publish selected
  clean-checkout results under `reports/experiments/`.
- `untested` lists coverage gaps. A passing record covers only the measured
  forward projections. It provides no evidence for training, full-model
  throughput, or TP/CP/EP communication.

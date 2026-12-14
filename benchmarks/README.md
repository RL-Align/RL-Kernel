# Benchmarks

Implementations are grouped by the measured component: `operators`, `layers`,
`backends`, `distributed`, `models`, or `e2e`. Shared profiling code lives in
`common`/`profiling`; tuning experiments belong in `tuning`.

Examples, from the repository root:

```bash
python benchmarks/operators/gemm/benchmark_det_gemm.py --help
python benchmarks/distributed/benchmark_rocm_collectives.py --help
python benchmarks/e2e/benchmark_stateless_executor.py --help
```

Some benchmark entry points require their target accelerator libraries even for
help output. Install the matching CUDA/ROCm environment before using them.
Existing top-level benchmark filenames remain compatibility launchers.

Write new local outputs to `artifacts/benchmarks/`; reviewed measurements belong
in `reports/experiments`, release evidence in `reports/releases`. Historic output
is preserved in `reports/archive`. Keep weights, workload, warmup, repetitions,
clocks, compiler flags, library versions and backend provenance identical for
before/after comparisons. Report both raw samples and median latency; report
throughput and peak memory separately. The refactor has no automatic performance
regression percentage gate.

### Qwen4 paired GRPO measurements (QW4-65)

Run the same single-turn text workload in separate CUDA jobs. Use VeOmni
for A and the RL-Kernel engine and rollout plugin for B. Keep R3 enabled,
MTP disabled and generation lengths fixed. Retain the original JSON inputs.

At each completed step, call
`benchmarks.e2e.qwen4_perf.measure_step(step, metrics, requests, peak_bytes)`.
Pass verl's global step metrics, the final vLLM `RequestOutput` for each
sample before conversion to `TokenOutput` (enable stats, one completion per
request), and one peak allocation in bytes per GPU in rank order. Reset
PyTorch peak stats in each measured worker before the step and read
`torch.cuda.max_memory_allocated()` after synchronization. Use the same worker
scope for both runs. This measures allocator peaks, excluding other processes
and allocations outside PyTorch. The collector assumes no padding, filtering
or prompt rewriting between the rollout and the GRPO token count.

Save each job as a JSON object with `engine` (`veomni` or `rlkernel`),
`steps` (the collected list), and `config` containing these shared inputs:

- `precision` from the QW4-05 `PrecisionPair.to_dict()` for the starting snapshot,
  `r3: true`, `mtp: false`
- `gpus` in rank order, `layout` (TP, EP, SP, PLE, offload),
  `revisions` (checkpoint, verl, VeOmni, vLLM and RL-Kernel) and
  `environment` (driver, clocks, toolchain and libraries)
- `sampling` and `grpo` with the resolved common recipe, seed and batch sizes

Run `python -m benchmarks.e2e.qwen4_perf A.json B.json --warmup 5`.
The report pools tokens and seconds across the timed steps. Request medians
use engine timestamps, excluding queue delay. Decode starts after token one.
A ratio of 0.9 is a planning target. Check teacher-forced parity separately
with QW4-53 before using timings as release evidence.

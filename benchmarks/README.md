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

For a synchronous colocated verl V1 job, put this checkout on PYTHONPATH
and set these variables in the launcher and its Ray runtime environment.
Use separate output files for A and B. The config file contains the shared
`config` object below. The plugin fills in the GPU UUIDs, R3/MTP flags and
`memory_scope`. Use a fresh output path for each run.

```bash
export VERL_USE_EXTERNAL_MODULES=benchmarks.e2e.qwen4_verl
export RLK_QWEN4_PERF_CONFIG="$PWD/config.json"
export RLK_QWEN4_PERF_OUTPUT="$PWD/A.json"
```

Keep the trainer mode at `sync`, enable rollout routing replay and set
`actor_rollout_ref.rollout.disable_log_stats=false`. Use one completion
per request, no filtering, padding or prompt rewriting, and no speculative
decoding. The opt-in module replaces the sync trainer and vLLM replica in
the benchmark process. Run separately from diagnostic tracing and the
single-request QSA capture plugin. Use native rollout for A. B requires
a working `rlkernel` actor and `RL_KERNEL_QWEN4_ROLLOUT=strict`. A
logprob-only plugin cannot produce a B measurement.

The server records final request timings before conversion to TokenOutput.
The trainer resets CUDA peaks on the actor workers at step start, reads
them after weight sync and joins requests to verl's global metrics after
the step timer stops. Both arms include measurement RPC overhead in the
step time. Peak GiB covers PyTorch allocations in actor processes only.
It excludes separate vLLM processes and allocations outside PyTorch.
The trainer writes the run on normal completion.

For an external collector, `benchmarks.e2e.qwen4_perf.measure_step` accepts
the step number, verl metrics, completed RequestOutputs and one synchronized
peak allocation per rank in bytes. Use the same measurement scope for both
arms. The comparison checks the supplied metadata. It cannot attest which
kernels actually ran.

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

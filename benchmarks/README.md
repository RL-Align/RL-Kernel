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

Use synchronous verl V1 with colocated actors and vLLM on one CUDA node.
Put this checkout on PYTHONPATH. Set these variables in the launcher and
Ray runtime. Use fresh output paths for A (VeOmni), B (RL-Kernel) and the
optional second A.

```bash
export VERL_USE_EXTERNAL_MODULES=benchmarks.e2e.qwen4_verl
export RLK_QWEN4_PERF_CONFIG="$PWD/config.json"
export RLK_QWEN4_PERF_OUTPUT="$PWD/A.json"
```

Keep trainer mode `sync`. Enable R3 on the actor and rollout, set
`actor_rollout_ref.rollout.disable_log_stats=false` and disable MTP
for both training and rollout (`actor_rollout_ref.model.mtp.enable=false`).
Use one completion per request, no filtering, padding or prompt rewriting.
Run without diagnostic hooks or the QSA capture plugin. A uses native
rollout. B requires a working `rlkernel` actor and
`RL_KERNEL_QWEN4_ROLLOUT=strict`. The current diagnostic profiles cannot
supply B.

To include QW4-54 refits, add `rl_engine.integrations.qwen4.verl_plugin`
to the comma-separated `VERL_USE_EXTERNAL_MODULES` on **both** arms.
Use DP=PP=1 and leave `RLK_QWEN4_CAPTURE_QSA` unset. The server keeps
the weight and cache checks, including the cost of hashing each TP shard.

Provide the shared inputs in `config.json` for each run.

- `precision` from QW4-05 `PrecisionPair.to_dict()` for the starting snapshot
- `layout`, `revisions` (checkpoint, verl, VeOmni, vLLM and RL-Kernel) and
  `environment` (driver, clocks, toolchain and libraries)
- `sampling` and `grpo` with the resolved recipe, seed and batch sizes

On Blackwell, set `TRITON_PTXAS_BLACKWELL_PATH` to the same assembler
before starting the actor and rollout workers. Record its version and the
actual MoE backend in `environment`. On SM120 with Triton 3.8, compiling
the same GDN forward with ptxas 13.0 and 13.3 changed BF16 outputs.

The actor worker must enable replay dispatch as well as have its engine
configured for R3. In verl `73b8661`, `ActorRolloutRefWorker` only enables
dispatch for Megatron and VeOmni. The Qwen4 RL-Kernel engine needs
equivalent wiring before a B run can qualify.

The collector adds GPU UUIDs in rank order, R3 and MTP flags, the NVML
interval and each server's live vLLM settings. These include scheduling
limits, chunked prefill, eager/graph mode, KV dtype and skipped layers,
prefix caching and TP/PP/DP. The release profile requires NVFP4 KV on
every QSA layer and frozen BF16 PLE on the actor. Each run stores the
actor's engine settings separately. Compare parallelism, precision and
offload across arms, keeping kernel choices visible since the two engines
use different implementations.

Each step includes measurement RPC overhead. `peak_allocated_gib` covers
actor PyTorch allocations. `sampled_device_peak_gib` is the highest NVML
reading on any participating GPU, sampled every 20 ms. It includes vLLM
and other processes, and can miss shorter spikes. Use exclusive GPUs for
performance claims. For external collection, pass actor peak bytes per rank
to `measure_step`, plus `device_bytes` in GPU order and `concurrency` (peak
overlapping requests per server).

The trainer writes metadata to `A.json.jsonl` on the first step and appends
one row per completed step. After interruption, inspect complete lines in
the journal. Only normal completion writes the final `A.json` with
`engine`, `actor_settings`, `config` and `steps`.

Run A/B/A in order, then compare with

```bash
python -m benchmarks.e2e.qwen4_perf A.json B.json --repeat-native A2.json --warmup 5
```

Omit `--repeat-native` for one pair. Both comparisons check the full
workload including warmup and require the same peak concurrency per
server at each step. The report shows individual step times and rates,
pooled tokens per second and each B/A ratio. Request medians exclude queue
delay. Prefill ends at the first token and decode starts there. Equal peak
overlap does not guarantee identical scheduler batches. Check QW4-53
parity separately before treating any timing as release evidence.

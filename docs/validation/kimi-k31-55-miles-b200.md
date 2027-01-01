# Task 55 on B200: native Miles vs Miles + RL-Kernel strict

This page covers the B200 measurement path for row 55: two arms of the same Miles Kimi-K3.1 RL
loop on row 54's reduced release-schema fixtures (4 and 13 layers, 896 MXFP4 routed experts,
seeded synthetic weights). The two arms use the same image, Miles commit, data, seeds and topology.
The only difference is `RL_KERNEL_KIMI_K31_STRICT=1`, which turns on item 39 (trainer seams)
and item 40 (SGLang rollout seams). Row 53's 93-layer runs use the same launcher with the released
checkpoint.

## Running one arm

`scripts/kimi_k31_miles_perf_arm.py` runs inside the Miles image. `RL_KERNEL_KIMI_K31_PERF_DIR` is
set in both arms: the probe
(`rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/perf_probe.py`) then appends Miles'
own `Timer` phases, rollout token counts and the trainer allocator peak to
`perf-<host>-p<pid>.jsonl`. The launcher writes `launch.json` with the resolved Miles arguments and
the recipe flags it dropped. A step runs from the end of one weight sync to the end of the next,
because the driver awaits both.

`benchmarks/benchmark_kimi_k31_miles_seams.py` measures the forward and forward+backward of each
item 39 seam on one GPU: the Miles/Megatron native callable against the RL-Kernel strict callable,
at the fixture's shapes.

The scripts that compared, summarized and charted these runs are not part of the tree any more.
They are in the history of `test-kimi-k31` (#1063, #1201).

## Measurement notes

- Step 0 includes the initial weight sync and allocator warmup. It is excluded.
- `train_s` includes Miles' `log_probs` pass, because `--use-rollout-logprobs` is dropped and the
  trainer recomputes logp in both arms. `logprob_s` is that pass on its own. Phase clocks can
  overlap.
- Inside the Pyxis container `/proc/self/cgroup` resolves to the node's root memory cgroup. Its
  usage is mostly page cache from the shared filesystem. Host peaks therefore use node-wide
  `MemTotal - MemAvailable`. They include other tenants on the node, and the co-tenant job count
  per node is recorded with each run.
- HBM is NVML `used` per GPU, so it covers both SGLang's static pool and the trainer.
  `trainer_allocator_peak_bytes` is the PyTorch allocator peak of the trainer processes. By
  default no memory per process was recorded, and the matrix cells were measured that way, so
  a difference in their NVML peak cannot be assigned to the trainer or to SGLang. The interleaved
  timing run below records it per process.
- GPU-hours are measured-window GPU-hours, not billed hours.
- **Token counts.** The arms sample different tokens, so they do not generate exactly the same
  number. `generated_tokens` and `optimized_tokens` are recorded per step; compare each phase per
  generated token, not only as a median of seconds. Window throughput times the *median* step does
  not give the tokens per step: throughput divides by the sum of all step times, so one slow step
  lowers it and leaves the median unchanged. The matrix cells did not
  record per-response lengths, so their padding and micro-batch shape cannot be normalised
  afterwards (Miles logs the mean, median, minimum and maximum length and the micro-batch count per
  rollout). The probe now records `response_lengths`, and the interleaved timing run fixes them.
- **Readback.** The strict arm writes its dispatch readback when `RL_KERNEL_KIMI_K31_READBACK_DIR`
  is set: one ledger snapshot (host synchronisation) and one JSON line per *eager* SGLang forward,
  which is prefill; decode batches replayed from CUDA graphs write none. The native arm has no such
  step. For timing, leave the variable unset and collect the provenance in a separate strict run.
- **Arm order.** The arms of a cell run one after the other, native first, so anything that changes
  with time on the node (page cache, other tenants) is confounded with the arm. Interleave the arms
  (native, strict, native, strict) on an exclusive node for a timing claim, and report the spread
  over steps and between the repeats.
- Each arm needs its own JIT caches
  (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `XDG_CACHE_HOME`). With a shared cache the
  second arm starts with the first arm's compiled kernels: in one 4L cell the first arm compiled
  140 Triton kernels during measured steps (106 in a single step) and the second arm none. That
  inflates the second arm's window throughput; median step time is much less affected. The
  per-arm numbers of such a cell are not comparable.
- Keep those caches on node-local storage (the container's `/tmp`, one directory per run and
  arm), not on the shared filesystem. Inductor's compile workers write a cubin and the trainer
  loads it right away; on the shared filesystem that load intermittently failed with `CUDA
  driver error: file not found` or `Stale file handle` and killed the arm.
- Even with cold per-arm caches, the native arm can still compile Triton kernels in measured
  steps (new sequence-length shapes). That raises the native window time but not its median step.
  Neither number alone is enough: report the median, the window total and the range over steps.

## Interleaved timing run

For a strict against native timing claim, run the arms in blocks in one job on an exclusive node:
`native-1 strict-1 native-2 strict-2`, then `strict-readback`.

- Every arm uses `--fixed-response-len`: Miles generates with `ignore_eos` through
  `rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/fixed_length.py`, so each step has
  exactly samples x `--max-response-len` tokens in both arms. A response of another length stops
  the run.
- The timed strict arms leave `RL_KERNEL_KIMI_K31_READBACK_DIR` unset. The last arm sets it: it
  carries the strict provenance for the row 53 check against `native-1`, and its difference from the
  timed strict arms is the cost of the readback.
- Refuse arms with unequal tokens, different Miles arguments or readback in a timed arm. Call a
  phase slower or faster only if the step ranges of the two arms do not overlap, in the same
  direction, in every block.

A fixed length removes the new sequence shapes that make the native arm compile kernels in measured
steps. The result is the steady-state cost, not the cost of the variable-length workload.

## policy_loss cell

`scripts/kimi_k31_miles_perf_arm.py --loss policy` replaces the recipe's `--loss-type
score_centering --rollout-top-logprobs-num 128 --score-centering-is none` with `--loss-type
policy_loss` in both arms, as row 54's `--loss policy` does. The policy loss gets its logp from
`math_utils.compute_log_probs`, the recipe's loss from score centering's
`selected_log_probs_and_entropy`. Item 39 binds both, so both cells exercise the strict trainer
logp.

## What a cell does not show

- **Rollout seams that are still native (item 40).** The strict arm binds `attn_res`, `dsa_topk`,
  `kda`, `kda_conv`, `kda_norm`, `logp` (including the top-128 logprobs of `score_centering`),
  `rmsnorm`, `router_top16` and `situ_glu` in SGLang. `dense_projections`, `dsa_indexer_scores`,
  `dsa_sparse_attention`, `gated_mla_projections`, `lm_head` and `routed_experts_mxfp4` still run
  SGLang's own kernels (`PENDING_SEAMS` in
  `rl_engine/integrations/engines/rollout/sglang/kimi_k31_strict/seams.py`). The cost of a cell is
  the cost of the bound seams, not of a fully strict rollout.
- **Already-aligned arms.** SGLang deterministic inference supports the attention backends
  `ascend`, `fa3`, `fa4`, `flashinfer`, `intel_xpu` and `triton`, but not `dsa`. Kimi-K3.1 uses
  `dsa`, so `--sglang-enable-deterministic-inference` does not start on this image, and Miles
  `--true-on-policy-mode` depends on it.
- **32xH200.** Not run. The same path runs on H100 with `--hardware H100` and the reduced
  fixtures.

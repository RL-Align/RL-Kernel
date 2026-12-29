# Task 55 on B200: native Miles vs Miles + RL-Kernel strict

This page covers the B200 measurement path for row 55: two arms of the same Miles Kimi-K3.1 RL
loop on row 54's reduced release-schema fixtures (4 and 13 layers, 896 MXFP4 routed experts,
seeded synthetic weights). The two arms use the same image, Miles commit, data, seeds and topology.
The only difference is `RL_KERNEL_KIMI_K31_STRICT=1`, which turns on item 39 (trainer seams)
and item 40 (SGLang rollout seams). The report format and #994's `summarize` are described in
[kimi-k31-55-perf-report.md](kimi-k31-55-perf-report.md). This page only adds what is specific to
B200 and the reduced fixtures.

## Pipeline

1. **One arm.** `scripts/kimi_k31_miles_perf_arm.py` runs inside the Miles image with
   `RL_KERNEL_KIMI_K31_PERF_DIR` set in both arms. The probe
   (`rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/perf_probe.py`) appends Miles'
   own `Timer` phases, rollout token counts and the trainer allocator peak to
   `perf-<host>-p<pid>.jsonl`. `tools/validation/kimi_k31_node_sampler.py` samples NVML `used` per
   GPU and node-wide `MemTotal - MemAvailable` into `mem-<host>.jsonl`. The launcher writes
   `launch.json` with the resolved Miles arguments and the recipe flags it dropped.
2. **Step rows.** `python -m tools.validation.kimi_k31_perf_steps --probe <arm>/perf --mem
   <arm>/mem --run-id <id> --steps <n> --out <arm>-perf.jsonl` writes `kimi-k31.perf-step.v1` rows.
   Step boundaries are driver awaits: from the end of one weight sync to the end of the next.
3. **Run manifests and conditions (row 53).** `python -m tools.validation.kimi_k31_run_manifest`
   runs once per arm and writes #992's `kimi-k31.comparison-run.v1`. Then
   `python -m tools.validation.kimi_k31_comparison_b200 --native ... --strict ... --out
   comparison.json` runs #992's `compare` unchanged, in two modes. First it checks the manifests as
   written. That check is always rejected, because #992 is scoped to 32xH200 and the full
   checkpoint. Second, it runs with only the scope-pinned fields (`model_revision`, GPU type, node
   count, layouts, device inventory) replaced in copies, after checking that both arms carry
   identical values; `device_identity` says whether the manifests recorded their devices. If
   #992 then rejects only the strict arm's backend provenance, the record is
   `kimi-k31.comparison-conditions-only.v1` (exit 2). That record contains every other #992 check
   (all passed), the failed provenance checks and the observed provenance.
4. **Report.** `python -m tools.validation.kimi_k31_perf_cells --cell
   label=4L-1node,conditions=...,native=...,strict=... [--cell ...] --kernel-latency
   seam-latency.json --out cells.json --charts charts/` summarizes each arm with #994's `summarize`
   and adds deltas: strict / native ratios and differences for step time, throughput, each phase,
   GPU-hours per million generated tokens, HBM, host memory and allocator peak. The report accepts a
   conditions-only record and labels every chart with it. A rejection record is refused.
5. **Kernel latency.** `benchmarks/benchmark_kimi_k31_miles_seams.py` measures the forward and
   forward+backward of each item 39 seam on one GPU. It runs the Miles/Megatron native callable
   against the RL-Kernel strict callable at the fixture's shapes and writes `seam-latency.json`.
6. **Bundle (row 57).** #995's `create` needs `strict/consistency.json` and a #994
   `performance.json`, and #994 needs a `comparison-check.v1`. A cell with a comparison check gets
   `performance.json` from `python tools/validation/kimi_k31_perf_report.py --conditions
   comparison.json --native native/perf.jsonl --strict strict/perf.jsonl --out performance.json`.
   Without row 54's consistency report the cells are packed with `create-probe` and checked with
   `verify`.

## Measurement notes

- Step 0 includes the initial weight sync and allocator warmup. It is excluded with
  `--warmup 1`.
- `train_s` includes Miles' `log_probs` pass, because `--use-rollout-logprobs` is dropped and the
  trainer recomputes logp in both arms. `logprob_s` is that pass on its own. Phase clocks can
  overlap.
- Inside the Pyxis container `/proc/self/cgroup` resolves to the node's root memory cgroup. Its
  usage is mostly page cache from the shared filesystem. Host peaks therefore use node-wide
  `MemTotal - MemAvailable`. They include other tenants on the node, and the co-tenant job count
  per node is recorded with each run.
- HBM is NVML `used` per GPU, so it covers both SGLang's static pool and the trainer.
  `trainer_allocator_peak_bytes` is the PyTorch allocator peak of the trainer processes. By
  default the sampler records no memory per process, and the matrix cells were measured that way, so
  a difference in their NVML peak cannot be assigned to the trainer or to SGLang. The interleaved
  timing run below records it with `--per-process`.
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
  inflates the second arm's window throughput; median step time is much less affected. Such a
  cell is passed to `kimi_k31_perf_cells` with `perf_note=<reason>`: its conditions and
  provenance stay, its per-arm numbers are labelled not comparable, and it gets no deltas.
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
- `kimi_k31_node_sampler --per-process` also records GPU memory per process. `kimi_k31_perf_steps`
  then splits the HBM peak of the step, the rollout and the train phase into trainer, SGLang, other
  processes and the rest NVML does not assign (`hbm_by_role`).
- `python -m tools.validation.kimi_k31_perf_repeats --launch-dir <run> --perf-dir <perf> --out
  repeats.json --markdown repeats.md --chart repeats.png` writes the medians with their range and
  the ratio of each block. It refuses arms with unequal tokens, different Miles arguments or
  readback in a timed arm. A phase is called slower or faster only if the step ranges of the two
  arms do not overlap, in the same direction, in every block.

A fixed length removes the new sequence shapes that make the native arm compile kernels in measured
steps. The result is the steady-state cost, not the cost of the variable-length workload.

## policy_loss cell

`scripts/kimi_k31_miles_perf_arm.py --loss policy` replaces the recipe's `--loss-type
score_centering --rollout-top-logprobs-num 128 --score-centering-is none` with `--loss-type
policy_loss` in both arms, as row 54's `--loss policy` does. The policy loss gets its logp from
`math_utils.compute_log_probs`, the recipe's loss from score centering's
`selected_log_probs_and_entropy`. Item 39 binds both, so both cells exercise the strict trainer
logp. #992 pins `algorithm == score_centering`, so the conditions check uses
`kimi_k31_comparison_b200 --substitute-loss`. That mode has its own `checker_mode`, and its output
is always a conditions-only record, never a comparison check. `strict_provenance.accepted` in that
record says whether the real strict provenance passes #992. The loss is also printed in each
chart title.

## What a cell does not show

- **Row 54 consistency.** #995's `create` also needs `strict/consistency.json`, a
  `kimi-k31.multiupdate-report.v1` for the same strict run ID, with `pass` true and zero
  mismatched tokens. A row 55 cell does not produce it, and row 54's checker cannot be run on it
  afterwards: it needs row 54's per-step trainer / rollout token captures and per-sync digests. A
  cell is therefore packed with `create-probe` and `verify`. A full bundle needs a strict run that
  records row 54's captures and row 55's probe together, with every rollout seam bound (strict
  arithmetic v4).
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
  `--true-on-policy-mode` depends on it. The cell records the attempt as
  `aligned-sgldet/UNSUPPORTED.json`.
- **Full checkpoint and 32xH200.** Not run. The same path runs on H100 with `--hardware H100`
  and the reduced fixtures.

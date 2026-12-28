# Task 54 — strict multi-update evidence

The actual adapters (39–42) must export separate trainer and rollout captures at the same policy version. For each retained response token, export one JSONL row with source (trainer/rollout), sample_id, position, token_id, policy_digest (SHA-256 of canonical adapter contents), backend_id (actual strict implementation), fallback=false, logp_bits (eight lowercase hex digits representing the original FP32 bits, not a rounded decimal), and independent_recompute=true on trainer rows. Canonically sort by sample_id then position; sample identity includes request/trajectory identity and prompt context. Record input IDs/masks/positions and exact sampling/scoring semantics in the run evidence. The exporter must capture independent computations, not copy or fabricate logprobs. This checker verifies the supplied evidence, not its authenticity.

The manifest schema kimi-k31.multiupdate.v1 contains run_id and rollouts, each with contiguous step, policy_digest, trainer_file, rollout_file; all but the final rollout also have update with grad_norm, before_digest, after_digest, rollout_ack_digest, base_before_digest, base_after_digest. File paths are relative to the manifest. Hash the actual trainable adapter tensors in canonical order on trainer and rollout after sync, and use a canonical digest for the frozen base. Do not hash a version counter instead of weights. Record nonzero advantage/update evidence and all rank traces separately. Export all retained tokens, not a passing subset. This gate cannot independently prove that capture files contain the entire workload, so review token counts against the framework's metrics.

    python -m tools.validation.kimi_k31_multiupdate --manifest strict/steps.json --updates 3 --out strict/consistency.json

Three effective updates require four rollouts, including one final post-update rollout. The 10 and 100 update modes use the same rule. Exact raw bits, including signed zero, are checked; a float comparison alone is insufficient. A missing capture or stale adapter is an error. The report includes first differing token, exact count and mean/max absolute difference. No training loop or GPU result is claimed here. The CPU fixture is synthetic and must never be used as experimental evidence.

The single-H100 projection probe runs a rank-8 adapter with three real
SGD steps on a generated FP32 fixture and scores in BF16. It independently
scores the same rows as one 16-row training batch and as reversed 5/5/5/1
rollout batches using a separately copied adapter. It also records a native
projection for each policy. This is a local tensor copy and projected-token
loss, scoped to one operator.

    python -m tools.validation.kimi_k31_h100_consistency reports/kimi-k31-h100/consistency-new

The [summary table](../../reports/kimi-k31-h100/consistency/summary-table.md),
the [per-update table](../../reports/kimi-k31-h100/consistency/steps-table.md)
and the [consistency figure](../../reports/kimi-k31-h100/consistency/h100.png)
were recorded on an NVIDIA H100 80 GB. Single-H100 raw captures are archived under reports/experiments/kimi-k31-h100/consistency. These are local projection probes, not full-model RL evidence.


The CLI writes an explicit failed result for malformed evidence, instead of
silently dropping the requested output report. The single-device probe records
the actual batch partition sizes and uses the inverse permutation when
reassembling token rows. The archived captures and chart are unchanged; only
their repository location follows the contributor guide.

# QW4-68 async trainer profile

[QW4-68 in RFC #923](https://github.com/RL-Align/RL-Kernel/issues/923#52-claim-rows) records which policy generated each active response token in `colocate_async` and `off_policy`. Both modes are comparison-only, including batches where every token came from the current actor. The synchronous release path stays unchanged.

## Capture each decode attempt

A six-token response can start under policy 7 and finish under policy 9. These two executions have identical token IDs and identical version bounds.

| Policy per generated token | Tokens at actor version 9 | Tokens two versions behind |
| :--- | ---: | ---: |
| `7 9 9 9 9 9` | 5 | 1 |
| `7 7 7 7 7 9` | 1 | 5 |

Keep one `ResponseTrace` per trajectory, using a key unique to the individual completion. A prompt ID can be shared by several completions. Append only newly emitted tokens, in order, while each chunk still has one known serving weight version.

For the [verl client](https://github.com/verl-project/verl/blob/73b8661a77711ab3b125dd40c0fb9dd413dcac18/verl/workers/rollout/llm_server.py#L182-L196), call `trace.record_verl_output(output)` immediately after the server RPC returns in `LLMServerClient.generate`, before the client adds `min_global_steps` and `max_global_steps`. The adapter reads the serving weight version from `output.extra_fields["global_steps"]`. The [resume loop](https://github.com/verl-project/verl/blob/73b8661a77711ab3b125dd40c0fb9dd413dcac18/verl/workers/rollout/llm_server.py#L306-L402) loses chunk boundaries. The adapter rejects those merged outputs. Other producers can use `record_chunk` with their observed version.

## Profile a batch on the actor

This CPU example uses the merged [QW4-38 trainer contract](https://github.com/RL-Align/RL-Kernel/pull/1137). It uses two synthetic chunks, a tool observation and padding. The backend field identifies the intended rollout configuration.

```python
from rl_engine.contracts.profiles.qwen4_async_trainer import profile_async_batch
from rl_engine.integrations.engines.rollout.qwen4_async import ResponseTrace

trace = ResponseTrace("prompt-4/session-1/0")
trace.record_chunk([11, 12], policy_version=7)
trace.record_chunk([13], policy_version=9)

# Token 90 is a tool observation. The last token is padding.
sample = trace.to_sample([11, 12, 90, 13, 0], [1, 1, 0, 1, 0])
assert sample["token_policy_versions"] == [7, 7, None, 9, None]

payload = {
    "mode": "colocate_async",
    "backend": "cuda",
    "actor_weight_version": 9,
    "rollout_weight_version": 9,
    "refit_acked": True,
    "samples": [sample],
}
report = profile_async_batch(
    payload,
    actor_weight_version=9,
    sample_ids=["prompt-4/session-1/0"],
    response_mask=[[1, 1, 0, 1, 0]],
    max_staleness=2,
)
assert report["tokens_by_staleness"] == {"0": 1, "2": 2}
assert report["active_tokens"] == 3 and report["stale_tokens"] == 2
assert report["mixed_version_samples"] == 1
assert report["comparison_only"] and not report["release_gate"]
```

1. **Align the rollout.** Use the response IDs and response mask after tool insertion and padding. Convert tensor rows with `.tolist()`. Only active positions consume generated tokens. The count and ordered IDs must match exactly. If truncation removed generated tokens, retain the corresponding chunk prefix before alignment. Exclude whole padding rows.
2. **Preserve the records.** Carry each sample with its trajectory through the queue. Assemble the QW4-38 payload in trainer row order. Include the observed refit status, rollout weight version and actor snapshot used for scoring. Preserve separate actor and rollout weight digests when available.
3. **Check before scoring.** Supply the consuming actor's weight version, ordered sample IDs and loss masks directly from the trainer. A dataloader step cannot identify the generating policy. A mismatched snapshot, row or mask raises `ContractResolveError`.
4. **Read the report.** Each histogram key is the actor version minus the token's policy version. Counts are per active token. The optional `max_staleness` is inclusive and defaults to no ceiling. The example limit of two is caller policy. `report["trainer"]` preserves the validated QW4-38 batch for replay.

## Enable the verl V1 integration

The same opt-in patch targets two revisions of verl's CUDA `colocate_async` trainer. Use a clean checkout of either revision and make this RL-Kernel checkout importable on the driver and rollout workers.

| verl revision | TransferQueue behavior |
| :--- | :--- |
| [`73b8661a77711ab3b125dd40c0fb9dd413dcac18`](https://github.com/verl-project/verl/blob/73b8661a77711ab3b125dd40c0fb9dd413dcac18/verl/trainer/ppo/v1/tq_schema.py) | The streaming dataloader selects trajectories. Prompt and session status records share the training partition. |
| [`64aef647d08113b2dc3643624ec916dbf025926d`](https://github.com/verl-project/verl/blob/64aef647d08113b2dc3643624ec916dbf025926d/verl/trainer/ppo/v1/agent_loop_tq.py) | The replay buffer selects trajectories. The worker writes the prompt status and response rows. |

Both workers use `{uid}_{session_id}_{index}` for a trajectory. The adapter checks the captured identity against the key the worker actually writes. It rejects prompt or session markers in a scoring batch before reading tensors. Only synthetic padding rows are excluded.

From the RL-Kernel root, set `VERL_DIR` to the pinned verl checkout and apply the patch there.

```bash
patch="$PWD/rl_engine/integrations/orchestrators/verl/patches/qw4-68-verl.patch"
git -C "$VERL_DIR" apply --check "$patch" && git -C "$VERL_DIR" apply "$patch"
```

Append these overrides to an existing CUDA V1 launch. Use a fresh report directory for each run, including restarts. The optional limit of two is an example.

```bash
trainer.v1.trainer_mode=colocate_async \
  +trainer.v1.qw4_68.mode=colocate_async \
  +trainer.v1.qw4_68.report_dir=/tmp/qw4-68-run-1 \
  +trainer.v1.qw4_68.max_staleness=2
```

Omit the `qw4_68` settings to disable the profile. To label an off-policy comparison, change only `qw4_68.mode` to `off_policy`. Scheduling, importance weighting and the loss stay under verl's control. The adapter requires one local update per publication (`parameter_sync_step=1`) so the previous completed step identifies the actor used for scoring.

### Check each replica before resuming

The default `weight_ack=manager` waits for the checkpoint manager on either pin. Its report contains `"weight_ack": {"source": "manager"}` and makes no claim about replica digests.

For [QW4-54](https://github.com/RL-Align/RL-Kernel/pull/1119) on `73b8661`, use a dedicated Qwen4 vLLM pool with DP=PP=1, MTP disabled and the colocated `naive` checkpoint backend. Leave QSA capture disabled. Disk-backed PLE needs checkpoint initialization. Set the following environment variable on the trainer and Ray workers before importing verl.

```bash
export VERL_USE_EXTERNAL_MODULES=rl_engine.integrations.qwen4.verl_plugin
```

Append `+trainer.v1.qw4_68.weight_ack=qwen4` to the launch overrides. The older pin uses a different vLLM module path and lacks the hybrid pool API. It supports manager acknowledgment only.

After every publication, including initialization, the driver waits for the manager and fetches the current hybrid pool targets. It calls `get_weight_ack.remote()` on each server before resuming generation. Each server must be ready and return the published version plus one SHA-256 digest per TP rank. Replicas must agree at each rank. Missing, failed or inconsistent acknowledgments invalidate the previous publication and stop the step. There is no fallback to manager acknowledgment.

In this mode, `report["weight_ack"]` contains `source`, `version`, `replicas` and the common rank-ordered `tp_sha256` list. It describes the publication for the consuming step. To verify changed weights, compare the same TP ranks across reports for the versions on either side of the interruption. A new version alone does not prove a parameter changed. These hashes cover named rollout parameters, excluding buffers and external PLE files. They do not identify the actor or a consolidated checkpoint, so the two scalar QW4-38 digest fields remain unset.

### What crosses the queue

1. Each training session gets a separate trace. The client captures raw replies before merging retries. Validation, teacher and reward calls do not contribute tokens. Cancellation clears the session trace.
2. The worker aligns the generated IDs to the response and stores `qw4_policy_versions` as an int64 vector with `-1` at inactive positions. A digest in the tag binds the trajectory key, response IDs, versions and resume offsets. Start with an empty queue when upgrading the patch because older rows lack these offsets. One session must produce one response. If a tool loop truncates generated tokens, the alignment check fails. The worker follows verl's failed-group handling.
3. The trainer waits for the weight update to commit at initialization and after each step. After balancing it filters synthetic padding rows, reads the remaining keys in actor order, verifies that both masks match the positions with a recorded policy version, and applies QW4-38 before computing old log probabilities. During the pause, verl rejects late requests with empty aborts. They retry without holding up the refit drain.
4. The driver writes `step-00000009.json` for actor version 9 and records active tokens, stale tokens, mixed-version samples and maximum lag under `qw4_68/`. The first writer publishes the complete file with a hard link in the same directory. Additional writes for that version use `step-00000009-<uuid>.json` to preserve every attempt. Use a filesystem that supports hard links. Treat multiple files for a version as separate observations and reconcile them before aggregating metrics. Store the reports with the run's private artifacts because they include trajectory IDs.

### Verify a resume across a weight update

A mixed-version sample can come from two independent tool turns. The patched `FullyAsyncLLMServerClient` records a resume only when the current call already holds generated tokens and the next attempt adds more. Empty attempts and a fresh call with the same request ID add no boundary.

The actor report maps each resumed sample ID to zero-based offsets in its **active tokens**. For example, versions `[7, 7, -1, 9]` with `resume_offsets={"a": [2]}` mean that the first new token after the retry used version 9. A retry at the same version also appears in this map. Samples without retries are absent.

Use this check on the JSON report from a candidate step. An empty result means that step provides no evidence of a resume under newer weights.

```python
def resumed_under_newer_weights(report):
    for row in report["trainer"]["samples"]:
        versions = [v for v, active in zip(row["token_policy_versions"], row["active_mask"], strict=True) if active]
        for offset in report["resume_offsets"].get(row["sample_id"], []):
            if versions[offset - 1] < versions[offset]:
                yield row["sample_id"], offset, versions[offset - 1], versions[offset]
```

The extra queue read, digest calculation, refit wait and report write can affect throughput. Keep profiled runs separate from performance measurements. The newer revision matches the verl pin used in the [QW4-54 synchronous refit probe](https://github.com/RL-Align/RL-Kernel/pull/1119). The async run needs a separate pool. Confirm that a nonempty request pauses, the replicas install changed weights, and the request resumes. Compare each raw reply's serving version and generated length with the active tokens in the actor report.

## CPU tests

Run from this checkout. No contract overlay is needed.

```bash
python -m pytest -q tests/integrations/engines/rollout/test_qwen4_async.py \
  tests/integrations/orchestrators/verl/test_qwen4_async.py \
  tests/contracts/test_qwen4_async_trainer.py \
  tests/integrations/qwen4/test_sync.py \
  tests/contracts/test_qwen4_ws2_trainer_mode.py
```

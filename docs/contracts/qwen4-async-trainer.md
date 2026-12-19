# QW4-68 async trainer profile

[QW4-68 in RFC #923](https://github.com/RL-Align/RL-Kernel/issues/923#52-claim-rows) records which policy generated each active response token in `colocate_async` and `off_policy`. Both modes are comparison-only, including batches where every token came from the current actor. The synchronous release path stays unchanged.

## Capture each decode attempt

A six-token response can start under policy 7 and finish under policy 9. These two executions have identical token IDs and identical version bounds.

| Policy per generated token | Tokens at actor version 9 | Tokens two versions behind |
| :--- | ---: | ---: |
| `7 9 9 9 9 9` | 5 | 1 |
| `7 7 7 7 7 9` | 1 | 5 |

Keep one `ResponseTrace` per trajectory, using a key unique to the individual completion. A prompt ID can be shared by several completions. Append only newly emitted tokens, in order, while each chunk still has one known serving weight version.

For the [pinned verl client](https://github.com/verl-project/verl/blob/64aef647d08113b2dc3643624ec916dbf025926d/verl/workers/rollout/llm_server.py#L150-L164), call `trace.record_verl_output(output)` immediately after the server RPC returns in `LLMServerClient.generate`, before the client adds `min_global_steps` and `max_global_steps`. The adapter reads the serving weight version from `output.extra_fields["global_steps"]`. The [resume loop](https://github.com/verl-project/verl/blob/64aef647d08113b2dc3643624ec916dbf025926d/verl/workers/rollout/llm_server.py#L290-L368) loses chunk boundaries. The adapter rejects those merged outputs. Other producers can use `record_chunk` with their observed version.

## Profile a batch on the actor

This CPU example requires the [QW4-38 trainer contract](https://github.com/RL-Align/RL-Kernel/pull/1137) (tested at `680dda81`). It uses two synthetic chunks, a tool observation and padding. The backend field identifies the intended rollout configuration.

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

## Scope and tests

The profile requires explicit calls at capture and consumption. It leaves scheduling, weight installation, importance weighting and loss computation to the trainer. Importing the module does not enable tracing. A missing QW4-38 dependency stops profiling.

```bash
python -m pytest -q tests/integrations/engines/rollout/test_qwen4_async.py \
  tests/contracts/test_qwen4_async_trainer.py \
  tests/contracts/test_qwen4_ws2_trainer_mode.py
```

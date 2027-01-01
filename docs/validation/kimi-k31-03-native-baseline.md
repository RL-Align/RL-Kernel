# Task 03 — native Miles baseline (Kimi-K3.1, CUDA)

RFC #924 row 03 `native_miles_baseline`: run the upstream Miles W4A16 text-only LoRA RL recipe
with SGLang rollout on the real checkpoint, with one real optimizer update and a post-update
adapter sync, native knobs unchanged, and versioned logs. This page records what was pinned, what
was added to the recipe and what the run had to show. The launcher and the scripts that collected
the evidence are not part of the tree any more; they are in the history of `test-kimi-k31` (#991,
#1111).

## What is pinned

| Item | Pin |
| --- | --- |
| Checkpoint | `moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. The recipe's alias `Kimi-K3.1` is not the checkpoint ID. |
| Checkpoint check | #953 `checkpoint_identity --mode full`, manifest `28ba3c02…c621b`, 96/96 shards |
| Image | `radixark/miles:kimi-k31`, manifest list `sha256:7b640c2b…3962` (amd64 `sha256:4a329526…e1b7`) |
| Miles | `921999cc037a` (pin `image`: the recipe commit of Miles #4667, as shipped in the image) |
| SGLang | `35708f76dfb7` (in the image; the K3.1 rollout commit #55171 builds on) |
| Megatron-LM | the image's `/root/Megatron-LM` |
| Recipe | `scripts/run_kimi_k31_w4a16_lora_32xh200.py`: PP4 x TP4 x CP2, EP8; rollout TP32 / EP32 / attention DP 4; score centering, rank-32 W4A16 LoRA, rollout logprob reuse, routing replay |
| Data | `dapo-math-17k/dapo-math-17k.jsonl` |

The recipe is unchanged on B200. For K3.1 its `hardware` field only sets eight GPUs per node, so
the trainer and rollout arguments are byte-identical to the H200 run.

## What is added, and why it changes nothing trained

* `--num-rollout 2`: rollout 0, update 0, adapter sync, rollout 1 on the new adapter, update 1.
* `--save-interval 1`: an adapter save after every update (the recipe saves every 5 rollouts and
  after the last), so the adapter digest is recorded per version.
* `--save-debug-rollout-data <run>/rollout_data/{rollout_id}.pt`: Miles' own rollout dump.
* `--extra-args=--seed 42` (from #986) and the recipe's `--extra-env-vars` for the NIC names.
* A probe sidecar. It sends a few prefill-scoring
  requests (fixed dapo prompt + fixed answer tokens, `lora_path=miles_lora`, the request Miles
  uses for prefill scoring) to every engine once per rollout window. A window opens only when
  the engine's access log shows Miles' own `/generate` completing after the latest
  `release_memory_occupation` (the colocated engine resumes its weights before the adapter sync
  but its KV cache only for the rollout; a prefill in between crashes the scheduler). It only
  reads.

## Acceptance

| Gate | Passes when |
| --- | --- |
| N1 optimizer update | a train step logged a finite, non-zero grad norm and a non-zero learning rate |
| N2 adapter changed | the adapter saved after each update has a different SHA-256 each time |
| N3 probe logprobs changed | the same probe tokens on the same engine have different FP32 logprobs in two rollout windows |
| N4 post-update rollout | an engine was probed in a later rollout window than its first, and Miles dumped rollout >= 1 |

A zero launcher exit code alone accepts nothing. The recipe reuses the rollout logprob in the
loss, so trainer/rollout parity is not measured here. It belongs to the controlled comparison
(row 53), which takes this run as its native arm.

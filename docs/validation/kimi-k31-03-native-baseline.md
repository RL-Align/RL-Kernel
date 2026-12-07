# Task 03 — native CUDA baseline

Use the upstream Miles #4667 launcher at e48b55133a96758c4c3de47a21c4aa14882faa47 (task 02, #981). Explicitly load moonshotai/Kimi-K3.1-Pro at 80aff651e9b2d2f5b9f70f92a0a7a77054418e16; the similarly named upstream recipe alias is not the checkpoint ID. The upstream recipe uses score centering, rank-32 W4A16 LoRA, rollout-logprob reuse and routing replay; do not replace these with GRPO or independently claim native parity.

## Preparation

- Four 8x H200 nodes with sufficient host RAM, local/shared checkpoint and dataset storage, working Ray/NCCL/IB and an identical pinned image on every node. The upstream 16x B300 variant is a separate topology, not this recipe.
- Use an immutable image digest. The operator must verify the image and actual GPU SKU on every node; the launch plan records a declared digest, not attestation.
- Clean Miles, Megatron and SGLang source checkouts in that image. Task 01 (#953) must be integrated before the full checkpoint verifier can execute.
- Download the exact checkpoint revision separately; stage DAPO data (dapo-math-17k/dapo-math-17k.jsonl) at the same path on every worker. Verify checkpoint and dataset on all nodes. Do not use automatic downloads on a rented single GPU.
- Start the Ray head and three workers following the upstream recipe. Use separate output directories for every run.

Plan without allocating GPUs:

    python -m tools.validation.kimi_k31_native_baseline --miles-dir /src/miles --megatron-dir /src/Megatron-LM --sglang-dir /src/sglang/python --checkpoint /models/Kimi-K3.1-Pro --data-dir /data --save-dir /shared/checkpoints --output /shared/results/native-42 --run-id native-42 --image-digest sha256:<64-hex> --megatron-revision <40-hex> --sglang-revision <40-hex> --steps 2 --seed 42

After the operator verifies all nodes, repeat with --execute --confirm-h200-cluster. The full check hashes all official shards and can take substantial storage I/O; run staging before paid GPU allocation where possible. No new GPU instance is created by the script. A zero exit code only means the launcher exited normally.

Acceptance: record resolved trainer and rollout configuration, actual runtime versions, at least one effective update, then a new rollout using the refreshed adapter. Export independently recomputed token logprob evidence for later comparison; reusing the rollout logprob in the loss is not a parity measurement. The native launcher, exact checkpoint, and 32-GPU execution are not yet validated by RL-Kernel. No measured results in this PR.

Single-H100 validation used PyTorch CUDA to enumerate and exercise the local
device and passed its actual GPU count to the same resource-count check used
by execution preflight. The check rejected the one-device inventory.
See [the H100 log](../../reports/kimi-k31-h100/baseline/h100.log).
The pinned launcher was inspected statically. Ray and the full checkpoint
preflight require the declared cluster and staged dependencies.

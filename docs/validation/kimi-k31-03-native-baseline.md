# Task 03 — native Miles baseline (Kimi-K3.1, CUDA)

RFC #924 row 03 `native_miles_baseline`: run the upstream Miles W4A16 text-only LoRA RL recipe
with SGLang rollout on the real checkpoint, with one real optimizer update and a post-update
adapter sync, native knobs unchanged, and versioned logs. The launcher, its plan schema, the
preflight and the first runbook come from #986 / #991 (Flink-ddd); this page extends them.

## What is pinned

| Item | Pin |
| --- | --- |
| Checkpoint | `moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. The recipe's alias `Kimi-K3.1` is not the checkpoint ID. |
| Checkpoint check | #953 `checkpoint_identity --mode full`, manifest `28ba3c02…c621b`, 96/96 shards |
| Image | `radixark/miles:kimi-k31`, manifest list `sha256:7b640c2b…3962` (amd64 `sha256:4a329526…e1b7`) |
| Miles | `921999cc037a` (pin `image`: the recipe commit of Miles #4667, as shipped in the image) |
| SGLang | `35708f76dfb7` (in the image; the K3.1 rollout commit #55171 builds on) |
| Megatron-LM | the image's `/root/Megatron-LM`, read at run start into `identity.json` / `plan.json` |
| Recipe | `scripts/run_kimi_k31_w4a16_lora_32xh200.py`: PP4 x TP4 x CP2, EP8; rollout TP32 / EP32 / attention DP 4; score centering, rank-32 W4A16 LoRA, rollout logprob reuse, routing replay |
| Data | `dapo-math-17k/dapo-math-17k.jsonl`; SHA-256 in `plan.json` |

Pin `pr4667` (`e48b55133a`, the commit #991 pinned, with #4667's 12-04 fixes) is accepted by the
launcher but needs a Miles checkout at that commit in place of `/root/miles`. Its rollout still
runs the image's SGLang. The run states which pin it used.

The recipe is unchanged on B200. For K3.1 its `hardware` field only sets eight GPUs per node, so
the trainer and rollout arguments are byte-identical to the H200 run. The plan records
`gpu: H200` (the recipe) and `gpu_actual` (the SKU every GPU of the job reported).

## What is added, and why it changes nothing trained

* `--num-rollout 2`: rollout 0, update 0, adapter sync, rollout 1 on the new adapter, update 1.
* `--save-interval 1`: an adapter save after every update (the recipe saves every 5 rollouts and
  after the last), so the adapter digest is recorded per version.
* `--save-debug-rollout-data <run>/rollout_data/{rollout_id}.pt`: Miles' own rollout dump.
* `--extra-args=--seed 42` (from #986) and the recipe's `--extra-env-vars` for the NIC names.
* A probe sidecar (`tools.validation.kimi_k31_native_probe`). It sends a few prefill-scoring
  requests (fixed dapo prompt + fixed answer tokens, `lora_path=miles_lora`, the request Miles
  uses for prefill scoring) to every engine once per rollout window. A window opens only when
  the engine's access log shows Miles' own `/generate` completing after the latest
  `release_memory_occupation` (the colocated engine resumes its weights before the adapter sync
  but its KV cache only for the rollout; a prefill in between crashes the scheduler). It only
  reads.

## Run (4 x 8 GPUs, one job)

1. Stage the checkpoint and data on a file system every node mounts. Run the #953 full check once
   (`python -m rl_engine.models.kimi_k31.checkpoint_identity --mode full --checkpoint-dir <ckpt>
   --repo-id moonshotai/Kimi-K3.1-Pro --commit-sha 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 --out
   <report>`). Later runs reuse that report with `CKPT_REPORT=<report>`; the launcher then checks
   the manifest digest, 96/96 shards and every shard's size.
2. Import the image once: `enroot import -o <images>/miles-kimi-k31.sqsh docker://radixark/miles:kimi-k31`.
3. Plan without GPUs (prints the resolved recipe command):

       python -m tools.validation.kimi_k31_native_baseline --miles-dir /src/miles \
         --megatron-dir /src/Megatron-LM --sglang-dir /src/sglang/python --checkpoint <ckpt> \
         --data-dir <data> --save-dir <save> --output <run> --run-id native-1 \
         --megatron-revision <40-hex> --gpu-sku B200

4. Submit:

       IMG=<images>/miles-kimi-k31.sqsh SNAP=<RL-Kernel checkout> RUN=<new run dir> CKPT=<ckpt> \
       DATA=<data> SAVE=<save> CKPT_REPORT=<report> GPU_SKU=B200 IFACE=<NIC> \
       sbatch --partition=<p> --output=<log> scripts/kimi_k31_native_baseline.sbatch

   Node 0 starts the Ray head, writes `identity.json` (Miles / SGLang / Megatron-LM commits and
   dirty flags, torch, CUDA, Triton, GPU), collects `gpu.txt` from all nodes, starts the probe and
   runs the launcher with `--execute --confirm-cluster`. Then it runs the gates. Nodes 1-3 run
   Ray workers.
5. Collect, redact and scan (outside the job):

       python -m tools.validation.kimi_k31_native_collect <run> <bundle>

   The bundle holds `manifest.json` (`kimi-k31.native-run.v1`), the plan, identity, GPU
   inventory, checkpoint report, evidence, probe results, the gzip launcher log and node-log
   tails. Every IP, foreign path, user/host name, PCI id and GPU UUID is replaced, and a final
   scan refuses the bundle if anything is left.

## Acceptance (`evidence.json`)

| Gate | Passes when |
| --- | --- |
| N1 optimizer update | a train step logged a finite, non-zero grad norm and a non-zero learning rate |
| N2 adapter changed | the adapter saved after each update has a different SHA-256 each time |
| N3 probe logprobs changed | the same probe tokens on the same engine have different FP32 logprobs in two rollout windows |
| N4 post-update rollout | an engine was probed in a later rollout window than its first, and Miles dumped rollout >= 1 |

A zero launcher exit code alone accepts nothing. The recipe reuses the rollout logprob in the
loss, so trainer/rollout parity is not measured here. It belongs to the controlled comparison
(row 53), which takes this run as its native arm.


## Preflight and safe retry behavior

The launcher records the requested plan before checking source revisions, dataset,
checkpoint and Ray cluster capacity. A failed preflight leaves that plan for
troubleshooting. A new attempt must use a fresh output directory: the launcher
will not overwrite an existing run identity. It validates *available* Ray GPUs,
not only the cluster's total GPU count. Shell-bound paths remain deliberately
restricted because Miles composes downstream shell arguments.

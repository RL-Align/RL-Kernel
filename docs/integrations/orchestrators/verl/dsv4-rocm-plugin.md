# Native DSV4 ROCm verl Engine Plugin

For one node with eight MI355X GPUs, see [below](#one-node-with-eight-mi355x-gpus). The rest
of this page is about two gfx942 nodes.

M2F-1 is an executable **candidate**, guarded by runtime preflight and per-worker
checks. **GPU regression: NOT_RUN.** Other M2F/M4 layouts remain blocked. AMD's
historical M2F-1–3 success was reported by the project owner; the source, image
and launch receipts for those runs are unavailable. They do not qualify this
new Plugin implementation.

## Architecture

```text
official verl.trainer.main_ppo / V1 sync trainer
  model.external_lib -> rl_engine.integrations.orchestrators.verl.plugin
    EngineRegistry(language_model, rlk_dsv4_rocm, vendor=amd)
      DSV4ROCmEngine -> existing RLKNativeMegatronEngine
        native MCore model, loss, optimizer and PP/EP schedule
        existing ROCm operator bindings and original checkpoint importer
  official hybrid worker / naive checkpoint backend
    official BucketedWeightSender -> ZMQ + HIP IPC
      DSV4ROCmWorkerExtension -> original-name vLLM loader and live readback
```

Actor's outer strategy remains `megatron`; its nested engine selects
`rlk_dsv4_rocm`. `worker_cls` owns original quantized loading, operator binding
and level-one sleep. `worker_extension_cls` subclasses the pinned official
`vLLMColocateWorkerExtension`, with its original IPC method signature. The
ordinary native Trainer, workers, scheduling and bucket transport are retained.
No fork runtime package or verl core patch is required.

## M2F-1 implementation

- A shared, context-owned safetensors reader supports indexed original shards,
  including weights/scales in different files. Actor and used Rollout projection,
  shared-expert and routed-expert bindings preserve original packed bytes/dtypes.
- The existing contiguous expert loader admits EP8 (32 of 256 experts per rank)
  with TP1/PP2/ETP1/CP1, dense DP8 and expert DP1. Native MCore owns dispatch and
  gradient communication. The original 43-layer split is 22/21.
- Actor ranks attest actual Ray GPU assignments, HIP PCI identities, node order,
  MCore coordinates and communicator membership before model allocation.
  Each node-local TP8 Rollout worker checks its corresponding physical GPU and
  runtime identity. Unexpected placement fails; no scheduling fallback is added.
- Actor registered buffers move with native parameter/optimizer offload, retaining
  dtype and object aliases. Completed qnorm activations and cached Actor GEMM
  transposes are released before CPU offload. During sync only exported state
  returns to GPU; frozen Actor bases stay offloaded while Rollout weights resume.
- Extra original Rollout weights and prepared head storage enter vLLM's native
  sleepable weight pool; persistent communication arenas remain outside it.
  Added allocations are included in the model memory budget. Frozen bases use
  level-one sleep and are never resent as trainable updates.

Original FP4/FP8 bases remain frozen. BF16/FP32 native embedding/head, norms,
mHC, router and compressor Parameters retain the existing trainability decisions.
There are no inserted LoRA adapters and no full-parameter RL claim. Optimizer
and export coverage checks reject omitted trainable state.

## Versioned synchronization and regression checks

The Actor gathers metadata, checks dense DP replication versus routed EP
ownership, and broadcasts one original-dtype tensor at a time. A standard
named-tensor header/trailer carries checkpoint identity, exact version and the
full shape/dtype/SHA256 manifest through the unmodified official bucket sender.
IPC remains node-local; inter-node reconstruction uses native collectives.

Version zero compares independently loaded checkpoint bytes. Later transactions
must advance exactly v+1 and preserve the initial manifest names. Each worker
uses the real vLLM loader and reads its live storage, including fused and TP
partitions. Borrowed bucket views never escape callbacks. Failed transactions
close admission. `rlk_weight_readback` also permits subsequent live-storage
inspection through vLLM collective RPC.

The M2F-1 loss hook compares every valid response's raw FP32 bit pattern with
Rollout and old-policy scores before the native loss runs. Nonfinite scores,
advantages or loss fail. Every Actor rank requires finite nonzero gradients
and changed trainable weights at each native optimizer step. Receipts retain
policy versions, compared-token counts, changed names and actual placement.

`m2f1_report` requires all 16 Actor ranks and both engines' eight TP workers,
complete versions, matching replicated bytes and contiguous TP coverage. Native
file logging retains phase/step times and throughput; worker receipts retain
sync latency and GPU memory peaks. These checks validate retained receipts;
they do not independently execute GPU math. Timing includes strict audit/hash
instrumentation, so a performance baseline must use comparable instrumentation.

## Runtime and launch

Use the immutable sources in [sources.lock.json](https://github.com/RL-Align/RL-Kernel/blob/main/examples/dsv4_rocm/sources.lock.json):

| Component | Candidate source/build |
| --- | --- |
| Official verl | `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e` |
| vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Megatron-Core | `97b50bdd936022ef58031c35db6d10581c181be0` |
| PyTorch / AITER / Transformers | `2.13.0+rocm10.0.0` / `amd-aiter==0.1.29` / `5.13.1` |
| Historical Triton / TE / Bridge | `3.8.0+git669b31ac` / `2.21.0.dev0` / Bridge 0.7 ABI |

The official #9033 base relocates vLLM modules; latest verl and CUDA's pin are
not substitutes. Source identities must be traceable to VCS metadata or clean
checkouts. Set `RL_KERNEL_COMMIT` to the reviewed installed RL-Kernel commit.
Actual HIP/driver/RCCL, kernel, TE, Bridge and Triton identities are captured on
every worker and compared. Those historical binary builds have not been
reproduced or qualified on this CPU host.

In identical Linux gfx942 environments on both nodes, install the pinned
official verl and the reviewed RL-Kernel checkout (`pip install --no-deps -e .`).
Start a dedicated Ray cluster with exactly the two GPU nodes and eight GPUs
on each. NODE_IPS must follow official verl's lexicographic node-IP order. Supply
original 43-layer checkpoint, native DAPO data and a fresh shared output path:

```bash
export RL_KERNEL_COMMIT=$(git rev-parse HEAD)
python -m rl_engine.integrations.orchestrators.verl.plugin_launch \
  --profile M2F-1 --checkpoint /shared/models/DeepSeek-V4-Flash \
  --train /shared/data/dapo-train.parquet --validation /shared/data/dapo-val.parquet \
  --node-ips "$NODE_IPS" --ray-address "$RAY_ADDRESS" --output "$OUTPUT" \
  --learning-rate "$LR" --weight-decay "$WEIGHT_DECAY" --steps 3
```

`LR` and `WEIGHT_DECAY` must come from the AMD launch configuration, because
public native-runner defaults differ from official verl. Other retained public
M2F-1 settings are 8 prompts × 16 responses, 1024/7168 caps, seed 1234,
Adam betas 0.9/0.999, clip 1.0, one PPO epoch and no KL. Exact historical AMD
optimizer/data equivalence remains unverified without its artifacts.

The launcher checks source/runtime, model/data and live Ray resources before
invoking `python -m verl.trainer.main_ppo` with packaged `dsv4_rocm_m2f1`.
`--dry-run` only prints a plan. Three effective updates and v0–v3 receipts are
required after a successful native Trainer exit. Keep console logs alongside
`launch.json`, placement/update/policy/Rollout receipts, `metrics.jsonl` and
`qualification.json`. Capture the final image digest with `RUNTIME_IMAGE_DIGEST`
and retain host driver/library build manifests.

After qualification, use a fresh run with 28 steps: three qualification, five
warmup and twenty measured steps. Inspect the last twenty:

```bash
python -m rl_engine.integrations.orchestrators.verl.m2f1_report "$OUTPUT" \
  --warmup 8 --measured 20 > "$OUTPUT/performance.json"
```

M2F-2/3, cross-node TP/EP and M4 have no Plugin runtime admission path. The
historical fork Recipe remains available. GPU capacity, native import/dispatch,
HIP IPC, zero-mismatch GRPO and matched AMD performance comparison remain
NOT_RUN until AMD executes this candidate. The previous
[audit](dsv4-rocm-plugin-audit.md) and [validation report](dsv4-rocm-plugin-validation.md)
describe the CPU scaffolding on which this follow-up is built.

## One node with eight MI355X GPUs

`M1F-1` (one TP8 rollout engine) and `M1F-2` (two TP4 engines) run on one gfx950 node.
As in M2F-1, only the BF16 and FP32 tensors are trained, about 0.5% of the parameters,
without LoRA. The host needs 100 GB of disk for the image, 170 GB for `/data` and 540 GB of
free memory (`M1F-2`: 850 GB). The launcher accepts only the packages of this image:

```bash
git clone https://github.com/RL-Align/RL-Kernel && cd RL-Kernel
docker build -f docker/Dockerfile.rocm_dsv4_gfx950 -t rl-kernel:dsv4-gfx950 .
docker run -it --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
  --shm-size 256g --ulimit nofile=1048576 \
  -v "$PWD:/workspace/RL-Kernel" -v /data:/data -w /workspace/RL-Kernel rl-kernel:dsv4-gfx950 bash
```

In the container, install RL-Kernel and get the weights (160 GB) and the 24 prompts:

```bash
pip install --no-deps --no-build-isolation -e .
hf download deepseek-ai/DeepSeek-V4-Flash --revision 60d8d70770c6776ff598c94bb586a859a38244f1 \
  --local-dir /data/DeepSeek-V4-Flash
hf download BytedTsinghua-SIA/DAPO-Math-17k --repo-type dataset \
  --revision 65877096c24ffa7abc4e4fa5edb95cf3413a5674 --local-dir /data/DAPO-Math-17k
python3 -c 'import pyarrow.parquet as pq; pq.write_table(pq.read_table(
  "/data/DAPO-Math-17k/data/dapo-math-17k.parquet").slice(128, 24), "/data/dapo-128-151.parquet")'
```

Then start Ray and three GRPO updates of 128 answers each. For the other layout, set
`--profile M1F-2`. No other process may use the GPUs:

```bash
export RL_KERNEL_COMMIT=$(git rev-parse HEAD) NODE_IP=$(hostname -i | awk '{print $1}')
ray start --head --node-ip-address=$NODE_IP --num-gpus=8 --port=6379 --disable-usage-stats
python3 -m rl_engine.integrations.orchestrators.verl.plugin_launch --profile M1F-1 \
  --checkpoint /data/DeepSeek-V4-Flash \
  --train /data/dapo-128-151.parquet --validation /data/dapo-128-151.parquet \
  --node-ips $NODE_IP --ray-address $NODE_IP:6379 --output /data/runs/m1f-1 --steps 3 \
  --learning-rate 1e-4 --weight-decay 0 --lr-decay-style linear --fixed-data-order
```

A run takes about 1 hour 40 minutes. It stops if the FP32 log-prob of a response token differs
between rollout and actor; a good run ends with `RECEIPTS_VERIFIED` in `qualification.json` of
its output folder. The trained weights are not saved. Before another run, call `ray stop` and
choose a new `--output`.

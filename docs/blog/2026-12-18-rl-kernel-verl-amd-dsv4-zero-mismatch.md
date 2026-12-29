# RL-Kernel x verl x AMD: Zero mismatch RL on DeepSeek-V4-Flash

By RL-Kernel Team and AMD Team

**Train–rollout consistency for DeepSeek-V4-Flash across three two-node parallel configurations on AMD ROCm.** In collaboration with AMD, we evaluated train–rollout log-probability consistency using 16 AMD Instinct MI308X GPUs in three parallel configurations: M2F-1 (Actor EP8 / Rollout TP8), M2F-2 (Actor EP8 / Rollout TP4) and M2F-3 (Actor EP4 / Rollout TP8), all with Actor TP1/PP2 and Rollout PP1/EP1. All three reported a mean absolute log-probability difference of zero.

![Train–rollout mismatch, mean absolute log-probability difference and training reward for M2F-1, M2F-2 and M2F-3](../assets/blog/dsv4-rocm-zero-mismatch/m2f-mismatch.png)

*Figure 1: Train–rollout mismatch, mean absolute log-probability difference and training reward across M2F-1, M2F-2 and M2F-3.*

- **What is mismatch?** The actor recomputes the log-probability of each sampled response token at the same policy version. Any numerical difference introduces a discrepancy into the policy ratio before the update. We verify the underlying FP32 values rather than apply a tolerance.
- **How we did it?** RL-Kernel aligns mHC, compressed sparse attention, quantized projections, routing and expert execution across the actor and rollout, with explicit ownership and fixed-order arithmetic. See [How It Works](#how-it-works-what-makes-deepseek-v4-flash-hard).
- **How to start?** RL-Kernel integrates with verl through an external Engine Plugin and a vLLM worker extension. See [Quick Start](#quick-start) for the Recipe and current integration status.

## How It Works: What Makes DeepSeek-V4-Flash Hard

DeepSeek-V4 combines manifold-constrained hyper-connections (mHC), compressed sparse attention and mixture-of-experts layers with packed low-precision weights. Training and serving may use different kernels, batches and parallel layouts. Different arithmetic or summation order can alter the last bits of a token's result, and a routing or attention-selection difference can propagate through subsequent layers.

For an unchanged policy, the expected ratio is:

$$
r_t = \exp\left(\log p_{\mathrm{actor}}(y_t\mid x,y_{<t})-\log p_{\mathrm{rollout}}(y_t\mid x,y_{<t})\right)=1.
$$

We compare raw FP32 log-probabilities for valid response tokens at the same policy version. The implementation in the [dsv4-rocm branch](https://github.com/RL-Align/RL-Kernel/tree/dsv4-rocm) follows these principles:

1. **Fixed arithmetic.** Align reduction order, accumulation precision and rounding boundaries on both engines.
2. **Stable selection.** Keep the top-k and expert routing decisions consistent, including tie-breaking and combine order.
3. **Compatible training and serving paths.** Match the numerical contract from prefill through decode, cache writes and recomputation.
4. **Explicit distributed ownership.** Validate PP, TP, EP and DP rank placement, and the policy version received by every rollout worker.
5. **Fail closed.** Reject unsupported configurations rather than silently change precision, topology or numerical behavior.

### mHC

- **Why it breaks batch invariance.** A controller GEMM combines multiple residual streams before normalization. Changes in the accumulation order can affect every residual stream.
- **How we solve it.** Align mHC pre/post/head, residual casts, RMSNorm and controller projections. The branch provides batch-invariant Triton kernels and matching backward contracts with fixed FP32 gradient accumulation order.
- **Kernels.** ROCm Triton mHC and deterministic linear paths ([#662](https://github.com/RL-Align/RL-Kernel/pull/662)).

### Attention

DeepSeek-V4 uses sliding-window attention and compressed KV attention. The numerical result depends on how projections, compression, selection and sparse attention are executed.

#### CSA / HCA

- **Why it breaks batch invariance.** Prefill and decode may choose different work decomposition, workspace sizes or accumulation order; a discrepancy in selection can also change the compressed entries attended to.
- **How we solve it.** Use the same fixed AITER sparse-attention profile for native prefill and paged decode, with a consistent BF16 output boundary. Stable Indexer Top-512 breaks score ties by column ID; fixed, no-split-K CK GEMMs align selected projections on AMD Instinct GPUs.
- **Kernels.** Stable Indexer selection ([#704](https://github.com/RL-Align/RL-Kernel/pull/704)), native sparse attention, fixed projection GEMM ([#873](https://github.com/RL-Align/RL-Kernel/pull/873)).

#### KV cache management

- **Why it breaks batch invariance.** A cached value is reused by later queries, so rounding or compression differences can accumulate across decoding steps.
- **How we solve it.** Preserve FP32 compressor projections and gradients. Bind C4/C128 to the production compression, normalization, RoPE and FP8 cache encoding/decoding boundaries so that recomputation and cached attention use the same numerical contract.
- **Kernels.** C4/C128 compressor and compressed-cache integration.

### MoE

#### Router

- **Why it breaks batch invariance.** A small difference in gate arithmetic or score normalization can change the selected expert set.
- **How we solve it.** Use deterministic FP32 router projection and stable Top-6 selection, resolving equal scores by global expert ID. Align hash- and learned-router probability arithmetic without changing the original routing semantics.
- **Kernels.** Router projection and routing contracts ([#602](https://github.com/RL-Align/RL-Kernel/pull/602), [#605](https://github.com/RL-Align/RL-Kernel/pull/605)).

#### Experts

- **Why it breaks batch invariance.** Expert execution changes with token grouping and parallel layout; a different order of summing multiple expert contributions can introduce a BF16 rounding difference.
- **How we solve it.** Retain the original packed FP4 expert and FP8 projection weights and scales, with the native W4A16 arithmetic boundaries and input gradients. Accumulate the six routed expert outputs in a fixed FP32 order, then cast once to BF16. A one-ULP mismatch after weight updates in deeper runs was traced to order-sensitive GPU accumulation ([#866](https://github.com/RL-Align/RL-Kernel/pull/866)).
- **Kernels.** Native packed FP4/FP8 path, fixed Top-6 combine.

### Expert parallelism

- **Why it breaks batch invariance.** Changing EP affects which GPU owns each expert, how tokens are exchanged and how their results are assembled. Changing rollout TP also changes its numerical decomposition.
- **How we solve it.** Dispatch expert slots to their owning ranks using RCCL all-to-all, restore the original token/slot order, and use fixed-order output combine. The EP implementation includes byte-level forward tests across EP1/2/4/8; full-model train–rollout comparisons are evaluated separately for each layout and policy version.
- **Kernels and runtime.** Forward EP ([#643](https://github.com/RL-Align/RL-Kernel/pull/643)), expert result restoration ([#612](https://github.com/RL-Align/RL-Kernel/pull/612)), fixed-order output combine ([#615](https://github.com/RL-Align/RL-Kernel/pull/615)).

These are the operator and integration contracts implemented in the branch. The reported runs used verl `cc35929b`, RL-Kernel `80efd9dd` (pre-merge head of [RL-Kernel#1248](https://github.com/RL-Align/RL-Kernel/pull/1248); runtime code identical to the merged `15b25b94`), vLLM `c07d58dc`, Megatron-Core `97b50bdd` and PyTorch `2.13.0+rocm10.0.0`.

```mermaid
flowchart LR
  subgraph verl["verl: RL orchestration"]
    P["Prompts"] --> RO["Rollout phase"]
    RO --> RW["Reward and advantage"]
    RW --> UP["Actor update phase"]
  end
  subgraph vllm["Rollout: vLLM with RL-Kernel operators"]
    G["Generate responses and rollout log-probabilities"]
  end
  subgraph meg["Actor: Megatron with RL-Kernel operators"]
    A["Recompute actor log-probabilities and train"]
  end
  RO --> G
  G -->|"responses, rollout log-probabilities"| A
  UP --> A
  A -->|"policy synchronization: bucketed transfer, version and ownership checks, parameter readback"| G
  G -.->|"compared at matching policy versions"| A
```

*Figure 2: Train–rollout architecture with RL-Kernel, Megatron and vLLM, including policy synchronization.*

## Results

### Setup

The [two-node recipe](https://github.com/RL-Align/recipes/blob/main/models/deepseek-v4/rocm/full-43l-no-dp/TWO-NODE.md) defines three main configurations. All share the original model depth and two-node GPU pool. In the reference layout, each actor pipeline stage occupies one node; in rollout, each node hosts one or two independent engines depending on TP size.

| Configuration | Actor TP / PP / EP | Actor dense DP / expert DP | Rollout TP / PP / EP | Rollout engines | GPUs |
| --- | --- | --- | --- | ---: | ---: |
| M2F-1 | 1 / 2 / 8 | 8 / 1 | 8 / 1 / 1 | 2 | 16 |
| M2F-2 | 1 / 2 / 8 | 8 / 1 | 4 / 1 / 1 | 4 | 16 |
| M2F-3 | 1 / 2 / 4 | 8 / 2 | 8 / 1 / 1 | 2 | 16 |

M2F-1 is the reference. M2F-2 changes inference TP while retaining the actor configuration. M2F-3 changes actor EP while retaining the rollout configuration. The rollout DP value is one per independent engine; the engine count is reported separately.

The actor and rollout reuse the same physical GPU pool in sequential phases. PP2 partitions the 43 layers into 22 and 21 layers according to the recipe. This is not a claim of DP-free training: dense DP and expert DP follow the Megatron rank layout.

```mermaid
flowchart LR
  subgraph n0["Node 0: 8 GPUs"]
    A0["Actor pipeline stage 0: layers 0-21<br/>M2F-1, M2F-2: EP8, dense DP8, expert DP1<br/>M2F-3: EP4, dense DP8, expert DP2"]
    R0["Rollout engines<br/>M2F-1, M2F-3: one TP8 engine<br/>M2F-2: two TP4 engines"]
  end
  subgraph n1["Node 1: 8 GPUs"]
    A1["Actor pipeline stage 1: layers 22-42<br/>M2F-1, M2F-2: EP8, dense DP8, expert DP1<br/>M2F-3: EP4, dense DP8, expert DP2"]
    R1["Rollout engines<br/>M2F-1, M2F-3: one TP8 engine<br/>M2F-2: two TP4 engines"]
  end
  A0 -->|"pipeline"| A1
  A0 -.->|"same GPUs, sequential phases"| R0
  A1 -.->|"same GPUs, sequential phases"| R1
```

*Figure 3: Actor and rollout parallel layouts across two eight-GPU nodes for M2F-1, M2F-2 and M2F-3.*

| Setting | Value |
| --- | --- |
| Hardware | 2 nodes × 8 AMD Instinct MI308X GPUs (gfx942), 192 GiB HBM each |
| Model | DeepSeek-V4-Flash, original 43 layers (checkpoint revision `60d8d707`) |
| Training / rollout | Megatron-based RL-Kernel actor / vLLM |
| Algorithm | GRPO (`adv_estimator: grpo`) with verl's `ppo_loss`, one PPO epoch, no KL term in the loss. The 834 tensors synchronised to the rollout after each update are the embedding, output layer and final norm, the mHC parameters, the layer norms, the router weight and bias, the attention sink, and the compressor and indexer small tensors; the FP4/FP8 projection and expert bases are frozen |
| Dataset | DAPO-Math-17k, revision `65877096`; the 3-update runs use 24 prompts (rows 128 to 151 of the dataset file), 8 per step; the performance run uses the full training set |
| Prompts × responses per step | 8 × 16 |
| Prompt / response token caps | 1,024 / 7,168 |
| Training steps | 3 effective updates per configuration; 28 training steps for the M2F-1 performance run |
| Precision | The exported tensors are BF16, except the mHC parameters, attention sink, compressor and indexer `ape`, and router bias, which are FP32; the frozen bases keep their original FP4/FP8 format |
| Optimizer | Adam (betas 0.9, 0.999), constant learning rate `1e-6`, no weight decay, gradient clip 1.0; optimizer state offloaded between phases, parameters not offloaded |

### Mismatch per step

All three configurations ran on the verl Plugin (RL-Kernel commit `80efd9dd`, [RL-Kernel#1248](https://github.com/RL-Align/RL-Kernel/pull/1248)) on the same 24 prompts (8 per step) with a per-request sampling seed. The Plugin's receipt verification passed in each run, with a mean absolute train–rollout log-probability difference of zero.

| Metric | M2F-1 | M2F-2 | M2F-3 |
| --- | ---: | ---: | ---: |
| Mean absolute log-probability difference | 0.0 | 0.0 | 0.0 |
| Raw FP32 mismatched-token count (`mismatch_count`) | 0 | 0 | 0 |
| Effective GRPO updates | 3 | 3 | 3 |
| Rollout engines | 2 | 4 | 2 |
| Response tokens compared, updates 1 / 2 / 3 (`compared_tokens`) | 149,761 / 201,456 / 184,674 | 149,761 / 201,456 / 184,674 | 149,761 / 201,456 / 184,674 |
| Total response tokens compared | 535,891 | 535,891 | 535,891 |
| Receipt verification | RECEIPTS_VERIFIED | RECEIPTS_VERIFIED | RECEIPTS_VERIFIED |

The actor and rollout do not need identical TP and EP layouts to achieve agreement. M2F-2 distributes rollout across more engines, while M2F-3 changes the actor's expert partitioning. The reported within-configuration agreement is maintained in both cases.

These results demonstrate agreement within each tested configuration. The next section compares the configurations with each other.

### Agreement across configurations

The launcher orders samples by dataset index, session ID and output index. With this ordering and per-request sampling seeds, M2F-1, M2F-2 and M2F-3 logged identical values for the four metrics below at each update. We show the shared values once, rounded for readability.

| Update | Mean reward | Gradient norm | Actor loss | Mean response length (tokens) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.453125 | 0.099889 | -0.021319 | 1,170.01 |
| 2 | 0.218750 | 0.104484 | 0.091690 | 1,573.88 |
| 3 | 0.578125 | 0.143834 | 0.143520 | 1,442.77 |

This comparison covers aggregate metrics across configurations. Comparing M2F-2 and M2F-3 with M2F-1 at each of the three updates, we also found the response token ids and rollout log-probabilities of all 128 samples, all 834 synchronized weight tensors (by SHA-256), all 7,704 per-parameter gradient hashes and the micro-batch order on all 16 ranks identical. Within each configuration, we separately verified bitwise agreement between actor and rollout log-probabilities for every compared response token.

### Training stability and performance

We ran M2F-1 for 28 effective GRPO updates using the full DAPO-Math-17k file as the data source, with eight prompts per step, per-request sampling seeds, deterministic batch ordering and raw sample recording disabled. All 28 updates passed receipt verification. Across **6,146,619 response tokens**, we observed **zero raw FP32 mismatches** and a mean absolute log-probability difference of **0.0**.

We excluded the first eight steps as warmup for timing and throughput. The measurements below cover steps 9–28. We ran vLLM in eager mode with prefix caching disabled and offloaded optimizer state between phases.

| Metric | M2F-1 |
| --- | ---: |
| Mean end-to-end step time (s) | 4,564.9 |
| Rollout throughput (response tokens/s) | 86.8 |
| Mean actor log-probability and training time (s) | 2,055.2 |
| Mean weight update time (s) | 56.5 |

We calculated rollout throughput by dividing total response tokens by total generation time across the 20 measured steps. Generation accounted for 53.7% of step time, actor log-probability recomputation for 4.8%, actor updates for 40.2% and weight updates for 1.2%.

Across all 28 steps, peak PyTorch memory allocation reached **117.16 GiB** for a single process. We also sampled device-wide HBM usage every five seconds with AMD SMI across all 16 GPUs. The highest sample on any one GPU was **139.66 GiB on node 0** and **136.70 GiB on node 1**. Device-wide usage includes memory outside the PyTorch allocator.

![Training reward, gradient norm, loss and train–rollout KL over 28 steps for M2F-1](../assets/blog/dsv4-rocm-zero-mismatch/m2f1-training-28steps.png)

*Figure 4: Training reward, gradient norm, loss and train–rollout KL divergence over 28 training steps for M2F-1.*

![Step breakdown, rollout throughput and peak GPU HBM usage over 28 steps for M2F-1](../assets/blog/dsv4-rocm-zero-mismatch/m2f1-performance-28steps.png)

*Figure 5: End-to-end training step breakdown, rollout throughput and peak GPU HBM usage for M2F-1 over 28 training steps.*

## Quick Start

### Plugin integration with verl

Model-specific numerical logic lives in RL-Kernel, while verl handles RL orchestration and vLLM handles rollout. An external trainer Engine Plugin and a rollout worker extension remove the need for a modified verl trainer.

The guarded M2F-1 implementation, merged into `dsv4-rocm` in [RL-Kernel#1037](https://github.com/RL-Align/RL-Kernel/pull/1037), uses the following extension points:

| Component | Integration |
| --- | --- |
| Actor | `model.external_lib` imports the Plugin, registering the ROCm engine with verl's EngineRegistry. |
| Configuration | Packaged Hydra configuration selects the `rlk_dsv4_rocm` engine using verl's normal configuration mechanism. |
| Rollout | vLLM's `worker_cls` and `worker_extension_cls` select RL-Kernel's ROCm worker and weight synchronization extension. |
| Policy transfer | The integration reuses verl's bucketed transport, adds version and ownership checks, and verifies actual parameter readback. |
| Numerical validation | Raw rollout log-probabilities and the corresponding actor recomputation are compared at matching policy versions. |

The Plugin has passed focused CPU validation, including registry/configuration, collective and transport contracts. Two-node GPU regressions on the original checkpoint, M2F-1, M2F-2 and M2F-3, each completed three effective GRPO updates on official verl; in every step the actor and rollout log-probabilities are bit-identical in raw FP32, and the Plugin's receipt verification passed. These runs used RL-Kernel commit `80efd9dd` from [RL-Kernel#1248](https://github.com/RL-Align/RL-Kernel/pull/1248), which adds M2F-2 and M2F-3 profiles, a per-request sampling seed and optional raw-data recording on top of PR #1037.

```mermaid
flowchart TB
  V["verl trainer (main_ppo), unmodified"]
  C["Packaged Hydra configuration"]
  E["Engine registry"]
  P["RL-Kernel Engine Plugin: rlk_dsv4_rocm"]
  W["vLLM worker_cls and worker_extension_cls: RL-Kernel ROCm worker and weight synchronization"]
  T["Policy transfer: verl bucketed transport, version and ownership checks, parameter readback"]
  N["Numerical validation: rollout log-probabilities against actor recomputation at matching policy versions"]
  V --> C
  C -->|"selects engine"| E
  E -->|"model.external_lib registers"| P
  V --> W
  P --> T
  T --> W
  W --> N
  P --> N
```

*Figure 6: Native verl orchestration, the RL-Kernel Engine Plugin and the vLLM worker extension.*

The [Plugin Recipe](https://github.com/RL-Align/recipes/blob/main/models/deepseek-v4/rocm/full-43l-no-dp/PLUGIN.md) contains the pinned dependencies, launch procedure and acceptance criteria. It uses official verl with RL-Kernel installed alongside the compatible ROCm runtime, invoking `python -m verl.trainer.main_ppo` with the packaged `dsv4_rocm_m2f1` configuration. The initial target is three effective updates with zero raw FP32 bit mismatches and verified weight readback from both rollout engines.

To reproduce the runs, use the image built from the dependencies pinned in the [Plugin Recipe](https://github.com/RL-Align/recipes/blob/main/models/deepseek-v4/rocm/full-43l-no-dp/PLUGIN.md) and an RL-Kernel checkout at commit `15b25b946232466fbd94e1c5dc0b0fb035ceae8c` on [`dsv4-rocm`](https://github.com/RL-Align/RL-Kernel/tree/dsv4-rocm). On each of the two nodes, start the container with all eight GPUs (one `--device=/dev/dri/renderD<N>` per GPU, eight in total), host networking, and the checkpoint, data, work directory and RL-Kernel checkout mounted at the same paths on both nodes. `$WORK` must be on storage shared by both nodes, because the run directory `OUTPUT` is created under it and both nodes write to it:

```bash
docker run -d --init --name dsv4_plugin --network=host --ipc=private --shm-size=16g \
  --device=/dev/kfd --device=/dev/dri/renderD<N> \
  --mount type=bind,source=$CHECKPOINT,target=$CHECKPOINT,readonly \
  --mount type=bind,source=$DATA,target=$DATA,readonly \
  --mount type=bind,source=$WORK,target=$WORK \
  --mount type=bind,source=$RECIPES,target=$RECIPES,readonly \
  --mount type=bind,source=$RL_KERNEL_CHECKOUT,target=/opt/dsv4/RL-Kernel,readonly \
  -e LD_PRELOAD=/opt/dsv4/lib/rlk-isolated-kfd.so -e RLK_ALLOWED_KFD_GPU_IDS=<KFD ids of the 8 GPUs> \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e VLLM_HOST_IP=$NODE_IP \
  -e NODE_IP=$NODE_IP -e HEAD_IP=$HEAD_IP -e WORK=$WORK -e RECIPES=$RECIPES \
  -e NCCL_SOCKET_IFNAME=$IFNAME -e GLOO_SOCKET_IFNAME=$IFNAME -e RAY_USAGE_STATS_ENABLED=0 \
  --entrypoint /bin/sh $IMAGE -c "exec sleep infinity"
```

`$RECIPES` is a checkout of [RL-Align/recipes](https://github.com/RL-Align/recipes).

Inside the container on each node, start Ray (the head on the first node in `NODE_IPS`, the worker on the second). `RL_KERNEL_COMMIT` and `VERL_FILE_LOGGER_PATH` are set on `ray start` because the Ray workers inherit its environment:

```bash
export RL_KERNEL_COMMIT=15b25b946232466fbd94e1c5dc0b0fb035ceae8c
export OUTPUT=$WORK/runs/m2f2  # the same run directory as in the launch step below
export VERL_FILE_LOGGER_PATH=$OUTPUT/metrics.jsonl
COMMON="--node-ip-address=$NODE_IP --num-gpus=8 --num-cpus=48 --disable-usage-stats \
  --node-manager-port=16380 --object-manager-port=16381 \
  --dashboard-agent-listen-port=16384 --dashboard-agent-grpc-port=16385 \
  --runtime-env-agent-port=16386 --min-worker-port=16479 --max-worker-port=16678"
# head node
ray start $COMMON --head --port=16379 --ray-client-server-port=16382 \
  --include-dashboard=false --dashboard-port=16383
# worker node
ray start $COMMON --address=$HEAD_IP:16379
```

Then, on the head node, run the launcher from a writable directory (Hydra writes its outputs under the working directory). `TRAIN_DATA` and `VALIDATION_DATA` are the DAPO-Math-17k parquet with the 24 prompts (rows 128 to 151):

```bash
export RL_KERNEL_COMMIT=15b25b946232466fbd94e1c5dc0b0fb035ceae8c
export CHECKPOINT=/path/to/DeepSeek-V4-Flash
export TRAIN_DATA=/path/to/dapo-math-17k-rows-128-151.parquet
export VALIDATION_DATA=$TRAIN_DATA
export NODE_IPS=<first node IP>,<second node IP>
export RAY_ADDRESS=$HEAD_IP:16379
export OUTPUT=$WORK/runs/m2f2  # on shared storage; must not exist
export LR=1e-6 WEIGHT_DECAY=0.0 STEPS=3
export RUNTIME_IMAGE_DIGEST=<image digest>
timeout 24h bash $RECIPES/models/deepseek-v4/rocm/full-43l-no-dp/run_plugin.sh \
  --profile M2F-2 --record-raw-data --lr-decay-style constant --fixed-data-order
```

`run_plugin.sh` passes extra arguments to the launcher and the last `--profile` wins: use `--profile M2F-1` (the default) or `--profile M2F-3` for the other configurations. `--lr-decay-style constant` keeps the learning rate at `1e-6` and `--fixed-data-order` reads the training data in file order. `--record-raw-data` writes the raw per-sample data of the run. `--no-per-request-seed` leaves the sampling parameters as official verl builds them, and `--no-deterministic-batch-order` leaves the batch order as official verl builds it.

The example runs M2F-2 for three updates. For the 28-step measurement, select `--profile M2F-1`, set `STEPS=28`, use the full training file, omit `--record-raw-data` and choose a fresh shared output directory on both nodes. Remove the `timeout 24h` limit because the 28 training steps took 35.72 hours in total.

## Limitations and Next Steps

The current milestone covers the reported two-node M2F-1–3 configurations of DeepSeek-V4-Flash. Our next goal is to extend bitwise train–rollout consistency beyond this initial hardware and workload scope.

1. **Native verl Plugin.** Publish the tested Recipe and dependency pins for M2F-1, M2F-2 and M2F-3.
2. **Longer RL runs.** Run at least 100 effective GRPO updates as the next milestone, verifying every response token at each policy version and monitoring reward, loss, gradient norm and training stability as weights evolve.
3. **PD disaggregation.** Extend bitwise consistency to disaggregated vLLM rollout. Verify the compressed KV cache, metadata and policy version across the prefill-to-decode handoff, and compare the resulting response log-probabilities against both colocated rollout and the actor.
4. **Batch invariance and distributed scaling.** Verify a fixed checkpoint and identical token sequences across batch sizes, sequence lengths, TP/EP layouts and GPU counts. Extend to cross-node TP/EP (M2F-4/5) and the four-node matrix with independent rank and parity checks.
5. **Training scope and hardware coverage.** Extend validation to additional trainable-parameter configurations and AMD Instinct architectures, without generalizing results from one precision or hardware configuration to another.
6. **Performance.** Reduce the cost of deterministic kernels and distributed synchronization; measure end-to-end step time, throughput and memory against a matched baseline while preserving exactness.

## Acknowledgments

### Open-Source Ecosystem and Framework Collaboration

This work brings together the RL-Kernel community, AMD ROCm engineers and verl contributors. It builds on [verl](https://github.com/verl-project/verl) for RL orchestration, [vLLM](https://github.com/vllm-project/vllm) for rollout, [Megatron-Core](https://github.com/NVIDIA/Megatron-LM) for distributed training and the ROCm ecosystem, including [AITER](https://github.com/ROCm/aiter) and [Composable Kernel](https://github.com/ROCm/composable_kernel). We also acknowledge the earlier [DeepSeek-V4-Flash RL work on AMD MI355X with verl](https://verl-project.github.io/posts/2026-10-30-deepseek-v4-flash-rl-rocm/).

### Core Contributors - DeepSeek-V4 ROCm

Special thanks to the contributors of DeepSeek-V4 support in RL-Kernel and the AMD engineers who helped with ROCm integration and validation.

**RL-Kernel**

**[Flink-ddd](https://github.com/Flink-ddd)** (Vensen Mu):
- Led the DeepSeek-V4 ROCm project, driving its technical direction, operator alignment, and cross-team coordination from development through validation.

**[KJLdefeated](https://github.com/KJLdefeated)** (Kai-Jie Lin):
- Expert-parallel forward execution, shared and routed expert operators.

**[zhangj1an](https://github.com/zhangj1an)** (Jian Zhang):
- mHC and RMSNorm; fixed-order RMSNorm residual operator.

**[inaniloquentee](https://github.com/inaniloquentee)** (Jiajie Li):
- Attention, Indexer, compressor, sparse-attention training contracts and distributed ownership.

**[maxiaosong1124](https://github.com/maxiaosong1124)** (Xiaosong Ma):
- Router contracts, deterministic Top-6 and router backward, verl Plugin integration.

**[hihaluemen](https://github.com/hihaluemen)** (Huihong Lu):
- Expert result restoration, output combine contracts and cross-configuration diagnostics.

**AMD ROCm**

**[zitian-wang](https://github.com/zitian-wang)** (Zitian Wang):
- Batch-invariant Triton mHC, layer-end operations and deterministic linear; led the two-node end-to-end RL experiments and validation.

**[PeterYang12](https://github.com/PeterYang12)** (Yuhan Yang):
- Configurable full-depth pipeline splits and fixed MoE output accumulation order; conducted single-node, eight-GPU end-to-end RL experiments and validation.

**[crystalhuanxie-del](https://github.com/crystalhuanxie-del)** (huanxie):
- Implemented deterministic Indexer Top-512, RoPE and CK output projection kernels, and validated numerical consistency on AMD Instinct GPUs.

**[a1021223029-lgtm](https://github.com/a1021223029-lgtm)** (Chunhui Shi):
- Enabled native MI350X support, including FP8 and W4A16, and validated four-layer GRPO training.

**Liz Li:**
- Supported AMD GPU resource allocation and coordinated project validation efforts.

**Fuwei Yang:**
- Supported AMD GPU resource allocation and coordinated project validation efforts.

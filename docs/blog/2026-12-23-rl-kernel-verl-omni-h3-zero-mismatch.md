# RL-Kernel x verl-omni: Zero mismatch RL on MiniMax-H3

By RL-Kernel Team

## TL;DR

We trained a LoRA on MiniMax H3 with FlowGRPO in verl-omni. With RL-Kernel, the rollout and trainer agreed bit for bit on velocities and transition means at every stochastic denoising step across 100 training steps on both H100 and B200.

- Even when both FlashAttention 3 calls matched exactly, the two H3 implementations differed by 3.5–3.6% in video velocity. We now run the same model on both sides.
- Median step time stayed within 3% of the stock recipe on both GPU types. Peak memory per GPU rose by 13.1 GiB on H100 and 11.8 GiB on B200.
- With the default recomputation pass, validation rewards were similar. When we skipped that pass and tightened the clip to 1e-5, the stock recipe clipped about half the samples. RL-Kernel clipped none.

## Introduction

Why would FlowGRPO clip a sample before the optimizer has taken a single step on the batch?

We saw it happen with MiniMax H3, a 50-block diffusion transformer (DiT) that generates video and audio together.
The rollout sampled a transition, and the trainer scored that same transition with the same weights.
Their log-probabilities differed by about 1e-5. The video velocities behind those scores differed by more than 3%.

By default, verl-omni recomputes the old log-probability on the trainer, so the gap shows up only in
the logs. We tried skipping that forward pass and using the rollout's score directly. When we tightened
the clip from 1e-4 to 1e-5, the stock recipe clipped about **49% of samples**, even though the weights
were unchanged between sampling and scoring.

We made the rollout run the trainer's DiT using [RL-Kernel](https://github.com/RL-Align/RL-Kernel).
With the same settings, **the clipping rate fell to zero**. In separate 100-step runs on H100 and B200, the
log-probability gap stayed at zero as the adapter changed. Median step time stayed within 3% of the
stock recipe on both GPU types.

Why share the whole model? On H100, the two FlashAttention 3 calls could return identical outputs
for identical inputs while the final video velocities still differed by 3.5–3.6%.

[![Explainer video: the mismatch, the fix and its cost](../assets/blog/h3-zero-mismatch/h3-explainer-poster.jpg)](../assets/blog/h3-zero-mismatch/h3-explainer.mp4)

*Video: A narrated walkthrough of the mismatch, how we fixed it, and what it cost on H100 and B200. ([MP4](../assets/blog/h3-zero-mismatch/h3-explainer.mp4))*

## Why mismatch matters

H3 denoises a latent in 10 steps. A window of three steps uses a stochastic differential equation (SDE).
At each one, the model predicts a velocity that determines the mean of a Gaussian. The rollout draws the
next latent from that Gaussian and records its log-probability. The trainer then scores the same draw.

If we use the rollout score directly, the importance ratio before the first update on that batch is

$$
r = \exp\left(\log p_{\mathrm{trainer}} - \log p_{\mathrm{rollout}}\right).
$$

For identical scores, $r = 1$. A log-probability gap of 1e-5 puts the ratio near 1.00001 or 0.99999,
depending on the sign. Both values fall comfortably inside the default clip window. Tighten the
window tenfold and they're right at its edges. The [training curves](#training-curves-what-bitwise-consistency-changes)
show how that choice affects learning.

There's another reason to look past the log-probability. FlowGRPO averages the score over every element of
the latent. In our runs, video velocities differed by 3.2–3.6% in relative L2, yet the averaged scores
differed by only about 1e-5. Even an exact match on the average would leave the individual predictions unchecked.

We kept verl-omni's FP32 metrics, `rollout_corr/logprob_abs_diff_mean` and `rollout_corr/logprob_abs_diff_max`,
and added digest checks on the velocity and the transition mean of each sample, SDE step, and modality.
They run when the trainer replays the rollout (`actor/rlk_velocity_mismatch` and `actor/rlk_mean_mismatch`)
and again in the training forward pass, before the step's first weight update (`actor/rlk_train_velocity_mismatch`
and `actor/rlk_train_mean_mismatch`). These four counts and `rollout_corr/logprob_abs_diff_max` are the five checks
we report below. We allow no tolerance.

Figure 1 compares the stock recipe, which runs the production implementation in both rollout and trainer (P/P), with RL-Kernel in both (R/R). We used the same prompts and seeds within each pair. The stock recipe had a nonzero gap
at every step. With RL-Kernel, the gap stayed at zero through all 100 steps as we updated the adapter.

![H100 results over 100 FlowGRPO steps with the maximum log-probability gap on the left and training reward on the right.](../assets/blog/h3-zero-mismatch/h3-fig1-g6-h100-final.svg)

*Figure 1 (a): On eight H100s, the stock recipe used FlashAttention 3. The separate row below the log scale marks exact zeros. Thin lines trace training reward per step and bars show 20-step means.*

![B200 results over 100 FlowGRPO steps with a nonzero log-probability gap for the stock recipe and zero for RL-Kernel.](../assets/blog/h3-zero-mismatch/h3-fig1-g6-b200.svg)

*Figure 1 (b): On eight B200s, the stock recipe used PyTorch SDPA because its FlashAttention 3 build targets Hopper. As on H100, all five RL-Kernel checks stayed at zero.*

## How it plugs into verl-omni

The trainer uses RL-Kernel's H3 implementation through a verl-omni actor engine. A vLLM-Omni worker extension
redirects the rollout's DiT calls to that same implementation. vLLM-Omni still schedules requests, encodes
text, and runs the VAE.

Our default layout uses two nodes with four GPUs each. We split the model across four GPUs within a node
using tensor parallelism (TP4) and keep one actor replica per node using data parallelism (DP2).
Each node also runs one TP4 rollout engine. That puts matching actor and rollout shards on the same GPU
(Figure 2).

| Component | How verl-omni connects to RL-Kernel |
| --- | --- |
| Trainer | `+rl_kernel=h3_t2va_lora` and `actor.strategy=rl_kernel_h3` select the H3 actor engine, which `model.external_lib` registers in every worker. We use TP4 × DP2 and deterministic FlashAttention 4. |
| Rollout | `rollout.engine_kwargs.vllm_omni.worker_extension_cls` registers the extension. It binds the sharded DiT on the first weight sync. `rollout.external_lib` registers the pipeline that returns the digests. |
| Weight sync | Both sides load the base checkpoint. The LoRA uses verl-omni's own colocated sync: actor rank `r` sends its shard to rollout rank `r`, which verifies the SHA-256 digest. |
| Checks | `rollout.calculate_log_probs=True` enables the log-probability comparison. The engine reports `actor/rlk_*` mismatch counts at every step. |

![Two eight-GPU layouts pair each rollout rank with an FSDP2 actor rank in stock verl-omni or a matching TP4 shard in RL-Kernel.](../assets/blog/h3-zero-mismatch/h3-fig-placement.svg)

*Figure 2: (a) Stock verl-omni gathers the LoRA from FSDP shards and sends a full copy to every rollout worker. (b) With matching TP4 layouts, each actor rank hands its shard to the rollout rank on the same GPU (purple).*

RL-Kernel ships these settings as one Hydra group. We add it to verl-omni's own launcher and keep the recipe's
data, LoRA, SDE, and reward settings.

```bash
ROLLOUT_TP=4 bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1.sh \
    "hydra.searchpath=[pkg://rl_engine.integrations.verl_omni.hydra_config]" \
    +rl_kernel=h3_t2va_lora \
    actor_rollout_ref.actor.strategy=rl_kernel_h3 \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA
```

The last three settings stay on the command line because the launcher sets them too. verl-omni also ships this
command as a script, [`run_minimax_h3_t2va_lora_v1_rlkernel.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rlkernel.sh), with a [short guide](https://github.com/verl-project/verl-omni/blob/main/docs/algo/rl_kernel_zero_mismatch.md).

Other layouts, such as TP4 with two-way context parallelism (CP2), are set with
`actor_rollout_ref.actor.rl_kernel_h3.{tp,cp,dp}`. A TP1 actor also needs `rollout_tp`, the TP size of the
rollout engines it feeds. From verl-omni's perspective there's still one data-parallel rank. Every actor rank
receives the full batch, and RL-Kernel divides the passes between replicas.

Three details mattered when we connected the two systems.

- **Request mode.** With `step_execution=False`, the binding handles one request per DiT call and replaces
  the entire forward pass. It rejects reference-KV caching, sparse attention, quantization, engine-side LoRA,
  and a TP size that doesn't match the configured grid.
- **Attention dispatch.** Importing vLLM disables cuDNN attention process-wide. The same PyTorch scaled
  dot product attention (SDPA) call can then select different kernels in the two processes. We pin the
  PyTorch backends inside the bound call.
- **GPU memory.** Once the binding takes over, we release vLLM-Omni's original DiT, freeing 16.6 GB per GPU.
  We also shard the AdaLN projection across TP ranks. Even with both changes, peak usage reaches 80,079 MiB
  per H100.

## How the two implementations differ

In the stock recipe, Diffusers runs H3 during training and vLLM-Omni runs its own H3 during rollout.
We compared the code we ran, using verl-omni `a634f4d8` and our fork based on it, vLLM-Omni `6039984e`,
Diffusers 0.43, PEFT 0.22, and RL-Kernel `f9ff5b920`.

| Component | Stock verl-omni | RL-Kernel + verl-omni |
| --- | --- | --- |
| DiT | Diffusers `MiniMaxH3Transformer3DModel` for training, vLLM-Omni `MiniMaxH3DiTModel` for rollout | RL-Kernel's sharded H3 on both sides |
| Layout (Figure 2) | FSDP2 across eight GPUs with Ulysses sequence parallelism (SP2) for training, one TP4 engine per node for rollout | TP4 × DP2 actor, one matching TP4 rollout engine per node |
| Projections | The trainer runs separate Q, K, V GEMMs and reduces over the full K dimension. The rollout fuses QKV and gate/up, then splits K across four GPUs for attention output and FFN down projections. | Eight fixed units and a shared reduction tree (Figure 4) |
| Norms, modulation, RoPE | The trainer uses `nn.RMSNorm` and rounds each BF16 operation. The rollout fuses operations in FP32, rounds once, and compiles blocks with Inductor (`enforce_eager=False`). | Identical kernels in eager mode |
| Attention | FlashAttention 3 on H100 with `deterministic=False` in the trainer's backward pass, SDPA on B200 | Deterministic FlashAttention 4 on both GPU types |
| LoRA | PEFT scales and adds `B(A x)` in BF16. vLLM folds the scale into B and uses `addmm` on each partial sum before the all-reduce. | BF16 storage, fixed reduction tree, one rounding (Figure 6) |
| Gradient sums | FSDP2 uses NCCL's FP32 reduce-scatter across eight GPUs with `full_determinism` off. | Fixed tree within a node, global pass order across replicas |
| Weight sync | Each rollout worker receives the full adapter. | Rank-to-rank transfer with SHA-256 verification and an all-or-nothing update |
| Checks | Logs `rollout_corr/logprob_abs_diff_*` | Requires a zero gap and zero mismatches across 192 rollout and 96 training-pass digests per step |

### Where the 3% comes from

We replayed 20 DiT calls from two prompts, each with 10 denoising steps, on one eight-GPU B200 node.
Both models ran in BF16 with PyTorch SDPA. At TP1, vLLM-Omni in eager mode differed from Diffusers by
3.26% for video and 1.16% for audio. None of the 20 calls matched bit for bit.

For each operation we ran two experiments. First we changed just that operation in the rollout to match
the trainer. Then we changed everything *except* that operation. The middle column shows how much each change
helps on its own. The last column shows how much error a single remaining difference can produce.
Each pair is the median relative L2 error against the trainer, video / audio.

| Change to the rollout | Only this change | All changes except this one |
| --- | --- | --- |
| AdaLN modulation: fused FP32 Triton → BF16 step by step | 2.93 / 0.99% | 3.10 / 1.10% |
| QK norm + RoPE: `fused_qk_norm_rope` → `nn.RMSNorm` + RoPE | 2.99 / 0.97% | 2.86 / 0.96% |
| Token-refiner norm | 3.00 / 1.03% | 0.62 / 0.34% (10 of 20 bitwise) |
| Final-layer norm | 3.25 / 1.15% | 0.18 / 0.23% |
| Attention call: SDPA on a sequence padded to 64 with a key mask → unpadded | 3.35 / 1.10% | 2.42 / 0.85% |
| Fused QKV, fused gate/up, activation order | bitwise, no change | 0 |
| How LoRA is applied: vLLM `addmm` → PEFT, trained adapter | bitwise, no change | 0 |

Changing AdaLN alone brought the video error down to 2.93%. Leaving AdaLN as the *only* difference
still produced 3.10% error. Leaving only QK normalization and RoPE unchanged produced 2.86% error.
Leaving only attention padding unchanged produced 2.42%. These errors don't add linearly. For scale, the difference between BF16 and FP32 was
2.98% for video and 1.26% for audio.

At TP1, matching all the operations closed the gap on **all 20 calls**, for both modalities.
Hidden states also matched at 10 points inside the model. Fusing the GEMMs and changing the LoRA
arithmetic made no difference at TP1.

Then we replayed the same TP1 inputs across GPUs. Even with every change in place, the video / audio
errors returned at TP2 (2.77% / 0.87%) and TP4 (2.66% / 1.01%). Splitting K changes which partial
sums the all-reduce adds together. Compilation mattered too. Inductor's forward pass differed from
eager execution by 2.32% / 0.85%.

We could keep matching operations, but we'd also have to match the reduction order for every layout
and check it again after compilation. We chose to share the whole DiT implementation (Figure 3).

![The rollout switches from vLLM-Omni's own H3 implementation to the same sharded DiT the trainer uses.](../assets/blog/h3-zero-mismatch/h3-fig2-rollout-binding.gif)

*Figure 3: The worker extension replaces the rollout's entire DiT call. Both paths now use the same projections, normalization, attention, and LoRA arithmetic.*

> **Why the FlashAttention 3 results can look contradictory.** On H100, the two FlashAttention 3 calls gave identical outputs on identical inputs. The full models still
> differed by 3.5–3.6% in video velocity, close to the 3.2% we saw with SDPA. A separate test asked whether
> the configured kernel could reproduce its own outputs and gradients across repeats, head splits, and
> batch sizes. It failed those checks. Matching a pair of forward calls is a weaker test.

The integration is a plug-in in RL-Kernel (`rl_engine/integrations/verl_omni/`). verl-omni, vLLM-Omni,
Diffusers, and PEFT are unmodified.

## What makes MiniMax H3 hard

Sharing the DiT solves one problem. The trainer can still see a sample in a different batch or on a
different number of GPUs than the rollout did. We want the sample to come out the same in both cases.
We test batch invariance by changing the neighboring samples and layout invariance by moving the work
across ranks.

In our DeepSeek-V4 kernels, GPUs only had to copy data between ranks. H3 is a 33B-parameter DiT.
Once we shard the attention output and feed-forward down projections, each GPU computes a partial
sum. The order in which we add those partial sums becomes part of the model's arithmetic.

Our rule is simple. **Choose the reduction tree before choosing how many GPUs will run it.**
Even the single-GPU reference follows that tree. We apply the same principle to attention over roughly
4,300 text, video, and audio rows, to the rank-64 LoRA gradients, and to the mean over each latent.
The [H3 parallelism notes](https://github.com/RL-Align/RL-Kernel/blob/test-h3/docs/operators/h3-parallel.md)
describe the implementation.

| What changed | Components |
| --- | --- |
| Reused | `DeterministicCollective`, `fixed_fp32_gemm`, single-GPU H3 operators (GEMM #535 / #554, RMSNorm, RoPE #656, AdaLN, SM90 boundary projections #646), strict LoRA linear (#574), deterministic FlashAttention 4, PyTorch AdamW, NCCL all-to-all |
| Adapted | verl-omni's SDE transition with a fixed-order mean for the log-probability, and the recipe's LoRA with BF16 storage and FP32 accumulation |
| Added | TP × CP × DP grid with eight canonical units, sharded loading, distributed LoRA, fixed-order row mean, exact gradient norm, rollout binding, shard-to-shard sync, and the training step |

### One canonical tree for every layout

Take the attention output projection. Its reduction dimension has 7,168 inputs. We cut it into eight
units of 896 inputs each. Every unit runs one fixed-order FP32 GEMM, and a balanced binary tree combines
the eight results. We round to BF16 once, at the root.

At TP1, one GPU evaluates the whole tree. At TP4, each rank owns two units and adds them locally.
The collective finishes the upper two levels of the same tree. At TP8 across two nodes, each node
computes its subtree, NCCL all-gather copies the two partial results, and each rank performs the final
addition. The GPU responsible for an addition can change. Its two operands stay the same.

Context parallelism splits token rows. For a weight gradient, we gather those rows exactly and traverse
the tokens in the single-GPU order. Each rank loads only its projection shards from the checkpoint,
bringing the initial TP4 footprint from 61.7 GiB to 34.8 GiB per GPU before the AdaLN optimization.

We tested 16 full-model layouts on one and two H100 nodes, including TP2, TP4, TP8, TP2 × CP2,
TP4 × CP2 with ring or Ulysses attention, variants with and without sequence parallelism, and an uneven
TP1 × CP3 split. Video and audio velocities, input gradients, each block's outputs and gradients, and
all 350 weight-shard gradients matched one GPU bit for bit. When we corrupted one row in block 17,
every rank flagged block 17.

The table lists representative layouts. The last row checks a complete training step.

| Layout | GPUs / nodes | Collective | Forward | dX | dW |
| --- | --- | --- | --- | --- | --- |
| TP2 | 2 / 1 | IPC tree | bitwise | bitwise | bitwise |
| TP4 | 4 / 1 | IPC tree | bitwise | bitwise | bitwise |
| TP8 | 8 / 2 | IPC tree in a node, then all-gather across nodes | bitwise | bitwise | bitwise |
| TP4 × CP2 | 8 / 2 | IPC tree in a node, NCCL all-to-all between nodes | bitwise | bitwise | bitwise (full model) |
| TP4 × CP2 + SP | 8 / 2 | same | bitwise | bitwise | bitwise (full model) |
| TP4 × DP2 (training step) | 8 / 2 | IPC tree in a node, per-pass LoRA gradients added in order across nodes | not compared separately | not compared separately | LoRA gradients and updated LoRA bitwise on 8 of 8 ranks |

![A sharded GEMM groups additions by GPU while RL-Kernel groups eight fixed units in a balanced tree.](../assets/blog/h3-zero-mismatch/h3-fig3-canonical-tree.gif)

*Figure 4: A conventional sharded GEMM groups additions by rank. With eight fixed units, TP1, TP2, TP4, and TP8 evaluate the same tree. The split between local and collective work moves up or down the tree.*

| Projection | Split across TP | Sum that crosses GPUs | Unit |
| --- | --- | --- | --- |
| Q, K, V, FFN gate/up | Output columns, keeping heads intact | The input gradient sums over outputs. Unit `j` covers block `j` of every fused weight. | One of eight output blocks |
| Attention output (7,168 → 5,376), FFN down (14,336 → 5,376) | Input columns | The forward pass sums over inputs. | 896 or 1,792 inputs, exactly 28 or 56 K tiles of 32 |
| Weight gradients | Same split as the weight | Each TP rank computes its own shard. Under CP we gather token rows first. | One fixed-order sweep over tokens |

The implementation lives in `minimax_h3/parallel.py` (`h3-parallel-v2`), `minimax_h3/ring_attention.py`,
`collectives/deterministic_collective.cu`, and `h3_sharded_load.py`. The collective uses CUDA IPC within
a node. NCCL all-to-all and all-gather handle data movement.

### Choosing an attention kernel

H3 has 56 heads. Depending on the layout, a rank may see 56, 28, 14, or 7 of them. A fast attention
kernel can change how it partitions keys with problem size or use atomic additions for key and value
gradients. Either choice can change the result.

We tested kernels that support backward at the H3 shape. We compared the 56-head reference with a
14-head forward pass and a 7-head forward and backward pass, checking the output and all three input
gradients. We also repeated calls and changed the batch.

| Attention | Invariant? (repeat, 56 → 14 / 7 heads, batch) | H100, forward + backward | B200, forward + backward |
| --- | --- | --- | --- |
| **FlashAttention 4, deterministic (used)** | **bitwise in all three** | **0.73 ms** | **0.72 ms** |
| FlashAttention 3, `deterministic=True` | bitwise in all three | 0.956 ms (FlashAttention 4 0.745 ms in the same run) | does not run (Hopper-only build) |
| FlashAttention 3 as the recipe calls it (`deterministic=False`) | fails repeat, head split and batch | 0.828 ms | does not run |
| FlexAttention (compiled) | bitwise in all three | 1.12 ms | 1.17 ms |
| SDPA, flash | not repeatable | 0.94 ms | 0.99 ms |
| SDPA, cuDNN | not repeatable (no deterministic kernel) | 0.66 ms | 0.62 ms |
| SDPA, memory-efficient, deterministic | bitwise in all three | n/a | 22.46 ms |

All the kernels reached about the same output accuracy against FP64 (relative L2 ≈ 2.3e-3).
The fastest H100 time in the table belongs to cuDNN, but that path failed the repeatability check.
**Deterministic FlashAttention 4 was the fastest kernel that passed all three checks.** In a paired
H100 run it took 0.745 ms versus 0.956 ms for deterministic FlashAttention 3. It was 1.5–1.6× faster
than FlexAttention across H100 and B200.

We use a single key split and a fixed backward order. The same CuTe implementation ships with vLLM 0.33
on Hopper and Blackwell, so both processes already have it. The recipe's FlashAttention 3 build is
Hopper-only, so on B200 the recipe falls back to SDPA.

The trainer checks which kernel actually ran and rejects a fallback
(`StrictFlashAttention4Core`, [#889](https://github.com/RL-Align/RL-Kernel/pull/889)).
With TP4 × DP2 each GPU handles 14 whole heads. A context-parallel layout starts with a subset of
the rows instead. Figure 5 shows how we give each rank complete heads again.

![Ulysses all-to-all exchanges row shards for whole attention heads and restores the row layout after FlashAttention 4.](../assets/blog/h3-zero-mismatch/h3-fig4-attention-cp.gif)

*Figure 5: Ulysses moves rows twice, once before attention and once after it. Each rank computes its heads over the full sequence, so no attention sum crosses GPUs.*

FlashAttention 4 has no interface for continuing another rank's dK or dV accumulators. That's why
we use Ulysses whenever we combine this kernel with context parallelism.

### LoRA on the grid

The recipe trains a rank-64 adapter on six projections in each of the 50 DiT blocks and the two
text-refiner blocks. We keep PEFT's layout. A and B live in BF16, and the reference path reads them as
FP32 and rounds their gradients once. Any sum that crosses GPUs follows the base projection's eight-unit tree.

Which sum crosses ranks depends on how we split the weight. For a column-parallel projection it's
the gradient of the intermediate activation `z`. For a row-parallel projection it's `z` itself.

| Target | A | B | Sum across GPUs |
| --- | --- | --- | --- |
| Q, K, V, FFN gate/up (column-parallel, gate and up share A) | Replicated | Sharded by output row | `dz = s · Σ dy B` follows the base input gradient's tree. |
| Attention output, FFN down (row-parallel) | Sharded by input column | Replicated | `z = Σ x Aᵀ` follows the base forward tree, even under SP. Its shape is tokens × 64. |

Under CP we gather token rows before computing `dA` and `dB`. Replicated tensors count once in the
gradient norm. The code is in `minimax_h3/parallel_lora.py` (`h3-parallel-lora-v2`), built on
`strict_lora_linear` (#574).

We tested six H100 layouts with both random B and B = 0. They covered TP2, TP4 + SP, TP4 × CP2 with
ring attention (with and without SP), TP4 × CP2 + SP with Ulysses, and TP8 + SP. All LoRA gradients
matched the single-GPU reference. Every rank also caught an injected error in block 17.

### Keeping the rollout adapter in sync

The binding unpacks vLLM-Omni's inputs into the trainer's layout using copies alone. It then runs
the sharded DiT on vLLM's existing TP4 group. On four H100s we verified that the inputs matched the
trainer's, every DiT call replayed exactly on one GPU, and all four batched requests matched their
individual runs.

Matching the model is only useful if the next rollout picks up the right adapter. With TP4 on both
sides, trainer rank `r` sends its shard to rollout rank `r` on the same GPU, which loads it directly.
A shard holds 650 tensors for the 50 DiT blocks, or 674 with the two text-refiner blocks.
The adapter stays separate from the base weights. Each receiver checks the sender's SHA-256 digest,
and the ranks commit the update together.

We changed one element on rank 2 to test the failure path. Every rank rejected the update and kept
its previous adapter. The binding and sync code live in `rollout/vllm/h3_omni_model.py` and
`h3_omni_worker.py`.

### The transition and the training step

Even after the velocities matched, we still had to score the sampled transition. We took one sample
and scored it alone, then in batches of 2, 4, and 8. With verl-omni's `Tensor.mean`, **33 of 144
comparisons differed**. The batch shape affected the order in which the squared differences were summed.

The SDE transition is the only part of verl-omni's arithmetic we reimplemented. In strict mode both
sides call `h3_sample_previous_step`. The transition mean, noise draw, and next latent matched the
original scheduler byte for byte in all 560 cases.

We changed how we average the squared differences for the log-probability. Each row is split into
chunks of 8,192 elements. We accumulate in ascending order across 1,024 lanes, then combine the
partial sums in a pairwise tree. Only the row length determines the order. The mismatch count fell to
**0 of 144**, and a video sampling call took 0.48 ms, compared with 0.67 ms for verl-omni's transition.

During training we accumulate LoRA gradients in pass order, compute an exact gradient norm, and apply
AdamW element by element. Each replicated tensor contributes once to the norm, which matched the
single-GPU value on TP2, TP4, TP8, and TP4 × CP2.

On two four-H100 nodes we ran two optimizer steps of three passes each at the recipe's training shape,
then repeated the test. Every accumulated gradient and updated LoRA tensor matched one GPU on all
eight ranks. When we changed one rank's gradient, only that rank reported a mismatch.

The relevant files are `reduction/row_mean.py` (`h3-row-mean-v1`), `minimax_h3/transition.py`,
`ops/norm/reproducible.py` (`exact_norm`, `clip_grad_norm_exact_`), and `train/h3_grid_actor.py`.

### Preserving gradient order across replicas

In our runs, splitting a sample across two context-parallel ranks halved the work per GPU but didn't
halve the time per pass. Two TP4 replicas could process two whole passes in parallel. The catch was how to
combine their gradients.

Consider four passes with gradients `p0` through `p3`. Replica 0 handles passes 0 and 2, and replica 1
handles passes 1 and 3. If each replica accumulates locally before the collective, we get
`(p0 + p2) + (p1 + p3)`. A single GPU computes `((p0 + p1) + p2) + p3`. In BF16, those expressions
can round differently even if the collective itself is deterministic.

We keep each pass's LoRA gradients separate. After each round the replicas exchange them with
all-gather, then both add the contributions in global pass order. The code rejects duplicate passes
and any gradient that a replica accumulated too early. Rollout replica `k` reads actor replica `k`'s LoRA.

On two four-H100 nodes, all eight ranks matched the single-GPU reference on both optimizer steps
and on a repeat, with 674 LoRA tensors and gradients per check. Only rank 5 flagged an error we injected
on rank 5. The implementation uses `make_grid(..., dp=2)` and `H3GridActor.exchange()` (#942).

### Which optimizations change the result?

Skipping a gradient for a frozen weight should leave every output bit unchanged. Moving a LoRA product
to tensor cores can change the order of FP32 additions. The two optimizations need different tests.

For the first, we compare digests with the optimization on and off. For the second, we fix the arithmetic
mode and compare every layout with a single GPU in that mode, then compare rollout with training.
Memory-only changes leave the arithmetic intact.

| Optimization | What must match | Measured effect or implementation | Why the check passes |
| --- | --- | --- | --- |
| Deterministic FlashAttention 4 with Ulysses CP (Figure 5) | Across layouts | 0.73 ms forward and backward on H100, about 1.3× faster than deterministic FlashAttention 3 | Fixed key order per head. All-to-all only copies rows. |
| Skip frozen base gradients (Figure 6) | On vs. off | Removes base `dW` GEMMs and the CP gathers they required | The optimizer discards these gradients. |
| Fuse Q, K, V LoRA GEMMs (Figure 6) | On vs. off | One 192-output `z = x Aᵀ` GEMM replaces three 64-output GEMMs. We also fuse `dA`. | Each 64-wide tile still corresponds to one A. |
| Widen BF16 in registers | On vs. off | Avoids FP32 activation copies and gathers each CP tensor once | Conversion to FP32 is exact. |
| Reduce-scatter plus all-gather with 16-byte peer loads (Figure 7) | On vs. off | Large TP sums need 1/TP as many peer reads as an all-reduce. | Each element follows the same FP32 tree. |
| Write directly to the staging buffer | On vs. off | Saves one copy per reduce-scatter | Same values and tree |
| Slice large tensors by column | On vs. off | Fits 768p rollout into the 256 MiB collective buffer | Elements reduce independently. |
| Sequence-parallel rollout | On vs. off | Each rank computes norms and gates for about 1/TP of the rows. | Even and uneven splits both match execution without SP. |
| `lora_gemm="fast"` (Figure 6) | Across layouts | Four LoRA products use BF16 tensor cores in place of FP32 FMA. | Products are exact. FP32 addition order changes within a tile, whose shape stays fixed across TP sizes. |
| Shard AdaLN projections | Memory only | TP4 weights fall from 34.8 to 16.6 GiB per GPU. | Each rank uses the same kernel for its columns, then gathers them in rank order. |
| TP4 × DP2 actor | Across replicas | Each replica runs half the passes. On H100 the old log-probability pass takes 8.12 s versus 13.19 s for the stock recipe. | Global pass order matches one replica. |
| quack base GEMMs on SM90 and SM100 | Against Triton | H100 768p rollout takes 25.00 s versus 48.85 s with Triton. | All 336 kernel cases matched bit for bit. |

The default LoRA GEMM mode is `"ieee"`. We used `"fast"` for the runs here. Both sides must select
the same mode, and the run records which one executed.

The changes are on RL-Kernel's `test-h3` branch in [#889](https://github.com/RL-Align/RL-Kernel/pull/889),
[#933](https://github.com/RL-Align/RL-Kernel/pull/933), [#934](https://github.com/RL-Align/RL-Kernel/pull/934),
[#942](https://github.com/RL-Align/RL-Kernel/pull/942), [#982](https://github.com/RL-Align/RL-Kernel/pull/982),
[#1058](https://github.com/RL-Align/RL-Kernel/pull/1058), [#1060](https://github.com/RL-Align/RL-Kernel/pull/1060) and
[#1064](https://github.com/RL-Align/RL-Kernel/pull/1064).

![Eight GEMM products in the forward and backward passes of a column-parallel LoRA projection.](../assets/blog/h3-zero-mismatch/h3-fig5-lora-products.gif)

*Figure 6: Green marks work we can save while preserving every output. Blue marks products whose accumulation order changes on tensor cores. Dashed lines mark unused work. Products with an FP32 operand keep the same arithmetic in both modes.*

![A reduce-scatter followed by an all-gather preserves the reduction tree while reducing peer reads.](../assets/blog/h3-zero-mismatch/h3-fig6-collective.gif)

*Figure 7: Rank r reduces only row block r, then all-gather copies the results to every rank. For TP8 across two nodes, each node evaluates its subtree locally before the final cross-node addition.*

## Results

We ran two sets of experiments. The first asked whether the rollout and trainer would keep agreeing
as the LoRA changed, and how much time and memory that would cost. The [second](#training-curves-what-bitwise-consistency-changes)
used a larger prompt set and three seeds to test whether that agreement affected learning.

### Consistency over 100 steps

For each GPU type we ran the stock recipe and RL-Kernel for 100 steps on two nodes of four GPUs,
with training and rollout colocated. We held the verl-omni base commit, data, seeds, reward, and
optimizer settings fixed within each pair.

- **Generation.** Each step used four prompts with four samples each. We generated 121 frames of
  256 × 384 (height × width) video (about 5 s at 24 fps) with audio, using 10 denoising steps and a three-step SDE window.
- **Training.** We made 25 passes over 16 prompts we wrote, with two optimizer updates per training step.
  LoRA rank was 64, alpha 128, and learning rate 3e-4. Training reward was the sum of CLAP and ImageBind scores.
- **Execution.** The stock actor used FSDP2 with Ulysses SP2 and the rollout ran vLLM-Omni's DiT.
  RL-Kernel used a TP4 × DP2 actor with deterministic FlashAttention 4. Both setups used two TP4 rollout engines.
  The upstream launcher defaults to SP1 and TP2 rollout engines. We set SP2 and TP4 for the stock runs.

The 192 comparisons per step come from 16 samples × 3 SDE steps × 2 modalities × 2 tensors
(velocity and transition mean). We repeat the check during training for the first mini-batch, giving
96 more comparisons. By the second mini-batch the optimizer has already changed the weights, so we
skip those 96 comparisons.

| 100 steps | H100, RL-Kernel | H100, recipe (FlashAttention 3) | B200, RL-Kernel | B200, recipe (SDPA) |
| --- | --- | --- | --- | --- |
| Velocity and transition-mean digests that differ, per step | **0 of 192 at all 100 steps** | not comparable | **0 of 192 at all 100 steps** | not comparable |
| Training-pass digests that differ, per step | **0 of 96 at all 100 steps** | not comparable | **0 of 96 at all 100 steps** | not comparable |
| Largest \|Δ log p\| per step | **0 at all 100 steps** | nonzero at all 100 steps, median 3.65e-5 (8.11e-6 to 1.92e-4) | **0 at all 100 steps** | nonzero at all 100 steps, median 3.4e-5 (9.7e-6 to 1.95e-4) |
| Mean \|Δ log p\| per step | **0** | median 1.1e-5 (up to 3.3e-5) | **0** | median 1.1e-5 (up to 3.3e-5) |
| Training reward, 20-step means | .331, .305, .176, .149, .183 | .343, .290, .226, .232, .083 | .370, .285, .242, .204, .204 | .357, .234, .239, .320, .214 |
| Time per step, median [range] | 74.94 s [70.41 to 80.31] | 77.11 s [66.85 to 86.30] | 45.27 s [43.86 to 47.65] | 44.14 s [40.56 to 47.64] |
| Peak memory per GPU | 80,079 MiB | 66,635 MiB | 81,638 MiB | 69,592 MiB |

The log-probability gap is the common metric. Our digest checks compare two executions of the same
DiT. The stock recipe uses separate implementations, so we mark those cells “not comparable.”

All four runs ended with lower training reward than they started with (0.62 on H100 and 0.59 on B200).
With one seed per configuration, we used these runs to check consistency over time. We reserve the
learning comparison for held-out prompts.

### Step time

The total step times were close, but the costs fell in different phases (Figure 8). We excluded
the first step from the timing medians.

| 100 steps, medians of steps 2 to 100 | H100, RL-Kernel | H100, recipe (FlashAttention 3) | B200, RL-Kernel | B200, recipe (SDPA) |
| --- | --- | --- | --- | --- |
| Time per step | 74.94 s | 77.11 s | 45.27 s | 44.14 s |
| Generation | 29.41 s | 30.10 s | 18.11 s | 19.61 s |
| Old log-probability pass | 8.12 s | 13.19 s | 4.83 s | 4.55 s |
| Actor update | 30.14 s | 25.10 s | 17.14 s | 14.41 s |
| Weight sync | 5.89 s | 6.30 s | 4.26 s | 4.21 s |

On H100, splitting passes between replicas saved 5.07 s on the old log-probability pass relative to
the stock recipe. The actor update cost an extra 5.04 s. On B200, the largest saving came from
generation, while the actor update again took longer. End to end, RL-Kernel took 0.97× the stock
step time on H100 and 1.03× on B200.

![Median training step times for generation, recomputation, actor update, and weight sync on eight H100s and eight B200s.](../assets/blog/h3-zero-mismatch/h3-fig7-final-stack.svg)

*Figure 8: The actor update took longer with RL-Kernel on both GPU types. Phase medians exclude advantage computation and data loading. Timing medians cover steps 2–100.*

An isolated rollout call was slower with RL-Kernel at both resolutions. We paired the two
implementations on the same four-GPU node, used one TP4 engine and 10 denoising steps, and took
the median of four requests.

| One rollout call | H100, RL-Kernel | H100, vLLM-Omni | B200, RL-Kernel | B200, vLLM-Omni |
| --- | --- | --- | --- | --- |
| 768p (768 × 1344, 5 s) | 25.00 s | 21.78 s | 14.96 s | 12.15 s |
| Training shape (256 × 384) | 2.34 s | 2.11 s | 1.46 s | 1.38 s |

### Training curves: what bitwise consistency changes

The stock H3 recipe already has a way to keep the discrepancy out of the loss. With
`algorithm.rollout_correction.bypass_mode=False`, the trainer recomputes the old log-probability
with the actor. It logs the rollout score and applies no rollout importance weights. Both scores
in the PPO ratio therefore come from the trainer.

What do we gain by making the rollout score accurate enough to use directly? We tested both paths
on eight B200s across two nodes, with three seeds per configuration and 100 steps per seed. RL-Kernel used a
TP4 × DP2 actor, and the stock runs used FSDP2 with Ulysses SP2.

We drew training prompts from 2,048 AudioCaps captions that name a visible sound source. Each
step used 16 prompts and eight samples per prompt. Every 10 steps we evaluated 64 held-out prompts
(60 captions and four prompts from the earlier runs). We kept the 256 × 384 resolution, 121 frames,
10 denoising steps, and rank-64 LoRA. Validation reward is the sum of
the CLAP and ImageBind scores, as in training, averaged over the 64 prompts.

We chose a learning rate of 1e-4 after a sweep. At the recipe's 3e-4, only the 32 × 8 setting stayed
stable. At 4 × 4, validation reward fell from 0.415 to 0.112 in 50 steps.

#### With recomputation, the curves track each other

The FlowGRPO clip comes from `actor.diffusion_loss.clip_ratio`, which defaults to 1e-4.

At the default diffusion clip, mean validation reward rose from 0.414 to 0.563 with RL-Kernel and
from 0.417 to 0.564 with the stock recipe (Figure 9a). The last three evaluations averaged 0.562
and 0.566, respectively. All 300 RL-Kernel training steps passed the training-pass check.
We saw no clear reward advantage with recomputation enabled.

#### Using the rollout score directly exposes the gap

With `bypass_mode=True`, the rollout supplies the old log-probability and we skip recomputation.
We used one mini-batch per step so that the trainer scored every sample before updating the weights.
Any departure from a ratio of 1 at that point measures disagreement between the two paths.

We first ran eight steps at seed 42. With RL-Kernel the ratio was exactly 1 for every clip setting
(`ppo_kl` = 0). With the stock implementation, once the LoRA became nonzero, the ratio typically
differed from 1 by about 1e-5 per sample (`ppo_kl` up to 2.4e-5). Tightening the clip made that
discrepancy visible in the fraction of samples clipped.

| Samples clipped per step, steps 1 to 8 | B200, recipe | H100, recipe | RL-Kernel, both GPUs |
| --- | --- | --- | --- |
| Clip 1e-4 | 0 to 1.6% | 0 to 1.0% | 0 |
| Clip 1e-5 | 17 to 76% | 21 to 72% | 0 |
| Clip 1e-6 | 87 to 97% | 86 to 99% | 0 |

We then used a clip of 1e-5 as a stress test. We picked it from the eight-step runs because it exposes
the mismatch, not because it trains faster. We kept one mini-batch per step and ran three 100-step
seeds per configuration (Figure 9b). We included the stock recipe with recomputation as a control. That extra
forward pass restores a ratio of 1 before the update.

| Clip 1e-5, three seeds | RL-Kernel + bypass | Stock + recompute | Stock + bypass |
| --- | --- | --- | --- |
| Validation reward at step 100, mean (seeds) | **0.559** (0.563, 0.543, 0.570) | 0.549 (0.541, 0.563, 0.544) | 0.484 (0.481, 0.488, 0.483) |
| Samples clipped | 0 | 0 | about 49% |
| Time per step, mean | 284 s | 299 s | 263 s |
| Mean validation reward reaches 0.54 | step 80, after 6.3 h | step 100, after 8.3 h | never |

**The largest difference was between the two configurations that skipped recomputation.** The stock path
clipped about 49% of samples and finished at a mean validation reward of 0.484. RL-Kernel clipped
none and reached 0.559. Even its lowest seed (0.543) finished about 0.05 above the best stock bypass
seed (0.488). This result is specific to the 1e-5 clip. We also trained stock bypass at the default 1e-4
for 100 steps on three seeds. It clipped about 0.5% of samples, no seed stalled, and it finished at 0.539
(0.539, 0.556, 0.521). That is 0.020 below RL-Kernel with bypass at 1e-5, a gap three seeds can't separate
from noise. So these runs don't show that skipping recomputation needs RL-Kernel at the default clip.

With recomputation restored, the stock recipe reached 0.549. RL-Kernel led by 0.007–0.021 at each
evaluation from step 10 onward, but the seed ranges overlapped at step 100. RL-Kernel's mean first reached
0.54 at the step-80 evaluation (6.3 hours). The stock control reached it at step 100 (8.3 hours).
The 15-second saving per step accounts for only about 5% of step time. The rest of the difference
in time to 0.54 comes from crossing that threshold at an earlier evaluation.

Those times compare only the two setups at a 1e-5 clip. With recomputation and the default 1e-4
clip (Figure 9a), either implementation reached 0.54 sooner: RL-Kernel at step 50 (4.5 hours) and stock
at step 60 (5.0 hours). The last three evaluations also averaged higher there, 0.562 and 0.566 against 0.550 and 0.538.
The two panels differ in both the clip and the number of mini-batches per step (two in 9a, one in 9b),
so we can't attribute that gap to the clip alone.

![Validation curves overlap with recomputation and separate when the stock rollout score is used directly at a clip of 1e-5.](../assets/blog/h3-zero-mismatch/h3-fig-consistency.svg)

*Figure 9: (a) With recomputation and a 1e-4 clip, both paths finish near 0.56. (b) At 1e-5, only stock bypass stalls. Lines show three-seed means, bands span the seeds, and dashes in (b) mark the first evaluation at or above 0.54.*

#### What the samples look and sound like

Both scores depend on the audio. CLAP compares it with the prompt, and ImageBind compares it with the
video. Neither one rates the picture by itself, so play the clips with sound. We show the four
validation prompts we wrote ourselves, from the two bypass setups at a 1e-5 clip.

![Frames from four validation prompts before training and after 100 steps with stock bypass and RL-Kernel bypass at three seeds, each labeled with its reward.](../assets/blog/h3-zero-mismatch/h3-fig-samples.jpg)

*Figure 10: One frame per clip, with the clip's reward in the corner. Each row is one prompt with the same validation noise. The first column shows RL-Kernel before training.*

[![Video of the validation samples, with sound](../assets/blog/h3-zero-mismatch/h3-samples-poster.jpg)](../assets/blog/h3-zero-mismatch/h3-samples.mp4)

*Samples: The same four prompts at seed 43, with sound. Each prompt plays before training, then after 100 steps with stock bypass, then with RL-Kernel bypass. ([MP4](../assets/blog/h3-zero-mismatch/h3-samples.mp4))*

Single prompts move in both directions. Averaged over the seeds, reward rose on 53 of the 64 prompts with
RL-Kernel and on 48 with stock bypass. On these four, RL-Kernel's average fell from 0.388 to 0.340 because
of the waterfall. The colored patches are there before training. They disappeared with RL-Kernel at
seed 42 but stayed at the other two seeds, so we don't credit consistency for the cleaner picture.

### Parallel layouts

In a separate B200 sweep we varied `ACTOR_TP × ACTOR_CP × ACTOR_DP`. Each eight-GPU configuration
ran 100 steps with RL-Kernel on both sides. All five mismatch checks stayed at zero. Times are
medians over steps 2–100.

| Actor layout | Rollout | Time per step | Peak memory per GPU | Fits a 94 GB H100 |
| --- | --- | --- | --- | --- |
| TP4 × DP2 (default) | 2 × TP4 | 51.3 s | 74 to 83 GB | yes |
| TP4 × CP2 | 2 × TP4 | 79.7 s\* | 72 to 80 GB | yes |
| TP2 × DP4 | 4 × TP2 | 37.5 s | 117 to 125 GB | no |
| TP1 × DP8 | 4 × TP2 | 33.2 s | 150 to 158 GB | no |
| TP1 × DP8 | 2 × TP4 | 37.1 s | 124 to 132 GB | no |

\* TP4 × CP2 used two nodes with four B200s each. The other rows used one node with eight B200s,
so their timings aren't directly comparable to the two-node results. In the CP2 run the actor update
alone took 49.4 s of the 79.7 s step.

TP4 × DP2 is our default because it fits a 94 GB H100 and avoids the CP2 update cost. On the
single B200 node, spending more memory on replicas and using fewer TP ranks gave shorter step times.
The fastest configuration used 150–158 GB per GPU. These constraints determine which layouts work.

- TP is 1, 2, 4 or 8, and each rank holds 56 / TP / CP of the attention heads.
- With FlashAttention 4, CP is Ulysses CP.
- The rollout's TP equals the actor's, except that a TP1 actor feeds TP2 or TP4 rollout replicas.
- Each rollout replica stays inside one node.
- Across nodes, sums use the hierarchical collective, with ranks numbered node by node.

### Component checks against one H100

We also tested the components separately. These comparisons use a single H100 as the reference
where applicable. The sync test deliberately corrupts one shard.

| Piece | RL-Kernel | Stock verl-omni |
| --- | --- | --- |
| Rollout vs trainer velocity | Every bound TP4 DiT call matched one GPU bit for bit. | 0 of 48 matched per group. Relative L2 was 3.2–3.6% for video and 1.2–1.3% for audio. |
| Log-probability in a batch vs. alone | 0 of 144 differed | 33 of 144 differed |
| Full model on 16 TP / CP / SP grids vs one GPU | bitwise, including 350 weight-shard gradients | not applicable (FSDP2 + SP) |
| LoRA gradients on 6 grids vs one GPU | bitwise | not applicable |
| Training step (2 optimizer steps, 8 ranks, 2 nodes) vs one GPU | bitwise, also on repeat | not applicable |
| Training step on TP4 × DP2 (2 replicas, 8 ranks, 2 nodes) vs one GPU | bitwise on 8 of 8 ranks, also on repeat | not applicable |
| LoRA sync tampered on one rank | refused on every rank | not checked |

## Quick Start

The recipe in [RL-Align/RL-Kernel#1090](https://github.com/RL-Align/RL-Kernel/pull/1090)
uses eight GPUs, on one node by default. Our 100-step comparisons used two nodes with four GPUs each. The host needs
`uv`, `git`, `ffmpeg`, and a CUDA 13.0 toolkit. Setup then installs a locked environment and downloads roughly
210 GB of model and reward weights. Start with the two-step consistency check
before running the two eight-step comparisons. The commands below use the merged recipe on `test-h3`.

```bash
git clone -b test-h3 https://github.com/RL-Align/RL-Kernel && cd RL-Kernel
bash scripts/h3_verl_omni/setup.sh all     # locked environment (~10 min), MiniMax H3 + reward weights (~210 GB), prompts
bash scripts/h3_verl_omni/run.sh gate      # 2 steps: R/R gate 0 on every step
bash scripts/h3_verl_omni/run.sh rr        # 8 steps, RL-Kernel + verl-omni (R/R), actor TP4 x DP2
bash scripts/h3_verl_omni/run.sh stock     # 8 steps, stock verl-omni (P/P)
```

- **Actor layout.** Run `ACTOR_TP=2 ACTOR_DP=4 bash scripts/h3_verl_omni/run.sh rr` for TP2 × DP4.
  Set `ACTOR_CP=2 ACTOR_DP=1` for TP4 × CP2.
- **Container.** Build with `docker build -f docker/Dockerfile.h3 -t rl-kernel:h3-verl-omni .` and run
  `CONTAINER=rl-kernel:h3-verl-omni bash scripts/h3_verl_omni/run.sh rr`. The recipe README includes
  an Enroot option for machines without Docker.
- **Two nodes.** Under Slurm, run `VARIANT=rr sbatch -N 2 --gpus-per-node=4 scripts/h3_verl_omni/slurm/h3.sbatch`
  from the repository root, adding your partition. Without Slurm, set `NNODES=2` and start `run.sh` on each node
  as the recipe README describes.

> **Which verl-omni checkout to use.** `setup.sh` checks out unmodified verl-omni at `a634f4d8`, and RL-Kernel connects to it as a plug-in.
> The runs in this post used an earlier version of the same integration in our [verl-omni fork](https://github.com/fusheng-ji/verl-omni/tree/d87ba139312c5cb509fcdd05cc91086f2b92433f).
> The plug-in passes the same per-step checks in two-step runs on eight B200s.

### Reproduce the bypass comparison

The commands above check consistency on the 16 prompts we wrote. Figure 9b needs a larger prompt set, which
the recipe doesn't include. We took it from the [AudioCaps](https://github.com/cdjkim/audiocaps) captions,
keeping those with 6–30 words that name a visible sound source. We then sampled 2,048 from the training split
and 60 from the validation split, and added the four prompts in `scripts/h3_verl_omni/prompts/test.txt` to the
validation file. A different sample will give different reward values.

```bash
# prompts-av/train.txt and prompts-av/test.txt: one caption per line
source scripts/h3_verl_omni/env.sh
"$H3_VENV/bin/python" scripts/h3_verl_omni/make_prompts.py prompts-av "$H3_E2E_ROOT/data/av"

export DATA_DIR=$H3_E2E_ROOT/data/av STEPS=100 TRAIN_TIMEOUT=86400
export TRAIN_PROMPTS=16 ROLLOUT_N=8 MINI_BATCH_PROMPTS=16
SEED=42 R=actor_rollout_ref.rollout V=actor_rollout_ref.rollout.val_kwargs.pipeline
args=(actor_rollout_ref.actor.optim.lr=1e-4 data.seed=$SEED $R.seed=$SEED $R.algo.sde_window_seed=$SEED
      trainer.test_freq=10 trainer.val_before_train=True
      $V.height=256 $V.width=384 $V.num_frames=121 $V.frame_rate=24.0
      $V.num_inference_steps=10 $V.true_cfg_scale=1.0 ++$V.output_type=pt
      actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5)
bypass=algorithm.rollout_correction.bypass_mode=True

bash scripts/h3_verl_omni/run.sh rr    "${args[@]}" $bypass   # RL-Kernel + bypass
bash scripts/h3_verl_omni/run.sh stock "${args[@]}" $bypass   # stock + bypass
bash scripts/h3_verl_omni/run.sh stock "${args[@]}"           # stock + recompute
```

Repeat with `SEED=43` and `SEED=44` for the other seeds. For Figure 9a, set `MINI_BATCH_PROMPTS=8`, leave out
the `clip_ratio` override and `$bypass`, and run `rr` and `stock`. For the default-clip control, run `stock`
with `$bypass` and set the clip override to 1e-4. Each run took seven to nine hours on eight B200s,
which is why we raise the recipe's time limit.

## Limitations

The clearest reason to use the shared DiT is to skip the old log-probability pass when a tight clip
makes the rollout score matter. If you already recompute that score, the three-seed results give
little reason to expect higher reward. The trade-off then comes down to reproducibility, memory,
and where your job spends its time.

- **Actor update and rollout latency.** The actor update took 30.14 vs. 25.10 s on H100 and 17.14
  vs. 14.41 s on B200. Isolated rollout calls took 1.15× and 1.23× as long at 768p, or 1.11× and
  1.06× at the training shape. We ran eagerly while stock vLLM-Omni compiled its blocks.
- **Memory.** Colocation keeps both model shards resident. On H100 we used 80,079 of 95,830 MiB
  per GPU versus 66,635 MiB for stock. On B200 we used 81,638 versus 69,592 MiB.
- **Scale.** We tested two four-GPU nodes at 256 × 384.
- **LoRA only.** The base weights are frozen, and the grid doesn't yet reduce gradients for the block
  norms or AdaLN projection.

## Related work

- [verl × RL-Kernel: Zero Train-Rollout Mismatch on DeepSeek-V4 and V4.1](https://verl-project.github.io/posts/2026-12-04-rl-kernel-zero-mismatch-deepseek-v4/),
  on the verl blog, covers the same problem for a mixture-of-experts LLM where GPUs only move data.
- [VeRL-Omni v0.3.0: Async Training and Broader Multimodal Post-Training](https://verl-project.github.io/posts/2026-10-29-verl-omni-v0-3-0/) introduced the MiniMax H3 audio-video recipe we used.
- [Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470) describes the policy gradient over
  the sampler's SDE steps that verl-omni's FlowGRPO implements.
- [RL-Kernel × vime × AMD: Bitwise Consistency Between Training and Rollout](2026-09-18-rl-kernel-amd-vime-qwen3-8b-train-rollout-bitwise-consistency.md)
  discusses reduction order and rounding boundaries in RL-Kernel's work on Qwen3-8B.
- [No More Train-Inference Mismatch: Bitwise Consistent On-Policy Reinforcement Learning with vLLM and TorchTitan](https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference),
  vLLM and TorchTitan teams, November 2025.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/),
  Thinking Machines Lab, 2025. Explains how batch-dependent operations can produce different outputs across runs.
- [Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826),
  Zhang et al., ICML 2026. Tree-Based Invariant Kernels (TBIK) fix one binary reduction tree for both the GEMM inside a GPU
  and the all-reduce across GPUs, so every TP size gives the same bytes, for LLM inference and RL rollout in vLLM and FSDP.
  Figure 4 applies this idea to a DiT across TP, CP, and SP. We extend it to backpropagation, weight-shard
  gradients, and LoRA.

## Acknowledgments

### Open-source projects

We built on [verl-omni](https://github.com/verl-project/verl-omni) for the FlowGRPO loop and H3 recipe,
[vLLM-Omni](https://github.com/vllm-project/vllm-omni) for rollout,
[Diffusers](https://github.com/huggingface/diffusers) for the reference model, FlashAttention 4 for
attention, and CLAP and ImageBind for reward. We used vLLM-Omni, Diffusers, and FlashAttention 4
without modification.

### Core contributors: MiniMax H3

Thanks to everyone who contributed MiniMax H3 support to RL-Kernel.

[fusheng-ji](https://github.com/fusheng-ji) (Wenbo Ji):

* MiniMax H3 CUDA lead.
* Strict single-GPU H3 operators and the full model.
* Runtime contracts and adapters for Diffusers, SGLang and vLLM-Omni.
* Distributed H3: TP, SP, CP and PP, LoRA on the grid, and the grid training step.
* The vLLM-Omni rollout binding and the verl-omni integration.
* The end-to-end runs and the speed work.

[maxiaosong1124](https://github.com/maxiaosong1124) (Xiaosong Ma):

* The H3 architecture diagrams.
* The WS1 / WS2 roadmap of the RFC.

[RichApple123](https://github.com/RichApple123):

* Batch-invariant full attention.

[zzf2024](https://github.com/zzf2024):

* Deterministic GEMM row for the FFN down projection.
* Deterministic GEMM rows for the FFN gate/up and the attention output projections.

[walker-ai](https://github.com/walker-ai) (Yitao Wang):

* Video patch pack / unpack.
* FP32 video input projection.
* FP32 video output projection.

[Jungle430](https://github.com/Jungle430) (Yingce Sun):

* Partial 3-axis multimodal RoPE.
* Unique index_select for the video and audio outputs.
* SwiGLU with separate and packed inputs.

[ThreeMonth03](https://github.com/ThreeMonth03):

* Conditioning noise mix.
* Packed row scatter.

[Jerry536-coco](https://github.com/Jerry536-coco):

* Euler step kernels.

[fxyan](https://github.com/fxyan):

* Sigma schedule.

[BPbruce](https://github.com/BPbruce):

* Packed layout schema and reference fixtures.

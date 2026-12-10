# Qwen3-Next: which strict components the rollout/replay match needs, and what each costs (B200)

This is RFC #428 baseline B. It starts from the certified strict path (A0) and switches **one** strict component back to each engine's own stock provider per row (vLLM on the rollout side, VIME/Megatron/FLA/TE on the replay and training side). For every row it measures:

- **Drift:** where the rollout and replay outputs first differ, and by how much, on the L2 matrix and on GSM8K.
- **Cost:** how much rollout and training time the strict component takes, relative to A0.

Figures:
- [`ablation-drift.png`](https://github.com/fusheng-ji/RL-Kernel/blob/8c48c017e6214b97d93596549d872c7ad7430ab8/pending/qwen3-next-strict-ablation/ablation-drift.png?raw=1) and [`ablation-cost.png`](https://github.com/fusheng-ji/RL-Kernel/blob/8c48c017e6214b97d93596549d872c7ad7430ab8/pending/qwen3-next-strict-ablation/ablation-cost.png?raw=1), written by `plot_qwen3_next_ablation.py`;
- [`ablation-h100-vs-b200.png`](https://github.com/fusheng-ji/RL-Kernel/blob/8c48c017e6214b97d93596549d872c7ad7430ab8/pending/qwen3-next-strict-ablation/ablation-h100-vs-b200.png?raw=1) for the H100 section.

Evidence (B200 and H100 row results, GSM8K and timing reports, the A6 probe; redacted): [`qwen3-next-strict-ablation-evidence.zip`](https://github.com/fusheng-ji/RL-Kernel/releases/download/qwen3-next-rfc428-evidence/qwen3-next-strict-ablation-evidence.zip), SHA-256 `e3d7aba02a2d9556ed296f797248f1adadab0f7add3124d6ed2edb745453f4c8`.

![Drift per layer](https://github.com/fusheng-ji/RL-Kernel/blob/8c48c017e6214b97d93596549d872c7ad7430ab8/pending/qwen3-next-strict-ablation/ablation-drift.png?raw=1)
![Drift and cost per row](https://github.com/fusheng-ji/RL-Kernel/blob/8c48c017e6214b97d93596549d872c7ad7430ab8/pending/qwen3-next-strict-ablation/ablation-cost.png?raw=1)

## Setup

- **Hardware:** 4 × B200, driver 580.126.20, TP4, EP1.
- **Software:** torch 2.13.0+cu130, vLLM 0.30.0, FlashInfer 0.6.18.post1, Megatron-core 0.16.0rc0, flash-linear-attention 0.4.2.
- **Checkpoint:** `Qwen/Qwen3-Next-80B-A3B-Instruct` revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`.
- **Rows run in qualification mode.** `VLLM_BATCH_INVARIANT=1` replaces aten matmul, softmax and the NCCL settings, which would hide the cuBLAS and NCCL rows. So every ablation row runs with it off and without a certificate: the profile refuses an ablated identity with a certificate. A1 measures that switch alone.

Each job first passed the TP4 chain (`preflight` → `layers` → `l2`) at its own commit, so A0 is the certified strict path:

| Measurement | Commit | Notes |
|---|---|---|
| L2 matrix, rows A1–A11 | `a45d6390` | one chain, then every row on that run's L2 matrix and frozen inputs |
| GSM8K drift, rollout and training timing | `87df63a9` | Between this commit and `a45d6390` the changes are a one-GPU test, the L2 validator, and the A4/A4b rollout reset (see A4). None of them is on the bench's code path, except that reset, which only matters when vLLM schedules a one-token first chunk. |
| Replay (forward-only) timing | `257cc2e2` | its own chain to l2, then A0 and every row on the same node |

```bash
python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 --checkpoint <ckpt> ...
python tools/validation/models/qwen3_next/qwen3_next_ablation.py --l2-run <l2 run> --row <row> --out <dir>
python benchmarks/models/qwen3_next/qwen3_next_ablation_bench.py --run <l2 run> --out <dir> --questions <gsm8k> \
    --rows A0,A1,...,A11 --steps sample,gsm8k-rollout,gsm8k-replay,time-rollout,time-replay,time-train
python benchmarks/models/qwen3_next/plot_qwen3_next_ablation.py --out <dir> --ablation <dir>/ablation --bench <report.json> ...
```

## Rows

| Row | Strict component replaced | Strict | Stock rollout (vLLM) | Stock replay / training (VIME) |
|---|---|---|---|---|
| A1 | none (`VLLM_BATCH_INVARIANT` off) | batch-invariant aten overrides on | off | off |
| A2 | dense GEMM, incl. LM head and the FP32 router | vLLM `linear_batch_invariant` | cuBLAS (`F.linear`) | cuBLAS (`F.linear`) |
| A3 | TP all-reduce | deterministic fixed-order all-reduce | vLLM TP group all-reduce (custom AR / NCCL) | `torch.distributed.all_reduce` (NCCL) |
| A4 | GDN convolution + recurrence | per-sequence conv, one-launch recurrent | vLLM's own GDN core (FlashInfer GDN prefill, Triton decode) | FLA `causal_conv1d` + `chunk_gated_delta_rule` |
| A4b | GDN convolution only | per-sequence conv | vLLM `causal_conv1d_fn` / `causal_conv1d_update` | FLA `causal_conv1d` |
| A5 | MoE routing + combine | FP32 fixed-order softmax, stable top-10, ordered FP32 combine | `fused_topk` + `moe_sum` | Megatron top-k router (top-k on logits, softmax of the ten) |
| A6 | MoE grouped GEMM | fused_moe Triton kernel, one fixed tile | fused_moe with vLLM's tuned tile for the token count | `torch._grouped_mm` |
| A7 | full-attention core | RL-Kernel deterministic attention | FlashInfer (vLLM's choice on B200) | SDPA (cuDNN / flash) |
| A8a | zero-centred RMSNorm | RL-Kernel CUDA norm | `vllm.ir.ops.rms_norm` with weight + 1 | Hugging Face formula |
| A8b | gated RMSNorm | RL-Kernel CUDA gated norm | FLA `rmsnorm_fn` (vLLM's) | FLA `rms_norm_gated` |
| A9 | vocab-parallel logprob | 64-tile vocab-parallel logprob | FP32 `log_softmax` + gather (vLLM sampler) | VIME `calculate_log_probs_and_entropy` |
| A10 | RoPE | strict rotation | vLLM `rotary_emb` | Transformer Engine fused RoPE |
| A11 | everything above except A4b (A4 includes the convolution) | | | |

## Results

| Row | L2 cells raw-bit equal | First drift (L2 matrix) | GSM8K tokens bitwise | GSM8K mean / p99 / max \|Δ logprob\| | GSM8K KL (k3) | Long rollout b64 | Replay fwd b16 | Training fwd+bwd |
|---|---:|---|---:|---|---:|---:|---:|---:|
| A0 | 16/16 (chain) | – | 100% | 0 / 0 / 0 | 0 | 233 s | 1.19 s | 540 s |
| A1 | 16/16 | none | 100% | 0 / 0 / 0 | 0 | 1.00× | 0.98× | 0.97× |
| A2 | 0/16 | L0 GDN mixer | 63.8% | 0.0088 / 0.171 / 0.95 | 6.3e-4 | 0.89× | 0.94× | 0.98× |
| A3 | 0/16 | L0 GDN mixer | 62.7% | 0.0102 / 0.194 / 1.04 | 8.7e-4 | 0.97× | 0.98× | 0.99× |
| A4 | 0/16 | L0 GDN mixer | 62.6% | 0.0100 / 0.189 / 0.74 | 8.2e-4 | 0.80× | 0.88× | **0.04×** |
| A4b | 0/16 | L0 GDN mixer | 62.6% | 0.0102 / 0.194 / 0.86 | 8.4e-4 | 0.94× | 0.96× | 0.73× |
| A5 | 0/16 | L0 MoE (mlp) | 62.9% | 0.0095 / 0.182 / 1.15 | 7.1e-4 | 0.95× | 0.97× | 0.98× |
| A6 | **16/16** | none | **100%** | 0 / 0 / 0 | 0 | 0.99× | 1.04× | 0.85×\* |
| A7 | 0/16 | L3 full-attention mixer | 62.9% | 0.0096 / 0.189 / 0.86 | 7.6e-4 | **0.50×** | **0.61×** | 0.87×\* |
| A8a | 0/16 | L0 post-attention norm | 91.1% | 0.0023 / 0.083 / 0.62 | 1.3e-4 | 1.00× | 1.05× | 0.87×\* |
| A8b | 0/16 | L0 GDN mixer (gated norm) | 62.6% | 0.0095 / 0.180 / 0.74 | 7.3e-4 | 1.02× | 0.97× | 0.88×\* |
| A9 | 0/16 | logprob only | 81.9% | 2e-8 / 2e-7 / 1e-6 | < 1e-7 | 0.99× | 0.97× | 0.98× |
| A10 | 0/16 | L3 full-attention mixer | 62.6% | 0.0100 / 0.190 / 1.21 | 8.4e-4 | 1.01× | 0.93× | 0.87×\* |
| A11 | 0/16 | L0 GDN mixer | 50.6% | 0.0096 / 0.183 / 1.15 | 7.6e-4 | **0.22×** | **0.42×** | **0.01×** |

- **L2 matrix:** 16 cells (prompts 8 / 64 / 256 / 1024 × batch 1 / 4 × full / chunked prefill), 16 teacher-forced tokens each. A row is raw-bit equal when tokens, full logits, logprobs and every layer's state match between the two independent processes. "First drift" is the earliest layer and sub-node that differs on any cell.
- **GSM8K:** 64 questions. A0 sampled one response each (temperature 1, 20,604 response tokens), and every row scores those same frozen tokens on both sides.
- **Times:** each timing job runs its own A0 on the same node, and every ratio is against that A0. Long rollout is prompt 512, batch 64, 512 new tokens. Replay is one forward of the replay actor at batch 16, prompt 512 + response 512 (a separate job, with its own A0). Training is one forward + backward at batch 4, prompt 512 + response 512.
- **\* One timing job's A0 was slow.** Training is a single step per row, and that job's A0 step took 605 s, against 540 s and 536 s for the A0 of the other two timing jobs. Its rows (A6, A7, A8a, A8b, A10) are 0.96–0.99× of those two. Training differences under about 5% are within noise. Replay is one measurement per shape of about 1 s, so replay differences under about 6% are within noise too (A0 vs A1, which run the same kernels, differ by 2%).

### What the rows show

1. **Every strict component except the MoE expert GEMM is needed for bitwise equality.** Each of A2–A5 and A7–A10 alone breaks raw-bit equality in all 16 L2 cells. A9 is the mildest: the stock logprob differs only by FP32 rounding (at most 1e-6 on GSM8K).
2. **A6 leaves every bit unchanged.** On B200, vLLM's tuned fused_moe tiles and `torch._grouped_mm` both give exactly the strict fixed-tile kernel's outputs. A one-GPU probe at 8 to 4096 tokens found 0 differing elements, with vLLM choosing BLOCK_K 64 against the strict 32, and other M/N tiles. None of these kernels splits K, so each adds the K chunks in the same ascending order. The L2 matrix compares forward outputs only; the backward is not compared bit for bit.
3. **A1 leaves every bit unchanged.** Once every op runs a strict provider, vLLM's batch-invariant overrides are not needed for the match.
4. **The amount of drift barely depends on which component causes it.** Any one drifting component gives about the same GSM8K drift as replacing all of them: mean 0.009–0.010, p99 0.17–0.19, KL 6–9e-4, about 63% of tokens bitwise. A11 gives 0.0096 / 0.183 / 7.6e-4. Once one layer differs, the difference grows to the same level through the 48 layers. The per-layer chart shows the same rise for every drifting row. A8a is smaller (91% of tokens bitwise), because the two stock norms mostly produce the strict norm's bits.
5. **The cost is concentrated in two components:**
   - **Training, GDN core.** A4 takes forward+backward from 540 s to 21.7 s (25×). The convolution alone (A4b) takes it to 393 s. Every other row is within noise. All components stock (A11): 4.5 s.
   - **Rollout, attention core.** A7 halves the long rollout (230 s → 115 s in its job). The GDN core (A4) saves 20%, dense GEMM (A2) 11%. All components stock (A11): 50 s, 4.6× faster. At batch 1, dense GEMM, GDN core and routing each save 20–30%.
   - **Replay forward, attention core.** A7 takes the replay forward to 0.61× of A0, the GDN core (A4) to 0.88×; every other row is within noise. All components stock (A11): 0.42×. The replay forward is about 1.2 s at batch 16, small next to the 540 s training step, whose cost is almost all in the GDN backward.

So matching bit for bit needs every strict component except the MoE expert GEMM. Each of those components also produces about the full drift on its own, so none of them can be dropped for most of the match. The time goes into the GDN core in training and the attention core in rollout, so those are the components to make faster.

### Notes per row

- **A4:** vLLM chose its FlashInfer GDN prefill kernel and its Triton GDN decode path. For decode, vLLM's log says its fused CUDA kernel does not apply to this configuration. vLLM's core reads and writes the layer cache itself, and it treats a one-token first chunk as a decode that keeps the slot's previous state. The strict exact-prefill scheduler makes such chunks in every chunked L2 cell, so A4/A4b now zero those slots in the cache, as the strict path does on its copy (`a45d6390`). Without that reset, the chunked cells were wrong (relative L2 of logits 0.7–0.9 against A0). The GSM8K and timing runs use vLLM's own scheduler, and their A4 drift matches the other rows (max 0.74).
- **A4b:** the rollout side is bitwise equal to A0. vLLM's convolution reproduces the strict one exactly, so all of A4b's drift comes from FLA's convolution on the replay side.
- **A3:** the replay side is bitwise invariant to batch size and chunking in only 8 of 16 cells. NCCL's all-reduce algorithm depends on the message size.
- **A5:** the first GSM8K replay was lost to a preemption: the resumed attempt found the previous attempt's rank directory (fixed in `cd61e17a1`). It was rerun at `87df63a9` on the same frozen tokens: 62.9% of tokens bitwise, like the other drifting rows.

## H100 (bitwise subset)

**Setup:**
- **Hardware:** one node, 4 × H100 80 GB, driver 580.178.04, with the same torch, vLLM, FLA and VIME versions as B200.
- **Commit:** `d1aa7ccf`, the code of this report plus `--skip-profile`. Rows run without the 48-layer profile capture; the L2 matrix and the first drift are computed as on B200.
- **Chain:** its own TP4 chain at that commit; `preflight`, `layers` and `l2` passed. That `l2` run is A0.
- **A4b:** the first run reached its 9.5 h cap after A10. A4b ran in a second run on the same node, with the same checkout (`d1aa7ccf`), environment and `l2` run; the runner resumed and ran only A4b's two steps and the GSM8K report.
- **GSM8K:** the 20,604 response tokens that A0 sampled on B200, frozen, scored by every row on both sides.
- **Not measured on H100:**
  - training: the strict TP4 actor's forward + backward does not fit in 80 GB;
  - rollout and replay timing: not in this round.

| Row | L2 cells raw-bit equal (B200 / H100) | First drift, H100 | GSM8K tokens bitwise (B200 / H100) | H100 GSM8K mean / p99 / max \|Δ logprob\| | H100 KL (k3) | GSM8K tokens that differ B200 vs H100 (rollout / replay) |
|---|---:|---|---:|---|---:|---:|
| A0 | 16/16 / 16/16 (chain) | – | 100% / 100% | 0 / 0 / 0 | 0 | 0 / 0 |
| A1 | 16/16 / 16/16 | none | 100% / 100% | 0 / 0 / 0 | 0 | 0 / 0 |
| A2 | 0/16 / 0/16 | **L0 MoE (mlp)** | 63.8% / 62.9% | 0.0095 / 0.189 / 0.81 | 7.2e-4 | 7,728 / 5,416 |
| A3 | 0/16 / 0/16 | L0 GDN mixer | 62.7% / 62.7% | 0.0099 / 0.194 / 1.21 | 7.8e-4 | 7,729 / 7,684 |
| A4 | 0/16 / 0/16 | L0 GDN mixer | 62.6% / 62.4% | 0.0097 / 0.189 / 0.87 | 7.6e-4 | 7,726 / 7,464 |
| A4b | 0/16 / 0/16 | L0 GDN mixer | 62.6% / 62.6% | 0.0102 / 0.194 / 0.86 | 8.4e-4 | 0 / 0 |
| A5 | 0/16 / 0/16 | L0 MoE (mlp) | 62.9% / 62.9% | 0.0095 / 0.182 / 1.15 | 7.1e-4 | 0 / 0 |
| A6 | **16/16 / 16/16** | none | **100% / 100%** | 0 / 0 / 0 | 0 | 0 / 0 |
| A7 | 0/16 / 0/16 | L3 full-attention mixer | 62.9% / 63.1% | 0.0095 / 0.187 / 0.74 | 7.3e-4 | 7,588 / 7,570 |
| A8a | 0/16 / 0/16 | L0 post-attention norm | 91.1% / 91.1% | 0.0023 / 0.083 / 0.62 | 1.3e-4 | 0 / 0 |
| A8b | 0/16 / 0/16 | L0 GDN mixer (gated norm) | 62.6% / 62.7% | 0.0095 / 0.179 / 0.73 | 7.3e-4 | 357 / 0 |
| A9 | 0/16 / 0/16 | logprob only | 81.9% / 81.9% | 2e-8 / 2e-7 / 1e-6 | < 1e-7 | 0 / 0 |
| A10 | 0/16 / 0/16 | L3 full-attention mixer | 62.6% / 62.6% | 0.0100 / 0.190 / 1.21 | 8.4e-4 | 0 / 0 |
| A11 | 0/16 / 0/16 | L0 GDN mixer | 50.6% / 50.4% | 0.0102 / 0.194 / 1.11 | 8.9e-4 | 10,006 / 10,004 |

The last column compares the logprobs of the same row on B200 and H100, one engine side at a time, over the 20,604 GSM8K tokens.

![B200 vs H100](https://github.com/fusheng-ji/RL-Kernel/blob/8c48c017e6214b97d93596549d872c7ad7430ab8/pending/qwen3-next-strict-ablation/ablation-h100-vs-b200.png?raw=1)

### What H100 shows

1. **The B200 results hold on H100:**
   - the same rows stay raw-bit equal (A1, A6: 16/16);
   - every other row drifts in all 16 cells;
   - every drifting row lands at about the same GSM8K drift as on B200 (about 63% of tokens bitwise, p99 0.18–0.19; A8a 91%, A9 82%).
2. **A6 is still raw-bit equal, without vLLM's tuned tile.** On B200, vLLM loads a tuned fused_moe config for this shape (`E=512,N=128,device_name=NVIDIA_B200.json`). On H100 there is none, and vLLM runs its default config. Both choices give exactly the strict kernel's outputs, on the L2 matrix and on all 20,604 GSM8K tokens.
3. **A2 first drifts in a different place.** On H100, the L0 GDN mixer output is still equal between the two engines in every cell, and the earliest difference is in the L0 MoE block (`p0008-b1-chunked`). On B200 it is already in the GDN mixer. All 16 cells still drift.
4. **The strict path gives the same bits on both GPUs.** A0's rollout and replay logprobs are identical on B200 and H100 for every GSM8K token.
   - A1, A4b, A5, A6, A8a, A9 and A10 are identical across the two GPUs as well, so their stock providers compute the same bits on both GPUs for these tokens. For A4b these are vLLM's and FLA's causal convolutions.
   - The rows that bring in cuBLAS GEMMs, NCCL all-reduce, the stock GDN recurrence or the stock attention (A2, A3, A4, A7, A11) change 26–49% of the tokens between the two GPUs. A4 and A4b differ only in the recurrence, so the A4 differences come from the stock GDN recurrence kernels.
   - A8b changes 357 rollout tokens (vLLM's gated norm) and no replay tokens.

## Not measured

- **Training on H100:** the strict TP4 actor needs about 120 GB per GPU.
- **H100 timing and the H100 48-layer profile:** this round measured drift only.

# Selected-token logp contract (Kimi-K3.1)

This contract covers [RFC #924][rfc] work item 26 (`lm_head_selected_logp`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`: the selected-token
log-probability over the untied LM head `language_model.lm_head.weight [163840, 7168]` (BF16),
forward and backward, at TP 1 and under vocab-parallel TP, plus the provenance needed to tell an
independent trainer recompute from a reused rollout logp. It does not cover ROCm, real
multi-GPU TP cells (WS2 item 31; the TP numerics are validated here by running every rank's
shard on one GPU), sampling (top-k/top-p support logprobs), or the LM-head LoRA (item 25).
Evidence is produced by `benchmarks/benchmark_kimi_k31_selected_logp.py` into
`docs/assets/validation/kimi-k31-selected-logp/`.

References read for the native behaviour:

- Rollout: sgl-project/sglang @ `9e29fd260f8b`, `srt/layers/logits_processor.py`
  (`_compute_lm_head`, `_copy_logits_to_buffer`) and `srt/layers/sampler.py`.
- Trainer: radixark/miles @ `e48b55133a96` (PR #4667, the primary CUDA revision of item 02),
  `scripts/kimi_k31_w4a16_lora_common.py`, `miles/backends/sglang_utils/arguments.py`,
  `miles/backends/megatron_utils/model.py` and
  `miles/backends/training_utils/loss/hub/score_centering/selected_log_probs.py`.
- Config: `config.json` of the pinned revision (`vocab_size = 163840`, `hidden_size = 7168`,
  `tie_word_embeddings = false`, no `logit_scale` / softcapping, `ignore_index = -100`,
  `pad_token_id = 163839`).

## Why a contract is needed

1. **The native recipe does not recompute the logp it compares.** Miles' K3.1 W4A16 LoRA recipe
   passes `--use-rollout-logprobs`: the SGLang logprobs replace the trainer's forward-only pass.
   A train/rollout "consistency" number from that run compares the rollout with itself.
2. **Native trainer and rollout use different logits precision.** The recipe's
   `--loss-type score_centering` forces `--sglang-enable-fp32-lm-head`, so SGLang computes the
   logits as `torch.mm(h, W.T, out_dtype=float32)`. The Megatron trainer runs the same loss with
   `fp32_output=False`: BF16 logits, then `z_t - max - log(sum exp(z - max))` in FP32. On the K3.1
   head every token differs (max 1.4e-2 against the rollout; the BF16 logits put the trainer
   215x further from FP64 than the FP32 head), and the trainer's logp also depends on the batch
   (3.1 % of tokens change between decode and prefill, 2-3 % between TP degrees). SGLang's FP32
   head itself was batch- and TP-invariant on these shapes on H200 (a cuBLAS measurement, not a
   guarantee).
3. **The repo's "strict" logp paths disagree with each other.** The item 27/28 chains (#983,
   #998) use the fused SM90 kernel (`sm90_deterministic_linear_logp`, FP32 logits). The item 51
   ablation (#959) uses `SM90LMHeadOp.forward_fp32` + `BatchInvariantLogpSM90Op`; every token
   differs from the fused kernel. The strict TP entry (`sm90_deterministic_linear_logp_tp`) uses
   det-GEMM BF16 logits and re-rounds them to BF16 after the temperature division: at TP 2 every
   token differs from TP 1 (max 2.9e-2, 450x the fused kernel's error vs FP64), and TP 4 / TP 8
   differ from TP 2 on 30 % / 26 % of tokens. The fused kernel's own TP entry (`fused_linear_logp_sm90_global_target` + a
   per-rank lse merge) differs from TP 1 on 15-28 % of tokens.
4. **The shared strict backward depends on global state and over-allocates.**
   `_StrictLinearLogpAutograd.backward` recomputes the logits with FP32 cuBLAS GEMMs, so a
   process-wide TF32 switch (common in Megatron trainers) changed 56,661 gradient elements; it
   computed the `[163840, 7168]` FP32 weight gradient even for a frozen head (11.2 GB extra at
   129 tokens); and a token's gradient depends on the batch it is in.

## Contract

`rl_engine/contracts/operators/selected_logp.py`, profile `k31-selected-logp-v1`:

| item | value |
|---|---|
| `kimi_k31_selected_logp_contract(config)` | built from `config.json`; fails closed on tied embeddings, a `logit_scale` other than 1, any softcapping, non-BF16 dtype, a vocabulary that is not 64 splits of whole 64-column tiles, a hidden size that is not a multiple of 32, an `ignore_index` inside the vocabulary |
| logits | `hidden @ W.T`, BF16 operands, FP32 accumulator, never rounded to BF16 |
| temperature | `z * fp32(1/T)` per row before the statistics (the stored logits stay unscaled) |
| reduction | 64-column tiles; 64 fixed splits of `V / 64 = 2560` columns (40 tiles); online softmax within a split, splits folded in ascending order; `lse = M + log(S)`; `logp = min(z_t - lse, 0)` |
| vocab-parallel TP | TP in {1, 2, 4, 8, 16, 32, 64} (shard = whole splits). Each rank computes its splits' `(max, sum, target logit)` partials; all-gather (transport only); the same fold. **Bytes do not depend on the TP degree.** |
| inactive tokens | `target == ignore_index`: logp 0, zero gradient; any other id outside `[0, 163840)` raises (`pad_token_id = 163839` is an ordinary vocabulary id) |
| backward | `dz = bf16(g * (onehot - p) [* 1/T])`, `p = exp(z' - lse)` from logits recomputed by the forward kernel; `dL/dh = bf16(dz @ W)` in 256-row chunks zero-padded to 256 rows (one GEMM shape, so a token's gradient does not depend on its batch); FP32 partials summed in rank order under TP; `dL/dW` only when the head requires grad; the LSE output carries no gradient |
| hardware | SM90 only (the fused kernel uses TMA); other devices fail closed |

Provenance: `selected_logp_record(...)` hashes the token ids and the logp bytes and records role
(train / rollout), source (`independent_recompute` / `rollout_reused`), profile, policy version
and TP degree. `check_strict_comparison(train, rollout)` refuses a reused rollout logp, a
different profile, policy version or token sequence. `miles_train_logp_source(args)` maps Miles'
`use_rollout_logprobs` to the source.

## Implementation

- `csrc/cuda/logprob/fused_linear_logp_sm90.cu`: the forward is split into
  `fused_linear_logp_sm90_split_partials` (a shard's per-split partials, optionally the FP32
  logits) and `fused_linear_logp_sm90_combine` (the ascending split fold). The existing
  `fused_linear_logp_sm90` / `_global_target` entries call the same two steps with the same
  arguments, so their bytes are unchanged; the whole entry runs under a device guard on
  hidden's device (tensor-map encoding included) and launches on PyTorch's current stream
  instead of the legacy default stream. The fold's FMA contractions are explicit intrinsics.
- `rl_engine/ops/logprob/k31_selected_logp.py`: `k31_selected_logp(hidden, weight_shard,
  target_ids, contract=..., temperature=..., tp_group=...)`. At TP 1 it is byte-identical to
  `sm90_deterministic_linear_logp`, so the item 27/28 chains already run this forward; their
  backward should move to this op.
- `rl_engine/reference/logprob/k31_selected_logp.py`: golden of everything after the GEMM,
  byte-equal to the kernel on CUDA.
- Shared fix in `rl_engine/backends/cuda/logprob/linear_logp.py`
  (`_StrictLinearLogpAutograd.backward`): FP32 GEMMs run with IEEE FP32 regardless of the TF32
  setting, and the weight / bias gradients are computed only when requested. Bytes are unchanged
  when TF32 is off.

The existing strict TP entries are left as they are (other integrations use them); the K3.1
contract does not accept them (`check_strict_comparison` requires `k31-selected-logp-v1`).

## Evidence

- `tests/contracts/operators/test_selected_logp_contract.py` (CPU): contract fields from the
  pinned config, fail-closed cases, provenance checks, golden TP invariance and accuracy, golden
  backward vs FP64 autograd.
- `tests/ops/logprob/test_k31_selected_logp.py` (SM90): TP 1 == the existing strict entry; kernel
  partials and fold == golden (with and without temperature); TP 2/4/8/16/64 == TP 1 byte for
  byte; the existing TP merge is not; decode == prefill (forward and input gradient); backward
  deterministic and independent of the TF32 / reduced-precision switches; accuracy vs FP64;
  `ignore_index`; weight gradient on request; the shared backward fixes; a two-GPU NCCL test
  (skipped on one GPU).

### Results on NVIDIA H200 (sm_90, CUDA 13.0, torch 2.14 cu130)

Real head shape, synthetic values; the GPU was shared with a running inference service, so
only short correctness runs were made (no timings).

`tests/contracts/operators/test_selected_logp_contract.py` +
`tests/ops/logprob/test_k31_selected_logp.py`: **61 passed, 1 skipped** (the two-GPU NCCL test).

Benchmark (`consistency.json`, `summary.md`, 512 tokens, decode = 32 tokens one at a time;
cells: tokens that differ / max |diff|):

| arm | max err vs FP64 | decode vs prefill | TP 2 / 4 / 8 vs its own base |
|---|---|---|---|
| native rollout (SGLang FP32 head) | 6.5e-5 | 0 | 0 / 0 / 0 |
| native trainer (Megatron, BF16 logits) | 1.4e-2 | 3.1 % / 9.5e-7 | 1.8 % / 1.6 % / 2.5 % |
| existing strict TP entry (base TP 2) | 2.9e-2 | 0 | - / 30 % / 26 % |
| **k31-selected-logp-v1** | **6.5e-5** | **0** | **0 / 0 / 0** |

| train vs rollout | tokens that differ |
|---|---|
| native: Megatron TP 1 vs SGLang TP 1, Megatron TP 4 vs SGLang TP 8 | 100 % / 100 % (max 1.4e-2) |
| existing strict TP entry: TP 4 vs TP 8; TP 2 vs the fused TP 1 | 17.6 %; 100 % (max 2.9e-2) |
| **k31: TP 4 vs TP 8, TP 1 vs TP 8** | **0 / 0** |

Input gradient (dL/dhidden): k31 decode == prefill on every row, Megatron autograd differs on
every row; both 2.9e-3 relative max error vs FP64.

![consistency](../assets/validation/kimi-k31-selected-logp/selected-logp-consistency.png)

Earlier probe (`probe.json`, 256 tokens): split partials + fold byte-identical to the existing
fused entry; golden == kernel on all 4096 split sums and 64 fold outputs (T = 1 and 0.7);
fused `_global_target` shards + rank merge differ from TP 1 on 15-28 % of tokens; item 51's
strict profile differs from the fused kernel on 64 / 64 tokens; before the fix the shared strict
backward allocated 11.2 GB extra at 129 tokens and the TF32 switch changed 56,661 gradient
elements.

The two FMA contractions of the fold (`S = fma(S, e_old, s * e_new)` per tile,
`S = fma(s_j, e_j, S)` per split) are written with `__fmaf_rn` / `__fmul_rn`. They are what
nvcc (CUDA 13.0) had emitted for the original plain-C expressions, measured against the golden;
the outputs of the rebuilt kernel are byte-identical to the saved outputs of the previous build.

## Open items

- Real multi-GPU TP cells (WS2 item 31) and the Megatron / SGLang bindings (items 39/40) that
  route both sides through `k31_selected_logp`, record provenance and drop
  `--use-rollout-logprobs` for strict runs.
- No performance numbers: the kernel is SM90-only and the only SM90 host available is a shared
  production node. `--perf` in the benchmark records them on a dedicated GPU. The item 51
  measurements on H20 (#959) show the fused kernel at 13.9 ms for one token against 0.75 ms
  for cuBLAS, so the decode latency of the strict head is the main follow-up.
- The existing strict TP entries keep their BF16-logits arithmetic for the integrations that use
  them; whether to move them to the split-partials path is a maintainer decision.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924

# Embedding and RMSNorm contract (Kimi-K3.1)

This contract covers [RFC #924][rfc] work item 08 (`embedding_norm_contract`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. It qualifies the
existing single-GPU CUDA embedding and RMSNorm kernels for K3.1 shapes. It does not cover ROCm,
TP/SP sharding of the norm or the vocabulary, the AttnRes norms (item 24), the KDA gated
`o_norm` (items 11-13), the DSA indexer LayerNorm (item 15), or a Miles/SGLang adapter
(items 39-40). Evidence is produced by `benchmarks/benchmark_kimi_k31_embedding_norm.py` into
`docs/assets/validation/kimi-k31-embedding-norm/`.

References read for the native behaviour:

- Trainer: NVIDIA-NeMo/Automodel @ `6797b5e9579a`, `components/models/kimi_k3/{model,situ}.py`
  (`KimiRMSNorm`, `_rms_norm_core`, `nn.Embedding(..., padding_idx)`).
- Rollout: sgl-project/sglang @ `9e29fd260f8b`, `srt/models/kimi_k3.py` and
  `srt/layers/layernorm.py` (`RMSNorm`, `VocabParallelEmbedding`).
- Checkpoint shapes and dtypes: `model.safetensors.index.json` and shard headers of the pinned
  revision.

## Why a contract is needed

Three things differ between the native trainer and the native rollout, or between the
checkpoint config and the reference model, at this layer:

1. **Cast order.** NeMo / HF `KimiRMSNorm` computes `w * bf16(x * rstd)`: the normalised row is
   rounded to BF16 *before* the weight multiply, which rounds again. SGLang's `RMSNorm` on the
   K3 model is built with the default `cast_x_before_out_mul=False`, i.e. a single FP32 epilogue
   `bf16(x * rstd * w)`. On random BF16 rows with outlier channels (all four K3.1 norm widths) the
   two orders disagree on **~25.8 % of elements** (max 1 ulp, CPU golden, see the tests).
   The FP32-epilogue result is the correctly rounded value of the FP64 reference on every element
   tested; the round-then-weight result is not on ~25.8 % of them.
2. **Epsilon per site.** `rms_norm_eps` is `1e-5` in the pinned config, but the MLA
   `q_a_layernorm` / `kv_a_layernorm` are constructed without an eps in the reference model and
   therefore use the `KimiRMSNorm` default `1e-6`. The config class default is also `1e-6`, so a
   loader that falls back to the class default silently changes every other norm. The contract
   reads eps from the pinned config, refuses a config without it, and pins the MLA eps.
3. **Embedding padding row.** The reference uses `nn.Embedding(vocab, hidden, padding_idx=163839)`,
   so the pad row never receives gradient. The existing RL-Kernel embedding backward accumulated
   into every id, and silently dropped out-of-range ids.

## Contract

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.embedding_norm.RMSNormContract` | `hidden`, `eps`, `cast_order` in {`fp32_epilogue` (default), `round_then_weight`}, BF16 act/weight; `validate()` |
| `EmbeddingContract` | `vocab_size`, `hidden`, `padding_idx`, `scale == 1.0`, BF16 table; `validate()` with id range check |
| `kimi_k31_embedding_norm_contract(config, cast_order=...)` | Builds the embedding and every in-scope norm site from the pinned `config.json` |
| `rl_engine.ops.norm.contract_rmsnorm.contract_rms_norm` | `impl="cuda"` (existing kernels) or `"golden"` (PyTorch); forward + backward |
| `rl_engine.ops.embedding.contract_embedding.contract_embedding` | `impl="torch"` (`F.embedding`) or `"sm90"` (existing Hopper kernel); deterministic dW |

Norm sites (instance counts match the checkpoint index):

| site | width | eps | instances |
| --- | --- | --- | --- |
| `input_layernorm` | 7168 | 1e-5 | 93 |
| `post_attention_layernorm` | 7168 | 1e-5 | 93 |
| `final_norm` (`model.norm`) | 7168 | 1e-5 | 1 |
| `q_a_layernorm` (MLA/DSA layers) | 1536 | 1e-6 | 24 |
| `kv_a_layernorm` (MLA/DSA layers) | 512 | 1e-6 | 24 |
| `routed_expert_norm` (latent MoE) | 3584 | 1e-5 | 92 |

Excluded sites fail closed (`contract.norm(site)` raises `KeyError`): `kda_o_norm` (FP32 `[128]`
weight, gated), `attn_res_norm` (`self_attention_res_norm`, `mlp_res_norm`,
`output_attn_res_norm`), `dsa_indexer_k_norm` (biased LayerNorm).

**RMSNorm rule.** Per row, `rstd = rsqrt(sum_f32(x^2) / H + eps)`; one row is reduced by one
thread block with a fixed tree whose width depends only on `H`, so the bytes of a row never
depend on the other rows, the batch size, the packed offset or padding. Then

- `fp32_epilogue`: `y = bf16(x * rstd * w)`;
- `round_then_weight`: `y = w * bf16(x * rstd)` (one BF16 product, correctly rounded).

`round_then_weight` requires `weight_dtype == act_dtype`; an FP32 weight would type-promote the
output, which is a different contract. Trainer and rollout must use the same order; the two
orders are separate profiles and are never claimed to match each other.

Backward. `dx` is row-local (`_C.rmsnorm_backward_dx`, FP32 math). `dw` is an FP32 left fold
over rows in flattened token order (`reduce_rows_fp32`), cast once. Padding rows carry zero
upstream gradient and leave the fold unchanged, so packed and padded layouts give identical
`dw` bytes. For `round_then_weight`, `dw = sum_f32(dy * bf16(x * rstd))`: the products are
exact in FP32 and are summed in FP32. Native autograd of the reference formula `w * n` (both
BF16) instead rounds every product to BF16 before summing, which on the K3.1 hidden width loses
up to several BF16 ulps where rows cancel; the contract does not reproduce that. The upstream
gradient of the normalised row is `bf16(dy * w)`. For LoRA RL the norm weights are frozen, so
`dw` is not on the Phase A path.

**Embedding rule.** Forward is `weight[ids]` in the table dtype, no multiplier (K3.1 has none;
the builder rejects multiplier keys and tied embeddings). Ids outside `[0, vocab)` raise
`ValueError` (`check_ids=False` skips the device sync when the caller guarantees the range).
Backward drops `padding_idx` positions, then accumulates each row in FP32 as a left fold over
its occurrences in flattened token order (`_deterministic_embedding_grad_weight`) and casts once.

## Reuse statement

No new kernel was written. `fp32_epilogue` on CUDA is byte-identical to the existing
`rmsnorm_cuda` (tested). `round_then_weight` reuses the same kernel with an FP32 all-ones weight:
`x * rstd * 1.0f == x * rstd` exactly, so the kernel returns `bf16(x * rstd)`, and one BF16
elementwise multiply applies the weight. Both orders therefore share one statistic and one
reduction tree. The embedding forward reuses `F.embedding` / `_C.embedding_sm90_forward` (a copy;
byte-equal, tested at the K3.1 shape on Hopper) and the existing sorted-segment FP32 reducer.

For LoRA RL (Phase A) the embedding table and the norm weights are frozen; what matters is the
forward bytes and `dx`. `dw` is qualified for completeness. Note that the deterministic embedding
`dw` materialises an FP32 `[163840, 7168]` table (~4.7 GB).

## Evidence

CPU (golden path, this repository's tests):

- `tests/contracts/operators/test_embedding_norm_contract.py`: sites, widths, eps and counts from
  the pinned config; fail-closed cases.
- `tests/ops/norm/test_contract_rmsnorm.py`: golden `round_then_weight` vs the NeMo formula
  (<= 1 ulp, < 0.01 % of elements, reduction-order only); cast orders differ by exactly 1 ulp on
  many elements; accuracy vs FP64; row/batch invariance; backward vs FP64 autograd.
- `tests/ops/embedding/test_contract_embedding.py`: exact gather, id range, pad row gets zero
  gradient, dW vs FP64 and vs `F.embedding(padding_idx=...)`, packed vs padded dW byte-equality.

CUDA (same files, skipped without a GPU and the compiled extension): per-width CUDA vs golden
(<= 1 ulp) and vs FP64; fp32_epilogue byte-equal to `rmsnorm_cuda`; decode vs prefill vs packed vs
padded byte-equality of `y` and `dx`; `dw` run-to-run and padding invariance; SM90 gather equal to
`F.embedding` at `[163840, 7168]`.

### Results on RTX PRO 5000 72GB Blackwell (sm_120, CUDA 12.8)

Tests: 67 passed, 1 skipped (`test_sm90_kernel_is_byte_equal_to_gather_at_k31_shape`, Hopper
only). The existing `tests/ops/norm/test_rms_norm.py::test_registry_dispatches_rms_norm` fails on
the base branch independently of this item: the CUDA priority map registers only the PyTorch
native `rms_norm` backend.

Benchmark (`benchmarks/benchmark_kimi_k31_embedding_norm.py`, 4096 rows per site, same BF16
inputs for every arm; full tables in
`docs/assets/validation/kimi-k31-embedding-norm/summary.md`):

| site | native trainer vs rollout | strict trainer vs rollout (either order) | native trainer decode vs prefill | strict decode vs prefill |
| --- | --- | --- | --- | --- |
| hidden 7168 | 25.80 % elements, 100 % rows, 1 ulp | 0 | 0.2 % rows, up to 2 ulp | 0 |
| q_a 1536 | 25.73 %, 100 %, 1 ulp | 0 | 0 % rows (max 1 ulp) | 0 |
| kv_a 512 | 25.90 %, 100 %, 1 ulp | 0 | 0 % rows (max 1 ulp) | 0 |
| routed_expert 3584 | 25.80 %, 100 %, 1 ulp | 0 | 0 % rows (max 1 ulp) | 0 |

- Every row differs between the native trainer (NeMo order) and the native rollout (SGLang order),
  even though each element is off by at most one ulp.
- The native trainer formula is itself not batch-invariant on the GPU: `torch.mean` picks a
  shape-dependent reduction, so the same token changes by up to 2 ulp between decode and prefill
  at the hidden width. The strict path is byte-identical across layouts.
- The rollout arm here emulates SGLang's FP32-epilogue order in PyTorch (`sgl_kernel` was not
  installed); a run with the real kernel is still to be done.
- Forward latency: strict is ~2x faster than the native PyTorch formula at decode sizes and up to
  ~7x at 16K tokens (hidden width), since it is one kernel instead of several elementwise ops.
  With a trainable weight, the deterministic FP32 dW row fold makes forward+backward slower than
  native for narrow widths at 16K tokens (512: 2.6 ms vs 0.6 ms); with a frozen weight (LoRA)
  that fold is not run (`fwd_dx` column).

## Open items

- Confirm the eps the SGLang K3 MLA path uses for `q_a_layernorm` / `kv_a_layernorm`; it must be
  `1e-6` to match the trainer (adapter item 40).
- Miles' Megatron K3.1 trainer norm implementation is not pinned yet (item 39); its cast order
  decides whether the native trainer arm is NeMo-like or epilogue-like.
- ROCm qualification is a separate gate.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924

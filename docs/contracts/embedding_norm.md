# Embedding and RMSNorm contract (Kimi-K3.1)

This contract covers [RFC #924][rfc] work item 08 (`embedding_norm_contract`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. It qualifies the
existing single-GPU CUDA embedding and RMSNorm paths for K3.1 shapes, and adds one CUDA source,
`csrc/cuda/norm/k31_rmsnorm.cu`: a faster batch-invariant RMSNorm (profile `k31-rmsnorm-v1`) with
a bit-exact PyTorch golden, and a memory-bounded embedding weight-gradient fold. It does not cover ROCm,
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
4. **Embedding dW memory.** The existing deterministic reducer pads to
   `[unique ids, max occurrences, hidden]` in FP32. With real token frequencies (Zipf) that is
   29.5 GB at 4096 tokens and 304 GB at 16384 tokens on the K3.1 table.

## Contract

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.embedding_norm.RMSNormContract` | `hidden`, `eps`, `cast_order` in {`fp32_epilogue` (default), `round_then_weight`}, BF16 act/weight; `validate()` |
| `EmbeddingContract` | `vocab_size`, `hidden`, `padding_idx`, `scale == 1.0`, BF16 table; `validate()` with id range check |
| `kimi_k31_embedding_norm_contract(config, cast_order=...)` | Builds the embedding and every in-scope norm site from the pinned `config.json` |
| `rl_engine.ops.norm.contract_rmsnorm.contract_rms_norm` | `impl="k31"` (default, `k31-rmsnorm-v1`), `"k31_golden"` (its bit-exact PyTorch replay), `"cuda"` (existing `rmsnorm-row-tree-v1` kernel, the item 27/28 chain stand-in) or `"golden"`; forward + backward |
| `rl_engine.reference.norm.k31_rmsnorm` | The bit-exact golden: `tree_sum`, `rstd`, `forward`, `backward_dx`, `weight_grad_rows` |
| `rl_engine.ops.embedding.contract_embedding.contract_embedding` | `impl="torch"` (`F.embedding`) or `"sm90"` (existing Hopper kernel); `dw_impl="auto"`/`"fold"`/`"reference"` |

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

**RMSNorm rule.** Per row, `rstd = 1 / sqrt(sum_f32(x^2) / H + eps)`, reduced in a fixed tree
whose shape depends only on `H`, so the bytes of a row never depend on the other rows, the batch
size, the packed offset or padding. Then

- `fp32_epilogue`: `y = bf16(x * rstd * w)`;
- `round_then_weight`: `y = bf16(bf16(x * rstd) * w)` (the NeMo order).

Each implementation is its own numeric profile (its tree and its `rstd` rounding are part of the
bytes); trainer and rollout must use the same profile and the same order (ablations A1, A4).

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
its occurrences in flattened token order (starting from the first value) and casts once.

## Implementation and reuse

**`k31-rmsnorm-v1`** (`csrc/cuda/norm/k31_rmsnorm.cu`). A row of `H` BF16 values is owned by
`TPR(H)` threads (32/64/128/256 for `H/8` up to 128/256/1024/2048 vectors); several rows share a
256-thread block. Each thread loads its 16-byte vectors `t, t + TPR, ...` once and keeps them in
registers, so the forward reads `x` once and writes `y` once. The statistic is a per-thread left
fold of `x * x`, a warp XOR butterfly (16, 8, 4, 2, 1) and a left fold of the row's warp sums;
`rstd = __fdiv_rn(1, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, H), eps)))`. Every step is an explicit
round-to-nearest intrinsic (no `rsqrtf`, no FMA contraction), which is what makes the golden
exact. Both cast orders are one template parameter, so `round_then_weight` costs the same as
`fp32_epilogue`. The `dx` kernel uses the same mapping: `g = dy * w` (rounded to BF16 for
`round_then_weight`), `xh = x * rstd`, `c = sum(g * xh) / H`, `dx = bf16((g - xh * c) * rstd)`.
`dW` stays the FP32 left fold over rows (`reduce_rows_fp32`). Inputs must be contiguous,
16-byte aligned BF16 with `H % 8 == 0` and `H <= 16384`; anything else raises. Calls without
autograd (rollout, `torch.no_grad`) launch the kernel directly.

**Golden** (`rl_engine/reference/norm/k31_rmsnorm.py`). Replays the same operations in the same
order: FP32 adds and products in PyTorch are correctly rounded on every backend. `torch.sqrt` on
FP32 is not (the x86 CPU kernel is one ulp off on some inputs, found on this hardware), so the
per-row scalars are computed in FP64 and rounded once, which equals the correctly rounded FP32
result for `/`, `+` and `sqrt`. The CUDA kernel is byte-equal to the golden on GPU and on CPU for
`y`, `dx` and `dW`.

**Kept as is.** The existing `_C.rmsnorm_forward` / `_C.rmsnorm_backward_dx` (`impl="cuda"`,
`rmsnorm-row-tree-v1`) is what the item 27/28 chains use today; with `fp32_epilogue` it is
byte-identical to `rmsnorm_cuda` (tested), so those chains can bind this contract without a byte
change and switch to `k31-rmsnorm-v1` as a separate, explicit profile change (A4: they differ by
one ulp on 0.3-3.5 % of rows). The embedding forward reuses `F.embedding` /
`_C.embedding_sm90_forward` (a copy).

**Embedding dW fold** (`_C.k31_embedding_dw_fold`). Positions are stably sorted by id; one thread
per (id, column) left-folds that id's rows in token order in FP32 and writes one BF16 row into a
zeroed BF16 table. Same order and bytes as the existing reducer (tested), O(tokens x hidden)
memory, no FP32 `[vocab, hidden]` table.

For LoRA RL (Phase A) the embedding table and the norm weights are frozen, so the hot path is the
forward and `dx`; `dW` is qualified for completeness.

## Evidence

Tests (`tests/contracts/operators/test_embedding_norm_contract.py`,
`tests/ops/norm/test_contract_rmsnorm.py`, `tests/ops/embedding/test_contract_embedding.py`):

- Contract: sites, widths, eps and instance counts from the pinned config; fail-closed cases.
- `k31-rmsnorm-v1`: CUDA vs golden byte-equality of `y`, `dx`, `dW` for every K3.1 width, both
  orders and 1/7/8/257/4096 rows, against the GPU and the CPU golden; widths 8 to 16384 covering
  every thread bucket and ragged vector counts; no-grad fast path equal to the autograd path;
  fail-closed dtype, width and alignment.
- Both CUDA profiles: decode vs prefill vs packed vs padded byte-equality of `y` and `dx`; `dW`
  run-to-run and padding invariance; accuracy vs FP64 (<= 1 ulp `fp32_epilogue`, <= 2 ulp
  `round_then_weight`).
- Embedding: exact gather, id range, pad row gets no gradient, dW vs FP64 and
  `F.embedding(padding_idx=...)`, packed vs padded dW, fold kernel byte-equal to the reference
  (including ids repeated 600 times and the `[163840, 7168]` table), SM90 gather equal to
  `F.embedding` at the K3.1 shape (Hopper only).

### Results on NVIDIA H200 (sm_90, CUDA 13.0, torch cu130)

Built with `KERNEL_ALIGN_FORCE_SM90=1`. Tests: 154 passed, 0 skipped, including the SM90 gather
byte-equal to `F.embedding` at `[163840, 7168]` and `k31-rmsnorm-v1` byte-equal to its golden. The
GPU was shared with a running inference service, so no performance numbers were taken on it.

### Results on RTX PRO 5000 72GB Blackwell (sm_120, CUDA 12.8, torch cu128)

Tests: 153 passed, 1 skipped (the Hopper-only SM90 gather). The pre-existing
`tests/ops/norm/test_rms_norm.py::test_registry_dispatches_rms_norm` fails on the base branch
independently of this item (the CUDA priority map registers only the PyTorch `rms_norm`).

Benchmark: `benchmarks/benchmark_kimi_k31_embedding_norm.py`, 4096 rows per site, the same BF16
inputs for every arm. Full tables in `docs/assets/validation/kimi-k31-embedding-norm/summary.md`.

| site | native trainer vs native rollout | strict trainer vs rollout (row-tree, k31 either order) | native trainer decode vs prefill | native rollout decode vs prefill | strict decode vs prefill |
| --- | --- | --- | --- | --- | --- |
| hidden 7168 | 25.80 % elements, 100 % rows, 1 ulp | 0 | 0.17 % rows, 2 ulp | 2.32 % rows, 1 ulp | 0 |
| q_a 1536 | 25.73 %, 100 %, 1 ulp | 0 | 0.02 % rows, 1 ulp | 0.56 % rows, 1 ulp | 0 |
| kv_a 512 | 25.90 %, 100 %, 1 ulp | 0 | 0.05 % rows, 1 ulp | 0.12 % rows, 1 ulp | 0 |
| routed_expert 3584 | 25.80 %, 100 %, 1 ulp | 0 | 0.02 % rows, 1 ulp | 0.83 % rows, 1 ulp | 0 |

![consistency](../assets/validation/kimi-k31-embedding-norm/embedding-norm-consistency.png)

- Every row differs between the native trainer (NeMo order) and the native rollout (SGLang order).
- Neither native formula is batch-invariant on the GPU: `torch.mean` picks a shape-dependent
  reduction, so the same token changes between decode and prefill. All strict paths are
  byte-identical across layouts.
- Accuracy against the correctly rounded FP64 result: `fp32_epilogue` (both kernels) 0.00 % of
  elements (1 ulp on 0.4-3.4 % of rows, from the FP32 `rstd`); `round_then_weight` and the native
  trainer 25.8 % of elements.
- The rollout arm emulates SGLang's FP32-epilogue order in PyTorch (`sgl_kernel` not installed).
- Backward: the native trainer's `dx` also changes between decode and prefill (1 ulp on 0.2-3.1 %
  of rows, 512 rows checked per site); every strict profile's `dx` is byte-identical.

Accuracy: relative L2 error against FP64 autograd (out / dx / dW), BF16 inputs:

| site | native trainer | row-tree | k31 `fp32_epilogue` | k31 `round_then_weight` |
| --- | --- | --- | --- | --- |
| hidden 7168 | 2.34e-3 / 2.34e-3 / 2.35e-3 | 1.66e-3 / 1.66e-3 / 1.80e-3 | 1.66e-3 / 1.66e-3 / 1.80e-3 | 2.34e-3 / 2.34e-3 / 2.46e-3 |
| q_a 1536 | 2.35e-3 / 2.34e-3 / 2.70e-3 | 1.65e-3 / 1.66e-3 / 1.67e-3 | 1.65e-3 / 1.66e-3 / 1.67e-3 | 2.35e-3 / 2.34e-3 / 2.54e-3 |
| kv_a 512 | 2.35e-3 / 2.35e-3 / 2.44e-3 | 1.66e-3 / 1.66e-3 / 1.52e-3 | 1.66e-3 / 1.66e-3 / 1.52e-3 | 2.35e-3 / 2.35e-3 / 1.95e-3 |
| routed 3584 | 2.33e-3 / 2.34e-3 / 2.04e-3 | 1.65e-3 / 1.66e-3 / 1.64e-3 | 1.65e-3 / 1.66e-3 / 1.64e-3 | 2.33e-3 / 2.34e-3 / 1.73e-3 |

The single-rounding `fp32_epilogue` order is about 29 % more accurate than the NeMo
round-then-weight order on the output and on `dx`, which is why it is the default.

![accuracy](../assets/validation/kimi-k31-embedding-norm/embedding-norm-accuracy.png)

Ablations (strict `k31` `fp32_epilogue` in the trainer, one factor changed in the rollout;
`elements / rows / max ulp`):

| row | factor | hidden 7168 | q_a 1536 | kv_a 512 | routed_expert 3584 |
| --- | --- | --- | --- | --- | --- |
| A1 | rollout uses `round_then_weight` | 25.80 % / 100 % / 1 | 25.73 % / 100 % / 1 | 25.90 % / 100 % / 1 | 25.80 % / 100 % / 1 |
| A2 | rollout uses the `torch.mean` statistic (same order) | 0.00 % / 4.91 % / 1 | 0.00 % / 1.07 % / 1 | 0.00 % / 0.39 % / 1 | 0.00 % / 2.91 % / 1 |
| A3 | MLA norm eps `1e-5` instead of `1e-6` (input RMS 0.03) | n/a | 87.3 % / 100 % / 2 | 87.2 % / 100 % / 2 | n/a |
| A4 | rollout uses the row-tree kernel (profile mismatch) | 0.00 % / 3.49 % / 1 | 0.00 % / 1.17 % / 1 | 0.00 % / 0.32 % / 1 | 0.00 % / 2.25 % / 1 |
| A5 | embedding dW without `padding_idx` | 1 dW row differs (the pad row) | | | |

![ablation](../assets/validation/kimi-k31-embedding-norm/embedding-norm-ablation.png)

Every ablation is detected. A3 depends on the activation scale: whether `1e-6` vs `1e-5` matters
for the real `q_a_proj` / `kv_a_proj` outputs needs checkpoint activations (item 07).

| input RMS | 0.001 | 0.003 | 0.01 | 0.03 | 0.1 | 1 |
| --- | --- | --- | --- | --- | --- | --- |
| elements differing (q_a and kv_a) | 100 % (166 ulp) | 100 % (71 ulp) | 100 % (11 ulp) | 87 % (2 ulp) | 8 % (1 ulp) | 0.08 % (1 ulp) |

![eps](../assets/validation/kimi-k31-embedding-norm/embedding-norm-eps.png)

Performance. GPU time from CUDA events with a cold L2 before every iteration (host overhead
overlaps the flush and is not included). Measured device copy bandwidth: 1106 GB/s.

Forward + dx with a frozen weight (the LoRA RL path), ms:

| site | T | native trainer | row-tree | k31 `fp32_epilogue` | k31 `round_then_weight` |
| --- | --- | --- | --- | --- | --- |
| hidden 7168 | 1 | 0.136 | 0.027 | 0.017 | 0.017 |
| hidden 7168 | 16384 | 12.57 | 1.197 | 1.055 | 1.053 |
| q_a 1536 | 16384 | 2.541 | 0.317 | 0.231 | 0.231 |
| kv_a 512 | 1 | 0.135 | 0.010 | 0.010 | 0.010 |
| kv_a 512 | 16384 | 0.519 | 0.180 | 0.067 | 0.068 |
| routed 3584 | 16384 | 6.258 | 0.622 | 0.530 | 0.529 |

Forward only at 16384 tokens, ms (% of the measured copy bandwidth for reading x and writing y):

| site | row-tree | k31 |
| --- | --- | --- |
| hidden 7168 | 0.526 (81 %) | 0.430 (99 %) |
| q_a 1536 | 0.150 (61 %) | 0.094 (97 %) |
| kv_a 512 | 0.090 (34 %) | 0.037 (82 %) |
| routed 3584 | 0.279 (76 %) | 0.217 (98 %) |

![perf](../assets/validation/kimi-k31-embedding-norm/embedding-norm-perf.png)

Roofline at 16384 tokens (memory roof = measured copy; FLOP / compulsory bytes per element:
forward 4 / 4, forward + dx 11 / 8):

| site | forward: native / row-tree / k31 | forward + dx: native / row-tree / k31 |
| --- | --- | --- |
| hidden 7168 | 11 % / 81 % / 99 % | 7 % / 71 % / 81 % |
| q_a 1536 | 13 % / 61 % / 97 % | 7 % / 57 % / 79 % |
| kv_a 512 | 23 % / 34 % / 82 % | 12 % / 34 % / 91 % |
| routed 3584 | 11 % / 76 % / 98 % | 7 % / 68 % / 80 % |

![roofline](../assets/validation/kimi-k31-embedding-norm/embedding-norm-roofline.png)

- `k31-rmsnorm-v1` is at 82-99 % of the copy roof at 16K tokens and 1.2-2.4x faster than the
  row-tree kernel there; forward + dx is 1.1-2.6x faster than row-tree and 4.6-12x faster than the
  native trainer formula. `round_then_weight` now costs the same as `fp32_epilogue`.
- Regression: for the 512-wide `kv_a_layernorm` at decode sizes (T = 1-16) the k31 forward is
  ~2 us slower than row-tree (0.008 vs 0.006 ms). Per decoder layer this is outweighed by the
  hidden-width norms (0.012 vs 0.018 ms each); forward + dx at T = 1 is equal (0.010 ms).
- With a trainable weight the `dW` row fold is sequential over rows; at 16K tokens it is slower
  than native autograd for the narrow widths (kv_a 2.49 vs 0.56 ms, q_a 6.36 vs 2.66 ms). A
  parallel tree would lose the invariance to inserted padding rows. Not on the Phase A path.
- End to end the norms are small: at 4360 tokens a 13-layer pass takes ~13 s in #998, where the
  norms are a few milliseconds.

Embedding (K3.1 table, Zipf(1.1) token ids), ms:

| T | max occurrences of one id | gather | dW fold | dW reference (buffer) |
| --- | --- | --- | --- | --- |
| 1 | 1 | 0.006 | 2.16 | 10.49 (4.7 GB) |
| 1024 | 135 | 0.041 | 2.18 | 13.85 (6.5 GB) |
| 4096 | 560 | 0.111 | 2.31 | 91.60 (29.5 GB) |
| 16384 | 2201 | 0.376 | 3.41 | does not fit (303.6 GB) |

The fold is byte-equal to the reference wherever the reference fits; its floor is zeroing the
BF16 table (2.35 GB).

![embedding dW](../assets/validation/kimi-k31-embedding-norm/embedding-norm-embedding-dw.png)

Figures and `summary.md` can be regenerated from the JSON without a GPU:
`python benchmarks/benchmark_kimi_k31_embedding_norm.py --plot-only`.

## Open items

- Confirm the eps the SGLang K3 MLA path uses for `q_a_layernorm` / `kv_a_layernorm`; it must be
  `1e-6` to match the trainer (adapter item 40).
- Miles' Megatron K3.1 trainer norm implementation is not pinned yet (item 39); its cast order
  decides whether the native trainer arm is NeMo-like or epilogue-like.
- ROCm qualification is a separate gate.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924

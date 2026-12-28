# Kimi-K3.1 multimodal RL full chain (RFC #924 item 60, `multimodal_rl_full_chain`)

One end-to-end multimodal RL step on the reduced 4-layer K3.1 text chain (item 27) with the
MoonViT vision tower (#973), the vision-embedding merge (#969), the hybrid cache (#967), the
operator trace (#966) and LoRA adapters (#968): image + text prompts, rollout, an INDEPENDENT trainer
recompute, a real update (reward, group advantages, masked clipped-PG loss, backward into the
LoRA adapters, one AdamW step), adapter-only sync v0 -> v1, and the same checks again under v1.

Code: `rl_engine/validation/k31_mm_rl/` (`data`, `vision`, `lora`, `chain`, `rl`, `drift`, `matrix`,
`run`, `vit_child`), axes `rl_engine/contracts/diagnostics/k31_mm_rl.py`, new kernel
`csrc/cuda/loss/k31_mm_rl_loss.cu` (`rl_engine/ops/loss/k31_mm_rl_loss.py`), tests
`tests/validation/test_k31_mm_rl_chain.py`, `tests/ops/loss/test_k31_mm_rl_loss.py`,
`tests/contracts/test_k31_mm_rl_axes.py`, benchmark `benchmarks/benchmark_kimi_k31_mm_rl_chain.py`,
results `docs/assets/validation/kimi-k31-mm-rl-chain/`.

## 1. Stand-ins and scope (read first)

* Real tensors: the item-27 cache (4 layers, 32-expert restricted subset per MoE layer), the real
  MoonViT-V2 weights, real embedding rows (text window `[2048, 6144)` plus the real rows of the
  media tokens `163584..163605`, range-fetched into `K31_MMRL_SPECIAL_ROWS`).
* No tokenizer files: text tokens (and the tokens of the `image WxH` string) are seeded draws from the
  embedding window; media special tokens use their real ids and rows. Sampling is restricted to the
  same window (top-p 0.95, temperature 1.0, seeded inverse CDF per row); the recorded logp is the
  raw full-vocabulary logp of the item-26 stand-in head (`sm90_deterministic_linear_logp`).
* The chain has no positional encoding (NoPE), so position ids are compared, not consumed.
* LoRA targets are a documented subset of the projections (`lora.DEFAULT_TARGETS`), scale
  `alpha / r = 2` (a power of two: exact BF16 backward scaling).
* Data parallelism is EMULATED on one GPU (no NCCL, one device): two "ranks" own disjoint
  sequence sets and gradient stores; the all-gather and the final reduction are done in process in
  canonical order. This proves the fixed-order reduction contract, not NCCL.
* The reward is a deterministic function of the generated token ids (fraction below id 4096): it
  exercises the update path; it is not a task reward and no learning-curve claim is made.

## 2. Contracts

### 2.1 WS1 gate (trainer recompute vs rollout, bitwise 0)

Rollout (per request: own vision encode, HF-layout merge `merge_vision_embeddings`, chunked
prefill, seeded decode through the hybrid cache) and trainer (ONE packed strict ViT pass over the
images of the pack, packed varlen merge `merge_packed`, packed prefill over prompt + generated
tokens, selected-token logp only on the generated rows) are two independent code paths. The trainer
never reuses the rollout's vision features. Compared bitwise: vision stage records and final
features, merged embeddings, position ids, labels, every chain operator boundary (#966 row
fingerprints, 4 layers) and the selected logp. The text-only control (T0) is a separate row and is
never used for the multimodal claim.

### 2.2 The update

`logp` -> `k31_mm_rl_grpo_loss` (new kernel) -> `dlogp` -> backward through the chain into the
LoRA adapters -> per-sequence FP32 `dA`, `dB` -> fixed adjacent-pair binary tree over the canonical
sequence id -> one AdamW step on FP32 masters (`foreach=False`); the BF16 adapters are the single
rounding of the masters.

* Loss: GRPO objective of `contracts/operators/loss.py`: `global_active_tokens` normaliser,
  `sequence_major_fixed` summation, group-relative advantages (two-pass population variance),
  asymmetric clip bounds. The mask is fused into the kernel: a row trains iff its label is not -100.
  Prompt rows and vision soft tokens (labels -100 from the merge) never contribute.
* Why per-sequence gradients: the #968 backward reduces over the whole packed batch, so its
  weight gradient depends on the pack. Here the weight gradient of each sequence is produced from its
  own rows and reduced in a tree over the canonical index, so a contiguous aligned block of
  sequences is a subtree and the update is invariant to pack order (C1), micro-batching (C0) and
  (emulated) rank split.
* Adapter-only sync: a canonical byte image of the adapters (sorted names, shapes, raw BF16) plus its
  sha256; the rollout side rebuilds independent tensors from the bytes and re-checksums. No base
  weights move. Policy version v0 -> v1.

### 2.3 Matrix (fixed replay, one factor at a time, no Cartesian product)

| row | what | expectation |
|---|---|---|
| A0 | WS1 rollout vs trainer, v0 | bitwise 0 at every stage |
| A0p | the same after the update, v1 | bitwise 0 |
| T0 | text-only control | bitwise 0 |
| C0 | batch composition (alone / two packs / subset rollout / other chunking) | bitwise 0 |
| C1 | request and image reorder (new pages and slots) | bitwise 0 |
| C2 | run-to-run | bitwise 0 |
| U0-U2 | update vs re-run, request reorder, micro-batch split | gradients and weights bitwise equal |
| W2, W2g | emulated 2-rank DP (contiguous / interleaved ownership) | bitwise equal to single rank |
| M1 | trainer ViT with default cuBLAS (child process, strict env unset) | drift detected, first = vision |
| M2 | unpinned ViT attention backend | drift detected, first = vision |
| M3 | trainer COPIES the rollout's vision features | looks clean while M1 drifts (reported) |
| M4 | image order swapped in the merge | drift detected, first = merge |
| M5 | loss mask includes soft tokens | drift detected, first = merge (labels) |
| M6 | stale policy: rollout v0, trainer v1 | drift detected, first = chain layer 0 |
| HF | strict vs HF-transcription reference | reported (different contract, no zero claim) |

`first drift` is reported as (stage, layer, op, token, element) with stage in
`vision | merge | chain | logp`.

Ablation notes (honest limits):

* M1 needs a child process: with `CUBLAS_WORKSPACE_CONFIG=:16:8` / `CUBLASLT_WORKSPACE_SIZE=1`
  set, default cuBLAS is already split-K free, so in-process it does not drift (recorded in the
  row as `same_process_default_cublas_bitwise_equal`). The child (`vit_child`) is the #973 control.
* M2: PyTorch's own dispatcher picks the flash kernel on this H20 / torch build, so "unpinned" by
  itself is bitwise equal here (`dispatcher_default_bitwise_zero`); the drift row forces the other
  backend the dispatcher picks when flash is not eligible (`efficient`, then `math`).
* M3 only has value because M1 really drifts: the copied-feature trainer is bitwise clean at the
  vision stage while an independent re-encode is not.

## 3. New CUDA kernel `k31_mm_rl_grpo_loss`

Selected-token clipped-PG loss with the loss mask fused (profile `k31-mmrl-grpo-loss-v2`): four
launches (active-row count; terms + `dlogp` + chunk fold; per-sequence fold of the chunk partials;
ordered fold over sequences). One 256-thread block handles a 1024-row chunk of one sequence.
The fold order depends only on the row index inside the sequence: slot `j * 256 + t`, per-thread
sequential fold over `j`, a 256-leaf stride-halving tree, chunk partials folded the same way (thread
`t` takes chunks `t, t + 256, ...`, same tree), sequences in ascending order. It never depends on the
batch composition, grid size or occupancy. (v1 used one warp per sequence with a serial fold: 1.7% of
the roof.) Byte-equal to the PyTorch golden (`k31_mm_rl_grpo_loss_reference`, the identical IEEE FP32
operation sequence) and to autograd; fails closed (`RuntimeError`, no fallback) if the symbol is
missing from `rl_engine._C`. The existing Triton GRPO loss works from logits, there was no selected-logp
clipped-PG kernel. The kernel is small: in the chain it is not the bottleneck (see the benchmark
summary) and its value is the fused mask + deterministic fold, not chain speed. Adapter checksum
kernels were NOT rewritten: #979 already ships `k31_miles_adapter_shard_audit`; the sync here uses
a host sha256 over the byte image.

## 4. Running

```
CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 flock /root/autodl-tmp/work/gpu.lock \
  python -m pytest tests/validation/test_k31_mm_rl_chain.py tests/ops/loss/test_k31_mm_rl_loss.py \
  tests/contracts/test_k31_mm_rl_axes.py -q
PYTHONPATH=. python benchmarks/benchmark_kimi_k31_mm_rl_chain.py
```

The chain test skips with an explicit reason when the 4-layer cache, the MoonViT weights, the media
embedding rows, CUDA or the strict cuBLAS environment are missing.

## 5. Performance, roofline and bottleneck (H20, `summary.md` has the full tables)

One RL step (2 prompts x 4 samples, 8 generated tokens, 12 images, 3120 trainer rows) takes about
12 s: rollout 27%, trainer forward 11%, trainer backward 61%, vision+merge 1%, loss kernel
~0%, reduce + AdamW 0.2%. A torch profiler pass over the backward shows it is host-launch bound
(about 6e5 kernel launches, CUDA time about half of the wall time), dominated by the DSA
sparse-attention backward stand-in (a stand-in of another owner's operator, deliberately not
rewritten here).

The loss kernel is byte-equal to the torch golden (same fixed chunk + tree order) and 64x / 445x /
412x faster than it at 32k / 1M / 16M rows (71 / 75 / 328 us). At 16M rows it moves 819 GB/s
(20.5% of the 4 TB/s H20 datasheet roof, 24% of the measured copy roof); the earlier one-warp-per-
sequence serial fold reached 66 GB/s (1.7%). Remaining gap: a fixed ~70 us floor per call (host
side: one tiny D2H of `cu` to build the chunk table, its H2D, five small allocations, four launches),
which dominates up to 1M rows, plus the extra count pass over `labels` and the per-row `expf`. It is
irrelevant for the step time. The step bottleneck is the backward, not this kernel.

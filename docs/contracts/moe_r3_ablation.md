# Kimi-K3.1 router / R3 ablation (`ablation_moe_r3`)

This document covers [RFC #924][rfc] work item 48 for `moonshotai/Kimi-K3.1-Pro`: router and
R3 replay on/off, expert-parallel (EP) combine order, MoE quantization and top-16 slot order,
with routing divergence reported **separately** from logp drift. It depends on the strict router
(item 20, `docs/contracts/k31_router.md`) and on the existing MXFP8 x MXFP4 expert operators; the
latent expert mapping and the MXFP4 grouped GEMM (items 21/22) are not implemented here.

## What R3 is

R3 is Miles rollout routing replay. The rollout records each token's routed expert ids; training
**replays** those ids instead of recomputing the top-16 selection. The gate weights of the
replayed ids are still recomputed from the training logits (sigmoid, gather, renormalize), so
gradients flow through the gate scores. With R3 on:

- routing divergence (expert set, slot order) is 0 by construction;
- logp drift can remain: the gate-weight bits come from training logits, and expert compute and
  combine order still differ.

## The reduced layer

`rl_engine/ops/moe/k31_moe_layer.py` (`K31ReducedMoE`):

```text
router -> 16 routed + 2 shared experts -> fixed-order combine -> reduced LM head -> selected logp
```

Reductions (the full expert weights are ~118 GB): the router is the real one (896 experts,
hidden 7168, sigmoid, top-16, noaux_tc bias, `c = 1.0`); the expert MLPs use `ffn = 256`
(real 3072); the LM head has vocab 32768 (real 163840) and is scaled so the logits have std 3.
Experts are MXFP4 weights (898 = 896 routed + 2 shared), the activation is MXFP8. The gate
weight rides into the experts as `p_s` (P5 routed-expert contract); the two shared experts are two
extra rows with `p_s = 1` after the 16 routed slots, so the combine is an unweighted fixed-order
sum of 18 rows. The layer output is the MoE output alone (no residual) and the LM head reads it
directly. The training batch is one packed batch of 8192 tokens with grad; rollout is decode
batches of 1 / 8 / 64 tokens on the same tokens (batch 1 covers the first 512, batch 8 the first
2048 tokens; batch 64 all 8192). dX is `d sum(logp) / d x`, for the first 1024 tokens in the
decode comparisons and every token in the packed ones.

Strict stack (everything batch invariant and run-to-run identical):

| Stage | Implementation | Source |
| --- | --- | --- |
| router | `k31_router_forward` (FMA gate GEMM, packed-key top-16, slot-order weights) | reused (item 20) |
| dispatch | stable sort of the 18 (token, slot) pairs by expert, `bincount` offsets | torch, new glue |
| experts | `Sm90FusedMoeMlp` fwd/bwd (MXFP8 x MXFP4 WGMMA, `p5-sm90-fused-mlp-v1`) with the repo `mxfp8_act_quant` on its input | reused |
| combine / dX fan-in | `k31_moe_combine` (`csrc/cuda/moe/k31_moe_combine.cu`) | **new** |
| head / logp | `selected_logprob` (DeepGEMM bf16 head, tile-merge logp, `dsv4-logprob-v1`) | reused |
| backward | explicit: head -> experts (`dx`, `dp_s`) -> combine fan-in; router dX through `k31_router_backward_dx` | reused + glue |

DeepGEMM: the head needs the pinned `deep_gemm` build (`pip install -e ".[dsv4]"`) and a CUDA 12.8+
toolkit for its JIT (`CUDA_HOME`). The layer tests
skip when DeepGEMM or the SM90 MoE extension (`KERNEL_ALIGN_MOE_SM90=1`) is missing.

## Deterministic combine kernel

`moe_slot_sum.cu` is the DSv4 top-6 kernel: its slot count is a compile-time 6 and it carries the
DSv4 shared/residual epilogue, so it cannot sum 16 routed + 2 shared rows. The new
`csrc/cuda/moe/k31_moe_combine.cu` (`k31_moe_combine(rows, inv, out)`) takes any slot count up to 32
from the inverse table `inv[t, s]` (the dispatched row of each slot):

```text
out[t] = cast(((rows[inv[t,0]] + rows[inv[t,1]]) + ...) + rows[inv[t,S-1]])
```

FP32, ascending slot, the first row copied, every add `__fadd_rn`, one final RNE to BF16 or FP32;
FP32 or BF16 rows. Each thread owns 8 columns of one token; there is no cross-thread reduction, so
the bytes of a token depend only on its own rows, never on the batch, the dispatch order or an EP
partition (a different EP partition only relabels `inv`). The same kernel is the dX fan-in over the
FP32 expert-dx rows. It is registered after `moe_slot_sum` in `build_tools/extensions.py` and
`csrc/bindings/ops.cpp`. Golden: `rl_engine/kernels/ops/pytorch/moe/k31_combine.py`
(`k31_moe_combine`, plus `ep_rank_combine`, the non-strict EP order used by row A4).

## Rows and method

One factor at a time, fixed replay (the #230 taxonomy). Every row compares two runs of the same
tokens and reports two separate groups:

- **routing divergence:** fraction of tokens with a different expert set, with a different slot
  order, the max gate-weight difference (dense over experts), and the 16th/17th key gap (FP64, from the
  reference logits) of the flipped tokens;
- **numeric drift:** max_abs and the bitwise-mismatch fraction of the MoE output, logp and dX.

Also reported: the first divergent token and the first divergent boundary, in pipeline order
`router_logits, router_ids_set, router_ids_order, gate_weights, expert_out, combine, logp, dx`
(`expert_out` is a per-token content hash of the 18 expert output rows, sorted by expert id).

| Row | Configuration (reference vs test) | Required result |
| --- | --- | --- |
| A0 | strict router + strict experts + slot-order combine, R3 off: decode vs train | bitwise 0 |
| A1 | native router (cuBLAS + `topk(sorted=False)`), R3 off: decode vs train | routing + logp drift |
| A2 | native router, R3 on: train replays the decode ids | routing 0, residual drift shown apart |
| A3 | strict router, train with replayed ids vs recomputed | bitwise 0 |
| A4 | combine order: slot vs expert-id vs EP=8 rank partial sums (FP32 partials; BF16 partials) | drift signature |
| A5 | MXFP8 act quant on vs off (BF16 reference experts, same packed batch) | drift signature |
| A6 | slot order of the same top-16 set: rank-sorted vs native unsorted | drift signature |
| C0 | batch invariance: strict train vs batches of 7 / 1000 / 4096 | bitwise 0 |
| C1 | token reorder inside the batch | bitwise 0 |
| C2 | run to run | bitwise 0 |

A1s / A2s repeat A1 / A2 on a gate whose logits are scaled to std 0.25 (denser keys, so more
16/17 near-ties) with the same experts and tokens, because with the model-like std 1.5 an
expert-set flip in 8192 tokens is rare.

Notes on the rows: A4 and A6 flip only the combine order (A6 keeps the strict weights and permutes
the columns; the permutation is the order `topk(sorted=False)` returns). A5 uses the torch BF16
reference expert path because the strict experts always quantize their activations (that is the
K3.1 expert format): the row measures the quantization factor itself, on both act-quant sites,
with a straight-through backward. A2 and A3 build the replay ids from the rollout for the tokens it
covers and from the training run elsewhere; the comparison covers the rollout tokens.

## Results (8192 training tokens, H20, ffn 256, vocab 32768)

`docs/assets/validation/kimi-k31-abl-moe-r3/summary.md` holds the full table (every case);
`abl-moe-r3-consistency.png` plots routing divergence (a) and numeric drift (b, c) as separate
panels and the 16/17 gap histogram (d).

Routing divergence (a) | numeric drift (b); decode 64 shown for the decode rows (batch 1 and 8 in
`summary.md`). "first" is the first divergent boundary.

| Row | set div | order div | max gate-w diff | out mism | out max_abs | logp mism | logp max_abs | dX mism | dX max_abs | first |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| A1 | 0 | 0 | 2.2e-8 | 1.3e-4 | 1.6e-2 | 2.3e-3 | 1.9e-2 | 0.24 | 6.3e-4 | router_logits |
| A1s | 1.2e-4 (1 token) | 2.4e-4 | 6.2e-2 | 3.0e-4 | 0.16 | 3.7e-3 | 0.15 | 0.15 | 5.9e-4 | router_logits |
| A2 | 0 | 0 | 2.2e-8 | 1.3e-4 | 1.6e-2 | 2.3e-3 | 1.9e-2 | 0.24 | 6.3e-4 | router_logits |
| A2s | 0 | 0 | 3.0e-8 | 1.8e-4 | 1.6e-2 | 3.5e-3 | 8.6e-3 | 0.15 | 5.9e-4 | router_logits |
| A3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| A4 expert-id | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.21 | 3.0e-8 | dx |
| A4 EP=8 (FP32 partials) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.44 | 6.0e-8 | dx |
| A4 EP=8 (BF16 partials) | 0 | 0 | 0 | 0.31 | 3.1e-2 | 1.0 | 3.7e-2 | 1.0 | 2.8e-3 | combine |
| A5 | 0 | 0 | 0 | 0.97 | 0.36 | 1.0 | 1.08 | 1.0 | 3.9e-2 | expert_out |
| A6 | 0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0.19 | 3.0e-8 | router_ids_order |
| C0 (7 / 1000 / 4096) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| C1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| C2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |

What the table says:

- **Strict is bitwise.** A0, A3, C0, C1, C2 are exactly 0 at every boundary, including dX, and
  replaying strict ids gives the strict weights bit for bit (A3), so R3 is unnecessary with the strict
  router.
- **Native router.** The cuBLAS logits differ in the last bits between a packed batch and decode
  batches for every token (`router_logits` is the first divergent boundary); the weights follow
  (about 1e-8). With std 1.5 no expert-set flip occurred in 8192 tokens; with dense keys (A1s,
  decode 64) one token flipped its 16th expert, with a 16/17 key gap of 3.2e-8, below the FP32
  rounding step of the keys, which moved that token's logp by up to 0.15.
- **R3 removes the routing divergence, not the drift.** A2s has set and order divergence 0, and
  the logp max_abs falls from 0.15 (A1s) to 8.6e-3; the residual comes from gate-weight bits. The
  weight bits are largely absorbed by the MXFP8 requantization inside the experts: they show up in
  the FP32 dX of every token (mismatch about 0.1-0.2) but in only about 1e-4 of the output elements.
- **Combine order.** Slot order, expert-id order and FP32 rank partials give identical BF16
  outputs (a sum of BF16 rows in FP32 is almost always exact), so the forward drift is invisible;
  the FP32 dX fan-in differs at the 1e-8 level (A4 expert_id / ep_rank). A BF16 partial per EP rank
  (what a BF16 reduce does) drifts the output (31% of elements) and logp at 3.7e-2.
- **Slot order (A6)** changes every token's slot order with the same set; the effect is the same
  FP32-only dX signature as the expert-id order.
- **MXFP8 act quant (A5)** is the largest factor: 97% of output elements, logp up to ~1.

Routing divergence and logp drift are independent: A6 has order divergence 1.0 and logp drift 0,
A2s has routing divergence 0 and logp drift > 0.

## Performance

`docs/assets/validation/kimi-k31-abl-moe-r3/abl-moe-r3-perf.png` and `abl-moe-r3-roofline.png`;
numbers from `summary.md` (H20, shared GPU, runs under the lock, median of `do_bench`, the combine
under CUDA-graph replay). T = 1 / 64 / 4096 / 16384.

| ms | T=1 | T=64 | T=4096 | T=16384 |
|---|---|---|---|---|
| router strict (gate GEMM + top-16 + weights) | 0.051 | 0.085 | 2.84 | 11.30 |
| router native (cuBLAS + topk) | 0.053 | 0.097 | 2.16 | 8.26 |
| router strict, R3 replay (GEMM + weights of given ids) | 0.237 | 0.278 | 3.05 | 11.55 |
| router native, R3 replay | 0.042 | 0.084 | 1.97 | 7.54 |
| combine `k31_moe_combine` (CUDA) | 0.004 | 0.005 | 0.380 | 1.506 |
| combine golden (torch, fixed order) | 0.272 | 0.319 | 6.76 | 26.29 |
| combine torch gather + sum (not strict) | 0.017 | 0.064 | 3.87 | 15.46 |
| layer strict, R3 off | 0.429 | 4.09 | 11.06 | 36.75 |
| layer strict, R3 on | 0.667 | 4.34 | 11.29 | 37.08 |
| layer native, R3 off | 0.428 | 4.09 | 10.37 | 33.99 |
| layer native, R3 on | 0.412 | 4.08 | 10.16 | 33.45 |

(layer = router + dispatch + experts + combine, no head.)

- The combine kernel is 17-70x faster than the fixed-order torch golden and 10x faster than the
  non-strict torch gather-sum at T = 16384. Roofline (compulsory bytes: every row read once, the
  output written once, the inverse table): BF16 rows 81% of the 4.0 TB/s datasheet roof (3.25 TB/s,
  97% of the measured copy roof), FP32 dX fan-in 90% (3.6 TB/s). The T = 64 points exceed the HBM
  roof (84% / 134%) because 33-66 MB of rows stay in the 50 MB L2 between graph replays. Block size
  128 and 3 row loads in flight were the fastest of a 4 x 2 sweep (3.26 TB/s vs 2.47 TB/s for 6 loads
  and 256 threads).
- The strict router is 1.35x the native one at large T (the item-20 FMA gate GEMM runs at 44% of
  the FP32 roof; top-16 + weights is selection-bound, 4.9% of the FP32 roof under a nominal
  60 FLOP/logit count), and equal at decode sizes.
- R3 on: with the native router the layer is 1-3% faster (no top-k). With the strict router R3
  replay replaces the selection kernel by the golden weight arithmetic in torch (about 25
  small kernels): +0.9% at 16384 tokens, +56% (0.24 ms) at T = 1, where it is launch bound. A fused
  "weights of given ids" kernel would remove that; it is not written (known gap).
- Strict vs native layer: +8% at 16384 tokens (router 3 ms, expert path the same), identical at
  decode sizes. The consistency a strict router buys costs this.

## Tests

| File | Content |
| --- | --- |
| `tests/ops/moe/test_k31_moe_r3.py` | combine kernel byte-equal to the golden (S = 1..32, FP32/BF16 rows and outputs), invariant to the dispatch layout and the batch; A0, A3 / R3-replay equality, C0/C1/C2 bitwise; A1, A2, A4, A5, A6 signatures; the routing metrics on a hand-made 16/17 flip |
| `tests/contracts/test_k31_moe_r3_axes.py` | axes manifest (CPU) |
| `tests/ops/router/*`, `tests/ops/moe/*` | existing router and MoE tests, unchanged |

## What was reused and what is new

Reused: the strict router and its backward (item 20), `Sm90FusedMoeMlp` forward/backward,
`mxfp8_act_quant`, `mx_quantize` / `mx_dequantize`, `ExpertBatch`, `selected_logprob`
(DeepGEMM head, tile-merge logp), `benchmarks/common/roofline.py` (unchanged).

New: `csrc/cuda/moe/k31_moe_combine.cu` (+ registration after `moe_slot_sum`), its CUDA and golden
wrappers, the reduced layer, the ablation harness, `rl_engine/contracts/diagnostics/k31_moe_r3.py`
(axes; `modules.py` is not edited), the benchmark and this document.

## Known gaps

- Reduced expert width (256) and vocabulary (32768); one layer, no residual, no attention.
- The strict experts always quantize activations, so A5 compares against a torch BF16 reference
  path, which is not itself batch invariant (both sides of A5 use the same packed batch).
- EP is simulated by reordering the combine; there is no real all-to-all and no EP dispatch kernel
  (item 32). The BF16-partial variant models a BF16 reduce.
- No expert-set flip appears with the model-like gate scale in 8192 tokens; the flip evidence
  comes from the dense-key variant (one flipped token). A larger batch would add flips.
- Decode batch 1 / 8 compare the first 512 / 2048 tokens only (one launch chain per token).
- NVIDIA CUDA only; no ROCm/Ascend path.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924

# Kimi-K3.1 13-layer AttnRes-boundary chain (RFC #924 item 28)

The generic `K31Chain` of item 27 ([`four_layer_chain.md`](four_layer_chain.md)) extended to the first
13 real layers (0-based 0..12) of `moonshotai/Kimi-K3.1-Pro`. It validates three things that a 4-layer
chain cannot reach: the AttnRes block boundary (a block is 12 layers, so layer 12 is the first layer
that reads a completed block summary), packed varlen attention, and sparse top-k with more than 2048
valid history at **every** DSA layer in both train prefill and rollout decode. The 4-layer behaviour,
tests and the `k31_text4l` cache are unchanged.

Code: `rl_engine/validation/k31_chain/` (`chain`, `weights`, `boundaries`, `matrix`, `calibrate`,
`ablations13`), axes in `rl_engine/contracts/diagnostics/k31_13layer.py`, kernel
`csrc/cuda/norm/k31_attn_res_history.cu` (+ `rl_engine/ops/norm`, `rl_engine/reference/norm`), tests
`tests/validation/test_k31_13layer_boundary.py`, `tests/ops/norm/test_k31_attn_res_history.py`,
`tests/contracts/test_k31_13layer_axes.py`, benchmark
`benchmarks/benchmark_kimi_k31_13layer_boundary.py`, results
`docs/assets/validation/kimi-k31-13layer-boundary/` (`summary.md`, `results-table.md`, 4 charts).

## 1. Layer types

0-based: KDA at 0,1,2,4,5,6,8,9,10,12; DSA at **3, 7, 11** (the official 1-based list 4, 8, 12).
Layer 0 has the dense MLP; layers 1-12 have latent MoE (restricted to 32 experts, see section 4).

## 2. AttnRes block boundary: semantics and citations

Public K3 code `hf_k3_ref/modeling_kimi_linear.py`, `attn_res_block_size = 12`:

* `:907-909` sets the per-layer flags; `:987` mixes only if `block_residual.shape[1] > 0`
  (empty-history init at `:1190`).
* `:995` commits when `layer_idx % attn_res_block_size == 0`; `:996-997` is the
  `torch.cat([block_residual, prefix])`; `:998` resets `prefix_sum = None`.
* `:1028` is the MLP-side mix; `:1075-1087` is `_apply_attn_res`; `:1216/1226` is the output mix.
* #935 `attn_res_chain.py`: `:126` (`attn_entries > 0`), `:128` (`pushed = i % block_size == 0`),
  `:133`, `:134`, `:144`.
* #970 `fixtures.py:415-416`: the flag `layer_1b % 12 == 0` marks the LAST layer of a block (0-based
  11); the commit happens at the start of the next layer.

Consequence for 13 layers: the commit layers are 0 and 12. The commit at layer 12 pushes the prefix
entering layer 12 (the sum of layers 0..11). Layer 12's attention-side mix still reads 1 history
entry (the embedding); its **MLP-side mix is the first to read 2 entries** (embedding + the committed
summary). The trace makes the boundary explicit with two boundaries recorded when
`trace_history=True` (the 4-layer boundary list is unchanged): `block_commit` (commit layers only)
and `history` (the stacked history exactly as the mixes read it, every layer).

## 3. Fixture and DSA history lengths

Requests of 2176, 2088 and 96 tokens (4360 tokens, seed 20261207), 16 decode steps per request.
Measured from the recorded `dsa_topk` boundaries (asserted in
`test_dsa_history_over_2048_at_every_dsa_layer_train_and_rollout`, not assumed):

| side | DSA layers 3, 7, 11 (identical at each) | request 0 (2176) | request 1 (2088) | request 2 (96, control) |
|---|---|---|---|---|
| train prefill | rows with history > 2048 | 128 | 40 | 0 |
| rollout (chunked prefill + decode) | rows with history > 2048 | 128 | 40 | 0 |

On those rows the selector keeps exactly 2048 of up to 2176 valid keys (max 128 dropped); the
control request keeps all its keys. The decode rows of requests 0 and 1 select from > 2048 valid
history at every DSA layer.

## 4. Real-tensor provenance

Same method as item 27 (HTTP `Range` from `hf-mirror.com`, `fetch_tensors.py`). New cache
`/root/autodl-tmp/work/k31_text13l`: common, embed and layers 0-3 (+ their experts) are **symlinks**
to `k31_text4l`; layers 4..12 are new. Backward-compatible `manifest.json`; the 4-layer tests pass
against `k31_text4l`.

* Downloaded **15,646,247,424 B (15.65 GB)** in 18 groups, summed time 1952 s (about 8.0 MB/s; one
  connection about 5.8 MB/s, 8 parallel about 11 MB/s); wall clock for the non-expert layers 4-12
  about 22.6 min.
* Layers 4/5/6/8/9/10/12 non-expert groups 1,267,744,256 B each; DSA layers 7 and 11
  859,212,800 B each (93-265 s, 4.8-9.2 MB/s); each of the nine experts groups (32 MXFP4 experts)
  561,512,448 B, 71-74 s (7.6-8.0 MB/s).
* Deep sha256 check (run once): 2665 tensors, 25,474,272,768 B, 27 files, all consistent, 28.4 s.
  4-layer check: 687 tensors, 9,828,025,344 B, 9 files.
* Disk after the fetch: 22 GB free of 50 GB.

Restricted-expert deviation as in item 27 (gate GEMM over all 896 logits, then logits and choice
bias of the excluded experts masked to `-inf`). Subsets are the 32 most-hit experts under the REAL
router, calibrated layer by layer (`calibrate.py --fixture 13l`). Layers 1-3 reuse the item-27
subsets (calibrated on its 2848-token fixture); layers 4-12 were calibrated on this 13-layer fixture
(4360 router tokens). 0-based expert ids:

* L1: 30 49 58 87 200 229 241 287 321 338 345 360 362 369 382 452 514 523 529 539 586 587 593 642 643 652 661 668 719 745 774 825
* L2: 66 155 176 188 261 262 292 371 382 386 393 441 464 496 506 509 520 521 559 601 652 653 667 693 735 763 776 795 819 825 829 846
* L3: 82 86 122 133 144 196 215 235 277 285 326 337 354 368 467 477 500 581 592 613 626 643 644 657 766 782 785 791 804 816 837 871
* L4: 40 95 136 149 150 157 164 174 262 264 293 314 360 387 431 434 495 505 541 544 549 607 631 656 727 729 730 734 765 809 831 857
* L5: 0 11 15 31 46 69 102 103 111 135 181 263 275 305 343 370 377 393 400 487 502 585 594 618 626 642 665 681 706 830 841 874
* L6: 46 74 76 131 133 179 195 229 245 252 265 324 360 385 391 407 413 424 445 446 466 513 558 603 687 763 777 793 804 831 860 879
* L7: 46 57 62 74 127 169 238 249 311 352 354 378 387 408 443 499 530 555 594 650 669 672 684 704 706 765 772 775 791 801 850 859
* L8: 78 217 224 263 275 314 362 373 379 395 397 410 419 422 502 519 600 608 643 649 654 655 657 717 728 737 792 821 840 842 872 891
* L9: 106 111 112 119 155 168 174 217 327 338 400 428 437 458 515 530 554 557 589 615 634 653 668 672 673 676 708 727 747 829 877 892
* L10: 17 48 72 90 109 177 179 209 357 370 381 393 425 453 454 501 515 579 596 624 667 671 681 686 696 711 784 789 814 821 828 870
* L11: 14 16 34 64 68 85 90 97 111 167 208 237 259 270 344 354 362 465 489 491 495 503 551 612 670 717 752 753 771 797 833 834
* L12: 15 26 34 82 94 106 164 231 315 396 410 416 419 422 532 574 656 662 667 712 714 730 732 741 790 819 830 836 853 862 865 879

Slot coverage (share of the router's top-k slots that fall in the subset) on this fixture for layers
1..12: 0.185, 0.294, 0.643, 0.731, 0.639, 0.331, 0.488, 0.329, 0.423, 0.340, 0.302, 0.299. Minimum
hits per subset expert 134-455. Coverage is low in layers 1 and 2: the chain tests bitwise
consistency, not model quality.

GPU memory: eager dequantised experts take about 47 GB. `ChainWeights(experts="jit")` dequantises
the packed MXFP4 experts on use (`auto` picks eager if enough memory is free); the bytes are
identical, proven by a test against the eager path on the 4-layer chain. The 13-layer boundary
stores are offloaded to host memory (`BoundaryStore(offload=True)`, row fingerprints computed on the
GPU at put time, about 30 GB per run). The host cgroup limit (about 150 GB) forced two memory
fixes in `Matrix` (free forward stores of backward runs; drop and lazily recompute the strict
rollout baseline around the train+rollout ablation A3).

## 5. Stand-ins

As item 27 (DSA indexer and sparse attention reference, NoPE-MLA assumptions, restricted experts,
detached embedding), plus the new history kernel. The sparse-attention reference is a torch stand-in
and dominates the time (section 8).

## 6. New kernel: `k31_attn_res_history_commit` (`k31-attn-res-history-v1`)

The commit of the block history, `[T, k, H] + prefix [T, H] -> [T, k+1, H]` (a pure byte move,
deterministic, byte-equal to the `torch.cat` golden, autograd Function whose backward splits the
gradient exactly). The strict chain commits once per block and feeds the contiguous history to both
mixes of every layer, instead of a `torch.stack` before every mix. It fails closed (`RuntimeError`,
no silent fallback) if the extension symbol is missing. Registered at new anchors in the CUDA-only
section of `csrc/bindings/ops.cpp` (declaration after `dsv4_mhc_post`, `m.def` after
`dsv4_inv_rope_fp8`), in `build_tools/extensions.py` (default CUDA list, before the
"DSv4 attention query / output side." comment) and `rl_engine/_C.pyi`. 43 tests.
Item 33 (PP/AttnRes state) is a separate owner; #935's `attn_res_mix` is untouched.

Measured (H20, T=4360, H=7168 bf16): see `summary.md`.

| k -> k+1 | kernel ms | torch.cat ms | torch.stack ms (old gather) | GB/s |
|---|---|---|---|---|
| 0 -> 1 | 0.008 (zero-copy view, no launch) | 0.007 | n/a | - |
| 1 -> 2 | 0.086 | 0.180 | 0.048 | 2911 |
| 2 -> 3 | 0.120 | 0.262 | 0.104 | 3132 |

Honest assessment: the kernel is 2.1-2.2x faster than `torch.cat` for k >= 1 (74-79% of the HBM
roof, 88-94% of the measured copy roof). The first commit (k = 0, an empty history) is a zero-copy
`[T, 1, H]` view of the prefix, exactly what the golden returns, so it costs no copy and no launch
(an earlier version copied it and was 7x slower than `torch.cat` there). Per pass, history glue
goes from 1.56 ms (stack before every mix) to 0.13 ms (one view + one kernel commit, 12x);
the prefix accumulation (`prefix + out`, 26 adds) costs 1.54 ms. End to end this is invisible
(train prefill 325 vs 325 tok/s with the old stack glue, decode 16.0 vs 15.8 tok/s) because one pass
takes 13.4 s. A fused add+commit could save at most about 0.12 ms per pass, so it was **not**
written. The kernel's value here is a deterministic, byte-checked commit with a defined backward,
not speed.

## 7. Matrix results (H20)

Rows as item 27 plus A6-A8 (rollout side unless noted). Full numbers, the per-layer drift-growth
table and the layer x op first-drift heatmaps are in `summary.md` and the charts.

| row | result |
|---|---|
| A0 strict train vs rollout | bitwise 0 on 392 boundaries (all 13 layers, incl. `block_commit` and `history`), the selected logp, 380 #966 trace events |
| C0 / C1 / C2 | bitwise 0 (6 / 2 / 2 cases) |
| B0-B2 backward (15 grad boundaries) | bitwise 0 |

| ablation | first drift | logp rows differing | max abs logp diff |
|---|---|---|---|
| A1 `torch.topk` tie rule | L3 `dsa_topk` (tok 170) | 3204 / 4360 | 0.524 |
| A2 FP16 KDA state round trip | L0 `kda_core` (tok 512) | 3256 / 4360 | 0.526 |
| A3 default cuBLAS GEMM (both sides) | L0 `f_a_proj` (tok 2049) | 262 / 4360 | 0.199 |
| A4 arrival-order MoE combine | L1 `moe_combine` (tok 12) | 4356 / 4360 | 0.521 |
| A5 BF16 AttnRes | L0 `mlp_mix` (tok 0) | 4360 / 4360 | 0.516 |
| A6 block commit one layer late | L12 `history` (tok 0) | 4360 / 4360 | 4.61 |
| A6b block commit one layer early | L11 `history` (tok 0) | 4360 / 4360 | 3.66 |
| A7 history gathered newest-first | L12 `history` (tok 0) | **0 / 4360** | 0 |
| A8 top-k over the last 2048 keys | L3 `dsa_topk` (tok 2048) | 168 / 4360 | 1.09 |

Every ablation is first seen at its expected (layer, op). A7 is the instructive case: at layer 12
the two history entries are summed, so the order is invisible in the logp (exactly 0 rows differ)
and only the explicit `history` boundary catches it; without the traced boundary this bug would pass
a logp-only check. A8 first differs at token 2048, the first row with more than 2048 valid keys.
**HF reference** (different contracts): first drift L0 `input_norm`, selected-logp max |diff| 19.46,
mean 13.09, 0/4360 rows bitwise equal; zero is not claimed.

![consistency](../assets/validation/kimi-k31-13layer-boundary/13layer-boundary-consistency.png)

![heatmaps](../assets/validation/kimi-k31-13layer-boundary/13layer-boundary-heatmaps.png)

## 8. Performance, roofline, bottlenecks (1 x H20, strict chain)

| mode | tokens/s |
|---|---|
| train prefill (packed varlen, 4360 tok) | 325 (13.42 s) |
| rollout chunked prefill (512) | 295 |
| rollout decode (batch 3) | 16.0 (187 ms / step) |
| train fwd+bwd with boundary capture | 46 (95 s) |
| HF reference train prefill | 888 (strict is 2.73x slower) |

![perf](../assets/validation/kimi-k31-13layer-boundary/13layer-boundary-perf.png)
![roofline](../assets/validation/kimi-k31-13layer-boundary/13layer-boundary-roofline.png)

Bottlenecks: in train prefill 92% of the time is attention, and each of the three DSA layers spends
about 3.99 s (30% of the pass) in the **torch stand-in sparse attention** (0.2% of the compute roof),
so a production sparse-attention kernel is the lever, not the AttnRes glue (about 0.01% of the pass).
In decode the MoE experts (67%) and the LM head (7%) dominate. Other roofline points: det-GEMM
91%, MoE expert MLP 75%, LM-head logp 54%, KDA core 11.5%, `k31_kda_short_conv` 20% of the HBM roof.

## 9. Scope and limits

Single GPU, no NCCL or CP/PP; 13 layers only (not the 69+24 layer model); 32 restricted experts
per MoE layer (layers 1-3 calibrated on the item-27 fixture); the strict chain has no accuracy claim
against HF. Not done here: items 17/18, 21, 22, 26 kernels; #960's branch was not merged.

# DSv4.1 flash-1017 MoE on ROCm (Triton) — M3

Branch `dsv4.1-rocm`. A port of the CUDA release's MoE block (`Dsv4MoE`,
`rl_engine/models/deepseek_v4/moe.py` and `rl_engine/models/deepseek_v41/moe.py` on `main`)
with every kernel replaced by Triton. The wiring, the numerics contract and the trainable
set follow the CUDA release; the bytes are ROCm's own (the GEMMs differ), so ROCm is
checked against the same PyTorch goldens, not against CUDA's outputs.

Nothing here touches `main`'s CUDA DSv4 / DSv4.1 code: every file is new and lives under
ROCm paths (`rl_engine/backends/rocm/`, `*_rocm.py`, `dsv41_*` goldens); no registry entry
is added.

## Files

| Piece | File | Profile |
| :--- | :--- | :--- |
| Router (gate GEMM, sqrt-softplus top-6, backward) | `rl_engine/backends/rocm/moe/dsv41_router.py` | byte-equal to golden |
| Route plan, slot-order combine, dispatch backward | `rl_engine/backends/rocm/moe/dsv41_route_plan.py` | byte-equal to golden |
| MXFP8 activation quant (OCP floor rule, finite flag) | `rl_engine/backends/rocm/moe/dsv41_mxfp8_act_quant.py` | byte-equal to `mx_quantize` |
| Routed experts MXFP8 x MXFP4, forward + dX | `rl_engine/backends/rocm/moe/dsv41_routed_mlp.py` | `dsv41-triton-routed-mlp-v1`, `dsv41-triton-routed-bwd-bf16-v1` |
| Shared expert: BF16 GEMM, MXFP8 fake quant (D12), clamp-SwiGLU | `rl_engine/backends/rocm/gemm/dsv41_bf16_linear.py`, `.../moe/dsv41_swiglu.py` | `dsv41-triton-bf16-gemm-v1` |
| Block: router -> plan -> [EP] -> experts -> combine, autograd, EP, LoRA, loading | `rl_engine/models/deepseek_v41/moe_rocm.py`, `lora_rocm.py` | `dsv41-rocm-moe-v1`, `dsv41-triton-lora-v1` |
| Goldens (copied from `main`'s PyTorch references) | `rl_engine/reference/moe/dsv41_router.py`, `dsv41_route_plan.py`, `reference/activation/silu_and_mul_clamp.py`, `reference/gemm/dsv41_mxfp8.py` | — |

`rl_engine/models/deepseek_v41/model.py` builds each layer's MoE with `load_moe`.

## Numerics

* Batch invariance: fixed tiles, no split-K, no atomics on values; each row's bytes depend
  only on that row (and its expert). Triton launches use `enable_fp_fusion=False`,
  `tl.div_rn` / `tl.sqrt_rn` / libdevice `exp` / `log1p`.
* Router: top-6 by `sqrt(softplus(logit)) + bias`, ties to the smallest id; weights
  `s / sum(s) * 1.5` (bias selects, never weights).
* Plan: rows sorted by (expert, token, slot); combine sums a token's 6 rows in slot order in
  FP32, then the shared expert and the residual once each, one BF16 round.
* Routed experts: activations MXFP8 (group 32, floor scale), weights MXFP4 (frozen);
  `clamp -> SwiGLU -> * p_s` (once) `-> MXFP8 -> fc2`. Backward recomputes `z`; the MXFP4
  weights expand exactly to BF16 only for scale codes in [2, 252] (fail-closed otherwise).
* Shared expert (D12): MXFP8 32x32 weights dequantized exactly to BF16 at load; activations
  rounded with DeepSeek's MXFP8 rule (ceil scale) before each BF16 GEMM.
* EP: `all_to_all_single` (RCCL) moves bytes only; the receiver restores the EP = 1 order,
  so output and `dx` are byte-equal for every EP size. The static exchange
  (`ep_static_tokens`, forward only) has no host sync.
* LoRA (CUDA release contract): forward byte-equal across EP sizes; with adapters the dX
  and adapter gradients match EP = 1 to relative L2 < 1e-3 (their FP32 `torch.mm` may pick a
  kernel from the row count).

## Roadmap M3 items vs this implementation

The user chose to follow the CUDA release, so a few roadmap items are deliberately
different:

| Roadmap item | Here |
| :--- | :--- |
| 13 Router: FP32 gate trainable with dW; image-span routing bias | Gate frozen (dX only), as in CUDA; no image bias (vision not loaded, CUDA D10). Hash routing is supported. |
| 14 EP dispatch / return | Done (dynamic + static exchange, backward along the same splits). |
| 15 Experts; shared expert trainable with dW | Routed experts done. Shared expert frozen (dX only), as in CUDA; trainable through LoRA (`shared_fc1` / `shared_fc2`). |
| 16 Trainable params, update and re-quantization | Not applicable under the frozen design (LoRA adapters are BF16, unmerged); left for M4+. |
| 17 Fixed-order combine; EP2/4/8 byte-equal | Done; EP 2 / 4 checked in-process (threads), multi-GPU MI300X run pending. |

## Tests

Run on any GPU (the kernels are plain Triton; on a CUDA host this checks them before an
MI300X):

```bash
python -m pytest -q tests/ops/moe/test_dsv41_moe_kernels_rocm.py \
    tests/ops/moe/test_dsv41_routed_mlp_rocm.py \
    tests/models/deepseek_v41/test_moe_block_rocm.py
```

* `test_dsv41_moe_kernels_rocm.py`: each kernel byte-equal to its golden (ties, NaN, hash
  routing, empty experts, T = 0, non-finite flags), GEMM batch invariance.
* `test_dsv41_routed_mlp_rocm.py`: forward byte-equal to the existing Triton lane and to the
  separate epilogue, close to the oracle; dX / dp_s against FP32 autograd; batch invariance
  at M = 1 / 16 / 17; LoRA hooks; scale-range fail-closed.
* `test_moe_block_rocm.py`: block output byte-equal to the goldens strung together; dX and
  LoRA gradients against FP32 autograd; EP = 2 / 4 (one rank empty) byte-equal to EP = 1;
  static exchange; `check_finite` modes; `load_moe`.

Verified 2026-12-03 under WSL Ubuntu 24.04 (CUDA): 38 + 17 + 16 passed. Still to do on
MI300X: the same tests on gfx942 / gfx950 and a multi-GPU RCCL EP run.

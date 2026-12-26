# Kimi-K3.1-Pro All-Linear & Expert LoRA Contract (`all_linear_expert_lora`)

- **RFC / Issue:** [#924](https://github.com/RL-Align/RL-Kernel/issues/924) — Work Item `25` (`WS1 P1`)
- **Numeric Profile:** `k31-lora-v1`
- **Target Architecture:** `moonshotai/Kimi-K3.1-Pro` (69 KDA layers, 24 Gated DSA layers, layer-0 dense MLP, 92 MoE layers with 2 shared experts + 896 routed experts / top-16)

## 1. Unmerged Adapter Contract (No Base-Weight Merge)

Kimi-K3.1-Pro Phase A runs LoRA RL on a frozen MXFP4 base checkpoint. Merging BF16 LoRA adapters into quantized base weights introduces requantization drift and breaks train/rollout parity. Under `k31-lora-v1`:

1. **Frozen base weights are never touched:** `merge_into_base()` always fails closed with `BaseWeightMergeForbiddenError`.
2. **Exact two-step epilogue:**
   ```text
   h[m, r]   = BF16(sum_k FP32(x[m, k]) * FP32(A[e, r, k]))          (32-lane strided + lane 0..31 fold)
   d[m, n]   = sum_{r=0..R-1} FP32(h[m, r]) * FP32(B[e, n, r])       (strict ascending r order)
   out[m, n] = BF16(FP32(y_base[m, n]) + (alpha / R) * d[m, n])      (IEEE __fmul_rn / __fadd_rn)
   ```
3. **Batch & Permutation Invariance:** Every output row depends solely on its own input row and expert ID, guaranteeing `out(x[perm]) == out(x)[perm]` and decode `M=1` == prefill `M=N` bitwise parity.

## 2. Covered Target Families

| Family | Layer Scope | Targets | Adapter Shape |
| --- | --- | --- | --- |
| **KDA Attention** | 69 KDA layers | `q_proj, k_proj, v_proj, g_proj, o_proj` | `[r, in] / [out, r]` |
| **Gated MLA Attention** | 24 DSA layers | `q_a_proj, q_b_proj, kv_a_proj, kv_b_proj, o_proj, o_gate_proj` | `[r, in] / [out, r]` |
| **Dense MLP** | Layer 0 | `gate_proj, up_proj, down_proj` | `[r, in] / [out, r]` |
| **Shared Experts** | Layers 1..92 (2 shared) | `shared_gate_up_proj, shared_down_proj` | `[r, in] / [out, r]` |
| **Routed Experts** | Layers 1..92 (896 routed, top-16) | `routed_fc1, routed_fc2` | `[896, r, in] / [896, out, r]` or shared `[1, r, in]` |

## 3. CUDA Kernels (`csrc/cuda/lora/k31_unmerged_lora.cu`)

- `k31_lora_epilogue_add`: Fused `BF16(FP32(y_base) + scale * delta)` epilogue supporting BF16 or FP32 `y_base`.
- `k31_grouped_expert_lora_down`: Single-launch warp-per-`(m, r)` down projection across all 896 experts with deterministic 32-lane strided accumulation and ascending lane fold.
- `k31_grouped_expert_lora_up_add`: Single-launch up projection fused with residual epilogue using explicit `__fmul_rn` / `__fadd_rn`, achieving 0-bit diff against `grouped_expert_lora_up_add_reference`.

## 4. Autograd Backward and Adapter-Only Sync

- `_K31GroupedExpertLoraFn` provides exact deterministic FP32 backward `(dx, dA, dB)` with ascending expert/token reduction order.
- `K31LayerLoraBundle.export_sync_tensors()` and `from_sync_tensors()` validate adapter-only train -> rollout sync with zero unconsumed keys and verify bitwise train == rollout agreement after real optimizer updates.

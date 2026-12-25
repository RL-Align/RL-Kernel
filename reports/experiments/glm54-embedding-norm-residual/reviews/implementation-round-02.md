# Implementation code review — Round 2

| Field | Value |
| --- | --- |
| Work item | RFC #1388 row 12 `embedding_norm_residual` |
| Reviewer | 全新零上下文独立审阅（fresh general-purpose subagent，环境 `deepseek-flash` / effort `max`） |
| Review target | range `8d2aaa3d..8341d73a` (branch HEAD `8341d73a`), base `8d2aaa3d` |
| Inputs given | Task requirements + frozen design (`docs/architecture/glm54-embedding-norm-residual-design.md`, onepager) + code diff / changed files only |
| Outcome | **通过（0 阻断）— 按闭环规则立即冻结并停止，不吸收非阻断建议** |

## Reviewer report

## 阻断问题

无

## 非阻断建议

- `tests/models/glm_loop/test_embedding_norm_residual.py:3373-3520` 和 `:3566-3782`：CUDA 侧目前只覆盖单次 use 的全 active key（`test_cuda_rms_norm_glm_shape_and_canonical_layout` 的 masked 对比仍走 `rmsnorm_cuda` direct path，并非 canonical `keys=-1`），没有在 CUDA tensor 上运行 packed/padded/permuted/chunked、跨 chunk / 两次 visit 的 keys 归并、以及 NaN padding 的 canonical 排除；这些目前只在 CPU 侧通过 `_Glm54CpuCanonicalRMSNorm`/Python session 验证。建议在 H20 前补一个 H=6144 的 CUDA layout 矩阵 + multi-use keys + NaN padding 用例，确保实际 CUDA canonical 行折叠路径被覆盖。
- `tests/models/glm_loop/test_embedding_norm_residual.py:2841-2912`、`:3119-3164`：CPU 的 frozen 模式 dense/attention 链只断言 A/B 梯度有限、非零，未调用 `_ref_dense_chain(..., frozen=True)` / `_ref_attention_chain(..., frozen=True)` 做 reference 对比；只有 GPU frozen 分支做了精度对比（本机 skip）。建议在 CPU frozen 分支直接接入已有 reference，使 frozen A/B 正确性在无 GPU 环境下也被保护；同时 attention unfrozen（及 GPU dense unfrozen）可顺手补 `*_base`/`q_up` 无 grad 且值未变断言。
- `rl_engine/models/glm_loop/embedding_norm_residual.py:418-486`（以及 `:534-540`）：`_Glm54CpuCanonicalRMSNorm` 是在生产模块内新增的一整套 CPU canonical VJP（手写 `dx` 公式），设计 §4.2 只写了包装 `canonical_cuda_rmsnorm`；其虽复用 `shape_invariant_rstd`、session 与 `reduce_rows_fp32`，仍存在与 shared canonical/reference 漂移的维护风险。建议明确其仅作 CPU gold 参考（或移入测试侧），或在模块 docstring/R 项中显式登记为新增接口。
- `rl_engine/models/glm_loop/embedding_norm_residual.py:143-154`：`_validate_token_ids` 仅排除浮点/复数/bool，`torch.uint16/uint32/uint64` 会通过 dtype 检查，随后 `flat < 0`/`flat >= vocab_size` 直接抛 `NotImplementedError: "lt_cpu" not implemented for 'UInt16'`。建议用 `_SIGNED_INTEGER_DTYPES` 显式拒绝（或先把 `flat` 转 `int64` 再做范围检查），给出干净的 `TypeError/ValueError`。
- `tests/models/glm_loop/test_embedding_norm_residual.py:3182-3224`：`test_lora_padding_gating_dense_and_attention` 比较 T=6 padded 与 T=5 active-only 两条经过 LoRA GEMM 的链，并断言 `embedding/w_in/w_out` 梯度逐 bit 相等；但设计 §4.3.5 明确 LoRA/GEMM 链不承诺跨 M/layout 逐 bit，本机通过依赖 CPU BLAS 在 M=5/6 下逐行结果恰好一致，换 BLAS/平台可能变脆。建议核心逐 bit 断言改为 `masked` vs `unmasked`（同为 T=6）或仅在无 GEMM 的 row-wise 路径断言 bitwise，对 active-only 采用容差判定。
- `tests/models/glm_loop/test_embedding_norm_residual.py:2056-2155`、`:1956-2015`：shell 测试使用单位量级随机 BF16 hidden，`1e-5` 与 `1e-6` 的差异容易被 BF16 舍入与 elementwise 容差掩盖；建议增加小幅度（如 `1e-3`）hidden 的 shell 输出/梯度断言及 FP32 norm weight 的 shell 用例（与 A2 的敏感向量对齐）。另外 A5 提到 `residual_add` 的孤立 layout invariance，目前仅由 shell layout 测试间接覆盖，可补一个直接 `glm54_residual_add` 的 layout/padding 逐 bit 用例。
- 其他小项：`tests/...:3263-3271` 真实词表 GPU 边界 ids 未包含随机 id（设计 A1 提到）；`tests/...:1929-1949` `rms_norm` adapter 测试未像 `embedding` 那样校验 `kind/source_input/source_files`；`rl_engine/models/glm_loop/embedding_norm_residual.py:321-324` `glm54_canonical_embedding` 仅在默认 `forward_op` 路径拒绝 ROCm，显式注入 `forward_op` 时不会触发 `_reject_rocm`，可在入口无条件检查。

## 结论

通过：未发现阻断性问题。冻结契约中的 embedding/RMSNorm eps 与 cast、residual 单次舍入、logical-key/padding/NaN 排除、adapter 梯度与 frozen/unfrozen 边界实现与设计一致；本机实测 `tests/models/glm_loop/test_embedding_norm_residual.py` 41 passed / 12 skipped，相关回归 98 passed / 116 skipped，`ci/run.py layout` 40 passed / 1 skipped，ruff 与两条 CPU operator CLI smoke 均通过。H20/SM90 证据按设计 R8 仍为待运行项，文档与测试标记已如实标注，未发现伪造 GPU 结果。

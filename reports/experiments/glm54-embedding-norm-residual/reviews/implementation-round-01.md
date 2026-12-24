# Implementation code review — Round 1

| Field | Value |
| --- | --- |
| Work item | RFC #1388 row 12 `embedding_norm_residual` |
| Reviewer | 零上下文独立审阅（fresh general-purpose subagent，环境 `deepseek-flash` / effort `max`） |
| Review target | commit `afab17c2` (`feat(glm_loop): qualify GLM-5.4 embedding, RMSNorm, residual and adapter boundary`), base `8d2aaa3d` |
| Inputs given | Task requirements + frozen design (`docs/architecture/glm54-embedding-norm-residual-design.md`, onepager) + code diff / changed files only |
| Outcome | **不通过 — 5 阻断问题**（已修复，进入 Round 2 独立复审） |

## Reviewer report

## 阻断问题

1. `tests/models/glm_loop/test_embedding_norm_residual.py:2660-2909`（另有 `:2942-3183`、`:2737`、`:2751-2753`）
   - 问题：A5 的 LoRA 梯度链只在 CPU 以缩小尺寸运行（`hidden=32`、`intermediate=64/32`、`q_rank=16`、`o_in=64`），CUDA/H20 段（2942 行起）没有 dense/shared 与 attention LoRA 链测试。设计 §4.3.5/A5 明确要求“核心路径在 CPU reduced 尺寸和 H20 真实 shape 上都必须运行（纳入核心 0 skipped）”：dense/shared `6144→12288/2048→6144`，attention `6144→2048→16384→6144`（H20 用 T=32/64）。此外 `_run_attention_chain` 的 `q_rank=16` 与 `GLM54_LORA_RANK=16` 相同，缩小拓扑把 `q_lora_rank` 与 LoRA rank 混为一谈，即使接入真实 shape，也无法捕获把 `2048` 与 `16` 写反的 shape 错误。
   - 最小修复：在 `requires_cuda` 下补充真实 GLM 形状、小 T 的 dense/shared 与 attention 链测试（按 `ws1.json` 容差 + 同输入确定性，并关闭 TF32）；把 reduced attention 链的 `q_rank` 改成不等于 `GLM54_LORA_RANK` 的值（例如 32）并同步 `_ref_attention_chain`；无 GPU 时保持 skip 并在证据中列为未运行。

2. `tests/models/glm_loop/test_embedding_norm_residual.py:2912-2919`（对照 `:2746`、`:2755`、`:2494-2515`）
   - 问题：注释声称测试“designated padding row”，但 `_run_attention_chain` 中所有行都是 active key（`[[index,0] for index in range(T)]`），`dy_row0_scale=3.0` 放大的是 active 第 0 行；没有 padding 行、没有 `keys=-1`、也没有 masked/unmasked 对照。dense 链的 `dy_row0_scale` 参数完全未使用。设计 A5 负例与 §4.3.5 要求覆盖“padding 行非零 upstream 不应影响 A/B（canonical/active 过滤）”以及“padding 行非零 dy 且未 mask 时 A/B 变化（证明 gating）”，当前测试未保护该契约。
   - 最小修复：在两条链中增加带 padding 行（`keys=-1`）的用例：padding 上游置零/被 mask 时 A/B 梯度与 active-only 逐 bit 相同；padding 上游非零且未 mask 时 A/B 变化；保留当前 active 行测试但修正注释/命名或改为真实 padding 行。

3. `tests/models/glm_loop/test_embedding_norm_residual.py:2943-3013`（另见 `:2982-3013`）
   - 问题：设计 §4.3.2/A1 要求直接 SM90 反向覆盖固定 layout 下的确定性（重复两次逐 bit）、对 FP32 golden 的 `elementwise` gradient 容差对照，以及 SM90 前向 batch-slice 逐 bit。当前 `test_cuda_sm90_embedding_real_glm_shape` 只测前向边界 id；`test_cuda_sm90_embedding_direct_bf16_accumulation_vs_canonical` 只在一个缩小形状上断言 BF16 与 canonical 累加的差异，没有确定性重复、没有 FP32 golden 梯度精度对照，也没有 SM90 前向 batch-slice/布局测试。
   - 最小修复：补充 `requires_sm90_embedding` 测试：真实/缩小形状下两次运行直接反向逐 bit 相同；vs FP32 golden 按 elementwise gradient 容差报告 max_abs/max_rel；并对同批 token 的 batch slice 做 SM90 forward 逐 bit 对照。

4. `tests/models/glm_loop/test_embedding_norm_residual.py:1255-1278`、`:1566`、`:3094-3128`
   - 问题：设计 §4.3.3/A2 要求用 FP64 公式验证 `NativeRMSNormOp.forward_fp32`（按 `reduction` FP32 reference 容差 `atol=1e-4, rtol=1e-4`，避免用 BF16 容差掩盖 golden 问题），以及 mask 路径对 `_native_dw`/`masked_fill` 与 fill-mask 前后布局不变的验证。当前测试只做 BF16 candidate vs FP32 gold（使用 BF16 容差 `0.05/0.02`）；`:1566` 在 `weight_dtype=float32` 时仍用默认 BF16 容差比较 FP32 `dw`；`:3094-3128` 只比较 mask 路径与 clean/canonical 逐 bit，没有 `_native_dw`/`masked_fill` 与 fill-mask 布局不变断言。
   - 最小修复：增加独立 FP64 公式参考，用 FP32 容差校验 `forward_fp32` 输出；FP32 weight 的梯度比较显式传 `dtype=torch.float32`；补充 mask + `masked_fill` 参考及 fill-mask 前后布局逐 bit 测试。

5. `rl_engine/models/glm_loop/embedding_norm_residual.py:427-439`、`:459-466`、`:524-534`（共享侧同行为见 `rl_engine/ops/norm/canonical_rmsnorm.py:29-37`）
   - 问题：canonical RMSNorm 前向无条件 `session.register(...)`，反向仅在 `needs_input_grad[1]`（weight 可导）时 `submit_rows`。在 GLM LoRA 冻结 norm 配方（设计 A5 frozen 模式）或文档化的 `glm54_layer_shell(..., logical_keys=...)` 冻结 norm 用法下，会产生永不提交的 canonical use，随后 `session.validate_complete()` 抛 `RuntimeError: incomplete canonical submissions`（本地已复现：hidden 有梯度、norm weight 冻结时 `in=0/1, post=0/1`）。这使冻结 norm 的 canonical shell 无法完成 session 校验，且文档未声明 weight 必须 `requires_grad=True`。
   - 最小修复：仅在 `weight.requires_grad` 时注册/提交 canonical use；冻结权重在 `glm54_canonical_rms_norm` 中走非 canonical 的 row-wise norm 路径（或入口明确 fail-closed 并更新文档）；`glm54_layer_shell` canonical 分支按权重可导性选择路径，并补充冻结 norm + `logical_keys` + `validate_complete` 测试。

## 非阻断建议

- `rl_engine/models/glm_loop/embedding_norm_residual.py:408-476`：`_Glm54CpuCanonicalRMSNorm` 在 GLM 模块内新写了一套 RMSNorm 前向/反向算术和 32 宽规约，虽然仅 CPU 且测试通过，但设计 §4.2 要求接口“仅编排现有算子、只包装 `canonical_cuda_rmsnorm`”。建议复用 `NativeRMSNormOp`、`rmsnorm_dweight_rows_fp32` 及现有 `_rms_norm_backward_rows`，或明确将其定位为测试专用 CPU shim 并写入设计/文档，避免与共享实现漂移。
- `tests/models/glm_loop/test_embedding_norm_residual.py:3141`：`test_cuda_residual_add_and_shell_glm_shape` 只标 `requires_cuda`，但 `glm54_layer_shell` 在 CUDA 上需要 `_C.rmsnorm_forward/_C.rmsnorm_backward_dx`；在“有 CUDA 但未构建扩展”的环境会失败而不是如模块 docstring 所称“skip cleanly”。建议改为 `requires_cuda_rmsnorm`，或显式断言 fail-closed 行为。
- `tests/models/glm_loop/test_embedding_norm_residual.py:1339`：`assert mismatches == 3` 强依赖 PyTorch/CPU 的 BF16 舍入细节，跨版本/平台易脆；建议改为 `assert mismatches > 0` 并记录计数。
- 清理测试中的恒真/死代码：`:1836` 的 `assert torch.equal(weight, weight)`；未使用的 `_ref_lora_forward_bf16`（`:501`）、`_canonical_embedding_weight_map`（`:662`）以及 dense 链的 `dy_row0_scale`（`:2494`）。
- unfrozen 链测试（`tests/...:2680-2706`、`:2883-2899`）未显式断言 `embedding`/norm/各 A/B 梯度非零（仅靠与 FP64 reference 的容差间接保证）；建议补充 `int((grad != 0).sum()) > 0`，并增加 `out` 的重复运行逐 bit 断言。
- `docs/operators/glm54-embedding-norm-residual.md:112-119` 标题声明 R1–R11，但正文未逐项列明 R11（LoRA target/shape 来源）且 R10 仅间接提及；`:106-109` 引用的设计文档与 `reports/.../h20-*.md` 当前不在提交内，PR 合并时这些引用会悬空。建议逐项列出 R1–R11 的假设/待确认状态，并将 H20 命令与未运行清单直接写入提交文档或确保设计/证据文件随 PR 进入仓库。
- `rl_engine/models/glm_loop/embedding_norm_residual.py:352-360`、`:524-538`：`glm54_rms_norm`/`glm54_canonical_rms_norm` 用 `x.is_cuda` 分派，在 ROCm 上 `is_cuda` 也为真；虽然文档声明 ROCm 未验证，仍建议在 CUDA-only 路径显式拒绝 `torch.version.hip` 或补 HIP 说明，避免在 ROCm 构建意外走 CUDA 名称的 kernel。
- 建议补充 canonical embedding 的 width-3 visit keys 与 FP32 weight 用例、shell 阶段 `h_attn` 的显式捕获对照，以及文档中关于 `SM90EmbeddingOp` 直接反向 BF16 累加（R3）与 canonical FP32 路径区别的显式警示。
- 测试中的 `_accuracy` 会把 FP64 reference `.float()` 转成 FP32 后比较；若仍作为“vs FP64 reference”证据，建议保留 FP64 计算/报告以避免双重舍入掩盖误差。

## 结论

不通过。存在冻结设计明确要求但未实现的验收测试（A5 H20 真实 shape LoRA 链、A5 padding gating、A1 直接 SM90 反向/批次 slice、A2 FP64 golden 与 mask fill-mask），以及 canonical RMSNorm 在冻结 norm 权重下登记悬挂 session use 导致 `validate_complete()` 失败的实际行为缺陷。本地验证仅覆盖 CPU：新测试 `36 passed, 5 skipped`，基线回归 `98 passed, 116 skipped`，文档两条 CPU `check_operator` 冒烟与 `ci/run.py layout`（`40 passed, 1 skipped`）通过；H20/ROCm 未运行，文档已标注 H20 blocked，但上述缺失测试并非仅“未运行”，而是尚未实现。

## 处理记录（Round 1 → Round 2 前）

- B1：`_run_attention_chain`/`_ref_attention_chain` reduced `q_rank` 改为 `32`（不与 `GLM54_LORA_RANK=16` 冲突）；新增 `test_cuda_lora_dense_shared_chain_real_shape`（dense `I=12288` / shared `I=2048`，`H=6144`，`T=32`，frozen/unfrozen，TF32 off，vs FP32 reference + 同输入确定性）与 `test_cuda_lora_attention_q_a_proj_chain_real_shape`（`q_rank=2048`、`o_in=16384`、`T=32`，frozen/unfrozen）；GPU 测试均 `requires_sm90_embedding` + `requires_cuda_rmsnorm` 标记。
- B2：新增 `test_lora_padding_gating_dense_and_attention`：真实 padding 行 `keys=[-1,-1]`；zero/non-zero padding upstream 下 canonical embedding/norm 梯度与 active-only 逐 bit 相同；未 mask 非零 padding upstream 改变 dense/attention 链 A/B 梯度。删除伪 padding 敏感度断言与未使用的 `dy_row0_scale`。
- B3：新增 `test_cuda_sm90_embedding_direct_backward_determinism_and_accuracy`（两次直接反向逐 bit、FP32 golden elementwise gradient 容差、未使用行零梯度）；在 real shape 前向测试加入 batch-slice 逐 bit 对照。
- B4：新增 `test_native_rms_norm_fp32_gold_matches_fp64_formula`（FP32 reference 容差）；canonical RMSNorm FP32 weight `dw` 使用 `dtype=torch.float32`；CUDA RMSNorm 测试补充 `_native_dw` (`masked_fill`) 容差对照及 padded-left/right mask fill 前后逐 bit 不变；`_accuracy` 改用 FP64 比较。
- B5：`glm54_canonical_rms_norm` 在 `weight.requires_grad=False` 时走 row-wise `glm54_rms_norm` 前向/per-token dx 路径（不登记 dangling session use），`glm54_layer_shell` canonical 分支自然生效；新增冻结 weight canonical RMSNorm 与 frozen/mixed norm shell + `validate_complete()` 测试；补充文档说明。
- 非阻断中已吸收：删除恒真/未使用 helper 与 `dy_row0_scale`；`assert mismatches > 0`；CUDA residual/shell 测试标记改用 `requires_cuda_rmsnorm`；unfrozen 链补非零断言；显式 ROCm fail-closed；unfrozen 链确定性；`_accuracy` 保留 FP64 比较；R1–R11 文档清单补充。

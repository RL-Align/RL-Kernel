# GLM-5.4 row 12 `embedding_norm_residual` 零上下文审阅闭环摘要

| Field | Value |
| --- | --- |
| Issue / work item | [RL-Kernel #1388](https://github.com/RL-Align/RL-Kernel/issues/1388) · row 12 `embedding_norm_residual`（WS1 P1, CUDA first / ROCm next, Reuse / qualify） |
| 工作区 / 分支 | `/root/orca/workspaces/RL-Kernel/rlk-1388-12-embedding-norm-residual` · `feat/rfc1388-12-embedding-norm-residual`（base `origin/main` @ `8d2aaa3d`） |
| 审阅对象 | [`docs/architecture/glm54-embedding-norm-residual-design.md`](../../../../docs/architecture/glm54-embedding-norm-residual-design.md)<br>[`docs/architecture/glm54-embedding-norm-residual-onepager.md`](../../../../docs/architecture/glm54-embedding-norm-residual-onepager.md) |
| 审阅方式 | 每轮独立零上下文会话（fresh general-purpose subagent，继承环境 `deepseek-flash` / `CLAUDE_CODE_EFFORT_LEVEL=max`）；只提供任务原始要求与上述两份方案文件，不读仓库代码/测试/git 历史/其他文档/历轮审阅；只写本轮审阅记录；不修改方案/代码，不做 commit/push/PR/GitHub 操作 |
| 闭环规则 | 存在任一阻断即「不通过」；每轮只修阻断/重要问题并自检全文一致性；某轮 0 阻断「通过」则立即冻结并停止，不吸收非阻断建议改主稿；最多 5 轮 |
| 最终状态 | **Round 3 通过（0 阻断），方案已冻结；共 3 轮（≤ 5 轮）** |
| 本轮边界 | 仅方案设计与审阅；未修改实现代码、未 commit/push、未开 PR、未评论 GitHub；等待主人确认方案后再进入实现 |

## 轮次摘要

| Round | 记录 | 结论 | 阻断问题 | 处理 |
| --- | --- | --- | --- | --- |
| 1 | [`round-01.md`](round-01.md) | **不通过** | 4 项：B1 A2 `eps` 敏感度数值判据在 WS1 `reduction` BF16 容差下不成立（`x=1e-2` 的错误候选差 ~0.042/0.046 < 阈值 ~0.069）；B2 A5 LoRA 链把 `q_a_proj`(6144→2048)/`gate_proj`(6144→12288/2048) 输出直接接 `[T,6144]` residual，维度不匹配；B3 zero-init 梯度结论写反（`B=0` 应为 `dB≠0, dA=0`）；B4 logical key “同 key 跨 chunk 合并”与“重复 key 拒绝”自相矛盾 | 修复全部 4 项并自检一致性：改用 `x=1e-3`（gold≈0.3015；`eps=1e-6` 差≈0.4056、错误公式差≈0.6886，阈值≈0.0560）；LoRA 链改为 dense/shared MLP `gate/up/down` 回 H=6144 与 `q_a_proj`→`q_up` stand-in(2048→16384)→`o_proj`(16384→6144) 链；修正 zero-init 推导与用例；明确 canonical session 不查重、wrapper 单次调用 `validate_logical_keys` 拒绝重复 active key，跨 chunk/visit 必须不重叠划分，padding 全列 `-1` |
| 2 | [`round-02.md`](round-02.md) | **不通过** | 3 项：B1 LoRA/GEMM 链 per-token `d_hidden`/`dx` 要求跨 packed/padded/permuted/chunked 逐 bit，与 GEMM/M 相关性及文档自身说明矛盾；B2 两 visit `dw` 测试使用 “frozen norm 权重” 与 frozen 模式 `requires_grad=False`/`.grad is None` 矛盾；B3 核心 A5 LoRA 依赖 DeepGEMM 与 “核心/GPU 0 skipped” 及 skip 策略冲突 | 修复全部 3 项并自检一致性：逐 bit layout 仅限 row 12 自有 row-wise 路径（embedding/RMSNorm/residual/token-wise stub）与 canonical 参数梯度，LoRA/GEMM 链用 WS1 容差 + 同输入确定性；两 visit 测试明确使用测试专用 `requires_grad=True` 的 norm 权重、visit-major `(visit, sample, pos)` 左折叠参考；核心 LoRA 梯度改用纯 PyTorch pinned 公式（不依赖 DeepGEMM，纳入核心 0 skipped），`deepseek_v4.lora`/DeepGEMM 仅可选 cross-check |
| 3 | [`round-03.md`](round-03.md) | **通过（0 阻断）** | 无 | 按规则**立即冻结**：不再吸收 round-03 的 12 条非阻断建议修改主稿；建议保留在 `round-03.md` 供主人/实现阶段参考 |

## 审阅重点核对（Round 3 结论摘要）

- **覆盖完整性**：背景、验收点 A1–A7、现有代码基线/差距、与 row 03/04 衔接、接口与改动文件、测试设计（正反例、packed/padded/permuted/chunked、cast 点、梯度进入 adapter 路径、确定性与 layout 不变性）、H20 验证计划、PR 计划、风险 R1–R11、一页图均覆盖任务要求。
- **关键数值自洽**：`eps=1e-3` 敏感例数值、residual cast 序列（`BF16(1.0+2^-8)=1.0` vs 错误 FP32 跨层累加 `1.0078125`）、LoRA zero-init 期望、GLM projection shapes（`q_a_proj 6144→2048`、`q_b_proj 16384→2048`、`o_proj 6144→16384`、`kv_a_proj_with_mqa 576→6144` 等）、embedding 表 1.772 GiB BF16 / 3.545 GiB FP32、106 slots 分解均自洽。
- **诚实性**：明确本机无 GPU、未构建 `_C`，H20 结果未运行；不声称跨引擎 strict parity；ROCm 明确 pending；row 13/22/23/27/28 边界清楚。
- **一页图一致性**：与设计文档的背景/任务/方案、数值、cast、layout、LoRA 边界、H20 命令、PR 规则一致。

## Round 3 非阻断建议（未吸收进主稿，留待主人/实现阶段决定）

`round-03.md` 列出 12 条非阻断建议，均未修改主稿；概要包括：
1. A4 负例表述（“非零 padding 上游梯度必须改变 dweight” 与“启用 mask/keys=-1 后不贡献”的措辞需在实现/文档中澄清）。
2. Residual 契约权威性：显式 `BF16(FP32(a)+FP32(b))` 作为契约真值，`torch.add` 为候选实现并验证一致；R2 核对作为实现前置 gate。
3. Triton 在核心测试与可选 cross-check 的定位统一。
4. `glm54_rms_norm` fail-closed 与 CPU gold 选择语义。
5. canonical shell 的 shape/callback 契约。
6. 证据模板拆分 model revision 与 fixture/checkpoint。
7. raw-bit 比较 helper 与 NaN/`-0.0` 语义。
8. LoRA op class 容差映射与 rank/alpha 负例归属。
9. A5 链 (ii) 中 base/stand-in 非零作用的表述。
10. 直接 SM90 embedding 梯度判定的明确 pass/fail gate。
11. 一页图风险与 ROCm 措辞补充（H20 可用性、target shape、ROCm 退回 `F.rms_norm`）。
12. PR 分支表述与既有工作分支对齐。

## 未决问题 / 需主人拍板（详见设计文档 §6）

1. **R1**：row 04 设计文档已存在但实现未落地；padded layout/logical key schema 归属、`pad_token_id` 是否用官方 config `154820`、常量单一来源去重。
2. **R2**：GLM-5.4 上游（Miles/Megatron TE、SGLang）residual/cast/norm weight dtype 口径最终确认；建议作为实现前置 gate。
3. **R3**：`SM90EmbeddingOp` 直接反向 BF16 累加 vs canonical/Triton FP32 累加；训练/资格路径选择及是否允许修共享 backward。
4. **R4**：row 12 与 row 27 的 adapter 边界、LoRA target 覆盖范围（本行覆盖 `q_a_proj`/`o_proj` + dense/shared MLP gate/up/down）、纯 PyTorch test oracle 与 DeepGEMM cross-check 的接受度、LoRA op class 按 reduction 容差映射。
5. **R5–R7**：padding 非有限值、T=0/全 padding 行为、ROCm 资格承接（row 50/后续 PR）。
6. **R8–R11**：H20 环境/镜像/构建可用性（含 DeepGEMM 仅影响可选 cross-check）、共享常量/文件重叠、跨引擎 strict parity 范围限定、LoRA target shape 来源与剩余 targets 覆盖。

## 本轮产出与未做事项

- 产出：
  - 设计文档：`docs/architecture/glm54-embedding-norm-residual-design.md`
  - 一页图：`docs/architecture/glm54-embedding-norm-residual-onepager.md`
  - 审阅记录：`reports/experiments/glm54-embedding-norm-residual/reviews/round-01.md`、`round-02.md`、`round-03.md`、本摘要 `summary.md`
- 未做：未修改任何实现代码/测试/配置，未 commit、未 push、未开 PR、未评论 GitHub；未运行 H20/GPU 验证（本机无 GPU、无 CUDA `_C` extension）；所有 GPU 证据留待主人确认方案后的实现阶段执行。

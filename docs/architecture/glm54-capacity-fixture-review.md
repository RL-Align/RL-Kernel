# GLM-5.4 `capacity_and_fixture` 方案审阅记录与摘要（RFC #1388 work item 04）

本文件汇总方案设计阶段的零上下文独立审阅闭环。逐轮原始记录保存在
[`reports/experiments/glm54-capacity-fixture/reviews/`](../../reports/experiments/glm54-capacity-fixture/reviews/)。

## 审阅协议

- **审阅者**：独立 worker，模型 `deepseek-flash`（`--model deepseek,deepseek-flash`），reasoning effort `max`（`--effort max`）；每轮均为新建、无历史上下文的 worker。
- **输入范围**：仅提供任务原始要求（`/tmp/glm54_review_requirements.md`：RFC #1388 row 04 验收点、15-layer spec 与 GLM-5.4 公开结构事实、设计必须覆盖项、审阅输出格式与规则）以及三份方案文件：
  - [`docs/architecture/glm54-capacity-fixture-design.md`](glm54-capacity-fixture-design.md)
  - [`docs/architecture/glm54-capacity-fixture-onepager.md`](glm54-capacity-fixture-onepager.md)
  - [`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`](../assets/rfc/glm54/capacity-fixture-onepager.svg)
  明确要求不读取仓库实现代码、测试、git 历史或其他文件，不修改方案文件，只写审阅输出文件。
- **输出格式**：`## 阻断问题` / `## 非阻断建议` / `## 结论`（`通过` 或 `需要修改`）；存在任何阻断即 `需要修改`，0 阻断必须为 `通过`。
- **闭环规则**：最多 5 轮；每轮只修阻断/重要问题并自检全文一致性；**某轮结论为通过（0 阻断）立即冻结并停止，不继续吸收非阻断建议修改主稿**。

## 轮次摘要

| 轮次 | 时间（CST） | 审阅 worker（dispatch / task） | 阻断 | 非阻断 | 结论 | 记录 |
| --- | --- | --- | ---: | ---: | --- | --- |
| Round 1 | 2026-12-24 18:27 | `ctx_ca4b27ba5e59` / `task_a8daaddf3a4b` | 6 | 8 | 需要修改 | [`round-01.md`](../../reports/experiments/glm54-capacity-fixture/reviews/round-01.md) |
| Round 2 | 2026-12-24 18:38 | `ctx_d72ca2ed9058` / `task_33b8278fe2ce` | 0 | 12 | **通过** | [`round-02.md`](../../reports/experiments/glm54-capacity-fixture/reviews/round-02.md) |

**审阅闭环结果**：共 **2 轮**（未超过 5 轮上限）；Round 2 结论为 **通过（0 阻断）**，主稿自 Round 2 起冻结；剩余 12 条非阻断建议未再改主稿，留待实现阶段按需参考。

## Round 1 阻断问题与修复摘要（均已落入 Round 2 冻结稿）

1. **B1 `CapacityReport` 示例重复计入 KV/top-k**：原示例把 8,192-token 的 KV+top-k 合计 `1.354` 放进 `kv_cache` 同时再列 `indexer_topk: 1.188`，且混用 8,192-token KV 与 16×4,096 replay 口径。
   - 修复：§4.7.4 拆分为 `kv_cache: 0.167` 与 `indexer_topk: 1.188`（互不重叠），场景显式记录 `kv_tokens`、`replay.responses/replay_tokens/placement`、`base_copies`、`trainer_present`；组件求和与 §4.7.3 一致，并在 `test_capacity.py` 强制断言。
2. **B2 tiny CPU reference 的 expert ID 范围与 tiny 配置矛盾**：tiny `n_routed_experts=4`，断言却写 `[0,16)`，并混淆 16 个 MoE slots 与 16 个 experts。
   - 修复：§4.5/A2 改为通用断言 `0 <= id < n_routed_experts`（15-layer `[0,16)`；tiny `[0,4)`），明确 tiny 反例 ID=4/15 必须失败；source expert mapping 采用通用公式 `floor(e × source_experts / fixture_experts)`，tiny 用 `(8,4)→[0,2,4,6]` 独立验证。
3. **B3 确定性 seed 公式遗漏 `seed` / `BASE_SEED`，format 参与 seed 未定义**：原公式不含 seed 参数，且 bf16/mxfp8 从不同随机源生成。
   - 修复：§4.3.3 公式改为 `sha256(f"{seed}:{schema_version}:{tensor_name}")`，公开参数 `seed: int = BASE_SEED = 20261224` 与 CLI `--seed` 生效；seed 不含 `format`，bf16/mxfp8 从同一套逻辑 FP32 源值派生（BF16 RNE cast / MXFP8 复用同一源量化）；manifest 记录 `seed`、`seed_policy`，并增加同 seed 顺序不变、不同 seed 不同、双格式共享逻辑源的测试。
4. **B4 indexer schema 清单漏列 `k_norm.bias`，计数/参数量与形状段不一致**：表中每 full 层 5 个 tensor、参数 56,231,424，但形状段只列 4 个名称。
   - 修复：§4.3.1 明确每 full 层 5 个 indexer tensor = 2 q-weight（`wq_b`、`wk`）+ 3 unquantized（`weights_proj`、`k_norm.weight`、`k_norm.bias [128]`），6 full 层共 30/12/18、参数 `6×9,371,904=56,231,424`；`k_norm.bias` 纳入 109 unquantized 与 `modules_to_not_convert`，schema 测试断言分组计数与参数。
5. **B5 LoRA adapter 目标模块集合未定义**：`210 tensors / 20,782,080 params / 41,564,160 B` 只对应一个未说明的目标子集。
   - 修复：§4.7.1 显式列出 105 模块/210 tensors：attention 每层 `q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`o_proj`（排除 `kv_b_proj`；15×4=60），dense MLP `gate/up/down`（3×3=9），shared expert `gate/up/down`（12×3=36）；给出每类 A/B 形状与参数推导（合计 20,782,080 params / 41,564,160 B），routed experts、`kv_b_proj`、indexer、router、gates frozen；`test_capacity.py` 从 config/target 集合推导并断言。
6. **B6 预算输出契约缺 host RAM / storage / sync，状态词表不一致**：`CapacityReport` 只有 HBM 相关字段，且 §4.6.2 的 `pass/pending/blocked` 与 §4.7.4 的 `fits/tight/blocked/pending` 冲突。
   - 修复：§4.7.4 将 `CapacityReport` 扩展为 `hbm / host_ram / storage / sync` 四个结构化维度（HBM 内拆出 KV/top-k/replay/activation 等互不重叠组件；host RAM、storage、sync 均有字段与单测），定义 `verdict ∈ {fits, tight, blocked}` 与显式阈值（`fits ≤ safety_limit − 1 GiB`、`tight` 到 95% nominal、`blocked` 超出或必需输入缺失），`requires_measurement`/`missing_inputs` 区分估算待测；H20 实测使用独立 `ValidationReport` 的 `status ∈ {pass, pending, blocked}`。H20 场景表按统一组件与训练态状态重算为 S2 36.17、S3 37.60、S4 61.47、S5 80.45 GiB（S5 按 1 GiB margin 判 `tight`），并明确 `topk_slots=19` 保守口径与 `producer_slots=6` 敏感度、activation 预留假设与阈值。

Round 1 非阻断建议中已吸收的重要项（随阻断修复一并落入冻结稿）：indexer top-k 19-slot 口径说明；activation/workspace 假设与敏感度；S3/S4 补入 trainer optimizer/grad；`modules_to_not_convert` 的 module 前缀 + bias 全名语义与 109 项展开；`verify_weights` 传入前过滤 `_scale_inv`；`validate_fixture` 增加 finite/NaN 与缺失 build report 失败；一页图磁盘/SVG 文案与空 panel 清理。

## Round 2 结果与后续处理

Round 2 结论为 **通过（0 阻断）**。审阅者列出 12 条非阻断建议，主题包括：表格舍入合计说明与测试容差；`blocked` 的“必需输入缺失”与 `missing_inputs`（待测项）区分；`--formats both` 的 `DIR/bf16`、`DIR/mxfp8` 目录布局与单格式 `validate_fixture(root)` 衔接；host RAM 中 replay buffer / 单 tensor FP32 峰值（embed/lm_head ~3.81 GB）推导；`sliced` 模式增加 source slice 逐 tensor 内容比对；E4M3/U8 使用字节级比较与 E8M0 code 255 校验反例；routing replay 若含权重时的口径；FP32 router 指计算精度还是存储 dtype 的官方 header 核对；`capacity.py` 公共签名/CLI scenario/measured override schema 与“四个结构化维度/六个预算量”措辞统一；storage 中 `total_payload_gb` 含 metadata/round-trip 临时空间拆分；一页图 SVG 长行溢出风险；以及 manifest 同名关系、`fixture_manifest.json` 与 `fixture_build_report.json` 的 hashes 发布方式、tiny 维度表补“其余同 15-layer”、row 04 不声称 full-model parity 的声明等小项。

按任务规则，**Round 2 通过后立即冻结主稿，不再吸收非阻断建议修改设计/一页图**；上述建议留待实现阶段按需吸收。

## 当前结论

- 方案覆盖 RFC #1388 work item 04 全部验收点与产出物要求；共完成 2 轮零上下文独立审阅（`deepseek-flash` / effort `max`）：Round 1「需要修改」（6 阻断 / 8 非阻断）→ Round 2 **「通过」（0 阻断 / 12 非阻断）**。
- 主稿自 Round 2 起冻结；未决事项（需主人/维护者确认）详见设计文档 §5（synthetic weights、15-layer source layer/indexer pattern、expert 选择、vision/NextN、磁盘/权重来源、与 01/03 字段与合并节奏、H20 拓扑等）。
- 本轮未修改实现代码、未 commit、未 push、未开 PR、未评论 GitHub；等待主人确认 §5 事项后进入实现。

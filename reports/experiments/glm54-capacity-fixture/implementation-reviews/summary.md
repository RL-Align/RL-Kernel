# GLM-5.4 `capacity_and_fixture` 实现代码审阅记录与摘要（RFC #1388 work item 04）

本文件汇总实现阶段的零上下文独立代码审阅闭环。逐轮原始记录保存在本目录
[`round-01.md`](round-01.md) – [`round-04.md`](round-04.md)。冻结设计文档与设计阶段审阅摘要位于
`docs/architecture/glm54-capacity-fixture-design.md`、`glm54-capacity-fixture-onepager.md`、
`glm54-capacity-fixture-review.md`（设计阶段 Round 2 已冻结，本轮未修改）。

## 审阅协议

- **审阅者**：独立 worker，模型 `deepseek-flash`（`--model deepseek,deepseek-flash`），reasoning effort `max`；
  每轮均为新建、无历史上下文的 worker。
- **输入范围**：任务原始要求（RFC #1388 work item 04 验收点 A1–A8、冻结设计约束与 §5 R1–R13 待确认项）、
  冻结设计三份文件、当前实现 commit 的 diff 与 13 个改动文件。明确禁止读取历史审阅记录、无关仓库文件/git 历史，
  禁止修改代码、测试、设计文档、manifest 或 git 状态；仅允许写本轮审阅记录。
- **输出格式**：`## 阻断问题` / `## 非阻断建议` / `## 结论`（`通过` 或 `需要修改`）；
  存在任何阻断即 `需要修改`，0 阻断必须为 `通过`。
- **闭环规则**：最多 5 轮；每轮只修阻断/重要问题并自检一致性；某轮结论为通过（0 阻断）立即冻结停止，
  不为非阻断建议继续修改实现。

## 轮次摘要

| 轮次 | 审阅 commit | 审阅 worker（dispatch / task） | 阻断 | 非阻断 | 结论 | 记录 |
| --- | --- | --- | ---: | ---: | --- | --- |
| Round 1 | `54985930` | `ctx_14c525297aba` / `task_43566643eb62` | 3 | 14 | 需要修改 | [`round-01.md`](round-01.md) |
| Round 2 | `01925204` | `ctx_38f1296df6cb` / `task_6e3d5612cd8e` | 3 | 10 | 需要修改 | [`round-02.md`](round-02.md) |
| Round 3 | `9c0095f9` | `ctx_d97beb1a5842` / `task_3086e7022ddb` | 2 | 12 | 需要修改 | [`round-03.md`](round-03.md) |
| Round 4 | `2f32f9cf` | `ctx_6a18215120b5` / `task_ad7ef2e6faab` | 0 | 9 | **通过** | [`round-04.md`](round-04.md) |

**实现审阅闭环结果**：共 **4 轮**（未超过 5 轮上限）；Round 4 结论为 **通过（0 阻断）**，
实现自 commit `2f32f9cf`（当前 HEAD）起冻结；Round 4 的 9 条非阻断建议未再改实现（按规则冻结）。

## 各轮阻断问题与修复摘要

### Round 1（commit `54985930` → 修复 commit `01925204`）

1. **sliced `verify_files` 失败返回值被忽略**：`_verify_source_files` 原先只把异常视为失败，对 `False` /
   `{"verified": False}` / `{"ok": False}` 等返回值仍硬编码 `verified=True`。
   修复：显式解释成功/失败返回约定并 fail-closed，增加 fake row 01 失败/成功回归测试；失败时关闭 source stack。
2. **`ValidationReport` 未传播 analytic `blocked`**：`build_validation_report` 可在内嵌 `CapacityReport` 为
   `blocked` / 缺场景输入时仍返回 `status="pass"`。
   修复：将 analytic `verdict == "blocked"`、`blocking_issues` 与 `scenario.*` 缺失输入并入
   `blocking_reasons` / `missing_inputs`，增加反例测试。
3. **activation 未实测状态未进入 `requires_measurement`**：提供其余 measured override 但缺
   `activation_workspace_gib` 时曾返回 `requires_measurement=false`、`missing_inputs=[]`。
   修复：measured HBM 峰值已提供而 activation 仍为假设时报告 `h20_measured_activation` 并保持
   `requires_measurement=true`；提供 activation override 后才清零。S3 无 measured 时仍与设计示例一致
   （`h20_measured_hbm`、`h20_measured_host_ram`、`sync_timing` 3 项）。

### Round 2（commit `01925204` → 修复 commit `9c0095f9`）

1. **sliced 来源验证可被部分/伪成功结果通过**：`verify_files` 返回文件列表未要求覆盖全部请求文件；
   `{"status": "ok"}` 等 status 字段被误当文件名；未把 source `config.json`/index 纳入验证；
   source 身份字段未校验。
   修复：请求文件包含全部 shards + `config.json` + `model.safetensors.index.json`，强制覆盖检查；
   识别 `status`/`state` 字段并 fail-closed 处理未知状态；manifest 记录 `requested_files`，校验
   `repo`/`release`/`revision` 非空与 `verified_files` 覆盖 `requested_files`；增加部分覆盖/status 反例。
2. **`load_fixture` manifest 校验不完整**：篡改 `layout`、`seed_policy`、provenance、缺失 source 块等可静默加载；
   损坏字段类型可能抛 `TypeError`。
   修复：`_load_manifest_checked` 补齐 `layout`、`seed_policy`、synthetic/source 互斥、sliced source 完整校验、
   字段类型检查（统一 `FixtureError`）与 slot row 严格类型校验；增加 load 反例测试。
3. **full 15-layer 合成生成器峰值 host RAM 超 8 GiB 预算**：FP32 out-of-place 缩放叠加前一 shard 的
   BF16 ~1.8 GiB tensor，峰值估算 ~8.86 GiB。
   修复：`generate_logical_fp32` 改原地缩放；`_write_sharded_fixture` 在生成大 unit 前按预测输出字节预 flush；
   新增保守峰值估算器 `estimated_synthetic_peak_bytes/gib`（full bf16/mxfp8 均 < 6.5 GiB tensor 级，8 GiB 预算含
   进程开销）并在容量报告 notes 与测试中体现；tiny golden 逐字节不变。

### Round 3（commit `9c0095f9` → 修复 commit `2f32f9cf`）

1. **sliced `validate_fixture(check_weights=False)` 必然误判失败**：`require_hashes=True` 时
   `tensor_hashes` 初始化为空 dict 但未填值，与 `sliced_source_hashes` 比较必然不等。
   修复：仅在 `require_hashes and check_weights` 时初始化并填充 hash map，否则传 `None` 跳过逐项比较；
   增加 sliced 两种格式 + `check_weights=False` / `require_hashes=False` 回归测试。
2. **row 03 `verify_weights` mapping 返回值 fail-open**：`{}`、`{"verified": false}`、`{"errors": [...]}` 等会被当作通过。
   修复：改为 fail-closed 解释（接受 `None`/`True`/显式成功或已知 status 字段的成功 mapping、空列表；
   拒绝 `False`、不成功 status 字段、失败诊断、空/未知 mapping 与其它类型），增加 fake row03 结果矩阵测试。

### Round 4（commit `2f32f9cf`）

- **阻断问题：无。**
- 结论：**通过**，实现冻结。9 条非阻断建议（`SchemaStats.e4m3_bytes` BF16 语义、部分畸形 JSON 非
  `FixtureError`、tiny 序列 `input_ids` 静默 cast、capacity provenance 词表、`remap_plan` 位置参数兼容、
  CLI 组合/异常提示、slow 测试磁盘提示、可选覆盖、清理项）按规则未再修改，详见
  [`round-04.md`](round-04.md)。

## 最终验证（commit `2f32f9cf`）

- `python3 -m pytest tests/models/glm_loop -q` → **75 passed, 1 skipped**
  （skip 为显式 `RLK_RUN_GLM54_FULL_FIXTURE=1` 的完整 15-layer 慢测；需 ~80+ GB 磁盘）。
- `python3 -m pytest tests/runtime/test_layout_compatibility.py tests/build -q` → **40 passed, 1 skipped**。
- `python3 ci/run.py layout` → 退出码 0（40 passed, 1 skipped）。
- `ruff check` → All checks passed；`ruff format --check` → 11 files already formatted。
- tiny CLI 冒烟：`build --tiny --formats both`、`validate --roundtrip`（bf16/mxfp8 roundtrip bitwise 相等）、
  `budget --format bf16 --device-gb 96 --json`（S3 verdict `fits`, 37.597 GiB）均通过（亦由
  `test_cli_tiny_build_validate_roundtrip` 覆盖）。
- 未执行：完整 15-layer fixture 生成/roundtrip（无 ≥100 GB 临时盘，未伪造）；H20 实测（无 GPU）；
  `pre-commit`/`mypy`/`black`/`isort`（环境未安装且无网络）；与 row 01/03 真实依赖模块的联调
  （PR #1401/#1407 尚未合入，本 base 使用自动检测的 compat fallback，接口按冻结设计对齐）。

## 待主人/维护者确认事项（设计 §5 R1–R13，本轮按设计默认假设实现）

- **R1** 默认 synthetic weights（manifest/README/shard metadata 明确标记 `synthetic-v1`，不冒充官方）；
  sliced 模式需 row 01 `verify_files`，默认拒绝未验证/未覆盖来源。
- **R2** layer map `0–6→0–6`、`7–10→27–30`、`11–14→55–58`；**R3** indexer full 0,1,2,6,10,14；
  **R4** expert `floor(e×256/16)=16e`；**R5** text-only、`num_nextn_predict_layers=0`、无 vision。
- **R6** 存储 ~40.7 GB、建议 ≥100 GB；**R7** gate config `loop_damp_gates.*` ↔ shard
  `loop_region_gate_1_*`、`_scale_inv` 命名；**R8** tiny reference 仅 topology/remap/loader/scale +
  stand-in attention/router（数值 oracle 留 row 08/24/25）。
- **R9** unquantized 全部先按 BF16 建模（FP32 router 为计算精度假设，官方 header 例外需按 pin 调整）；
  **R10** #1401/#1407 合并后按最终接口重跑测试/重算 manifest（兼容层会自动切换到真实模块）；
  **R11** synthetic MXFP8 使用 `mx_format` frozen block-32 规则，不声称与官方 release codes 等价。
- **R12** H20 1 卡 96GB 未实测：S2/S3/S4 解析 fits，S5 解析 tight（~80.45 GiB，余量 ~0.016 GiB），
  native smoke 拓扑/实际 RAM/磁盘需 H20/row 05 确认；**R13** synthetic loop gate 非零小权重/零 bias。
- 其余未决项见设计文档 §5；实现审阅无遗留阻断问题。

# Wan `attention_fa4` 方案零上下文审阅记录（RFC #1352 row 12）

| 项目 | 内容 |
| --- | --- |
| 审阅对象 | `docs/architecture/wan-attention-fa4-design.md`、`docs/architecture/wan-attention-fa4-onepager.md` |
| 审阅方式 | 每轮启动独立零上下文审阅者（新会话，仅提供任务要求 + 两份方案文件；不读取仓库代码/测试/git/历史审阅记录） |
| 审阅模型 / effort | `deepseek-flash` / `max`（Orca worker start `--model deepseek,deepseek-flash --effort max`） |
| 审阅输出格式 | `## 阻断问题` / `## 非阻断建议` / `## 结论`（`通过` 或 `需要修改`） |
| 轮次上限 | 最多 5 轮；修复阻断或重要问题后复审 |
| 原始记录 | `reports/experiments/wan-attention-fa4/reviews/round-01.md`、`round-02.md`、`round-03.md` |
| 最终状态 | **3 轮完成；Round 2、Round 3 结论均为 `通过`，无未解决阻断问题**；Round 3 后未再修改方案，剩余非阻断建议留待实现阶段吸收 |

---

## 1. 轮次摘要

### Round 1 — 结论：`需要修改`

- **阻断问题 2 项**：
  1. **B1（A6 / §4.4.2 / §4.4.4）**：shared text K/V 的 batch 梯度断言在数学上不成立。若多个样本共享同一 K/V leaf（`expand` / 参数共享），`dK/dV` 是跨样本梯度求和，不可能与 `B=1` 单样本逐 bit 相等；且 batch 重排可能改变跨样本 FP32 累加位模式，与“逐 bit 相等 + 打乱顺序”要求矛盾。方案未定义 “shared” 是共享存储还是独立副本。
  2. **B2（§4.4.1 / §4.4.2 / §4.5）**：32,760 长度验证证据链不自洽。§4.4.1 声称由 A5/A6 覆盖，但 A6 矩阵未列 32,760；精度矩阵最高 2,048（9,360 仅可选），32,760 cross 精度可选；forward+backward exact repeat 归属写成 “pytest 或 GPU 脚本”，存在两边都未强制覆盖的缺口；缺少 32,760 的可执行正确性路径。
- **非阻断建议 7 项**：9,360 self 精度改为必跑；benchmark 峰值内存按模式独立 reset；补充 split-KV 运行时 provenance 依赖与更多字段负例；核对 core 接口/provenance 字段与 eager/lazy 初始化；补充非连续输入/`lse`/`readback`/混合 dtype/负控制；缩放需在 BF16 cast 前；`core` 注入边界。

**Round 1 后修复（已全部落入 Round 2 方案）**：

- **B1 修复**：A6 明确限定为“batch tensor 中每样本拥有独立 K/V 行”（值可相同但独立存储）；§4.4.4 拆分两类语义：独立行逐 bit 比较 `out/dQ/dK/dV` 与 batch 重排；真正共享同一 leaf 的 `dK/dV = Σ_i dK_i` 不做单样本逐 bit 断言，明确不纳入本接口逐 bit 声明；cross shared 值场景通过复制为独立行覆盖；§5 增加 R11 记录该语义边界待确认。
- **B2 修复**：新增 query-chunked FP32 reference（`rl_engine/validation/operators/wan_attention_fa4.py`，chunk=256，逐块手工计算并 FP32 累积 `dK/dV`，先与 `NativeAttentionOp.forward_fp32` 在 self 与 `Sq != Skv` 小形状对拍）；32,760 self/cross 均纳入精度检查；新增**唯一必跑 GPU 资格命令** `benchmarks/operators/attention/benchmark_wan_attention_fa4.py --qualify`，统一承担 32,760 六形状 accuracy（含 `out/dQ/dK/dV`）、forward+backward exact repeat、alone-vs-batch、时间/峰值显存并输出 JSON；pytest 覆盖契约/负例/边界/fixture；9,360 self 精度改为 pytest 必跑。
- **非阻断建议吸收**：A6 语义边界写入 R11；benchmark 内存按 fwd / fwd+bwd 分别 reset 并记录 baseline；R2b 增加 split-KV provenance 字段依赖；补充缺失/畸形/`fallback_reason`/`merge_order`/`accum_dtype`/`downcast_at`/`fa_api_source`/`attention_backend`/`production_ready`/`native_attention_arithmetic` 等负例；R6 明确默认 `__init__` 立即构造并 fail-fast、模块级 lazy、`readback()` 语义、`core` 为 test hook；补充非连续输入、`lse`、`readback`、混合 dtype、阈值负控制、`no_grad` vs 带 grad out 逐 bit；明确缩放发生在 FP32 cast 前并记录常量/标定规则；记录 core 实际签名/provenance 字段供实现第一步核对。

### Round 2 — 结论：`通过`（无阻断问题）

- 逐项核对确认 A1–A9、测试正负例与数值/逐 bit 口径、H20 验证计划、PR 计划、风险确认清单完整，B1/B2 已修复。
- **非阻断建议 8 项**：计时协议 “alternating rounds” 与计时对象口径；cross 32,760 reference 口径统一并加强 chunked helper 对拍（含 `Sq != Skv`）；A6 共享 K/V 边界写入确认清单；`split_kv=None` 显式归一化并核对 `lse` 布局；注入 core 静态属性缺失/`bool` 伪装 `int` 负例与 provenance 严格类型；固定 `torch.set_float32_matmul_precision("highest")`；计时/峰值前清理前序临时对象并说明 baseline；补充 `lse` 逐 bit 重复与设计文档归档位置。

**Round 2 后修订（Round 3 方案）**：

- 计时协议明确 3 个 alternating 轮次（每轮内 fwd/fwd+bwd 交替各测一次），报告各自 median；计时对象明确为 `WanAttentionFA4` wrapper 调用（含输入校验与 provenance 校验，不含输入分配/`grad_out` 生成）；内存峰值按模式独立 `empty_cache` + `reset_peak_memory_stats`，记录 `baseline_allocated` 与 peak-baseline 口径。
- cross 32,760 行删除 materialized 备选歧义，统一 chunked；chunked helper 对拍形状加入 `Sq != Skv`（如 `1024×512`、`129×512`）及 FP32 `1e-4/1e-4` 对拍；保留 materialized cross 32,760 作为可选独立交叉校验（非替代）。
- §5 增加 R11（A6 共享 K/V 语义边界待确认）；§6 确认清单加入 R11。
- `split_kv=None` 显式归一化为 `SplitKVSpec.disabled()`；核对项加入 `lse` 布局 `[B,H,Sq]`/FP32。
- 负例补充 core 属性缺失、`num_splits=True`、`deterministic_backward=1`、provenance `num_splits=True` 等 `bool` 伪装；`lse` 加入 exact repeat 与 finite 检查。
- fixture 增加 `torch.set_float32_matmul_precision("highest")`（可用时）并恢复；PR 文件列表增加共享验证 helper 与设计/审阅文档归档说明。
- one-pager 同步更新：chunked reference、`--qualify` 唯一必跑命令、A6 独立 K/V 行语义、待确认事项加入 A6 边界。

### Round 3 — 结论：`通过`（无阻断问题）

- 对照 A1–A9 与任务覆盖项全部通过，无自相矛盾、曲解验收点或遗漏项；明确“无需复审；实现阶段若调整 provenance 假设、chunked reference 口径或 A6 边界可再触发复审”。
- **非阻断建议 6 项（留待实现阶段吸收，未再修改方案）**：
  1. 实现 PR 中固定一次“与实际安装 FA4 / vLLM compat provenance 对表”的记录；静态守卫、结果校验、fake op 负例共用同一组字段名与严格类型（尤其 `bool`/`int`）。
  2. 共享 K/V leaf（`expand`/broadcast）场景可补 `out`/`dQ` 与单样本逐 bit 一致、聚合 `dK/dV` 与固定顺序/FP32 reference 数值检查。
  3. 为 `_assert_bits` 增加负控制（`+0`/`-0` 或单 bit 扰动必须判不等），并为“模拟非确定性 backward（重复/batch 重排产生不同位模式）”增加 harness 负例。
  4. 明确 chunked FP32 reference 的 backward 逐块手工计算并释放中间 scores/probabilities（避免普通 autograd 在 128 个 chunk 上保留计算图导致显存回到 ~96 GiB 量级）；JSON 记录最终 chunk 大小与参考计算峰值显存；统一 onepager `chunk=256` 与 design “建议/可调”表述。
  5. 补充 `forward_with_lse` 与 `__call__` 的 `out` 逐 bit 相等断言；32,760 `repeat_equal` 如成本允许覆盖新建 wrapper/core 实例或在 JSON 标注同实例；证据 JSON 记录 `ws1.json` 路径/版本或 contract hash。
  6. `core` 注入 hook 边界措辞：静态/返回字段不一致会被拒绝；生产路径可要求 `isinstance(core, StrictFlashAttention4Core)`（测试用真实 core + fake op 或受控子类），避免文档承诺超出字段校验能提供的保证。

---

## 2. 结论摘要

| 轮次 | 结论 | 阻断问题 | 非阻断建议 | 处理 |
| --- | --- | ---: | ---: | --- |
| Round 1 | 需要修改 | 2（B1 shared K/V 语义、B2 32,760 证据链） | 7 | 全部修复/吸收后进入 Round 2 |
| Round 2 | 通过 | 0 | 8 | 重要/易改项已吸收为 Round 3 方案；进入 Round 3 确认 |
| Round 3 | 通过 | 0 | 6 | 方案定稿；非阻断建议留待实现阶段吸收 |

- **审阅闭环结果**：共 3 轮（未超过 5 轮上限）；无未解决阻断或分歧；最终方案状态为 **通过，等待主人/维护者确认 §5 待确认事项后进入实现**。
- **未决事项**：§5 R1（FA4 包/H20 兼容）、R2（deterministic backward 实际行为与验收口径）、R2b（split-KV provenance 字段/口径）、R5（chunked FP32 reference 接受度）、R6（模块位置/共享 core 守卫/初始化时机）、R7（benchmark 形状/B=1 口径）、R8（H20 可用性）、R11（A6 共享 K/V 语义边界）。这些属于环境/口径确认，不构成方案阻断。

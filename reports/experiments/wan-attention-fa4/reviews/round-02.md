# 零上下文审阅 · Round 2

审阅依据：任务要求 + `docs/architecture/wan-attention-fa4-design.md` + `docs/architecture/wan-attention-fa4-onepager.md`

## 阻断问题

无。

逐项核对结果（仅基于任务要求与两份方案文件）：

- **背景与范围**：§1 说明了 row 12 要验证的内容（strict profile 下 rollout/trainer 逐 bit 一致、attention 走 RL-Kernel strict 实现且不能静默回退）及其在 Wan 2.1/2.2 中的位置（12/24 heads、head_dim 128、MHA、non-causal、BSHD、Q/K 预处理边界、I2V/14B/ROCm 范围外），与任务要求一致。
- **issue row 12 验收点**：A1（non-causal self-attention，12/24 heads）、A2（cross-attention，512/1,024 text tokens，允许 `Sq != Skv`）、A3（strict FA4 core + deterministic backward）、A4（out 与 dQ/dK/dV 数值检查）、A5（exact repeats，原始比特）、A6（alone vs in batch 逐 bit 一致）、A7（32,760 tokens 时间与峰值显存）、A8（split-KV on 与 nondeterministic backward 拒绝）、A9（阈值与 bitwise 适用边界）均有明确口径，未遗漏或曲解 issue 原文；A6 对“共享同一存储/参数的 K/V 跨 batch 求和”的语义边界说明诚实且技术上成立，不作为缺陷。
- **方案可实现性与自洽性**：§3 给出现有 strict FA4 core 位置、可复用/需改动文件与接口；§4.1–4.3 给出 wrapper 接口、输入契约、fail-closed 规则、执行流程、provenance 二次校验与上下游接口；明确不写新 kernel、不 fallback、复用 `StrictFlashAttention4Core`；对基线签名/provenance 字段要求实现第一步核对，未作未经证实的断言。
- **测试设计**：§4.4 正例（边界/fixture/32,760 全形状 self 与 cross）、负例（split-KV fixed/auto、deterministic=False、core 属性动态改写、provenance 逐字段破坏、无 fallback、输入契约、非连续输入、`lse` 行为）、数值口径（WS1 attention BF16 `atol=5e-2, rtol=2e-2`、FP32 reference 全程禁用 TF32/autocast、输入与 grad_out 在 BF16 cast 前缩放到 RMS≈1、32,760 用 query-chunked FP32 reference 且先在中小形状对拍）齐全；逐 bit 比较使用 `int16/uint16` 视图区分 `+0/-0`；exact repeats 与 alone-vs-batch 覆盖前向与三个梯度、同一实例与新建实例、batch 重排；32,760 accuracy/repeat/batch/timing 唯一归属 `benchmark_wan_attention_fa4.py --qualify`，不存在 pytest 与脚本二选一遗漏。
- **GPU 验证计划**：目标 1× NVIDIA H20 96GB / SM90；§4.5.1 明确记录完整设备名、GPU 数、拓扑、driver、CUDA toolkit/runtime、PyTorch、Python、FA4 `api_source`/`package_version` 等，并给出预检脚本与失败即停止、不改走 fallback 的规则；§4.5.3 给出 6 个 32,760 形状（self 12/24；cross 12/24 × 512/1,024）、fwd 与 fwd+bwd 时间、分别 reset 的 `max_memory_allocated/reserved`、5 warmup/20 timed/3 rounds 协议与 JSON 证据字段，符合任务要求。
- **PR 计划**：§4.6 明确 base `test-wan`、一个 row 一个 PR、不合并 `test-h3`；PR 标题为 `[WS1][CUDA][Wan] attention_fa4: ... (RFC #1352 row 12)`；PR body 第一行为 `Labels: Wan, multimodal, new-model, WS1, platform: cuda, needs-gpu-ci`；PR body 自附完整测试命令与结果、环境信息、32,760 时间/显存表和负例证据，符合任务列出的 How-to-contribute 规则。
- **风险与确认事项**：§5 覆盖 FA4 依赖/H20 兼容性（R1）、deterministic backward 实际支持与验收口径（R2）、split-KV provenance 校验依赖（R2b）、H20 batch 不变性（R3）、32,760 显存/时间（R4）、chunked FP32 reference 正确性与接受度（R5）、模块位置/shared core 守卫/初始化时机（R6）、benchmark 形状是否含 CFG `B=2`（R7）、H20 可用性（R8）、测试时间预算（R9）、ROCm 与其他模型边界（R10），对未知点诚实，且明确主人确认前不进入实现。
- **One-pager**：以 Mermaid 加三块（背景 / 具体任务 / 方案）呈现，中文为主、技术术语保留 English，内容与设计文档一致，满足产出物要求。

## 非阻断建议

1. **计时协议措辞对齐 RFC §6 的 “3 alternating rounds”**：§4.5.3 目前写“共 3 轮，报告 3 轮 median 的中位数”，未明确“alternating”是否指 forward-only 与 forward+bwd 交替轮次。建议在实现/benchmark 说明中明确是否按 RFC §6 交替测量，并注明计时对象是 `WanAttentionFA4` wrapper 调用（含 provenance 校验）还是底层 core 调用；理由：避免与正式协议口径不一致或 PR 审阅时产生歧义。
2. **cross 32,760 的 reference 口径统一并强化 chunked helper 对拍**：§4.4.2 cross 32,760 行仍保留“或以 materialized reference 同口径”的括号表述，而前文说明统一使用 chunked；建议删除该歧义。同时建议在 chunked helper 对拍 `NativeAttentionOp` 的中小形状中明确加入 `Sq != Skv` 的 cross 形状（如 `1024×512`）；另外 cross 32,760 的 materialized FP32 scores 量级较小（`H=24, Skv=1024` 约 3.2 GiB），可作为额外的 full-size 独立校验，或在风险 R5 中说明为何仅以在中小形状验证过的 chunked helper 为准。理由：降低 R5 对 32,760 证据可信度的影响。
3. **将 A6 的共享存储 K/V 语义边界纳入主人/维护者确认清单**：§4.4.4 已清楚界定“每样本独立 K/V 行”才要求单样本与 batch 内样本逐 bit 相等，共享 leaf 的 `dK/dV` 为跨样本求和；建议把该解释也写入 §5 确认事项（并说明 cross-attention 中共享 text K/V 经 `expand` 的调用方场景如何处理，是否增加对 FP32 reference 的数值聚合检查）。理由：避免维护者对 “equality alone and inside a batch” 的预期与测试口径不一致。
4. **参数归一化与字段细节**：`WanAttentionFA4.__init__` 在 `split_kv=None` 时建议显式归一化为 `SplitKVSpec.disabled()` 再传给 `StrictFlashAttention4Core`，并确认基线 core 是否接受 `split_kv=None`；§4.2 第 1 步的实现前核对建议同时覆盖 `lse` 的布局（`[B, H, Sq]`）与 dtype。理由：减少实现阶段的接口适配不确定性。
5. **加强注入 core 的静态属性负例与类型严格性**：现有负例主要覆盖错误取值与动态改写，建议补充注入 core 缺少属性/属性类型异常（如 `num_splits` 缺失、`num_splits=True` 之类的 `bool` 伪装整数）时 wrapper 在调用底层 op 前拒绝的测试；provenance 校验同样拒绝 `bool` 伪装整数字段。理由：进一步闭合 fail-closed 边界。
6. **参考数值环境与版本兼容**：建议在测试 fixture 中除 `allow_tf32=False` 外，视 PyTorch 版本同时固定 `torch.set_float32_matmul_precision("highest")`（或新版 `fp32_precision="ieee"`）并在 `finally` 中恢复；理由：避免不同 PyTorch 版本下 TF32/精度设置行为差异影响 FP32 reference 可比性。
7. **峰值显存测量前的临时对象清理**：§4.5.3 已说明按模式分别 `empty_cache` + `reset_peak_memory_stats`；建议再明确同一形状在 accuracy / exact repeat / batch 检查完成后先释放临时张量并 `empty_cache`，再开始计时与峰值显存测量，同时说明峰值是否包含在 reset 之前已分配的输入 leaf。理由：避免前序检查污染峰值读数或不同实现之间口径不一。
8. **可选补充 `lse` 的逐 bit 重复检查与设计文档归档位置**：`forward_with_lse` 路径的 `lse` 若参与上层 logprob 计算，建议在 exact repeat 中附带检查其逐 bit 一致（issue 只要求 out 与三个梯度，故仅作建议）。另外 PR 文件列表未列出设计文档本身，建议明确设计文档/one-pager 是否随 PR 提交或仅作内部记录，并在 PR 中给出可访问位置。理由：证据完整性与可追溯性。

## 结论

**通过。**

当前方案完整覆盖 issue row 12 的全部验收点（A1–A9）、测试正负例与数值/逐 bit 口径、H20 GPU 验证计划（含环境记录）、How-to-contribute 匹配的 PR 计划以及诚实的风险/待确认清单，未发现需要阻断进入主人/维护者确认环节的问题。建议采纳上述非阻断建议（尤其是计时协议措辞、cross 32,760 reference 口径统一、A6 共享 K/V 边界确认）后再进入实现。

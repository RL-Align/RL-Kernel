# Wan `checkpoint_identity` 实现代码审阅摘要（RFC #1352 row 01）

- 协议：每轮由独立零上下文 worker（`deepseek,deepseek-flash`，effort `max`）仅依据任务要求、
  设计文档（`docs/architecture/wan-checkpoint-identity.md`，已含 Round 06 设计复审通过）与
  代码 diff/改动文件，按「阻断问题 / 非阻断建议 / 结论」输出；最多 5 轮，0 阻断即冻结停止。
- 范围：base `dcfea9a2` 以上的 row 01 实现（`rl_engine/models/wan/*`、
  `tools/weights/verify_wan_checkpoint.py`、`tests/models/wan/*`、`tests/data/wan/*`、
  `rl_engine/__init__.py` 容错 import 与文档同步）。

| 轮次 | 审阅提交 | 阻断 | 非阻断 | 结论 | 记录 |
| --- | --- | ---: | ---: | --- | --- |
| Round 01 | `e46cc656` | 3 | 7 | 不通过 | [`round-01.md`](round-01.md) |
| Round 02 | `a23a7852` | 0 | 6 | 通过（冻结） | [`round-02.md`](round-02.md) |

## Round 01 阻断项与修复

1. Manifest 自检 VAE/scheduler 精确 key set 退化与原生 `KeyError` → 按 profile 使用
   `_VAE_KEYS_1_3B/5B`、`_SCHEDULER_KEYS_1_3B/5B` 显式校验，再 normalize；补未知/缺键测试。
2. `expected_transformer_schema` 未按 `cross_attn_norm=false` 省略 `norm2` → 条件加入
   `norm2.{weight,bias}`；补 schema 变化与 profile 拒绝测试。
3. 提议 fixture 字面量 golden 门禁不完整（loader/CLI summary/篡改测试仍硬编码）→ 所有
   硬编码 proposed identity/fingerprint 仅保留在 `WAN_FIXTURE_LITERALS_CONFIRMED=1` 门禁
   golden 测试中；其余测试改为按当前文档重算/当前存储值校验；实现报告明确标注 proposed；
   补 fixture ID→checkpoint 显式映射。

同时修正了 Round 01 非阻断建议中的报告一致性/顺序问题（snapshot header pin 状态、
`verify_index_and_headers` index 优先顺序、unresolved digest 下载前检查、safetensors import
包装、未使用 helper）。

## 最终状态

Round 02 结论为 **通过（0 阻断）**，按任务规则冻结并停止，不再为后续非阻断建议修改代码；
Round 02 的非阻断建议仅记录在 `round-02.md`，其中未决确认项（fixtures、official Hub pins、
实权重 BF16 digest、BF16 digest scope 等）见
[`../implementation-report.md`](../implementation-report.md)。

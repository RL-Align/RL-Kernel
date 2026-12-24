# Wan `attention_fa4` 代码零上下文审阅闭环摘要（RFC #1352 row 12）

| 项目 | 内容 |
| --- | --- |
| 被审阅实现 | commit `64d3e810`（base `origin/test-wan` @ `dcfea9a2`） |
| 审阅方式 | 独立零上下文 worker（新会话），仅提供任务要求 + `docs/architecture/wan-attention-fa4-design.md` / onepager + 本轮 commit diff/文件 |
| 审阅模型 / effort | `deepseek-flash` / `max` |
| 轮次上限 | 最多 5 轮 |
| 原始记录 | `reports/experiments/wan-attention-fa4/code-reviews/round-01.md` |
| 最终状态 | **Round 1 结论 `通过`（0 阻断，8 非阻断建议）；按任务要求立即停止审阅闭环，未为处理非阻断建议继续修改代码或加轮** |

## 轮次摘要

| 轮次 | 结论 | 阻断问题 | 非阻断建议 | 处理 |
| --- | --- | ---: | ---: | --- |
| Round 1 | 通过 | 0 | 8 | 记录为后续可选改进；任务规定通过即停止，不再扩写或修改 |

### Round 1 非阻断建议（原文见 `round-01.md`）

1. 资格脚本在 `make_wan_inputs` / `chunked_reference_parity` 阶段抛异常时不写出 JSON 证据（退出码仍非零）。
2. 32,760 `lse` 逐 bit 重复未纳入 `repeat_equal`，且只比较新建实例。
3. split-KV provenance 仍有少量字段（`requested_split_kv_size`、`split_kv_plan_source`、`split_kv_backend` 值域）未严格校验。
4. 构造后私有 `_core` 替换未复查 `isinstance`；注入子类边界仅靠字段校验。
5. RMS≈1 标定使 softmax 接近均匀，缺少 peaked-logit 补充数值用例。
6. `Sq=Skv=1` 退化形状仅约束 reference 的 `dQ/dK≈0`，未断言 candidate 精确为零。
7. 资格 JSON 缺少 `nvcc`/相关库版本、peak−baseline 显式增量，失败路径可能写出非标准 `NaN`。
8. pytest 精度/重复用例不记录实测 RMS/缩放常数；`last_provenance` 失败后保留旧值。

- **未解决阻断或风险**：无审阅阻断问题；H20 实测证据（A7 与逐 bit 结论）仍需主人租到 H20 后运行 `--qualify` 与 pytest 产生。
- **审阅 worker 备注**：该 helper 结束回合时未发送 `worker_done`（Orca 报 idle escalation），已通过会话 transcript 完整提取审阅输出，并用 `worker-stop` 结算该 Dispatch；审阅内容完整、结论为通过。

# 零上下文审阅 · Round 3

审阅依据：任务要求 + `docs/architecture/wan-attention-fa4-design.md` + `docs/architecture/wan-attention-fa4-onepager.md`

## 阻断问题

无

## 非阻断建议

1. **Provenance 字段名与 `lse` 布局的落地核对**
   Design §4.2 步骤 1 已诚实声明“实现前确认”实际签名/字段/`lse` 布局，但正文同时出现 `core_id` / `strict_core_id`、`backend_id` / `attention_backend`，以及 `split_kv` 的 `actual_split_kv_size is None`、`boundaries == [[0, Skv]]`、`merge_order == "global_block_index"` 等具体取值。建议在实现 PR 中固定一次“与实际安装 FA4 / vLLM compat 版本 provenance 对表”的记录，并让静态守卫、结果校验和 fake op 负例共用同一组字段名与严格类型（尤其 `bool` / `int` 区分）。
   理由：该不确定性已被方案标记，不阻断设计；但对表记录可避免实现阶段因字段名或结构差异导致误放行/误拒绝。

2. **共享 K/V leaf（broadcast/expand）场景可再补 `out` / `dQ` 检查**
   Design §4.4.4 对“独立 K/V 行”与“共享 leaf 的 `dK/dV` 跨样本求和”的语义边界划分正确。建议对共享 leaf 场景额外断言每个样本的 `out` 与 `dQ` 仍与单样本逐 bit 一致，并对聚合后的 `dK/dV` 与固定顺序 / FP32 reference 做数值检查（不要求与单样本逐 bit 相等）。
   理由：可把 “alone vs in batch” 对 broadcast 输入也覆盖完整，同时保持 `dK/dV` 累加语义的准确性。

3. **为逐 bit 比较与非确定性 backward 模拟增加负控制**
   Design §4.4.1 已规划精度阈值负控制；建议同样为 `_assert_bits` 增加负控制（`+0`/`-0` 或单 bit 扰动必须判不等），并增加“模拟非确定性 backward（重复运行或 batch 重排产生不同位模式）时 repeat/batch 检查必须报错”的 harness 负例。
   理由：证明 exact repeats 与 alone-vs-batch 检查本身有效，而不只是覆盖正例，也部分回应 R2 中“FA4 可能接受 `deterministic=True` 但行为非确定”的风险。

4. **明确 32,760 chunked FP32 reference 的内存实现细节**
   Design §4.4.1 已给出 `chunk=256` 与内存估算，并计划与小形状 `NativeAttentionOp.forward_fp32` 对拍；建议明确 backward 采用逐块手工计算并及时释放中间 scores/probabilities（避免 autograd 在 128 个 chunk 上保留计算图），同时在 JSON 中记录最终 chunk 大小与参考计算峰值显存，并统一 onepager 的 `chunk=256` 与 design 的“建议/可调”表述。
   理由：否则 chunk 化若仍由普通 autograd 串联，保存张量可能把 32,760 self 的参考计算重新推回约 96 GiB 量级；这是实现注意事项，不改变方案口径。

5. **补充少量边界一致性断言与证据字段**
   - `forward_with_lse` 与 `__call__` 的 `out` 本身也做逐 bit 相等断言（§4.4.3 第 6 条目前写了 `out` 的梯度一致；建议把 `out` 一并纳入）。
   - 32,760 的 `repeat_equal` 若成本允许，也覆盖新建 wrapper/core 实例的重复（与 pytest 的“同一实例 + 新建实例”一致），或在 JSON 中明确标注仅同实例。
   - 证据 JSON 除 Git commit 外记录 `ws1.json` 路径/版本或 contract hash，便于复现阈值来源。

6. **`core` 测试注入 hook 的边界措辞与校验**
   Design §4.1 称“注入对象不能通过伪造 provenance 绕过检查”；严格而言，如果注入对象同时伪造全部静态属性与返回值字段，wrapper 仅靠字段校验无法区分。建议明确 `core` 仅 test-only：生产路径可要求 `isinstance(core, StrictFlashAttention4Core)`（测试继续用真实 core + fake op 或受控子类），或将该句表述改为“静态配置或返回字段不一致会被拒绝”。
   理由：避免文档承诺超出字段校验能提供的保证；对生产行为无实质影响。

## 结论

通过

对照任务要求与 issue row 12 验收点（A1–A9）及方案覆盖项检查：Wan 2.1/2.2 背景与 attention 角色、strict FA4 core 位置与复用/改动清单、non-causal self-attention（12/24 heads）、cross-attention（512/1,024 text tokens）、strict core + deterministic backward、`out` 与 `dQ/dK/dV` 数值口径、exact repeats、alone vs in batch、32,760 tokens 时间与峰值显存、split-KV 与非确定性 backward 的 fail-closed 拒绝、H20 环境记录、PR 标题/Labels/自附测试命令与结果、风险与待确认事项均已明确覆盖，未发现自相矛盾、曲解验收点或遗漏项。上述非阻断建议可在实现阶段吸收；§5 中 R1/R2/R2b/R5/R6/R7/R8/R11 等仍需主人/维护者确认后进入实现，属于口径与环境确认，不构成本轮方案阻断。无需复审；若实现阶段调整 provenance 假设、chunked reference 口径或 A6 边界，可再触发复审。

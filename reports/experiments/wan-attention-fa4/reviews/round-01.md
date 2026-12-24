# 零上下文审阅 · Round 1

审阅依据：任务要求 + `docs/architecture/wan-attention-fa4-design.md` + `docs/architecture/wan-attention-fa4-onepager.md`

审阅范围声明：本轮只阅读上述任务要求与两份方案文件；未阅读仓库代码、测试、git 历史、其他文档或历史审阅记录，也未修改方案文件。

## 阻断问题

### B1. `A6` / §4.4.2 / §4.4.4 的 “shared text K/V” batch 梯度一致性断言在数学上不成立，测试无法按字面实现

- **对应任务要求**：issue row 12 的 “Check output and all three gradients, exact repeats, and equality alone and inside a batch”；方案 `A6` 明确把 “distinct 与 shared text K/V” 纳入单样本与 batch 的逐 bit 一致性比较。
- **方案位置**：design.md `A6`（第 58 行）、§4.4.2 “alone vs batch” 行（第 240 行）、§4.4.4 batch 测试说明（第 270 行）。
- **问题**：
  - 对 **shared text K/V**，如果 batch 内各样本共享同一份 K/V（同一存储、`expand` 或等价共享），batch forward 的 `out` 与 `dQ` 可以按样本独立比较；但 `dK`、`dV` 是共享 K/V tensor 的梯度，按注意力定义是 batch 内所有样本贡献的求和，即 `dK_batch = Σ_i dK_i`、`dV_batch = Σ_i dV_i`。因此 `dK_batch` / `dV_batch` 不可能与单个 `B=1` 样本的 `dK` / `dV` 逐 bit 相同。
  - 进一步地，batch 顺序打乱会改变跨样本求和的浮点累加顺序；即使 backward 完全 deterministic，只要跨样本是在浮点规约中求和，位模式也可能随顺序变化。方案却同时要求 shared K/V 下 “该样本的 `dK` / `dV` 逐 bit 相同” 与 “batch 顺序打乱” 检查，这两条在共享存储语义下互相冲突。
  - 如果实际实现改为 `repeat` 成独立的 `[B, Skv, H, D]` 存储，则每个样本的梯度切片独立，字面断言才成立；但方案没有定义 “shared text K/V” 究竟指 `expand`/共享 tensor 还是值相同但独立存储的 batch tensor，导致验收口径不可判定。
- **必须修复**：
  - 明确 “shared text K/V” 的 tensor 语义（共享存储 vs 每样本独立副本）。
  - 将 batch 测试拆成两种情况并分别给出数学正确的断言：
    1. 每样本独立 K/V：逐样本比较 `out`、`dQ`、`dK`、`dV` 与 `B=1` 的原始比特，并验证 batch 重排不变。
    2. 真正共享 K/V：逐样本比较 `out` 与 `dQ` 的原始比特；对共享 `dK` / `dV`，比较 batch 梯度与各样本单独梯度的聚合结果（需明确累加顺序；若要求逐 bit，应固定顺序或规定在何种精度/口径下比较；否则明确使用与 reference/sum 的数值比较），不再断言单样本 `dK` / `dV` 等于 batch `dK` / `dV`。
  - 同步修正 `A6`、§4.4.2 测试矩阵、§4.4.4 的 `_run`/batch helper 说明（以及 one-pager 中相应措辞，如有）。

### B2. 32,760 长度的验证证据链与方案文本不自洽，且缺少可执行的正确性/批一致性路径

- **对应任务要求**：issue row 12 的 “Check output and all three gradients, exact repeats, and equality alone and inside a batch. Report time and peak memory at 32,760 tokens.”；以及 task 的 “方案是否自洽、可实现、可验证”。
- **方案位置**：design.md §4.4.1（第 230 行）、§4.4.2 精度与 exact repeats / alone vs batch 矩阵（第 237–240 行、第 246 行）、§4.5.3（第 353 行）、§5 R5。
- **问题**：
  - §4.4.1 声称 “32,760 长度由 A5/A6（逐 bit 重复/批不变性）和 A7（时间/显存）覆盖”，但 §4.4.2 的 “alone vs batch” 矩阵只列了 `{128, 1024, 9360}`，没有 `32,760`；A5 的 exact repeat 只能证明同一输入重复执行可复现，不能证明 32,760 下 `out` / `dQ` / `dK` / `dV` 的数值正确性。
  - 精度矩阵中 self-attention 最高只到 `Sq=Skv=2048`（真实 1.3B 的 `9,360` 仅标为 “可选”），cross-attention 的 32,760 精度检查被标为 “可选”；因此 32,760 这一 row 12 的核心长度目前没有 `out` + 三个梯度的数值正确性验证路径。R5 虽诚实提出了 full reference 不可行的问题，但只是把口径留给主人确认，未给出默认可执行的替代验证路径。
  - §4.4.2 与 §4.5.3 对 32,760 的 forward+backward 逐 bit 重复表述为 “由测试或 GPU 资格脚本执行” / “若脚本只做 forward 重复，则说明 backward 重复在 pytest 中覆盖”；结合 R9 提到完整 32,760 可能移出默认 pytest，存在 backward exact repeat 在 pytest 与基准脚本两边都未强制覆盖的证据缺口。
- **必须修复**：
  - 消除 §4.4.1 与 §4.4.2 之间的矛盾：要么补充 32,760 的对应测试/资格脚本条目，要么明确删去 “A6 覆盖 32,760” 的声明并说明范围。
  - 给出 32,760 的可执行验证路径：至少把可行的 cross-attention `Sq=32,760, Skv=512/1024` full FP32 reference 检查纳入资格脚本（方案自估 scores 约 3 GiB，H20 96GB 可承担）；对 32,760 self-attention，明确采用 query-chunked FP32 reference 或其他经维护者确认的数值口径，或者明确列为需主人/维护者确认的范围豁免并在方案中记录确认结果。
  - 明确 32,760 的 forward+backward exact repeat 归属到唯一、必跑的 GPU 资格命令（并写入 `repeat_equal` 证据与 PR body），避免 “pytest 或脚本” 造成遗漏。

## 非阻断建议

1. **把真实 `self H=12, T=9,360` 精度用例从“可选”改为必跑。** 它是 Wan2.1-T2V-1.3B 的核心长度（`wan13-short`），单份 FP32 reference 规模远小于 32,760，H20 上有条件执行；仅用 2,048 边界形状无法覆盖该真实 fixture 的调度行为。建议在 §4.4.2 中固定为必跑，并在无法执行时记录原因。

2. **拆分 benchmark 的 peak memory 测量边界。** §4.5.3 目前写的是“每个形状开始前”重置峰值统计，但 forward-only 与 forward+backward 分别报告 `max_memory_allocated` / `max_memory_reserved`；建议在两种模式开始前分别执行 `torch.cuda.reset_peak_memory_stats()`（以及必要时 `empty_cache()`），并在 Event 计时前后显式同步，避免第一种模式的峰值污染第二种模式，保证报告值可复现。

3. **补充 split-KV 运行时校验相关的风险/确认项与负例。** §5 的 R2 较详细覆盖了 nondeterministic backward，但没有同等明确列出 split-KV 的运行时校验依赖：FA4 package 是否可靠暴露 `actual_split_kv_policy`、`boundaries`、`split_kv_fallback` 等字段，以及维护者是否接受“构造拒绝 + 静态 guard + provenance 校验 + 负例”作为 “split-KV on 的运行必须被拒绝” 的验收口径。建议新增/合并一个 R 项，并为 provenance 中缺失或畸形的字段、`merge_order`、`accum_dtype`、`downcast_at`、`fallback_reason`、`fa_api_source`、`attention_backend`、`production_ready`、`native_attention_arithmetic` 等校验点补负例，同时断言拒绝时 fake op 未被调用。

4. **核对 core 接口与 provenance 字段假设，并补齐 eager/lazy 初始化项。** §4.2 使用 `core.forward_bshd_with_lse(..., output_dtype=q.dtype)` 并依赖 `DeterministicAttentionCoreResult` 及 `merge_order`、`accum_dtype`、`downcast_at` 等字段；§3.1 基线描述没有逐一列出这些签名/字段。实现前应先核对实际接口，若字段名或参数不同，应修正方案而不是降级或绕过校验。另外，§4.2 提到 “默认在 `__init__` 构造，也可延迟到第一次调用，见 §5 待确认”，但 §5 没有对应的独立 R 项；建议并入 R6，明确默认行为、缺 FA4 时的报错时机，以及 `readback()` 在 lazy 模式下是否构造 core。

5. **补充若干测试细节，提升 fail-closed 与数值口径覆盖度。** 建议明确加入：非连续输入（验证 `.contiguous()` 后 autograd 正确）、`lse` 的 shape/dtype/finite 且不改变 `out` 梯度路径、`readback()` 不执行 attention 且字段正确、混合 dtype/多余 kwargs/空张量拒绝、以及对阈值的负控制（故意扰动 candidate 必须被 `assert_close` 捕获）；§4.4.4 已提到 `no_grad` 与带 grad forward 的 `out` 逐 bit 一致，建议明确将其作为必跑断言写入矩阵。

6. **明确输入与梯度缩放发生在 BF16 cast 之前。** §4.4.1 同时要求 “先 FP32 生成再 cast BF16，使 candidate 与 reference 看到同一组已量化 BF16 值” 和 “缩放 Q/K/V 与 grad_out”；建议明确缩放发生在 FP32 生成后、BF16 cast 前（并记录缩放常数或标定规则），避免先 cast 再缩放造成 reference 与 candidate 看到不同量化值或 RMS 失控。

7. **明确 `core` 注入参数仅为 test hook 的边界。** `WanAttentionFA4(core=...)` 用于测试注入 fake core/fake op 时，若没有类型或来源约束，自定义 core 可以伪造 provenance；建议在接口说明中标注测试注入边界，或在非测试路径校验 `core` 的身份/来源，使 fail-closed 的静态校验与 provenance 校验边界更清晰。

## 结论

`需要修改`。

必须修复项：

1. **B1**：修正 `A6` / §4.4.2 / §4.4.4 中 shared text K/V 的 batch 梯度比较口径，区分独立 K/V 与真正共享 K/V，避免数学上不可能成立的逐 bit 断言及 batch 顺序矛盾。
2. **B2**：消除 §4.4.1 与 §4.4.2 关于 32,760 覆盖范围的自相矛盾，给出 32,760 的可执行正确性（至少 cross full accuracy + self 的明确口径）与 forward+backward exact repeat 证据路径，并使其落入唯一必跑的 GPU 资格命令。

其余为可选的增强建议。建议修复 B1/B2 后进入 Round 2 复审；若主人/维护者对 32,760 的精度或 batch 验证范围另有确认结论，也应在复审前写入方案，并同步修正覆盖声明。

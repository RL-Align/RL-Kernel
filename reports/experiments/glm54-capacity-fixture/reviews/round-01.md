# 零上下文独立审阅 · Round 1

审阅对象：
- `docs/architecture/glm54-capacity-fixture-design.md`
- `docs/architecture/glm54-capacity-fixture-onepager.md`
- `docs/assets/rfc/glm54/capacity-fixture-onepager.svg`

审阅范围声明：本轮只阅读任务要求 `/tmp/glm54_review_requirements.md` 与上述三份方案文件；未阅读仓库实现代码、测试、git 历史、其他文档或历史审阅记录；未修改方案文件。

## 阻断问题

### B1. `CapacityReport` 示例中的 KV cache 与 indexer top-k 重复计入

- 位置：设计文档 §4.7.4 `components_gib`（`"kv_cache": 1.354` 与 `"indexer_topk": 1.188`），对照 §4.7.2 的 8,192-token 行与 §4.7.3 的 S3/S4 场景。
- 问题：§4.7.2 在 8,192 tokens 时给出 `KV cache = 0.167 GiB`、`indexer top-k = 1.188 GiB`、合计 `1.354 GiB`；§4.7.4 却把合计值 `1.354` 放在 `kv_cache` 中，同时又单独列出 `indexer_topk: 1.188`。两者相加为 `2.542 GiB`，与 §4.7.2 的 `1.354 GiB` 矛盾；按该示例求和 S3/S4 的 KV/top-k 项会比 §4.7.3 的 `1.35 GiB` 多出约 `1.19 GiB`。此外示例混用了 8,192-token KV 与 16×4,096 的 `indexer_replay: 9.5`，没有标明各 component 的场景/token 口径。
- 为什么阻断：这是容量输出契约中的明确算术/字段错误；`test_capacity.py` 若同时断言 §4.7 表格数值与 JSON 字段，必然冲突，或者会把重复计数固化成错误 golden，并影响 headroom/`blocked`/`tight` 判定。
- 具体修复建议：将 `kv_cache` 改为 8,192 tokens 对应的 `0.167`（或在 schema 中改为 `kv_topk_total: 1.354` 并去掉同一求和中的 `indexer_topk`），确保 `components_gib` 各字段互不重叠；在报告中显式记录 `tokens`、`responses`、`replay_tokens` 等场景基准；增加单测断言每个场景的组件之和与 §4.7.2/§4.7.3 表格一致。

### B2. Tiny CPU reference 的 expert ID 范围 `[0,16)` 与 tiny 配置 `n_routed_experts=4` 自相矛盾

- 位置：设计文档 §4.5 tiny 维度表（`n_routed_experts / top_k / shared = 4 / 2 / 1`）与 §4.5 独立不变量第 5 条（“每个 MoE slot（16 个）输出 top-k fixture ID 唯一且在 `[0,16)`”）。
- 问题：tiny fixture 只有 4 个 routed experts，合法 expert ID 应为 `[0,4)`，而断言写成 15-layer 的 `[0,16)`；“16 个”在这里是 16 个 MoE slots，不是 16 个 experts。该断言会把越界 ID 4–15 判为通过，无法真正验证 tiny reference 的 expert ID 路由。此外“source map 映射后唯一/in-range”没有定义 tiny 的 source experts 数量或映射公式。
- 为什么阻断：核心验收点“Validate expert IDs”在 tiny reference 中的断言存在自相矛盾和假通过风险；一个错位的专家映射仍可能通过 `[0,16)` 检查。
- 具体修复建议：把断言写成 `0 <= id < n_routed_experts`，并明确 15-layer 为 `[0,16)`、tiny 为 `[0,4)`；增加反例测试（tiny 中 ID=4 或 15 必须失败）；明确 tiny 的 source-expert 映射（例如复用通用 `floor(e * source_experts / fixture_experts)` 并写明 `source_experts` 取值，或明确 tiny 不验证 source mapping），同时明确“16 个 MoE slots”与 expert 数量的区别。

### B3. 确定性 seed 公式遗漏 `BASE_SEED` / `--seed`，且 format 参与 seed 的后果未定义

- 位置：设计文档 §4.3.3 第 1 步（`BASE_SEED=20261224` 与 `generator seed = sha256(f"{schema_version}:{format}:{tensor_name}")`）；§4.4 `write_fixture(..., seed: int = 20261224)`；§4.6.1 CLI `--seed 20261224`。
- 问题：给出的 seed 派生公式不包含 `BASE_SEED` 或 `seed` 参数。按字面实现，`write_fixture(seed=...)` 与 CLI `--seed` 完全不改变生成的权重，与“seed policy”、`BASE_SEED` 和 CLI 参数语义矛盾。与此同时，公式包含 `{format}`，意味着 `bf16` 与 `mxfp8` 两种格式会从不同随机源生成不同逻辑权重；文档未说明两格式是否应共享同一套逻辑权重，还是有意独立。
- 为什么阻断：这是公式/公开 API 的直接矛盾，会导致随机种子失效、manifest/golden 的 seed 记录与产出一致性无法验证；若后续期望用 BF16 与 MXFP8 fixture 做同权重对照/dequant 核对，格式相关 seed 会造成不可比。
- 具体修复建议：将 seed 纳入 hash 输入（例如 `sha256(f"{seed}:{schema_version}:{format}:{tensor_name}")`），并在 manifest 中记录实际 seed 和 seed policy；增加“同 seed 不同 shard 顺序/并行度结果一致”和“不同 seed 结果不同”的测试。明确格式策略：若两格式应表示同一逻辑 fixture，应从共同 seed/共同 FP32 源派生后量化（seed 不含 format）；若有意独立，则在文档与测试中显式声明，避免被误当作同一权重对照。

### B4. indexer 张量 schema 的形状清单与计数/参数量不一致，漏列第五个张量

- 位置：设计文档 §4.3.1 表 `indexer (6 full) | 30 | 12 | 18 | 56,231,424` 与同节形状段（仅列出 `indexer.wq_b`、`indexer.wk`、`indexer.weights_proj`、`indexer.k_norm [128]`）；另见 §4.2.1 “18 indexer unquantized”与 §4.3.3 “`k_norm` bias 为 `0.1 * N(0,1)`”。
- 问题：30 个 indexer tensor / 6 个 full layer = 每个 full layer 5 个 tensor；56,231,424 / 6 = 9,371,904 params，而形状段四个张量之和为 8,388,608 + 786,432 + 196,608 + 128 = 9,371,776，恰少 128；同时 18 个 unquantized / 6 = 每层 3 个，但形状段只列出 `weights_proj` 和 `k_norm` 两个 unquantized 名称。§4.3.3 已提到 `k_norm` bias，说明第五个张量应为类似 `indexer.k_norm.bias [128]` 的张量，但 schema 清单漏列。
- 为什么阻断：这是 fixture 核心 schema 的计数/形状矛盾；实现者按形状段只能生成每层 4 个 indexer tensor（共 24 个），无法得到表中断言的 30 个、12 个 q-weight、18 个 unquantized、817/1,525 条目和 12,816,331,970 参数量，也无法正确生成 109 项 `modules_to_not_convert`。
- 具体修复建议：在形状段补齐第五个张量的准确名称/形状/dtype（按官方 header 确认为 `indexer.k_norm.bias [128]` 或实际名称），明确每个 full layer 为 2 个 q-weight + 3 个 unquantized（`weights_proj`、`k_norm.weight`、`k_norm.bias`）；在 schema 测试中加入分组计数/参数断言，并把该 bias 纳入 109 项 unquantized/modules_to_not_convert 清单。

### B5. LoRA adapter 的目标模块集合未定义，现有数字只对应一个未说明的特定子集

- 位置：设计文档 §4.7.1 LoRA 公式（“rank 16, alpha 32，attention + dense/shared MLP”及 `210 tensors / 20,782,080 params / 41,564,160 B`）、§4.6.2 同步实测项、§3.1 对外部 Miles LoRA targets 的引用。
- 问题：`210 tensors` 意味着 105 个目标模块（每个 A/B 两个张量）。按给定配置反推，只有目标集合为“每层 attention 的 `q_a`、`q_b`、`kv_a`、`o`（即排除 `kv_b`）×15 层 + dense MLP `gate/up/down`（3 层）+ shared expert `gate/up/down`（12 层）”时，才得到 60+9+36=105 模块 / 210 tensors / 20,782,080 params；若把 `kv_b` 也算入 attention，则为 120 模块 / 240 tensors / 27,786,240 params。文档仅写“attention + dense/shared MLP”，并在别处引用外部 `test_glm_loop_15layer_lora.py`，没有在本方案中列出目标模块、哪些投影被排除以及每目标 LoRA A/B 形状。
- 为什么阻断：这是容量模型、同步预算和后续 row 05 LoRA 配置共同依赖的定义；不同实现者会得到不同 tensor 数/参数量/字节数，无法复现 `210 / 20,782,080 / 41,564,160`，也可能与 Miles 的 LoRA target 定义不一致。
- 具体修复建议：显式列出 LoRA 目标模块后缀与数量（说明是否排除 `kv_b` 及原因），给出每个目标的 rank/alpha 与 A/B shape 公式；增加单测从 config 推导出 105 模块/210 tensors/20,782,080 params/41,564,160 B；在 manifest 或容量报告和 row 05 接口约定中固定该目标集合。

### B6. 预算输出契约未覆盖 host RAM / storage / sync，且状态词表与 H20 报告说明不一致

- 位置：设计文档 §4.6.2 第 3 点（固定字段 `hardware、software、fixture hashes、config、measured/analytic、headroom、pass/pending/blocked`）与第 4 点；§4.7.1/§4.3.4 的 prose 预算；§4.7.4 `CapacityReport` JSON 示例；§2 A7 的验收点与证据。
- 问题：Issue 明确要求 “Budget HBM, host RAM, storage, KV, replay and sync”，但 §4.7.4 的 `CapacityReport` 字段规格只有 HBM 相关 `components_gib`（base、LoRA、KV/top-k、replay、activation、CUDA/NCCL margin），没有 host RAM、storage、sync 的结构化字段；§4.4 的 `capacity.py` 能力列表也未包含 host RAM/storage；A7 的“公式单测（与 §4.7 表格一致）”中，§4.7 的表格只覆盖 KV/top-k 与 H20 场景，host RAM/storage/sync 仅有 prose 数字与 H20 实测计划。与此同时，§4.6.2 要求固定字段/结果为 `pass/pending/blocked`，而 §4.7.4 规定 `status` 取值为 `fits|tight|blocked|pending` 且“不得写成 pass”，`tight` 的阈值也未定义。
- 为什么阻断：这是明确验收点与可验证输出契约之间的缺口——实现可以只通过 HBM 公式测试而把 host RAM、storage、sync 留在 prose/实测中，形成假通过；两套状态词表会让 `capacity_report.json` schema/测试出现字段或取值不兼容，甚至误报通过。
- 具体修复建议：在 `CapacityReport`（或明确定义独立的 H20 report schema）中补齐所有六个预算维度的字段与公式/单测：host RAM（生成器峰值、`--lora-base-cpu-backup` 需的 base 加 buffer、建议 RAM）、storage（BF16、MXFP8、合计 payload、建议可用磁盘）、sync（LoRA payload 字节数、FP32 staging 字节数、实测耗时/带宽字段）；明确每个字段的 token/replay 场景基准。统一定义 `fits/tight/blocked/pending` 的阈值并为 `tight` 给出可判定条件，或把 H20 报告的 `pass/pending/blocked` 与容量 `status` 明确分成两套 schema，禁止机器状态使用未定义的 `pass`。

## 非阻断建议

1. **Indexer top-k 的 19-slot 假设与“visit 1 不重新 top-k / shared 继承”需显式对齐**：按方案自身 slot 表，真正产生新 top-k 的只有 6 个 first-visit/coda full slots（layers 0,1,2,6,10,14），而 §4.7 公式按 19 slots 计 top-k cache/replay（155,648 B/token）。若这是为每 slot 独立 buffer 的保守口径（并对应所引用上游注释），请在公式假设中明确说明；否则只按 6 个产生 top-k 的 slot 计算会把 S5 的 top-k 与 replay 各降到约 3/19（S5 估算会从约 80.2 GiB 显著下降）。建议报告同时给出保守口径与按继承复用的实现口径/敏感度，因为 S5 距安全水位仅约 0.3 GiB。
2. **activation/workspace 预留 8 GiB 跨 S2–S5 恒定，需给出依据或敏感度**：S3/S4 是 8,192 tokens，S5 是 65,536 tokens / 16×4,096 replay，但三者都使用 8 GiB 固定预留。建议在 `capacity.py` 中写明 token/batch/microbatch、gradient checkpointing、logits 分块等假设，或将其参数化并报告“若 activation/workspace 超过 X GiB 则 S5 变为 blocked”的敏感度；同时说明 S2 trainer-only 是否不含 KV/top-k 而 S3 含 KV/top-k。
3. **S3/S4 是否包含 trainer optimizer/grad 状态**：S2 明确列了 `adapter/opt/grad ≈0.3`，S3/S4 只有 `adapters 0.04/0.08`。若 S3/S4 是 trainer+rollout colocated，应补入约 0.3 GiB 并更新合计/余量；若只是 rollout/推理驻留，建议明确标注，避免被理解为已覆盖训练态。
4. **明确 `modules_to_not_convert` 的条目语义与精确清单**：当前写成“109 个 unquantized module/tensor 前缀”，但模块前缀与 tensor 前缀计数不同（例如 `loop_damp_gates.0` 模块覆盖 weight+bias，`k_norm` 覆盖 weight+bias，router gate 可能覆盖 weight 与 correction bias）。建议说明条目是模块名前缀还是 tensor 名前缀，给出精确生成规则/清单，并测试“前缀展开后恰好等于 109 个 unquantized tensors、`map_scales` 恰好返回 708 对”。
5. **明确 `verify_weights(records, index_names)` 对 MXFP8 `_scale_inv` 名称的处理**：MXFP8 的 `model.safetensors.index.json` 包含 1,525 个条目（含 708 个 `_scale_inv`），而 §4.4 校验步骤把 `index_names` 直接传给 row 03 的 `verify_weights`。请确认 row 03 是接受/忽略 scale 名还是只接受权重名；若需要过滤，应在接口说明和测试中写明，避免依赖合并后接口行为不明。
6. **在 `validate_fixture` 中显式加入 NaN/Inf 拒绝与完整 fixture 的哈希来源要求**：生成阶段声明不放 NaN/Inf，但校验步骤未列 finite 检查；按 RFC 证据契约“拒绝重复/缺失/NaN”，建议对每个读取 tensor 增加有限性断言和损坏 NaN 反例。另 `validate_fixture` 的字节/哈希核对依赖 `fixture_build_report.json` 或 tiny golden；完整 15-layer fixture 被复制到另一台机器而缺少 report 时，manifest 目前只记录 schema digest，建议把 payload/shard digest 写入 manifest 或要求 validate 在缺失 report 时失败，避免无法做字节完整性验证。
7. **与任务 owner 确认 tiny CPU reference 的“参考”边界**：当前 §4.5 明确使用 stand-in attention/router，只做 topology/contract trace，数值 attention/router 留给 row 08/24。建议在 A2/§4.5 与 issue 维护者确认这是否满足 “tiny CPU reference” 的验收口径；若期望最小数值前向，则需明确 row 08 hook 的接入点和最小非-attention 数值路径，避免实现后再返工。
8. **一页图/文档的小口径对齐**：一页图待确认项写 `~41GB 磁盘`，设计文档建议 `≥100 GB` 可用磁盘，请统一为“~41 GB payload / 建议 ≥100 GB 可用空间”；§4.7.3 S4 的“约余 19 GiB（安全水位下约 19.3 GiB）”建议只保留安全水位口径，并注明标称 96GB 换算为约 89.4 GiB，避免读者误算成 96GB 下的余量；SVG 中 `y="896"` 处有一个 `height="0"` 的空 panel，可删除。

## 结论

需要修改

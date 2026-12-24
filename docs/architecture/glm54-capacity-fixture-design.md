# GLM-5.4 15-layer fixture 与 capacity 预算方案设计（RFC #1388 work item 04）

| Field | Value |
| --- | --- |
| Issue | [RL-Kernel #1388](https://github.com/RL-Align/RL-Kernel/issues/1388) row 04 `capacity_and_fixture` |
| Owner | CUDA @Xingkai98 |
| Branch / base | `feat/rfc1388-04-capacity-fixture`，base `origin/main` @ `8d2aaa3d` |
| 目标硬件 | 1× NVIDIA H20 96GB（CUDA，SM90）；CPU-only CI/reference |
| 依赖 | row 01 `checkpoint_identity`（#1401）、row 03 `architecture_fingerprint`（#1407），只读参考 |
| 状态 | **方案设计稿；未修改实现代码、未 commit / push / 开 PR / 评论 GitHub，等待主人确认后进入实现** |
| 相关资产 | 本文：[`docs/architecture/glm54-capacity-fixture-design.md`](glm54-capacity-fixture-design.md) · 一页图：[`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`](../assets/rfc/glm54/capacity-fixture-onepager.svg) · 一页图文字版：[`glm54-capacity-fixture-onepager.md`](glm54-capacity-fixture-onepager.md) · 审阅摘要：[`glm54-capacity-fixture-review.md`](glm54-capacity-fixture-review.md) |

> 说明：本文件中的 15-layer 结构来自上游 Miles 的公开 spec 与测试，但该 15-layer checkpoint 本身**未发布**；本文的 source layer / source expert remap、synthetic 权重、dtype 细节和容量数字均为**方案提案**，不是已测得结论。凡引用外部仓库/commit 均在下文标明。容量数字是解析预算（analytic budget），不是 H20 实测值；H20 验证计划见 §4.6。

## 1. 背景

GLM-5.4（`GlmLoopForConditionalGeneration`，754B）是一个 loop transformer：文本 decoder 存 **78 physical layers**，执行 **106 execution slots**。其中 26 层 prelude、28 层 core 连续执行两次（visit 0 / visit 1）、24 层 coda。core 的两次 visit 共享同一套权重与 LoRA adapter，但各自拥有独立的执行状态与 KV cache；每次完整 pass 后有一个 per-token damp gate（`loop_region_gate_1_0` / `loop_region_gate_1_1`）。attention 使用 MLA（`q_lora_rank=2048`、`kv_lora_rank=512`、`qk_nope=192 + qk_rope=64`、`v=256`）与 DSA：32×128 indexer，`index_topk=2048`，indexer 类型按 `full` / `shared` 继承；visit 1 不重新做 top-k，而是在**同一个 softmax** 中同时读取 visit 0 的 sparse KV bank（配对的 visit 0 已选位置）和 visit 1 自己的 128-token local window，重叠位置出现两次。MoE 为 FP32 sigmoid router、256 routed experts、top-8、1 个 shared expert、scaling 2.5；前 3 层 dense。原始 `zai-org/GLM-5.4` 权重为 MXFP8：E4M3 + UE8M0 `_scale_inv`，block 为 1×32（每行每 32 列一个 scale）。

Week 1 的 reduced CUDA 路径不直接跑 754B 全模型，而是用一个 **15-layer cut**：7 prelude + 4 loop×2 + 4 coda = **19 slots**，16 routed experts（上游 spec 与测试见 §3）。这个 cut 的 checkpoint 在 Miles 中**未发布**，RFC §3.1 要求 row 04 重建并公开 conversion code、确定性的 layer/expert mapping 与 hashes；如果使用 synthetic weights 必须明确标记 `synthetic`。没有这个 fixture，row 05（native Miles smoke）、row 10（week-one report）、row 12/13（算子 qualification）、row 32（reduced strict chain）都无法在同一输入上进行可复现对比。

row 04 是 **foundation P0 / CUDA**，其价值在于：

1. **唯一可信的 reduced fixture**：固定 15-layer config、权重布局、layer/expert/index-source remap、scale 映射与 loader 契约；避免后续各 row 各自复制常量或各自切权重导致“看起来一样、实际不同”的假对比。
2. **先验证 remap 再上 GPU**：loop 模型最容易出错的是 visit 0/1 的 cache 与 index source 混淆、coda 入口错用 visit 1 的 top-k、expert ID 在 256→16 重映射后错位、以及 MXFP8 scale 与 weight 对不上。row 04 用 tiny CPU reference 与 schema/round-trip 测试把这些错误在 CPU CI 上拦住。
3. **容量决策**：上游 15-layer 用 8×H200；当前目标是 1×H20 96GB。必须先算清 BF16/MXFP8 权重、LoRA sync、KV、indexer top-k replay、routing replay、host RAM 与 storage，判断单卡 H20 能跑什么配置、哪些必须降 token 数/放 host/磁盘或多卡；否则 row 05 会在没有预算依据的情况下反复 OOM。
4. **依赖衔接**：row 01 固定 release 身份与 scale map，row 03 给出 106（以及 reduced 19）个 `SlotRecord`；row 04 的 fixture manifest、remap 与验证入口直接消费它们的字段，形成后续 row 的统一接口。

**本任务明确不改实现**：本轮只产出设计文档、一页图与零上下文审阅记录；实现代码、测试、PR 都在主人确认后创建。

## 2. 具体任务与验收点（对应 issue row 04）

issue row 04 原文：

> **04 · capacity_and_fixture** — Build the 15-layer fixture and a tiny CPU reference. Validate index sources after remapping, expert IDs, scales and loader round-trip. Budget HBM, host RAM, storage, KV, replay and sync. Depends on 01, 03. Foundation P0 / CUDA / New.

| # | 验收点 | 本方案落实 | 验证证据 |
| --- | --- | --- | --- |
| A1 | Build the 15-layer fixture | `rl_engine/models/glm_loop/fixture.py` 生成 config / tensor schema / manifest；`tools/weights/build_glm54_fixture.py` 支持 `bf16` 与 `mxfp8` 两种格式；15 physical layers / 19 slots / 16 experts；明确 `synthetic` 或 `sliced` provenance | schema 测试、tiny fixture 生成 golden、15-layer metadata 测试；H20/大磁盘机器生成完整 fixture 并记录 shard SHA-256 |
| A2 | Build a tiny CPU reference | `rl_engine/models/glm_loop/tiny_reference.py`：与 15-layer 相同的 7+4×2+4 / 19-slot topology，但 tiny 尺寸（H=64、`n_routed_experts=4` 等）；用 stand-in attention/router 执行并输出 trace，独立验证 slot/cache/index source/expert ID/gate 语义；不重复 row 08 的数值 attention oracle | CPU 单测：19 slots、共享权重同一对象、visit 状态独立、index source 使用、expert ID 在 `[0,n_routed_experts)`、gate 触发、确定性重复；tiny 反例 ID=4/15 被拒绝 |
| A3 | Validate index sources after remapping | 定义 full 78/106 → fixture 15/19 的 `layer_map` 与 `index_source` 重映射规则；用独立重算与 row 03 `build_slot_records` 双实现对拍；断言 visit 1 复用配对 visit 0、coda 入口用 first-visit source、full coda source 指向自身 | 19-row slot table golden；正确/错误 source 反例（loop 入口、loop 出口、coda 入口、visit1 误用自身） |
| A4 | Validate expert IDs | 定义 256→16 确定性 expert map（提案 `source = floor(e × 256 / 16) = 16e`）；router gate/bias 行与 expert 权重按映射切片；router/replay/日志使用 fixture ID 0..15，manifest 保留 source ID 映射；路由 replay 每个 visit 独立 stream | mapping 单测（唯一、升序、in-range、源/逆映射 round-trip）；router top-8 ID 范围/去重；交换 visit stream / 越界 / 重复映射反例 |
| A5 | Validate scales | MXFP8 格式使用 E4M3 `weight` + U8 `weight_scale_inv`，shape `[N, ceil(K/32)]`（block 1×32）；复用 `rl_engine/moe/mx_format.py` 的 e4m3/e8m0 codec；`map_scales` 对 fixture 精确返回 708 个 weight→scale；109 个 unquantized tensor 与 `modules_to_not_convert` 完全一致 | `map_scales(fixture_root)` golden、scale shape/dtype/dequant 精确测试；缺 scale / 多 scale / 错 shape / unquantized 带 scale 等反例 |
| A6 | Validate loader round-trip | `load_fixture(root)` 懒读取并校验 manifest/config/index；复用 `SafetensorsDir` / `OriginalCheckpointSource` 读取；name-level source↔fixture 映射 round-trip；save→load→save 逐 tensor bitwise 相等 | tiny fixture 完整 round-trip；15-layer schema + 可选大文件 round-trip；损坏 shard/index/name/shape/dtype/manifest 反例 |
| A7 | Budget HBM, host RAM, storage, KV, replay and sync | `rl_engine/models/glm_loop/capacity.py` 提供纯函数预算模型与 CLI；对 15-layer fixture 给出解析数字与 1×H20 96GB 场景；`CapacityReport` 结构化覆盖 HBM / host RAM / storage / sync 四个维度（KV/top-k/replay 在 HBM 维度内），区分 analytic/measured 与 `verdict`/`requires_measurement`；H20 验证使用独立 `ValidationReport` 状态 `pass/pending/blocked` | 公式单测（与 §4.7 表格及组件求和一致，覆盖六个维度）；`test_capacity.py` 校验 verdict 阈值、场景基准、missing inputs 与 measured override；超预算必须显式 `blocked` 不得静默通过 |
| A8 | 与 01/03 接口衔接、H20 验证计划 | 明确调用/复用 #1401 的 `RELEASES` / `verify_files` / `map_scales` 与 #1407 的 `SlotRecord` / `build_slot_records` / `verify_weights`；规定 fixture 自有 manifest 与 release pin 的边界；给出 H20 实测步骤与通过标准 | 接口表与依赖 PR 对照；H20 验证记录（实现阶段执行；本轮为计划） |

### 2.1 范围边界（不在 row 04）

- **不实现数值 attention oracle**：row 08（`two_bank_reference`）负责两 bank attention、重叠位置、padding、packed sequence、2,047/2,048/2,049 key 边界。row 04 的 tiny CPU reference 只做 topology/remap/loader/scale 的独立参考与 plumbing trace；数值 attention 通过预留 hook 接入 row 08，不创建平行实现。
- **不实现运行时 index-source 检查**：row 17 负责 full/shared 继承的运行期检测与 negative control；row 04 只验证 fixture/remap 后的静态 `SlotRecord` 与 tiny reference trace。
- **不实现 router / replay 算子**：row 24/25 负责 router 与 visit routing replay；row 04 只验证 fixture 的 expert ID 映射、replay stream 占位与预算。
- **不实现 native Miles smoke**：row 05 在 reduced fixture 上跑真实 BF16 GRPO、LoRA update、fresh rollout；row 04 交付其输入 fixture、mapping 与容量预算。
- **不实现 MXFP8 release loader**：row 46 负责原始 shards、UE8M0、exceptions 与 kernel 支持；row 04 的 MXFP8 fixture 只用于 scale/loader/remap 自检，不声称与官方 release 的量化数值逐 bit 等价。
- **不做 full 754B baseline**：row 11/33 负责；row 04 只在背景和预算对照中引用 full 规模。
- **不修改 row 01/03 的 PR 文件**：只能复用其接口；如接口不够用，记录问题并在确认后以最小兼容方式适配，不编辑其分支/文件。

## 3. 现有代码基线、GLM-5.4 结构与 15-layer spec 关系

### 3.1 main 上可复用资产（source-level，尚需 GLM 运行期验证）

**基线快照**：`origin/main` @ `8d2aaa3d`。main 上**没有** `rl_engine/models/glm_loop/`；该包由依赖 PR #1401/#1407 引入（当前 Open，未合并到 main）。本方案只读参考这两个 PR 的公开接口。

| 现有资产 / 先例 | 可复用内容 | row 04 采用方式 |
| --- | --- | --- |
| `rl_engine/moe/mx_format.py` | frozen P5 MX codec：`mx_quantize("e4m3")`、`mx_dequantize`、`e8m0_decode`、`MXTensor`；block 32 along last dim，E8M0 bias 127，E4M3 satfinite | 复用其 e4m3/e8m0 编解码规则生成/解码 fixture 的 MXFP8 scales；**不修改**该文件；GLM 的 scale 是每行每 32 列，与 `mx_format` 的 `[..., K/32]` 形状一致；synthetic 量化按该 contract 冻结 |
| `rl_engine/models/deepseek_v4/loader.py` · `SafetensorsDir` | 懒加载 sharded safetensors，`weight_map` 索引，`name -> Tensor` 映射 | fixture archive 读取复用或包装 `SafetensorsDir`；不复制一套 safetensors 解析 |
| `rl_engine/integrations/common/original_checkpoint.py` · `OriginalCheckpointSource` | 原 dtype 逐 tensor 读取、拒绝重复 index key、shard/index name 一致性检查、`get_slice` | 用于 source checkpoint 切片读取与 fixture 读取的交叉校验；无写入能力，写入用 `safetensors.torch.save_file` |
| `rl_engine/models/deepseek_v41/loader.py` · `checkpoint_spec` / `random_checkpoint` / `mxfpv8_dequant` 模式 | “config 推导完整 tensor schema → 随机/确定性 checkpoint → 测试 schema 与 release 相等”的写法；`mxfp8_dequant` 32×32 不直接适用 GLM 1×32 | 借鉴 schema/random checkpoint 结构；**不**复用 32×32 dequant；GLM 使用 `mx_format` 的 per-row block-32 |
| `rl_engine/validation/fixtures/cpu_cross_config.py` · `SyntheticCpuCausalLM` | CPU-only 合成模型/适配器模式，明确不暗示 CUDA/分布式支持 | tiny CPU reference 保持 CPU-only、显式标记非生产 runtime |
| `rl_engine/moe/fixtures.py` + `tests/fixtures/moe/golden_hashes.json` | seed 派生（`sha256(name)`）、golden hash manifest 测试，防止 RNG/libm 漂移静默改 golden | fixture 生成使用同样的 per-tensor seed 派生 + tiny golden hashes；完整 15-layer 用 manifest sidecar 记录 payload SHA-256 |
| `rl_engine/config/workload.py` / `rl_engine/models/qwen3/spec.py` | canonical JSON hash（`sort_keys=True, separators=(",",":")`）、manifest 身份记录风格 | fixture manifest 的 `spec_sha256` / config hash / mappings hash 使用 canonical JSON |
| PR #1401 `rl_engine/models/glm_loop/checkpoint_identity.py` | `RELEASES`（两 release revision 与 290 files pin）、`verify_files(root, release, names=())`、`map_scales(root)`（`weight_scale_inv` 命名、config `modules_to_not_convert` 重命名 loop gate） | 若从 release 切片，先用 `verify_files` 校验源文件；MXFP8 fixture 直接调用 `map_scales` 验证 scale 映射；fixture 本身不冒充 release snapshot |
| PR #1407 `rl_engine/models/glm_loop/architecture_fingerprint.py` | `SlotRecord(layer, visit, caches, index_source, dense, gate)`、`build_slot_records(config)`、`verify_weights(records, names)` | fixture config 必须满足 `build_slot_records`；测试对比独立重算；fixture index 调用 `verify_weights`；不修改其实现 |

> 引用外部仓库（只读参考，不引入依赖）：Miles `radixark/miles` @ `96842d30a508c2afd5846a1f8bc94f969e3c0eac` 的 `scripts/models/glm5.4-754B_15layer.py` / `glm5.4-754B.py`、`miles_plugins/models/glm_loop/{glm_loop,layers,loop_region,attention,reference}.py`、`tests/e2e/torchtitan/test_glm_loop_15layer_ep.py`、`tests/e2e/torchtitan/test_glm_loop_15layer_lora.py`、`tests/fast-gpu/test_glm_loop_megatron.py`、`docs/models/glm/glm5-4.md`；SGLang `sgl-project/sglang` @ `9f36269954fe` 的 `python/sglang/srt/configs/glm_loop.py`。HF release `zai-org/GLM-5.4` @ `e123c583d8cea643b7fec941d9b4b925a4ca4c2b` 与 `zai-org/GLM-5.4-BF16` @ `a546af7b525aac32187222e5fcff6a67ed960a08` 的 `config.json` 与 safetensors header 仅作观察参考（2026-12-24）；正式 pin 以 row 01 #1401 为准。

### 3.2 GLM-5.4 结构：full 与 15-layer fixture 对照

| 维度 | 官方 full `zai-org/GLM-5.4`（config 观察） | 15-layer fixture（Miles spec + 本方案提案） |
| --- | --- | --- |
| physical layers | 78（prelude 26 + loop 28 + coda 24） | **15**（prelude **7** + loop **4** + coda **4**） |
| execution slots | 106（26 + 2×28 + 24） | **19**（7 + 2×4 + 4） |
| routed experts | 256，top-8，shared 1 | **16**，top-8，shared 1（来自 spec 覆盖） |
| dense prefix | 3 层（`first_k_dense_replace=3`） | 3 层（0–2） |
| hidden / vocab | 6144 / 154880 | 6144 / 154880（同 full） |
| MLA | q_lora 2048, kv_lora 512, qk_nope 192 + qk_rope 64, v 256, 64 heads | 同 full |
| DSA | 32×128 indexer, `index_topk=2048`; `indexer_types` 21 full / 57 shared | 同参数；15 层 pattern 见 §4.2（6 full / 9 shared） |
| loop | 2 cycles, `loop_swa_window=128`, 2 个 damp gate | 同（2 cycles, window 128, 2 gates） |
| MoE FFN | dense 12288；routed/shared 2048 | 同 full |
| 权重/参数 | 754B；BF16 release ~1.5 TB（RFC §3.1） | **12,816,331,970 params**；BF16 payload **25.633 GB**；MXFP8 payload **15.063 GB** |
| 张量条目数 | MXFP8 release：59,044 E4M3 weight + 59,044 scales + 892 unquantized = 118,980 | BF16：**817** 逻辑 tensor（708 q-weight + 109 unquantized）；MXFP8：**1,525** 条目（708 weight + 708 `_scale_inv` + 109 unquantized） |

上游 Mes 15-layer spec（`scripts/models/glm5.4-754B_15layer.py` @ `96842d30a508`）只覆盖：

```python
# 上游原文（引用的外部仓库代码）
load_sibling_model_args(__file__, "glm5.4-754B",
                        prelude_layers=7, loop_layers=4, coda_layers=4, num_experts=16)
```

它没有给出 15-layer checkpoint 的 `config.json`、权重或 layer/expert 选择。上游测试 `test_glm_loop_15layer_ep.py` 说明 checkpoint 未发布、需从 FP8 cut 转 BF16；`test_glm_loop_15layer_lora.py` 给出 LoRA targets；这两个事实决定 row 04 必须把 15-layer fixture 的 config 生成、remap 与 provenance 变成可复现实现（见 §4）。

### 3.3 与依赖 01 / 03 的接口衔接

| 依赖 | 现状接口（只读） | row 04 的用法与边界 |
| --- | --- | --- |
| row 01 `checkpoint_identity`（#1401） | `checkpoint.json` 固定 `GLM-5.4` / `GLM-5.4-BF16` revision 与 290 文件 size/SHA-256；`verify_files(root, release, names=())`；`map_scales(root) -> {weight: scale}`；`modules_to_not_convert` 中 gate 名为 `model.language_model.loop_damp_gates.{cycle}`，shard 名为 `loop_region_gate_1_{cycle}` | fixture 自带 `fixture_manifest.json`，**不是** release snapshot，不调用 `verify_files` 校验 fixture；若采用 `sliced` 模式，先用 `verify_files` 校验 source release 文件再切片；MXFP8 fixture 的 `config.json` 顶层 `quantization_config.modules_to_not_convert` 使用 row 01 兼容命名，fixture 测试直接调用 `map_scales(fixture_root)` 断言精确映射；manifest 记录 source release revision 引用，不复制大 pin 表 |
| row 03 `architecture_fingerprint`（#1407） | `SlotRecord(layer, visit, caches, index_source, dense, gate)`；`build_slot_records(config)`；`verify_weights(records, names)`；15-layer fixture 19 slots 支持不需要额外代码 | fixture config 满足 `architectures == ["GlmLoopForConditionalGeneration"]`、`text_config` 的 `loop_*` 字段和 `indexer_types` / `mlp_layer_types` 契约；测试将 `build_slot_records(fixture_config)` 与 §4.2 独立表逐项相等；对 BF16/MXFP8 fixture index 调用 `verify_weights(records, weight_names)`（传入前过滤 `_scale_inv`，只传 weight 名）；不修改 row 03 文件；若 #1407 合并前字段变动，在实现时按锁定 commit/接口适配 |
| row 01/03 字段命名风险 | `indexer_types` / `mlp_layer_types` 长度必须等于 physical layers；`caches` 中 visit 1 用 `(layer, slot)`（因 fixture prelude=7，layer 与 first-visit slot 相等）；gate 名使用 shard 命名 `loop_region_gate_1_*` | fixture manifest 同时记录 config 名与 shard 名映射，测试双向解析；如果维护者统一成 `loop_damp_gates.*`，fixture 生成器仅改别名映射并重算 manifest hash（见 §5 R10） |

## 4. 方案设计

### 4.1 文件布局与交付物（实现阶段才创建）

| 路径 | 职责 |
| --- | --- |
| `rl_engine/models/glm_loop/fixture.py` | fixture config/schema/remap/loader 核心：`fixture_config(...)`、`tensor_schema(...)`、`remap_plan(...)`、`write_fixture(...)`、`load_fixture(...)`、`validate_fixture(...)`、`roundtrip_fixture(...)`；仅 CPU 可用，不 import CUDA |
| `rl_engine/models/glm_loop/capacity.py` | 纯 Python 预算模型：权重/LoRA/KV/top-k/replay/activation/HBM、host RAM、storage、sync 估算与 `CapacityReport`（`fits/tight/blocked`、`requires_measurement`），支持 measured override 与敏感度报告 |
| `rl_engine/models/glm_loop/tiny_reference.py` | tiny CPU reference：同 15/19 topology、tiny 维度；slot/cache/index-source/expert-ID/gate trace 与 loader/scale 自检；预留 row 08 attention oracle hook |
| `rl_engine/models/glm_loop/fixture_manifest.json` | 小体积提交物：schema version、fixture config canonical sha256、15-layer tensor schema digest、layer/expert/slot remap golden、dtype/format 规格、generator 版本；**不提交权重** |
| `tools/weights/build_glm54_fixture.py` | CLI：`build`（bf16/mxfp8/both，支持 `--tiny` / `--slice-source`）、`validate`、`roundtrip`、`budget`；流式写 shards，输出 `fixture_build_report.json` |
| `tests/models/glm_loop/test_fixture_schema.py` · `test_fixture_remap.py` · `test_fixture_roundtrip.py` · `test_tiny_reference.py` · `test_capacity.py` | CPU-only 单测与反例；15-layer metadata-only 测试；tiny 完整 round-trip；可选大文件慢测 |
| `tests/fixtures/glm_loop/tiny_golden_hashes.json` | tiny fixture 的 golden 字节/manifest 摘要，防 RNG/序列化漂移 |
| `docs/architecture/glm54-capacity-fixture*.md` · `docs/assets/rfc/glm54/capacity-fixture-onepager.svg` · `reports/experiments/glm54-capacity-fixture/reviews/` | 本方案文档、一页图、零上下文审阅记录（本轮产出；实现 PR 是否携带由主人决定） |

约定：权重文件（`.safetensors`）**绝不提交到仓库**；生成路径由 CLI 显式指定（如 `/scratch/glm54-fixture/{bf16,mxfp8}`）；`fixture_manifest.json` 与可选的 `fixture_build_report.json` 只含 config/schema/mapping/hash 元数据。

### 4.2 15-layer fixture config 与 remap 规则

#### 4.2.1 config 提案

以官方 `config.json`（`zai-org/GLM-5.4` @ `e123c583...`）为模板缩剪，保留 full 尺寸字段，只改 layer/loop/expert 相关字段；text-only，不含 vision、不含 NextN prediction layer（`num_nextn_predict_layers=0`，见 §5 R5）。

```json
{
  "architectures": ["GlmLoopForConditionalGeneration"],
  "model_type": "glm_loop",
  "text_config": {
    "model_type": "glm_loop_text",
    "vocab_size": 154880,
    "hidden_size": 6144,
    "intermediate_size": 12288,
    "moe_intermediate_size": 2048,
    "num_hidden_layers": 15,
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "n_routed_experts": 16,
    "num_experts_per_tok": 8,
    "n_shared_experts": 1,
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "first_k_dense_replace": 3,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
      "mrope_section": [8, 12, 12],
      "partial_rotary_factor": 1.0,
      "rope_theta": 8000000,
      "rope_type": "default"
    },
    "max_position_embeddings": 1048576,
    "index_topk": 2048,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "indexer_rope_interleave": true,
    "loop_prelude_layers": 7,
    "loop_layers": 4,
    "loop_cycles": 2,
    "loop_coda_layers": 4,
    "loop_swa_window": 128,
    "indexer_types": [
      "full", "full", "full", "shared", "shared", "shared",
      "full", "shared", "shared", "shared",
      "full", "shared", "shared", "shared", "full"
    ],
    "mlp_layer_types": [
      "dense", "dense", "dense",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse"
    ],
    "num_nextn_predict_layers": 0
  },
  "tie_word_embeddings": false
}
```

- `indexer_types` 取官方 78 层列表的**前 15 项**（full 位于 0,1,2,6,10,14；6 full / 9 shared）；`mlp_layer_types` 为 3 dense + 12 sparse。
- **MXFP8 变体**额外带顶层 `quantization_config`：从官方字段复制 `{"quant_method":"mxfp8","fmt":"e4m3","scale_fmt":"ue8m0","weight_block_size":[1,32],"activation_scheme":"dynamic"}`；`modules_to_not_convert` 生成为 fixture 的 **109** 个 unquantized module/tensor 前缀（7 个 global/gate + 60 norm + 18 indexer unquantized + 24 router = 109），并沿用 row 01 的 gate 配置名 `model.language_model.loop_damp_gates.{c}` / `.bias`，使 `map_scales` 可直接工作。BF16 变体省略 `quantization_config`，全部 tensor 为 BF16。
- **gate 字段校验**：`build_slot_records` 需要 `architectures` 与 `text_config` 的 `loop_*`、`indexer_types`、`mlp_layer_types`；`indexer_types` 首层必须 full（本 config 满足）。`num_nextn_predict_layers=0` 为本方案提案，见 §5 R5。

#### 4.2.2 layer 重映射（full 78 → fixture 15）

15-layer spec 只固定 7/4/4；本方案提案按“保留各 region 的 full/shared indexer 角色”选择 source physical layers：

| fixture physical | source full physical | indexer 类型（source 与 fixture 一致） | 角色 | 说明 |
| --- | --- | --- | --- | --- |
| 0–2 | 0–2 | full | prelude dense | 直接对应 full dense prefix |
| 3–5 | 3–5 | shared | prelude sparse | 用 fixture full 2 |
| 6 | 6 | full | prelude sparse | 新 full indexer |
| 7–9 | 27–29 | shared | loop visit0 稀疏 | 原 source 继承被剪掉的 full 26；**重映射到 fixture 6**（最近保留的 full） |
| 10 | 30 | full | loop visit0 稀疏 | 新 full indexer |
| 11–13 | 55–57 | shared | coda 稀疏 | 原 source 继承被剪掉的 full 54；**重映射到 fixture 10**（最近保留的 full） |
| 14 | 58 | full | coda 稀疏 | 新 full indexer |

这条映射的一个关键性质：source layers 27–29 / 55–57 在 full checkpoint 里本来就是 `shared`（没有 indexer 权重），fixture 对应层也保持 `shared`（无 indexer 权重）；只有被剪掉的 full layers 26 / 54 的继承关系需要重映射。因此 fixture `indexer_types` 恰好等于 full 列表前 15 项，`indexer` 权重存在性也与 source 一致。

对应的 **source slot map**（fixture slot → full 106-slot 编号；仅用于 provenance / remap 校验，不替代 fixture 自己的 cache key）为：fixture slots 0–6 → full slots 0–6（source layers 0–6 visit0）；slots 7–10 → full slots 27–30（source layers 27–30 visit0）；slots 11–14 → full slots 55–58（source layers 27–30 visit1，`54 + (source_layer - 26)`）；slots 15–17 → full slots 83–85（source layers 55–57 coda，`82 + (source_layer - 54)`）；slot 18 → full slot 86（source layer 58 coda）。注意 fixture coda 物理层 11–14 的 source layer 是 55–58，而 source slot 是 83–86；两者不同，测试显式区分。

**index_source 重映射规则**：对于 shared 物理层，若其 source full layer 已被剪掉，则指向 fixture 执行顺序中（first-visit chain）它前面最近的**保留 full** slot；其他保持原样。由此得到下方 19-slot 表。等价地，fixture config 经 row 03 `build_slot_records` 计算应得到同一结果，测试双实现交叉验证。

#### 4.2.3 19 个 slots 的 golden 表（row 03 `SlotRecord` 语义）

| slot | layer | visit | caches | index_source | dense | gate | config indexer |
| ---: | ---: | ---: | --- | ---: | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | True | | full |
| 1 | 1 | 0 | 1 | 1 | True | | full |
| 2 | 2 | 0 | 2 | 2 | True | | full |
| 3 | 3 | 0 | 3 | 2 | False | | shared |
| 4 | 4 | 0 | 4 | 2 | False | | shared |
| 5 | 5 | 0 | 5 | 2 | False | | shared |
| 6 | 6 | 0 | 6 | 6 | False | | full |
| 7 | 7 | 0 | 7 | 6 | False | | shared |
| 8 | 8 | 0 | 8 | 6 | False | | shared |
| 9 | 9 | 0 | 9 | 6 | False | | shared |
| 10 | 10 | 0 | 10 | 10 | False | `loop_region_gate_1_0` | full |
| 11 | 7 | 1 | 7,11 | 6 | False | | shared |
| 12 | 8 | 1 | 8,12 | 6 | False | | shared |
| 13 | 9 | 1 | 9,13 | 6 | False | | shared |
| 14 | 10 | 1 | 10,14 | 10 | False | `loop_region_gate_1_1` | full |
| 15 | 11 | 0 | 15 | 10 | False | | shared |
| 16 | 12 | 0 | 16 | 10 | False | | shared |
| 17 | 13 | 0 | 17 | 10 | False | | shared |
| 18 | 14 | 0 | 18 | 18 | False | | full |

要点：
- visit 1 slots 11–14 **不重新运行 indexer**，`index_source` 复用配对 visit 0（layer 7–9 → 6；layer 10 → 10），即使 layer 10 的 config 类型是 `full`；`caches=(7,11)` 等表示同时读取 first bank 的 slot 7 和自己的 slot 11。
- coda slot 15–17（layers 11–13，shared）的 `index_source=10`，即**第一个 visit 的 slot 10**，不是 visit 1 的 slot 14；这是 coda 入口最易错的边界。coda slot 18（layer 14，full）自己产生 top-k，`index_source=18`。
- gates 只在 layer 10 的 visit 0 / visit 1 结束后出现：slot 10 `loop_region_gate_1_0`，slot 14 `loop_region_gate_1_1`；coda 无 gate。
- 该表在实现时同时由 (a) 独立 reference 代码重算、(b) row 03 `build_slot_records(fixture_config)` 计算、(c) `fixture_manifest.json` golden 断言三方一致。

#### 4.2.4 expert 重映射（full 256 → fixture 16）

- 提案公式：`source_expert(e) = floor(e * 256 / 16) = 16 * e`，即 fixture expert `0..15` 映射到 source expert `0, 16, 32, …, 240`；一般化为 `floor(e * source_experts / fixture_experts)`，并要求严格递增、唯一、in-range。
- 切片时：`mlp.gate.weight` 取 source rows `[source_expert(e)]`（shape `[16, 6144]`）；`mlp.gate.e_score_correction_bias` 取对应 16 个元素；每个 `mlp.experts.{e}.*` 取对应 source expert；shared expert 不重映射；attention/indexer/norm/global 按 layer map 取。
- 运行时/日志/replay 中一律使用 fixture expert ID 0..15；manifest 记录 `expert_map`（fixture→source）与反向查询；replay stream 仍按 slot 编号（16 个 MoE slots：slots 3–18 去掉 dense 0–2 后共 16 个），visit 0/1 各自独立。
- 验证：对 fixture router 输出的 top-8 ID 检查范围 `[0,16)`、同一 token 内不重复、weight 归一化/scale 2.5 留给 row 24；对 mapping 检查唯一与 round-trip；反例包括重复 source ID、越界 source ID、负 ID、非递增/乱序。

### 4.3 Fixture 格式、生成、确定性与存储

#### 4.3.1 tensor schema（15-layer, text-only）

| 组 | 逻辑 tensor 数 | 其中 q-weight | 其中 unquantized | 参数量 | BF16 大小 (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| attention projections (`q_a/q_b/kv_a/kv_b/o`, 15 layers) | 75 | 75 | 0 | 2,475,294,720 | 4.611 |
| norms (`input/post_attn/q_a/kv_a`, 15 layers) | 60 | 0 | 60 | 222,720 | 0.0004 |
| dense MLP (layers 0–2) | 9 | 9 | 0 | 679,477,248 | 1.266 |
| routed experts (12 sparse ×16) | 576 | 576 | 0 | 7,247,757,312 | 13.500 |
| shared expert (12 sparse) | 36 | 36 | 0 | 452,984,832 | 0.844 |
| indexer (6 full) | 30 | 12 | 18 | 56,231,424 | 0.105 |
| router (`mlp.gate` + bias, 12 sparse) | 24 | 0 | 24 | 1,179,840 | 0.002 |
| global (`embed_tokens`, `norm`, `lm_head`) | 3 | 0 | 3 | 1,903,171,584 | 3.545 |
| loop gates (2 cycles × weight/bias) | 4 | 0 | 4 | 12,290 | <0.001 |
| **合计** | **817** | **708** | **109** | **12,816,331,970** | **23.872** |

（分组求和校验：75 + 60 + 9 + 576 + 36 + 30 + 24 + 3 + 4 = 817；q = 75 + 9 + 576 + 36 + 12 = 708；unquantized = 60 + 18 + 24 + 3 + 4 = 109；参数量求和 12,816,331,970，BF16 payload 25,632,663,940 B = 23.872 GiB。）

形状按官方 release header 观察与 Miles bridge 确认：`q_a_proj [2048,6144]`、`q_b_proj [16384,2048]`、`kv_a_proj_with_mqa [576,6144]`、`kv_b_proj [28672,512]`、`o_proj [6144,16384]`；**每个 full-indexer 物理层有 5 个 indexer tensor**：2 个 q-weight（`self_attn.indexer.wq_b.weight [4096,2048]`、`self_attn.indexer.wk.weight [128,6144]`）+ 3 个 unquantized tensor（`self_attn.indexer.weights_proj.weight [32,6144]`、`self_attn.indexer.k_norm.weight [128]`、`self_attn.indexer.k_norm.bias [128]`）。因此 6 个 full 层共 30 个 indexer tensor（12 q + 18 unquantized），参数量为 `6 × (4096×2048 + 128×6144 + 32×6144 + 128 + 128) = 6 × 9,371,904 = 56,231,424`；`k_norm.bias` 的 6 个条目必须同时出现在 `modules_to_not_convert` 与 109 个 unquantized 计数中。其余形状：dense MLP `gate/up [12288,6144]`、`down [6144,12288]`；routed/shared `gate/up [2048,6144]`、`down [6144,2048]`；router `mlp.gate.weight [16,6144]` + `mlp.gate.e_score_correction_bias [16]`；embed/head `[154880,6144]`；loop gate `[1,6144]` + `[1]`。MXFP8 变体的每个 q-weight `[N,K]` 对应 `weight_scale_inv` shape `[N, ceil(K/32)]`，与观察到的官方 header 一致（例如 `q_b_proj` scale `[16384,64]`，`kv_b_proj` `[28672,16]`）。

#### 4.3.2 两种格式

| 格式 | 内容 | tensor 条目 | payload 字节 | 用途 |
| --- | --- | ---: | ---: | --- |
| `bf16` | 全部 817 个逻辑 tensor 存 BF16；无 scale | 817 | **25,632,663,940 B**（23.872 GiB / 25.633 GB） | row 05 native Miles BF16 smoke、单 GPU 容量/加载基线 |
| `mxfp8` | 708 个 q-weight 存 E4M3 + 708 个 `weight_scale_inv` U8（E8M0 code）+ 109 个 unquantized BF16 | 1,525 | **15,063,054,724 B**（14.029 GiB / 15.063 GB；其中 E4M3 weight 10,910,564,352 B，scale 340,955,136 B，BF16 3,811,535,236 B） | 验证 `map_scales`、scale shape/dtype、dequant、loader round-trip 与 row 46 接口 |

- `bf16` 格式的 dtype 约定：所有 unquantized tensor（norms、router weight/bias、indexer k_norm/weights_proj、gates、embed/norm/lm_head）使用 BF16，与观察到的 BF16 release 抽样 header 一致；如果 row 01/03 或官方 header 显示某些 text-only tensor 是 FP32（例如预测层/特殊 bias），fixture schema 将按 pin 调整并重算 manifest（§5 R9）。
- `mxfp8` 格式的 unquantized dtype 同样先按 BF16 建模；E4M3 码与 U8 scale 使用 `rl_engine.moe.mx_format.mx_quantize(..., "e4m3")` 生成，scale 编码为 E8M0（bias 127，拒绝 code 255 NaN）；`weight_scale_inv` 的 shape 使用 `[N, ceil(K/32)]`，每行独立 scale（1×32 block）。当 `provenance=sliced` 时，**不重新量化**：直接复制 source 的 E4M3 codes 与 U8 `_scale_inv`，并用 `map_scales`/shape 校验。
- **官方 release 的 1×32 scale 语义**由 row 01 pin 与 row 46 loader 负责；synthetic 量化使用仓库既有 `mx_format` 冻结规则，**不声称**与官方 release 对同一 logical weights 产生相同 codes（§5 R11）。

#### 4.3.3 确定性生成算法

1. **seed 派生**：公开参数 `seed: int = BASE_SEED = 20261224`（CLI `--seed` 同值）；每个 tensor 的 generator seed = `int.from_bytes(sha256(f"{seed}:{schema_version}:{tensor_name}".encode()).digest()[:8], "little")`。公式**不包含 format**：`bf16` 与 `mxfp8` 从同一套逻辑 FP32 源值派生（`bf16` 做 RNE cast；`mxfp8` 从同一 FP32 源值调用 `mx_quantize`），以便两种格式可对照/可复算；与 shard 顺序、并行度、进程数无关。manifest 记录实际 `seed`、`seed_policy` 与 `schema_version`；同 seed 不同顺序结果一致、不同 seed 结果不同。
2. **数值初始化**（先得到逻辑 FP32 源值，再按格式落盘）：
   - 2D 线性权重：`N(0, 1) / sqrt(K_out_in)`（即 `scale = 1/sqrt(in_features)`），再按目标 dtype 转换：BF16 直接 RNE cast；MXFP8 先 FP32 量化（`mx_quantize`），保存 codes/scales。
   - norm / k_norm：`weight = 1 + 0.1 * N(0,1)`；`k_norm.bias = 0.1 * N(0,1)`。
   - router `mlp.gate.weight`：`N(0, 1/sqrt(H))`；`e_score_correction_bias`：`0.01 * N(0,1)`（保证有限、非全零）。
   - loop gates：为让 fixture 测试 gate 产生非平凡行为，synthetic fixture 使用 `weight ~ N(0, 1/sqrt(H))`、`bias = 0`，manifest 标注 synthetic；若需要复用参考初始化（weight=0, bias=-log(cycles-1)），可用零权重/零 bias，但 trace 仍验证 gate 被调用（§5 R13）。
   - embed/lm_head：`N(0, 1/sqrt(H))`；所有生成与落盘前/后都断言 finite（拒绝 NaN/Inf）。
3. **写入**：按 tensor 逐项生成并流式写入分片；每片目标 payload ≤ 2 GiB（便于控制 host RAM 峰值）；`safetensors.torch.save_file` 写临时文件再原子 rename；`model.safetensors.index.json` 在全部 shard 写完后生成，含 `weight_map` 与 `metadata.total_size`。
4. **golden / manifest**：
   - `fixture_manifest.json`（小文件可提交）包含 `schema_version`、`fixture_id`、canonical config sha256、tensor schema digest、layer/expert/slot/index-source golden、format counts/bytes、generator version、`synthetic` flag、`seed`、`seed_policy`；**不含权重**。
   - 完整生成时 CLI 另外写 `fixture_build_report.json`（不强制提交，可放 `/scratch`；PR body 引用路径）：每个 shard 的 size/SHA-256、每个 tensor 的 sha256（可选；817 条约 ~100 KB）、summary `payload_sha256`。row 05/10 把该 report 与 fixture 一起归档。`validate_fixture` 对 15-layer 必须找到 report（或 manifest 内嵌的 shard digest）；缺失且未显式 `require_hashes=False` 时失败，不能把“没有 report”当成校验通过。
   - tiny fixture 的完整 golden 字节/哈希提交在 `tests/fixtures/glm_loop/tiny_golden_hashes.json`；生成算法或 torch RNG 变化会使测试立即失败，而不是静默漂移。
   - `provenance`：`"synthetic"` 或 `"sliced"`；synthetic 时 manifest、生成的 `README`、safetensors `__metadata__["rlk_fixture"]="synthetic-v1"` 都明确标记；sliced 时记录 source repo/revision、`verify_files` 通过的文件列表、mapping 与 source tensor hash。

#### 4.3.4 存储预算

- BF16 fixture payload 25.633 GB；MXFP8 15.063 GB；两者都生成约 **40.70 GB**；加 shard headers、index、manifest、build report 约 < 50 MB；建议预留 **≥ 100 GB** 磁盘（含临时 shard、round-trip 校验副本、row 05 replay output store 16 GB、LoRA checkpoint < 1 GB、日志）。
- 仓库本身只放 manifest/schema/tiny golden，预计 < 500 KB；不提交任何权重。
- 若采用 `sliced` 模式，还需额外存放源 full release（`GLM-5.4` ~? MXFP8 / `GLM-5.4-BF16` ~1.5 TB，按 row 01 pin 的发布大小）；row 04 默认 synthetic，sliced 仅作为 owner 选择（§5 R1）。

### 4.4 校验入口与公共 API

建议最小接口（未实现，待确认后落地）：

```python
# rl_engine/models/glm_loop/fixture.py（提案）
def fixture_config(*, layout=(7, 4, 2, 4), experts=16, format="bf16") -> dict: ...
def tensor_schema(config: dict, format: str) -> dict[str, TensorSpec]: ...
def remap_plan(config: dict, source_layout=(26, 28, 2, 24), source_experts=256) -> RemapPlan: ...
def write_fixture(root: Path, config: dict, format: str, *, seed: int = 20261224,
                  source: Path | None = None) -> FixtureManifest: ...
def load_fixture(root: Path) -> FixtureArchive: ...  # lazy, validates config/index/manifest
def validate_fixture(root: Path, *, check_weights: bool = True,
                     require_hashes: bool = True) -> FixtureReport: ...
def roundtrip_fixture(root: Path, out: Path) -> RoundtripReport: ...
```

`FixtureArchive` 暴露 `config`、`manifest`、`keys()`、`__getitem__(name)`、`get_slice(name)`、`shape(name)`，形态与 `SafetensorsDir` / `OriginalCheckpointSource` 兼容；`tensor(name)` 返回原 dtype（E4M3/F8_E4M3 或 BF16），`dequantized_bf16(name)` 对 MXFP8 q-weight 显式 dequant（使用 `mx_format.e8m0_decode` + `e4m3_decode` 的 per-row block-32 逻辑，输出 BF16/FP32），不静默转换。

`validate_fixture` 固定检查顺序（失败即报错；不回退到宽松加载；`modules_to_not_convert` 为“module 前缀 + bias tensor 全名”清单，展开后必须恰好 109 个 unquantized tensor，且 `map_scales` 返回 708 对）：

1. `config.json`、`fixture_manifest.json`、`model.safetensors.index.json` 解析与 canonical `spec_sha256` 一致；
2. format/provenance/config 与 manifest 一致（synthetic 标记必须存在；sliced 必须带 source info）；
3. `build_slot_records(config)` 与独立 reference golden 完全相等（19 个 `SlotRecord`，含 `caches`/`index_source`/`dense`/`gate`）；
4. `verify_weights(records, index_names)`（row 03 接口）通过；传入前显式过滤掉 `_scale_inv`（只传 weight 名，避免依赖 row 03 对 scale 名的过滤行为）；额外完整 schema 校验：每个 tensor 的 name/shape/dtype/quantized 标志与 `tensor_schema(config, format)` 全等，无缺/多/重名；所有读取到的 tensor 断言 finite（拒绝 NaN/Inf）；
5. MXFP8：`map_scales(root)`（row 01 接口）返回的映射集与 schema 全等（708 条）；scale shape 必须 `[N, ceil(K/32)]`，dtype U8；unquantized 集合等于 `modules_to_not_convert` 展开后的 109 个 unquantized tensor——`modules_to_not_convert` 采用“module 前缀（如 `...input_layernorm`、`...k_norm`、`...weights_proj`、`...mlp.gate`）+ 独立 bias tensor 全名（如 `...k_norm.bias`、`...mlp.gate.e_score_correction_bias`、`loop_damp_gates.*.bias`）”的语义，展开后恰好 109 个；BF16 格式确认无 `_scale_inv`；
6. remap：`layer_map` / `expert_map` / `source_slot_map` 唯一、in-range、round-trip；indexer 存在性与 `indexer_types` 一致；shared 层无 indexer 权重；
7. loader：每个 shard 实际读取成功，tensor 字节/哈希与 build report 或 tiny golden 一致（15-layer 缺 report 且未显式 `require_hashes=False` 时失败）；`roundtrip` 写回后再逐 tensor 比较（bitwise `torch.equal` + dtype/shape + 名称映射）；
8. 任何上述步骤失败都抛出带具体 tensor/section/实际值 vs 期望值的错误，不返回“部分通过”。

CLI（建议）：

```bash
# 实现阶段在 CPU 机器上可运行（tiny）；完整 15-layer 需 ≥50GB 临时空间
python tools/weights/build_glm54_fixture.py build --tiny --formats both --out /tmp/glm54-tiny
python tools/weights/build_glm54_fixture.py validate /tmp/glm54-tiny --roundtrip
python tools/weights/build_glm54_fixture.py build --formats both --seed 20261224 --out /scratch/glm54-fixture
python tools/weights/build_glm54_fixture.py validate /scratch/glm54-fixture --roundtrip
python tools/weights/build_glm54_fixture.py budget --format bf16 --device-gb 96 --json
```

`--tiny` 使用 §4.5 的 tiny 维度但保留 15/19 topology；`--formats both` 生成 bf16 与 mxfp8；`--slice-source PATH` 为可选 sliced 模式（需 source release 已通过 row 01 `verify_files`）；`budget` 输出 `CapacityReport`（含 HBM/host RAM/storage/sync 四个维度，见 §4.7.4）。

### 4.5 Tiny CPU reference

**定位**：row 04 的 tiny CPU reference 是**独立于 CUDA 与生产 loader 的 CPU 参考实现**，用于验证 fixture/remap/index-source/expert-ID/scale/loader 契约；它不实现数值 attention oracle（row 08）或 router 数值参考（row 24），也不作为生产 runtime 路径。实现上使用与 15-layer **相同的 loop topology（7/4/2/4 → 19 slots）**，但 tiny 维度：

| 字段 | tiny 提案值 |
| --- | --- |
| physical / slots | 15 / 19（prelude 7, loop 4, cycles 2, coda 4） |
| `hidden_size` | 64 |
| `vocab_size` | 128 |
| `intermediate_size` / `moe_intermediate_size` | 128 / 32 |
| `n_routed_experts` / `top_k` / shared | 4 / 2 / 1 |
| `q_lora_rank` / `kv_lora_rank` | 32 / 16 |
| `num_attention_heads` / `qk_nope` / `qk_rope` / `v` | 4 / 8 / 8 / 8 |
| `index_n_heads` / `index_head_dim` / `index_topk` | 2 / 16 / 8 |
| `indexer_types` / `mlp_layer_types` | 与 15-layer 相同（full 0,1,2,6,10,14；dense 0–2） |
| `loop_swa_window` | 4 |
| `rope_parameters.mrope_section` | `[1, 1, 2]`（`sum×2 = qk_rope_head_dim = 8`） |

**tiny reference 的职责与 trace**（`tiny_reference_forward(input_ids, weights, *, attention=None, router=None) -> TinyTrace`）：
- 使用确定性的 CPU 权重（可来自 tiny fixture 或独立生成的 tiny map）；执行 19 slots，每个 slot 记录：`slot`、`layer`、`visit`、`cache_keys`（新增/读取的 cache）、`index_source_slot`、`indexer_ran`（仅 first-visit/full 或 coda full slot 为 True）、`expert_ids`（MoE slot；visit 0/1 独立）、`gate`（若该 slot 结束一个 cycle）、`input_hash`/`output_hash`（便于定位）。
- **stand-in attention**：默认使用最小确定性 op（例如只读取 cache bank 做加权/投影并返回同 shape），其目的只是触发 slot 顺序、cache 读写记录与 index source 选择；不检查 attention 数值、重叠位置或 softmax。接口 `attention` 可注入 row 08 的 `two_bank_reference`，届时再验证数值一致性（行 08 职责）。
- **stand-in router**：默认根据 slot/hidden 的确定性函数产生 top-2 expert ID（或读取 fixture router 权重的简化 top-k），用于检查 ID 范围/去重/visit 独立/replay stream；数值 router 由 row 24/25 验证。
- **独立不变量断言**：
  1. 权重共享：同一 physical layer 的 visit 0 与 visit 1 slot 引用同一 weight object/name；但 cache/state dict 以 slot 为 key，19 个 slot 各自独立；
  2. slot 顺序：严格 `[0..18]`；slot 7–10 为 layer 7–10 visit0，slot 11–14 为 layer 7–10 visit1，slot 15–18 为 layer 11–14 coda；
  3. index source：visit1 的 slot 11–14 读取配对 visit0 的 top-k（6/6/6/10），不重新运行 indexer；coda slot 15–17 读取 slot 10 的 first-visit selection，不读取 slot 14；coda slot 18 自行运行 indexer；
  4. gates：slot 10 / 14 各触发一次 `loop_region_gate_1_0` / `_1`，顺序固定；无重复；
  5. expert IDs：**15-layer fixture** 的 `n_routed_experts=16` → 每个 MoE slot（16 个）输出 top-k fixture ID 唯一且在 `[0,16)`；**tiny reference** 的 `n_routed_experts=4` → ID 唯一且在 `[0,4)`（通用断言为 `0 <= id < config.n_routed_experts`；`16 个 MoE slots` 与 `16 个 experts` 是不同概念，tiny 中二者数值不同）。tiny 反例必须验证 ID=4 与 ID=15 被拒绝。source map 采用通用 `source = floor(e * source_experts / fixture_experts)`：15-layer 验证 `(256,16) → [0,16,32,…,240]`，tiny 用独立测试 case `(8,4) → [0,2,4,6]`（tiny 权重不声称来自 full release；只验证通用映射函数唯一/in-range/round-trip）；visit0/visit1 独立 stream；
  6. 确定性：相同输入与 seed 两次运行 trace/logits bitwise 相等；
  7. loader/scale：tiny bf16 与 mxfp8 fixture 的 save→load→roundtrip 逐 tensor bitwise 相等；`map_scales` 精确。
- **反例**：手动破坏 config（例如把 coda `indexer_types` 首层改 full、删除 full 层、把 visit1 source 指向错误 slot、swap visit stream）必须让 reference 断言或 fixture validation 失败；不得静默通过。

### 4.6 CPU/GPU 测试设计与 H20 验证计划

#### 4.6.1 CPU / CI 测试

| 测试文件 | 覆盖 | 预期规模 |
| --- | --- | --- |
| `test_fixture_schema.py` | 15-layer schema 的 tensor 命名/形状/dtype/quantized 标志/数量（817 / 1525）；**indexer 每组 5 tensor（2 q + 3 unquantized，含 `k_norm.bias [128]`），6 full 层共 30/12/18，参数 56,231,424**；与官方 release 抽样 header 对齐；MXFP8 `scale_inv` shape `[N, ceil(K/32)]`；config↔schema 一致性；`modules_to_not_convert` 展开语义与 109 项清单；BF16 无 scale | 元数据级，秒级，不分配大权重 |
| `test_fixture_remap.py` | 19-row slot/index-source golden；独立重算 vs row 03 `build_slot_records`；layer_map/expert_map/index-source/source-slot remap；名字双向映射；错误 remap 反例（loop 入口、coda 入口、visit 误用自身、重复/越界、tiny expert ID=4/15） | 秒级 |
| `test_fixture_roundtrip.py` | tiny fixture（bf16 + mxfp8）生成→`validate_fixture`→`roundtrip_fixture` bitwise 相等；`map_scales`；`verify_weights`（过滤 `_scale_inv`）；`SafetensorsDir`/`OriginalCheckpointSource` 兼容读取；损坏 shard/index/manifest/名字/shape/dtype/NaN/Inf 反例；缺 `fixture_build_report.json` 时 15-layer `validate_fixture` 默认失败；seed 入 hash 的测试（同 seed 不同 shard 顺序/并行度一致、不同 seed 不同、bf16/mxfp8 共享逻辑源）；tiny golden；可选 `slow` 15-layer 完整生成/roundtrip（默认跳过或需显式 flag） | tiny 秒级；完整 15-layer 磁盘/时间受限时标记慢测 |
| `test_tiny_reference.py` | tiny reference 的 19-slot trace、共享权重身份、cache/index-source/expert-ID（`[0,4)`）与 gate 断言、确定性、swap visit 反例、generic expert map `(8,4)→[0,2,4,6]`、stand-in 边界说明 | 秒级 |
| `test_capacity.py` | §4.7 表格数值、组件求和（kv_cache 与 indexer_topk 不重复）、HBM/host RAM/storage/sync 四个维度、LoRA target 推导（105 模块/210 tensors/20,782,080 params/41,564,160 B）、verdict 阈值（fits/tight/blocked）、`requires_measurement`/`missing_inputs`、measured override、JSON 字段稳定 | 秒级 |

固定命令（实现后执行；本轮不创建实现文件）：

```bash
python -m pytest tests/models/glm_loop -q
python -m pytest tests/models/glm_loop/test_fixture_schema.py tests/models/glm_loop/test_fixture_remap.py \
  tests/models/glm_loop/test_tiny_reference.py tests/models/glm_loop/test_capacity.py -q
python -m pytest tests/runtime/test_layout_compatibility.py tests/build -q
python ci/run.py layout
pre-commit run --all-files
mypy rl_engine/models/glm_loop tools/weights/build_glm54_fixture.py
```

tiny CLI 冒烟（CPU，无需 GPU）：

```bash
python tools/weights/build_glm54_fixture.py build --tiny --formats both --out /tmp/glm54-tiny
python tools/weights/build_glm54_fixture.py validate /tmp/glm54-tiny --roundtrip
```

#### 4.6.2 目标 H20（1× NVIDIA H20 96GB, SM90）验证计划

H20 本轮不可用（当前执行环境无 GPU），因此以下为**实现阶段的验证计划**；未执行的项目在 PR/报告中标记 `pending`，不得写成通过。

1. **环境登记**：记录 H20 GPU 型号/显存、driver/CUDA、PyTorch、safetensors、Miles/SGLang image digest 与 commit（与 row 02 framework_snapshot 对齐）、host RAM、可用磁盘、文件系统。若无法获得兼容 Miles/SGLang image，先完成 CPU fixture 与预算报告，并把 native smoke 标为 blocked（RFC §6）。
2. **fixture 生成与自检（H20 主机或同规格 CPU 节点）**：
   - `build --formats both --out /scratch/glm54-fixture`（synthetic，seed 20261224）；记录耗时、峰值 host RAM、磁盘占用、`fixture_build_report.json` 的 shard SHA-256；
   - 再次生成到不同目录（至少抽检若干 shard 或完整若时间允许）验证确定性；运行 `validate --roundtrip` 与 `map_scales`；确认 manifest 标记 `synthetic`。
3. **容量实测（与 §4.7 解析值对照）**：
   - 用 `capacity.py` 或独立脚本在 H20 上加载 BF16 fixture 到实际训练/rollout 路径（优先 row 05 launcher；若 row 05 未就绪，先用 `SafetensorsDir`/目标框架模型构建做加载/前向 smoke），记录 `torch.cuda.max_memory_allocated/reserved`、`nvidia-smi --query-gpu=memory.used`、host peak RSS、OOM/swap；
   - 至少测 §4.7 的 S2（trainer-only BF16 LoRA, seq 4096）、S3（colocated 单份 base + max_total_tokens 8192）、S4（colocated 双份 base + 8192）；S5（65536 tokens + 16×4096 replay 在 HBM）仅在需要时运行并必须记录是否超过安全水位；
   - 测一次 LoRA adapter sync：210 tensors / 20,782,080 params / 41,564,160 B payload 的传输时间与校验开销；测 KV/top-k 分配随 token 数的变化（4096/8192/65536）；测 replay 存储位置（HBM vs host/disk）；
   - 输出 **H20 `ValidationReport`**（与 `CapacityReport` 分开定义）：字段至少含 `schema`、`hardware`、`software`、`fixture_hashes`、`scenario`（tokens/responses/replay placement/topology）、`measured`（peak HBM allocated/reserved、host peak RSS、storage used、sync ms/bandwidth）、`analytic`（对应的 `CapacityReport`）、`headroom_gb`、`status: pass|pending|blocked`、`missing_inputs`；`status` 仅在全部验证与实测通过时为 `pass`，未执行/缺硬件为 `pending`，执行后失败/OOM/超过安全水位为 `blocked`。
4. **通过标准**：
   - CPU 测试全部通过（不跳过关键用例；硬件相关 skip 必须列出）；
   - fixture manifest/schema/remap/scales/roundtrip 全部通过；
   - H20 实测峰值显存 ≤ 标称 96GB 的 90% 安全水位（约 86.4 GB ≈ 80.47 GiB；以 H20 实际可用显存为准）且无 OOM/swap；若超过则记录为 `blocked` 并给出降低 `max_total_tokens`、将 replay/冻结 base 放 host/disk 或调整拓扑的建议；
   - 所有 synthetic/sliced 来源、hash、命令、版本与未执行项在报告/PR body 明确列出。

### 4.7 容量预算（HBM / host RAM / storage / KV / replay / sync）

以下为**解析估算**，单位同时给出 GiB（2^30）与 GB（10^9）；假设：BF16 权重按 2 bytes；MLA KV cache 每 slot 每 token 存 `kv_lora_rank 512 + qk_rope_head_dim 64 = 576` 个 BF16 元素；19 slots 各自独立 KV cache；indexer top-k 每 token 每 slot 存 `2048` 个 int32；replay 与 cache 均为单引擎 rank（单 GPU）口径；attention/workspace 需 H20 实测，表中给保守预留而非声称实测。

场景基准必须显式记录：`tokens`（KV/top-k 长度）、`responses` / `replay_tokens`（replay 规模）、`base_copies`、`trainer_present`、`replay_placement`。**indexer top-k 采用 19-slot 保守口径**（上游 15-layer test 注释 “19 slots × 2048 int32 = 156 KB per KV token per rank”，与引擎按 19 slots pin top-k buffer 一致）；按逻辑生产者只有 6 个 full first/coda slots 会产生新 top-k，若实现只按 6 个 slot 分配存储/重放，则 top-k 与 indexer replay 可缩小至 6/19（约 31.6%）。`capacity.py` 用参数 `topk_slots=19` 默认保守值，并在报告中同时给出 `producer_slots=6` 敏感度值（不改变下面的保守预算表）。

#### 4.7.1 公式

- **权重**：`W_bf16 = 12,816,331,970 × 2 = 25,632,663,940 B`；`W_mxfp8 = 15,063,054,724 B`（见 §4.3.2）。
- **LoRA adapter**：固定目标集合（rank 16, alpha 32；A `[r, in]`，B `[out, r]`）：
  - attention：每 physical layer 4 个目标 `q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`o_proj`（**排除 `kv_b_proj`**；与上游 Miles `test_glm_loop_15layer_lora.py` 的 LoRA targets 一致）；15 层 ×4 = 60 模块；
  - dense MLP（layers 0–2）：`mlp.gate_proj/up_proj/down_proj`；3 层 ×3 = 9 模块；
  - sparse MLP shared expert（layers 3–14）：`mlp.shared_experts.gate_proj/up_proj/down_proj`；12 层 ×3 = 36 模块；
  - 合计 **105 模块 / 210 tensors**；每目标 A/B 参数 = `r × (in + out)`：
    - attention/layer：q_a `16×(6144+2048)=131,072`、q_b `16×(2048+16384)=294,912`、kv_a `16×(6144+576)=107,520`、o `16×(16384+6144)=360,448` → 893,952；×15 = 13,409,280；
    - dense/layer：3×294,912 = 884,736；×3 = 2,654,208；
    - shared/layer：3×131,072 = 393,216；×12 = 4,718,592；
    - 合计 **20,782,080 params / 41,564,160 B BF16（39.64 MiB / 0.0387096 GiB）**；routed experts、`kv_b_proj`、indexer、router、damp gates frozen。
- **KV cache**：`KV(tokens) = slots × (512 + 64) × 2 × tokens = 19 × 1,152 × tokens = 21,888 × tokens` bytes。
- **indexer top-k cache/replay**：`TOPK(tokens) = topk_slots × 2,048 × 4 × tokens = 19 × 8,192 × tokens = 155,648 × tokens` bytes（`topk_slots=19` 保守；producer 敏感度 `topk_slots=6` 时 49,152 × tokens）。
- **indexer replay output**：`R_index = responses × replay_tokens × TOPK(1)`；16 responses × 4096 tokens = `16 × 4096 × 155,648 = 10,200,547,328 B`（9.50 GiB / 10.20 GB）；若 `topk_slots=6` 则 3.0 GiB。
- **routing replay**：16 个 MoE slots × top-8 × 4 B = `512 B/token`；16×4096 tokens = **33,554,432 B (32 MiB / 0.03125 GiB)**（若存 int64 则 64 MiB）。
- **sync**：每次同步只发 LoRA adapter **41,564,160 B**（BF16）+ 210 tensor 元数据/校验；瞬时 FP32 staging 约 2× = **83,128,320 B (79.3 MiB)**；初始加载 base BF16 每份 23.87 GiB；传输耗时按 PCIe/NVLink 带宽实测记录（`measured_ms` / `measured_bandwidth_gbs`，未测为 null）。
- **storage**：BF16 25.633 GB + MXFP8 15.063 GB + 元数据/临时 ≈ **40.746 GB payload**；建议 ≥100 GB 可用（含临时/round-trip/row 05 replay store 16 GB/LoRA checkpoint）。
- **host RAM**：生成器按 shard ≤2 GiB 流式写，峰值目标 **≤8 GiB**（tiny 测试 <1 GiB）；native smoke 若使用 `--lora-base-cpu-backup`，host 需保存一份 BF16 base **23.872 GiB** + 进程/缓存/replay buffer（`replay_buffer_gib` 未定，按实际存储位置记录），建议 ≥64 GiB；H20 主机实际内存待确认（§5 R12）。
- **activation/workspace 假设与敏感度**：S2–S5 的 `activation_workspace_reserve=8.0 GiB` 是保守估算，假设 microbatch 1、full activation recompute、chunked logits、attention/MoE 临时与 CUDA graph/allocator 不超此值；它不是实测值，`requires_measurement=true`。敏感度（按安全水位 80.466 GiB）：S3 可容纳 activation ≤ 50.87 GiB，S4 ≤ 27.00 GiB，S5 仅 ≤ 8.016 GiB（即若 S5 的 activation/workspace > 8.016 GiB 则明确超过安全水位）；H20 必须用实测峰值替换该假设。

#### 4.7.2 KV / top-k 表（19 slots，BF16 KV，int32 top-k）

| tokens | KV cache | indexer top-k | 合计 | 合计 (GB) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 0.083 GiB | 0.594 GiB | 0.677 GiB | 0.727 GB |
| 8,192 | 0.167 GiB | 1.188 GiB | 1.354 GiB | 1.454 GB |
| 32,768 | 0.668 GiB | 4.750 GiB | 5.418 GiB | 5.817 GB |
| 65,536 | 1.336 GiB | 9.500 GiB | 10.836 GiB | 11.635 GB |

#### 4.7.3 H20 96GB 场景预算（解析估算，非实测）

安全水位假设：标称 96 GB = `96×10^9 B / 2^30 = 89.407 GiB`；`safety_fraction=0.90` → **80.466 GiB**；`fits` 要求 `total ≤ safety_limit - 1.0 GiB = 79.466 GiB`（保留至少 1 GiB 测量余量）；`tight` 为 `79.466 < total ≤ 0.95×nominal = 84.937 GiB`（要求 H20 实测，不得当作默认配置通过）；`blocked` 为 `total > 84.937 GiB`、缺少必要输入/显式超限。`activation/workspace` 预留为保守估算，包含 attention/MoE 临时、CUDA graph/allocator/NCCL 余量需实测；下表仅用于设计决策与 H20 对照。

表中的 `trainer opt/grad = 0.30 GiB` 包含 trainer LoRA adapter + 梯度 + Adam/FP32 状态与杂项（保守合计）；`rollout adapter = 0.039 GiB` 为单个 rollout engine 的 LoRA payload；S2 trainer-only 不含 rollout adapter 与 KV/rollout replay。

| 场景 | 组成（GiB，未列 0） | 估算合计 | 相对安全水位 80.466 GiB | 结论/建议 |
| --- | --- | ---: | --- | --- |
| S1 CPU 生成/校验/tiny 测试 | GPU 0；host <8 GiB（流式 shard）；storage 40.746 GB payload（两种格式）；建议磁盘 ≥100 GB | — | host/storage | 无需 GPU；需足够的临时/round-trip 盘 |
| S2 H20 trainer-only BF16 LoRA，seq 4096 | base 23.872 + trainer opt/grad 0.30 + activation 8 + margin 4 | **36.17 GiB** | 余量充足（fits） | 单卡 H20 可优先验证 |
| S3 H20 colocated 单份 base + max_total_tokens 8192，replay 放 host/disk | base 23.872 + trainer 0.30 + rollout adapter 0.039 + KV 0.167 + topk 1.188 + routing 0.031 + activation 8 + margin 4 | **37.60 GiB** | 余量充足（fits） | 推荐默认容量配置 |
| S4 H20 colocated 双份 base（trainer+rollout）+ 8192 tokens，replay 放 host/disk | 2×base 47.745 + trainer 0.30 + rollout adapter 0.039 + KV 0.167 + topk 1.188 + routing 0.031 + activation 8 + margin 4 | **61.47 GiB** | 余 19.0 GiB（fits） | 可尝试；需实测确认 |
| S5 H20 双份 base + 65536 tokens + 16×4096 indexer replay 常驻 HBM | 2×base 47.745 + trainer 0.30 + rollout adapter 0.039 + KV 1.336 + topk 9.500 + indexer replay 9.500 + routing 0.031 + activation 8 + margin 4 | **80.45 GiB** | 仅余 ~0.016 GiB 到安全水位（按 1 GiB margin 规则为 **tight**） | **不推荐默认**；需实测并缩小 max_total_tokens/降低并发/将 replay 移到 host/disk |

> 注：S5 说明上游 8×H200 配置中 `max_total_tokens=65536` 与 16×4096 replay 的显存开销在单卡 H20 上非常紧张；S5 的 `80.45 GiB` 仅比 `80.466 GiB` 安全水位少 `0.016 GiB`（且 activation 假设仅 8 GiB 未实测），按 `fits` 需 1 GiB 余量规则判为 `tight`。row 04 的容量结论是“fixture 权重本身（23.9 GiB）和单卡 LoRA/短上下文可容纳，但 native 16-response/65k-token 全开配置需要在 H20 上实测并可能降配置或使用多卡”。这不是实现阻塞，而是需要主人/row 05 决定运行拓扑的输入。

#### 4.7.4 budget 输出契约（实现阶段）

`CapacityReport` 与 H20 `ValidationReport` 是两套 schema，状态词表分开：

- **`CapacityReport`（解析/估算）**：`verdict ∈ {fits, tight, blocked}`；不定义 `pass/pending`；`requires_measurement` 指示是否仍有估算项（`measured` 未全部替换时为 `true`）；`missing_inputs` 列出待补实测项。`tight`/`blocked` 阈值见 §4.7.3。
- **H20 `ValidationReport`（实测）**：`status ∈ {pass, pending, blocked}`；`pending` = 未执行/缺少硬件或软件；`pass` = 全部测试/校验通过且实测 peak HBM ≤ `0.90 × nominal`、无 OOM/swap；`blocked` = 已执行但出现失败/OOM/超过安全水位或缺失必需依赖（同时记录 `missing_inputs`）。

`CapacityReport` 示例（S3 场景；组件互不重叠，求和与 §4.7.3 一致）：
```json
{
  "schema": "rlkernel.glm54_fixture_capacity.v1",
  "fixture": {"id": "glm54-15layer-e16", "format": "bf16", "provenance": "synthetic", "seed": 20261224},
  "scenario": {
    "device": {"name": "H20-96GB", "nominal_gb": 96, "nominal_gib": 89.407, "safety_fraction": 0.9, "safety_limit_gib": 80.466},
    "base_copies": 1, "trainer_present": true, "replay_placement": "host_or_disk",
    "kv_tokens": 8192, "replay": {"responses": 16, "replay_tokens": 4096, "topk_slots": 19, "placement": "host_or_disk"},
    "activation": {"reserve_gib": 8.0, "assumption": "seq>=8192, microbatch 1, full recompute, chunked logits; PENDING H20 measurement"},
    "lora": {"rank": 16, "alpha": 32, "modules": 105, "tensors": 210, "params": 20782080,
             "targets": ["q_a_proj","q_b_proj","kv_a_proj_with_mqa","o_proj","dense/shared gate_proj/up_proj/down_proj"]}
  },
  "dimensions": {
    "hbm": {
      "components_gib": {
        "base_weights": 23.872, "trainer_opt_grad": 0.30, "rollout_adapter": 0.039,
        "kv_cache": 0.167, "indexer_topk": 1.188, "indexer_replay": 0.0,
        "routing_replay": 0.031, "activation_workspace_reserve": 8.0, "cuda_nccl_margin": 4.0
      },
      "total_gib": 37.597, "safety_limit_gib": 80.466, "verdict": "fits", "requires_measurement": true,
      "topk_producer_sensitivity_gib": {"topk_slots_6": {"indexer_topk": 0.375, "indexer_replay": 0.0}}
    },
    "host_ram": {
      "generator_peak_gib": 8.0, "cpu_base_backup_gib": 23.872, "replay_buffer_gib": null,
      "process_overhead_gib": null, "recommended_min_gib": 64.0, "requires_measurement": true,
      "basis": "shard<=2GiB streaming; native smoke may use --lora-base-cpu-backup"
    },
    "storage": {
      "bf16_payload_gb": 25.633, "mxfp8_payload_gb": 15.063, "metadata_gb": 0.05,
      "total_payload_gb": 40.746, "recommended_free_gb": 100.0
    },
    "sync": {
      "lora_tensors": 210, "lora_modules": 105, "lora_params": 20782080,
      "lora_payload_bytes": 41564160, "fp32_staging_bytes": 83128320,
      "measured_ms": null, "measured_bandwidth_gbs": null, "requires_measurement": true
    }
  },
  "verdict": "fits",
  "requires_measurement": true,
  "missing_inputs": ["h20_measured_hbm", "h20_measured_host_ram", "sync_timing"],
  "notes": ["analytic values; not H20 measurements; S3 replay is on host_or_disk so HBM indexer_replay=0; see §4.7.3 for S2-S5"]
}
```
`tests/models/glm_loop/test_capacity.py` 必须断言：每个场景的 `components_gib` 求和等于 `total_gib`；`kv_cache` 与 `indexer_topk` 字段互不重叠；`storage`/`host_ram`/`sync` 字段齐全；`verdict` 在 `fits/tight/blocked` 边界正确；`measured` 缺失时 `requires_measurement=true`；H20 `ValidationReport` 仅在显式实测全部通过时为 `pass`，缺硬件为 `pending`。

### 4.8 PR 计划（实现阶段；本轮不执行）

- **base / 分支**：`main` @ `8d2aaa3d`；分支 `feat/rfc1388-04-capacity-fixture`；PR 以 `main` 为目标。依赖 #1401/#1407 当前为 Open：实现 PR 等它们合并后再 rebase；若维护者允许 stack，则在 PR body 明确依赖 PR 与 commit，不修改依赖文件。
- **预计改动文件**（全部新增，不改已有实现）：
  - `rl_engine/models/glm_loop/fixture.py`
  - `rl_engine/models/glm_loop/capacity.py`
  - `rl_engine/models/glm_loop/tiny_reference.py`
  - `rl_engine/models/glm_loop/fixture_manifest.json`
  - `tools/weights/build_glm54_fixture.py`
  - `tests/models/glm_loop/test_fixture_schema.py` / `test_fixture_remap.py` / `test_fixture_roundtrip.py` / `test_tiny_reference.py` / `test_capacity.py`
  - `tests/fixtures/glm_loop/tiny_golden_hashes.json`
  - 设计/审阅文档是否随 PR 提交由主人决定；若随 PR，则加入 `docs/architecture/glm54-capacity-fixture*.md`、`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`，并运行 `mkdocs build --strict -f mkdocs.yaml`。
- **PR 必附证据**：
  1. 行为变更说明（新 fixture/tiny reference/校验入口/容量模型；synthetic 标记；不修改已有 kernel）；
  2. 验证命令与结果：`pytest tests/models/glm_loop -q`、tiny CLI build/validate/roundtrip、`python ci/run.py layout`、pre-commit/mypy；
  3. 15-layer 完整 fixture 的生成命令、耗时、shard SHA-256/report 路径（若机器无法生成，明确写 pending 与缺失条件，按 RFC §6 执行）；
  4. H20 实测结果或 pending 说明（固定 JSON schema 与命令）；
  5. 未执行/跳过项、硬件/软件版本、外部引用 commit。
- **本轮不执行**：不写实现代码、不 commit/push、不开 PR、不评论 GitHub；不修改 #1401/#1407。

## 5. 风险、未知点与需要主人/维护者确认的问题

| # | 问题 | 本方案提案 | 需要谁确认 / 影响 |
| --- | --- | --- | --- |
| R1 | **是否允许 synthetic weights** | 默认 synthetic（明确标签 + manifest + `rlk_fixture` metadata），不冒充官方权重；另提供 `--slice-source` 从官方 BF16 release 确定性切片（需源文件校验、~1.5 TB 源存储） | 主人/维护者；若必须真实权重才能做 row 05，需要提供 release 存储/镜像与切片策略 |
| R2 | **15-layer source layer mapping** | `[0..6] → 0..6`、`[7..10] → 27..30`、`[11..14] → 55..58`（保留各 region 的 full/shared indexer 角色；被剪 full 26/54 的继承重映射到 fixture 6/10）；fixture `indexer_types` = full 前 15 项 | 与 @abinzzz（row 03）、@Flink-ddd、row 05 owner 确认；若上游隐藏 15-layer config 使用其它层选择，需要对齐 |
| R3 | **15-layer config 的 indexer / dense pattern** | 采用 full 78 层 `indexer_types[:15]`（full 0,1,2,6,10,14）与 `mlp_layer_types` 3 dense + 12 sparse；PR #1407 测试示例曾用 `[0,1,2,6,10]`（不含 14），需确认 14 是否应为 full | 维护者/@abinzzz；影响 indexer 权重数量（6 vs 5 full layers）与 schema 817/1525 计数 |
| R4 | **expert subset 映射** | `source = floor(e*256/16)=16e`；源 router 行/bias/expert 权重对应切片；若合成则仅记录 mapping 规则 | 维护者/row 05/25；若希望选择特定 experts（如带 bias 最大值/特定 ID）需确认 |
| R5 | **vision / NextN 范围** | fixture 默认 text-only，无 vision、无 prediction layer，`num_nextn_predict_layers=0`；上游 15-layer checkpoint 可能保留 vision tower（~656M params/1.31GB BF16）和默认 NextN 配置，row 05 的 SGLang/Miles loader 可能需要它们 | 主人/row 05/SGLang+Miles 验证者；若 loader 必须有 vision/NextN，可提供 optional 生成或 source slice，需扩展 schema/预算 |
| R6 | **存储与磁盘** | 默认两种格式共 ~40.7 GB，建议 ≥100GB 可用；仓库不存权重 | 主人确认 H20 主机/共享盘空间；若空间不足，可仅生成 BF16 + tiny MXFP8 校验，完整 MXFP8 改为按需 |
| R7 | **loader 接口与字段命名** | fixture archive 复用 `SafetensorsDir`/`OriginalCheckpointSource` 风格；`weight_scale_inv` 使用 `_scale_inv`；gate shard 名 `loop_region_gate_1_*`、config 名 `loop_damp_gates.*` 用映射表；manifest schema version 化 | 与 row 01/03/12/13/46 owner 确认；避免后续 loader 再定义字段 |
| R8 | **tiny CPU reference 范围** | topology/remap/loader/scale + stand-in attention/router trace；数值 attention oracle 留给 row 08，数值 router 留给 row 24/25；不创建平行数值实现 | 主人/row 08/17/24 owner；若希望 tiny reference 直接跑数值 attention，需与 row 08 合并/引用其 oracle |
| R9 | **unquantized dtype 细节** | fixture 先全部 BF16；若 row 01 pin/官方 header 中 text-only 存在 FP32 例外（如特定 bias/预测层参数），实现时按 release schema 镜像并更新 manifest/hash | row 01/@abinzzz；当前引用 header 抽样未覆盖全部 text-only tensor，需在实现前核对 |
| R10 | **与 01/03 合并节奏 / 字段变动** | 只读依赖当前 PR 接口；若 #1401/#1407 合并前字段/函数名变化，实现时按最终 main 接口适配并重算 manifest golden | 主人/@abinzzz；PR 计划默认等依赖合并后 rebase |
| R11 | **synthetic MXFP8 scale 语义** | synthetic 用 `mx_format` frozen block-32 规则；不声称与官方 release codes 相同；sliced 时复制原 codes/scales 并用 `map_scales` 验证；官方 MXFP8 数值语义归 row 46 | 主人/维护者；若需要 fixture 与 release 同 codes，只能 sliced 或实现 HF 量化规则（建议留给 row 46） |
| R12 | **H20 单卡 vs 8×H200 与 native smoke 拓扑** | row 04 负责预算与 fixture；S2–S4 解析估算可容纳，S5 接近安全水位需实测/降配置；native Miles smoke（row 05）实际拓扑由 owner 决定，若需多卡记录 blocked/pending | 主人/@Xingkai98/row 05；确认 H20 主机实际 RAM/disk/软件 image 与 token/replay 配置 |
| R13 | **gate 初始化语义** | synthetic fixture 的 loop gate 使用非零小权重/零 bias 便于观察 gate 行为；若 row 05 要求参考初始化（weight=0, bias=-log(cycles-1)=0），可改为零权重并保留 trace 调用检查 | 主人/row 05/22；不影响 gate 是否存在与 slot 表 |

## 6. 审阅闭环

本方案与一页图完成后，交由独立零上下文审阅者（模型 `deepseek-flash`、reasoning effort `max`，每轮新建会话，只读任务要求与方案文件，不读取仓库实现代码/测试/git/历史审阅记录）按「阻断问题 / 非阻断建议 / 结论」审阅；存在阻断则修复后进入下一轮，结论为通过（0 阻断）即冻结，最多 5 轮。逐轮原始记录保存于 `reports/experiments/glm54-capacity-fixture/reviews/round-NN.md`，摘要与最终状态见 `docs/architecture/glm54-capacity-fixture-review.md`。

# GLM-5.4 15-layer fixture 与 capacity 预算 · 一页图（文字版）

> 对应 SVG：[`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`](../assets/rfc/glm54/capacity-fixture-onepager.svg)
> 设计稿：[`docs/architecture/glm54-capacity-fixture-design.md`](glm54-capacity-fixture-design.md) · RFC #1388 work item 04 · 待主人确认

## 背景

- GLM-5.4 是 loop transformer：**78 physical layers → 106 execution slots**（26 prelude + 28 core×2 visits + 24 coda）；core 两次 visit 共享权重/adapter，但各有独立 KV cache 与 128-token window；每次 pass 后有 per-token damp gate。
- 结构：MLA（H=6144，q_lora 2048，kv_lora 512，192+64 RoPE，v 256）+ DSA（32×128 indexer，top-2048，full/shared 继承）+ MoE（256 experts，top-8，1 shared，前 3 层 dense）+ MXFP8（E4M3，1×32 UE8M0 scales）。
- Week 1 reduced CUDA 模型是 **15-layer cut**：7 prelude + 4 loop×2 + 4 coda = **19 slots**，16 routed experts。上游 checkpoint **未发布**；row 04 必须重建 fixture/mapping/哈希，并预算 **1× H20 96GB** 的容量。
- row 04 是 foundation P0，依赖 row 01 `checkpoint_identity`（#1401）与 row 03 `architecture_fingerprint`（#1407），为 row 05/10/12/13/32 提供统一输入。

## 具体任务

1. **15-layer fixture**：config + BF16 / MXFP8 两种格式 + manifest/哈希；权重不入库。
2. **tiny CPU reference**：同一 15/19 topology、tiny 维度；验证 slot/cache/index source/expert ID/gate 与 loader/scale；数值 attention oracle 留给 row 08。
3. **校验 4 件事**：remap 后 index sources（19-slot golden）、expert IDs（256→16）、scales（`map_scales`，708 对）、loader round-trip（bitwise）。
4. **预算 6 项**：HBM、host RAM、storage、KV、replay、sync。
5. **接口与 H20 验证计划**：对齐 01/03 字段；给出可执行、可记录 pending 的 H20 验证步骤。

关键规模：

| 项 | 数值 |
| --- | --- |
| 参数量 / 逻辑 tensor | 12,816,331,970 / 817（BF16） |
| BF16 payload | 25,632,663,940 B（23.872 GiB / 25.633 GB） |
| MXFP8 payload | 15,063,054,724 B（14.029 GiB / 15.063 GB） |
| MXFP8 条目 | 1,525（708 weight + 708 `_scale_inv` + 109 unquantized） |
| LoRA（rank 16） | 105 模块 / 210 tensors / 20,782,080 params / 41,564,160 B |

## 方案

- **fixture / remap**：15 physical = prelude 0–6，loop 7–10，coda 11–14；fixture `indexer_types` 取 full 前 15 项（full 0,1,2,6,10,14）。source 映射提案：`0–6→0–6`、`7–10→27–30`、`11–14→55–58`；source expert `floor(e×256/16)=16e`。
- **19 slots 关键点**：visit1 slots 11–14 读配对 first-bank（cache `7,11` 等）并复用 visit0 index source（6/6/6/10）；coda slots 15–17 的 index source 是 **slot 10（first visit）不是 slot 14**；coda slot 18 自选；gates 在 slot 10 / 14。expert ID 断言为 `0 <= id < n_routed_experts`（15-layer `[0,16)`；tiny `[0,4)`）。
- **LoRA targets**：attention 每层 `q_a/q_b/kv_a/o`（排除 `kv_b`）+ dense/shared `gate/up/down`；routed experts、indexer、router、gates frozen。
- **校验顺序**：config/schema → `build_slot_records` vs 独立 golden → `verify_weights`（过滤 `_scale_inv`）→ `map_scales`（708）→ remap 双向 round-trip → loader save/load/save bitwise → tiny CPU trace / capacity 公式（含 finite/NaN 与缺失 report 失败）。
- **H20 96GB 解析预算**（标称 96GB = 89.41 GiB；安全水位 90% ≈ 80.47 GiB；`fits` 另留 ≥1 GiB 余量，`tight` 需实测）：
  - KV：19 slots × 576 × 2 B = **21,888 B/token**；indexer top-k：19 × 2048 × 4 = **155,648 B/token**（保守 19-slot 口径；仅 6 个 producer 时为 6/19）；合计 177,536 B/token（4096 tokens ≈ 0.677 GiB；65536 tokens ≈ 10.84 GiB）。
  - replay：16×4096 tokens indexer replay = **9.50 GiB**；routing replay（16 MoE slots×top8×int32）= 32 MiB。
  - 场景估算：S2 trainer-only ≈ 36.17 GiB；S3 colocated 单 base + 8192 tokens ≈ 37.60 GiB；S4 双 base + 8192 ≈ 61.47 GiB；S5 双 base + 65536 + replay 常驻 ≈ 80.45 GiB（按 1 GiB margin 判 **tight**，不推荐默认，需 H20 实测/降配置或另议拓扑）。
- **待确认**：是否接受 synthetic weights；15-layer source layer/indexer pattern；vision/NextN 是否必须；~40.7 GB payload / 建议 ≥100 GB 可用磁盘与 H20 实际 RAM/image；与 01/03 字段命名对齐（详见设计文档 §5）。

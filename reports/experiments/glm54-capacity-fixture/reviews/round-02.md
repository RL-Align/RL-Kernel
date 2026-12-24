# 零上下文独立审阅 · Round 2

审阅对象：GLM-5.4 RFC #1388 work item 04（`capacity_and_fixture`）方案三份文件：
- `/root/orca/workspaces/RL-Kernel/rlk-1388-04-capacity-fixture/docs/architecture/glm54-capacity-fixture-design.md`
- `/root/orca/workspaces/RL-Kernel/rlk-1388-04-capacity-fixture/docs/architecture/glm54-capacity-fixture-onepager.md`
- `/root/orca/workspaces/RL-Kernel/rlk-1388-04-capacity-fixture/docs/assets/rfc/glm54/capacity-fixture-onepager.svg`

审阅范围声明：本轮只阅读任务要求与上述方案文件；未阅读仓库代码、测试、git 历史或其他文件；未修改方案文件。

## 阻断问题

无阻断问题。

已对 task 要求与 issue row 04 验收点覆盖、15-layer 参数/张量计数（817 / 708 / 109，12,816,331,970 params，BF16 25,632,663,940 B，MXFP8 15,063,054,724 B 及其 E4M3/scale/BF16 分解）、LoRA 目标与参数量、19-slot 表、layer/expert/source-slot remap、indexer full/shared 模式与继承关系、KV/top-k/replay/sync/storage/HBM 公式、S2–S5 场景合计与阈值、以及 H20 验证口径做交叉核算，未发现阻断级自相矛盾、算术/计数错误、验收点遗漏、与给定事实冲突或假通过缺口。

## 非阻断建议

1. **§4.7.2 KV/top-k 表的 8,192 行与 §4.3.1 GiB 列的舍入呈现**：8,192 tokens 行的精确分量为 KV 0.166992 GiB + top-k 1.1875 GiB = 1.354492 GiB（合计 1.354 GiB 正确），但按 3 位小数展示的 0.167 + 1.188 相加为 1.355；§4.3.1 的 GiB 分量按 3 位小数相加为 23.873 而总计写 23.872（精确值 25,632,663,940 B = 23.8723 GiB，总计正确）。建议在表注说明合计按未舍入值计算，或统一展示 4 位小数；`test_capacity.py`/`test_fixture_schema.py` 的求和断言应使用精确值或明确容差。

2. **§4.7.3 与 §4.7.4 `blocked` 触发条件与 `missing_inputs` 语义**：§4.7.3 把“缺少必要输入”列为 `blocked` 触发条件，而 §4.7.4 将 `missing_inputs` 定义为“待补实测项”，且 S3 示例 JSON 在 `missing_inputs` 含 3 项时仍给出 `verdict: "fits"`、`requires_measurement: true`。建议明确区分“必需场景输入缺失（如 device nominal、format、tokens、base_copies、replay placement）→ `blocked`”与“实测值待补（记入 `missing_inputs` + `requires_measurement=true`，不触发 `blocked`）”，并在 `test_capacity.py` 的 missing inputs 用例中固定该区分，避免实现把二者混为一谈。

3. **§4.1 / §4.4 / §4.3.3 `--formats both --out` 的目录布局与单格式 API 的衔接**：§4.4 的 `write_fixture(root, config, format, ...)` / `validate_fixture(root, ...)` 按单格式根目录定义（根下检查 `config.json`、`fixture_manifest.json`、`model.safetensors.index.json`），而 CLI 示例 `build --formats both --out /tmp/glm54-tiny` 后直接 `validate /tmp/glm54-tiny`，且 §4.1 仅以 `/scratch/glm54-fixture/{bf16,mxfp8}` 暗示子目录。建议明确写出：`--out DIR` 生成 `DIR/bf16` 与 `DIR/mxfp8` 两个 fixture 根（各自一份 config/manifest/build report），CLI `validate DIR` 遍历子目录；`validate_fixture(root)` 仍只接受单个格式根，避免 BF16/MXFP8 的 `config.json` 与 tensor 条目冲突或校验入口歧义。

4. **§4.7.1 / §4.7.4 host RAM 的 replay 与单 tensor 峰值**：S3/S4 设置 `replay_placement: host_or_disk` 时 `host_ram.replay_buffer_gib` 为 `null`，但同一文档已给出 16×4096 indexer replay = 9.5 GiB、routing replay = 32 MiB 的解析值；建议将其作为带 placement 条件的解析值填入并纳入 `recommended_min_gib=64` 的求和说明（例如 23.872 + 9.5 + 进程/框架开销）。另外，`shard ≤2 GiB` 并不约束单 tensor 的 FP32 源值峰值：`embed_tokens`/`lm_head` 各 951,582,720 参数，FP32 源值约 3.81 GB（3.55 GiB），同时生成 BF16 副本时瞬时约 5.7 GB；建议说明采用按行分块生成或把该瞬时峰值计入“生成器峰值 ≤8 GiB”的推导，并在 H20/大磁盘节点用峰值 RSS 复核。

5. **§4.2.4 / §4.6.1 `sliced` 模式的数值级切片校验**：当前 A4/A6 明确覆盖映射唯一性、range、name-level 双向 round-trip、源 tensor hash 记录，但未明确要求“切片后的 fixture tensor 内容等于 source 在 `layer_map`/`expert_map`/`source_slot_map` 指定位置的切片”（尤其 router 行、`e_score_correction_bias`、`mlp.experts.{e}.*`、复制不改写的 MXFP8 codes/`_scale_inv`）。synthetic 默认模式下这无影响；若实现 `--slice-source`，建议增加对 source slice 的逐 tensor 比对（或对 source slice 与 fixture tensor 做 SHA-256 相等断言），否则切片错位仍可能通过计数/范围/名称检查。

6. **§4.4 步骤 4/5/7 的 bitwise 比较与 E8M0 校验**：步骤 7 写“bitwise `torch.equal`”，但对 `float8_e4m3fn` 等 dtype，部分 PyTorch 版本/后端不支持 `torch.equal` 直接比较，且 `torch.equal` 对 `+0/-0` 是值相等而非字节相等；建议明确对 E4M3/U8/BF16 通过 `view(torch.uint8)`（或原始字节）逐字节比较。另外 §4.3.2 规定生成时拒绝 E8M0 code 255（NaN），但 `validate_fixture` 步骤 5 仅列 shape/dtype/集合检查；建议在步骤 5 显式断言所有 scale 的 E8M0 code 不含 255，并加入对应的损坏反例（因 U8 张量的 finite 检查不会捕获该问题）。

7. **§4.2.4 / §4.7.1 routing replay 口径**：`16 MoE slots × top-8 × 4 B = 512 B/token` 仅覆盖 int32 expert ID；建议注明是否不含 top-k 权重（若保存 FP32 权重则再加 16×8×4 = 512 B/token，32 MiB 变 64 MiB），或与 row 24/25 的 replay 记录 schema 对齐后更新预算公式与 S5 明细。

8. **§1 / §4.3.2 / R9 “FP32 sigmoid router”与 unquantized dtype**：给定事实指出 MoE 为 FP32 sigmoid router，而 §4.3.2 先按 BF16 建模全部 unquantized tensor（含 router weight/bias）。R9 已给出按官方 header 修正的机制，但建议进一步明确“FP32”指前向计算精度还是 checkpoint 存储 dtype，并在生成前核对官方 BF16/MXFP8 header 中 `mlp.gate.weight`、`mlp.gate.e_score_correction_bias`（以及其它 bias）是否 FP32；若存在 FP32 存储例外，按精确参数重算 BF16/MXFP8 payload 字节与 manifest hash（当前未量化仅 3.8 GB，单个 tensor dtype 差异影响很小但应显式闭环）。

9. **§4.4 / §4.6.1 / A7 capacity.py 接口与术语**：建议补出 `capacity.py` 的公共函数签名（输入 fixture spec/scenario/measured、输出 `CapacityReport`）与 CLI 场景参数（如 `--scenario`、`--tokens`、`--base-copies`、`--replay-placement`、`--measured`），并定义 `measured override` 的输入/输出 schema（§4.7.4 示例 JSON 只有 `requires_measurement`/`missing_inputs`，未展示 `measured` 块及哪些字段可覆盖）。同时建议统一 A7 证据中“覆盖六个维度”与 §4.6.1 “四个维度”的措辞为：报告四个结构化维度（hbm/host_ram/storage/sync）+ 六个预算量（HBM、host RAM、storage、KV、replay、sync），避免测试与验收口径字面不一致。

10. **§4.3.4 / §4.4 存储与临时空间口径**：40.746 GB 已含 0.05 GB metadata（建议在字段名或脚注中说明 `total_payload_gb` 实际含 metadata，或拆成 `payload_gb` + `metadata_gb`）。建议给出 ≥100 GB 磁盘建议的占用拆分：若 `validate --roundtrip` 同时保留 BF16 与 MXFP8 的 round-trip 输出副本（再约 40.7 GB），加上原 payload 40.7 GB、row 05 replay store 16 GB、LoRA <1 GB 与临时 shard，可能接近或超过 100 GB；同时统一 CLI 注释“完整 15-layer 需 ≥50GB 临时空间”与“建议 ≥100 GB”的差异（单格式顺序清理 / 双格式并存）。

11. **一页图 SVG 长行溢出风险**：第三列（x=992，panel 右边界 1376，viewBox 宽 1440）中 y=736 的单行文本 `• 标称 96GB=89.41 GiB；安全水位 90%≈80.47 GiB；activation/workspace 待实测` 按常见 CJK/拉丁字体宽度估算明显超过 panel 可用宽度并可越过 viewBox 右边界，`activation/workspace 待实测` 这一关键 caveat 可能被裁切；y=856 的 warning 行及第二列少数长行也接近/超过 panel 宽度。建议用 `<tspan>` 拆成多行或缩短文案，并用渲染器确认无裁切；文字版 onepager.md 中的对应内容已完整保留。

12. **其他小项（非阻断）**：
   - §4.1 的提交物 `rl_engine/models/glm_loop/fixture_manifest.json` 与每个生成 root 下的 `fixture_manifest.json` 同名，建议说明二者关系（后者是否由前者模板生成、BF16/MXFP8 两格式各一份还是合并一份），并考虑把 synthetic 15-layer 的 shard digest / `payload_sha256` 作为可提交的 manifest 字段/文件写入仓库或 PR 可访问位置，使“发布 hashes”自包含而非仅留在 `/scratch` build report；
   - §4.5 “仅 first-visit/full 或 coda full slot 为 True”中的斜杠可改写为“first-visit 的 full slot 或 coda full slot”，避免被误读为 visit1 full；
   - §4.5 tiny 维度表未列出的标量（`first_k_dense_replace=3`、`routed_scaling_factor=2.5`、`scoring_func=sigmoid`、`topk_method=noaux_tc`、`n_shared_experts=1` 等）建议注明“其余同 15-layer”，便于直接实现 tiny config；
   - §1 / §2.1 可增加一句与 RFC 证据契约对齐的显式声明：row 04 不声称 full-model parity，也不涉及/不把 policy v0 与 v1 当作 parity；本轮仅交付 fixture、tiny CPU reference、校验与预算。

## 结论

通过

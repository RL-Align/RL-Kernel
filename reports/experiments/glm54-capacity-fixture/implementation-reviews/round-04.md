# 实现代码零上下文独立审阅 · Round 4

审阅对象：commit 2f32f9cf（base 8d2aaa3d，4 个 commit），GLM-5.4 RFC #1388 work item 04 实现。
审阅范围声明：仅阅读任务指定输入：冻结设计 `docs/architecture/glm54-capacity-fixture-design.md`、`glm54-capacity-fixture-onepager.md`、`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`；实现 diff（`git log/diff --stat 8d2aaa3d..HEAD`，共 13 个文件）中的 `rl_engine/models/glm_loop/{__init__.py,fixture.py,capacity.py,tiny_reference.py,fixture_manifest.json}`、`tools/weights/build_glm54_fixture.py`、`tests/models/glm_loop/{__init__.py,test_fixture_schema.py,test_fixture_remap.py,test_fixture_roundtrip.py,test_tiny_reference.py,test_capacity.py}`、`tests/fixtures/glm_loop/tiny_golden_hashes.json`。运行了轻量 CPU 核对：`python3 --version`、`python3 -m pytest tests/models/glm_loop -q --durations=10`（75 passed, 1 skipped，跳过项为显式 slow 15-layer 生成），以及容量数值/配置与报告畸形输入/额外 shard tensor/门控非零/别名展开/tiny 钩子/ValidationReport 边界等临时 `python3` 探针（均在 `/tmp` 临时目录，不写仓库）。未读取历史审阅记录（`docs/architecture/glm54-capacity-fixture-review.md`、`reports/experiments/glm54-capacity-fixture/reviews/`）、未读取其他仓库实现文件或无关 git 历史、未运行 15-layer 大文件生成、未修改任何代码/测试/设计文档/manifest/git 状态；唯一写入为本审阅文件。经逐项核对 A1–A8、设计 §4.2–§4.7 与 R1–R13，未发现阻断问题。

## 阻断问题

无阻断问题。

## 非阻断建议

1. **NB-1** `rl_engine/models/glm_loop/fixture.py:781`：`schema_stats()` 在 `format == "bf16"` 时把 `e4m3_bytes` 填成 `q_params * 2`（BF16 权重字节数），而 BF16 fixture 实际没有任何 E4M3 tensor；`SchemaStats.to_dict()` 会输出误导性的非零 `e4m3_bytes`（manifest 的 `_format_summary` 与测试目前未暴露该字段）。建议 BF16 分支置 `0`，若确实需要 BF16 可量化权重字节数则单独命名一个字段。

2. **NB-2** `rl_engine/models/glm_loop/fixture.py:414-418`、`3649`、`3736`、`3508-3513`：若校验输入是类型异常的 JSON（仍属 fail-closed，不会静默通过），会抛出裸 `TypeError`/`ValueError` 而非 `FixtureError`：例如 `config.json` 的 `text_config.hidden_size: null` 在 `int(tc.get(...))` 处报 `TypeError`；build report 的 `payload_bytes: null`/`shards.*.bytes: null` 在 `int(...)` 处报 `TypeError`；sliced manifest `source.layer_map: 5` 在 `list(...)` 处报 `TypeError`。这也会绕过 `tools/weights/build_glm54_fixture.py:195-198` 的 `except FixtureError` 干净报错路径（CLI 仍以 traceback 非零退出）。建议把这些转换纳入带 section 上下文的 `FixtureError`。

3. **NB-3** `rl_engine/models/glm_loop/tiny_reference.py:363-366`：非 tensor 的 `input_ids` 序列直接 `torch.tensor(list(input_ids), dtype=torch.long)`，未校验元素类型；实测 `tiny_reference_forward([0.9, 1.2])` 得到 `(0, 1)`、`[True, False]` 得到 `(1, 0)`（静默截断/布尔转 int），而 tensor 输入路径会正确拒绝 float dtype。建议对序列入口同样先校验每项为 int 且非 bool，再构造 tensor。

4. **NB-4** `rl_engine/models/glm_loop/capacity.py:419-428`（另 `364-365`）：`analyze_capacity` 接受任意 `provenance` 字符串，实测 `provenance="bogus"` 会原样写入 `fixture.provenance` 且 `seed` 为 `None`；`scenario.seq_len` 也未做类型/取整校验。容量模型本身是纯解析报告、fixture 侧 manifest/validator 已强制 provenance，不构成静默校验通过，但建议约束 `provenance ∈ {synthetic, sliced}`（synthetic 时校验 seed 为 int），避免报告被标成非设计词表。

5. **NB-5** `rl_engine/models/glm_loop/fixture.py:919-924`：`remap_plan(config, *, source_layout=..., source_experts=...)` 把 `source_layout`/`source_experts` 设为 keyword-only，而设计 §4.4 的建议签名允许位置传参（`remap_plan(config, source_layout=(...), source_experts=256)`）；按设计片段字面调用 `remap_plan(cfg, (26,28,2,24), 256)` 会得到 `TypeError`。建议放宽为 positional-or-keyword（或明确在接口文档标注 keyword-only）；内部与测试均用关键字，不影响当前行为。

6. **NB-6** `tools/weights/build_glm54_fixture.py:84-103` 与 `fixture.py:2344-2355`：`build --formats both --slice-source PATH` 的组合必然在其中一个格式失败（sliced 模式按设计不重新量化、要求 source 格式与目标一致），且失败前可能已创建/留下空的输出目录；建议在 CLI 入口直接拒绝该组合，或明示 `--slice-source` 只能配单个匹配格式。另外 `build_glm54_fixture.py:191-198` 只捕获 `FixtureError`，非法 `--measured-json`（`JSONDecodeError`）或容量 `ValueError`（如 `--device-gb 0`）会直接打印 traceback 而非结构化错误，建议一并捕获并返回非零码。

7. **NB-7** `tests/models/glm_loop/test_fixture_roundtrip.py:1213-1216`：slow 15-layer 测试的 skip 提示写 “needs ~40GB disk”，但该测试在同一 `tmp_path` 下同时保留 bf16/mxfp8 源目录及各自 round-trip 副本，峰值约 25.6×2 + 15.1×2 ≈ 81.4 GB（与设计 §4.3.4 建议 ≥100 GB 一致）；按 40–60 GB 盘开启 `RLK_RUN_GLM54_FULL_FIXTURE=1` 可能中途写满。建议更新提示/说明，或在每个格式 round-trip 完成后删除中间目录。

8. **NB-8** 测试覆盖可选增强（非阻断，代码路径已实现或经探针确认 fail-closed）：a) `fixture.py:1935-1937` 的 “多 scale/未知 weight 的 `_scale_inv`” 分支尚无直接反例测试（当前 `unq_scale` 用例命中 “unquantized” 分支）；b) shard 内多出/改名 tensor 导致 shard/index 名称不一致的样例未在测试中显式构造（探针确认 `OriginalCheckpointSource` 会以 `checkpoint shard/index tensor names disagree` 拒绝）；c) `build_glm54_fixture.py` 的 `roundtrip` 子命令未单独测试（目前通过 `validate --roundtrip` 间接覆盖）；d) “15-layer 缺 `fixture_build_report.json` 默认失败” 只用 tiny 样例覆盖（共享同一代码路径），可在 slow 或 metadata 级测试中补充说明。

9. **NB-9** 小清理项：`fixture.py:2417-2419` 与 `3539-3541` 为永远不生效的 `pass` 守卫；`fixture.py:144-145` 的 `_GATE_MODULE_RE`/`_CONFIG_GATE_RE` 与 `1825` 的 `tensor_bytes` 未使用；`fixture.py:823-834` 在 `expand_modules_to_not_convert` 中先算 `candidates` 紧接着又算 `matched`，逻辑重复。另 `validate_fixture` 的实际检查顺序（如 README/shard metadata 先于 remap/slots、shard SHA 后于逐 tensor hash）与设计 §4.4 列出的固定顺序不完全一致，但所有检查均存在且 fail-closed，可选是否对齐或加注释说明。

## 结论

通过

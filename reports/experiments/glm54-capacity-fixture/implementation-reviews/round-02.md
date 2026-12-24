# 实现代码零上下文独立审阅 · Round 2

审阅对象：commit 01925204（base 8d2aaa3d，2 个 commit），GLM-5.4 RFC #1388 work item 04 实现。
审阅范围声明：只读取了任务要求、冻结设计文档 `docs/architecture/glm54-capacity-fixture-design.md`、`docs/architecture/glm54-capacity-fixture-onepager.md`、`docs/assets/rfc/glm54/capacity-fixture-onepager.svg`，以及本次实现列出的 13 个文件（`rl_engine/models/glm_loop/{__init__,fixture,capacity,tiny_reference}.py`、`fixture_manifest.json`、`tools/weights/build_glm54_fixture.py`、5 个测试文件、`tests/fixtures/glm_loop/tiny_golden_hashes.json`）；用 `git log`/`git diff --stat`/`git show` 核对了 base `8d2aaa3d` 到 `01925204` 的提交范围。运行了 `python3 -m pytest tests/models/glm_loop -q`（72 passed, 1 skipped，跳过项为显式 slow full 15-layer 测试），并在临时目录做了少量 CPU 探针（loader manifest 校验、verify_files 结果解释、schema 排序/峰值估算）。未读取 `docs/architecture/glm54-capacity-fixture-review.md`、`reports/experiments/glm54-capacity-fixture/reviews/` 或历史审阅记录，未读取其他无关仓库文件/无关 git 历史，未修改任何代码、测试、设计文档、manifest 或 git 状态。

## 阻断问题

1. **Sliced 来源验证可被部分/伪成功结果静默通过，未保证覆盖全部 source 文件** — `rl_engine/models/glm_loop/fixture.py:2369-2549`（`_VERIFY_STATUS_KEYS`、`_verify_status_reason`、`_interpret_verify_files_result`、`_verify_source_files`）、`fixture.py:2172-2193`（`_SourceSlicer` 传入的 `names`）、`fixture.py:3192-3213`（`_validate_sliced_source_block`）。
   问题：`_verify_source_files` 只检查 `verified_files` 非空（`fixture.py:2541-2542`），不检查返回的文件列表是否覆盖传入的 `names`；`_interpret_verify_files_result` 对显式 `files`/`verified_files` 列表只做类型/非空检查（`fixture.py:2464-2473`、`2479-2504`），对 per-file mapping 也只检查返回的键（`2474-2477`），没有要求所有请求文件都出现。且 `_VERIFY_STATUS_KEYS`（`2369-2385`）不含 `"status"`，`_verify_status_reason` 未识别 `"status"` 字段，`{"status": "ok"}` 会被 `_interpret_verify_files_result` 当成文件名列表 `["status"]` 成功返回；未知状态值 `"passed"` 也会走同一路径被接受。另外 `_SourceSlicer` 只把 `weight_map.values()` 的 shard 文件名传给 `verify_files`（`2172`、`2187-2193`），未传入源 `config.json`/`model.safetensors.index.json`；`_validate_sliced_source_block` 也仅检查 `verified_files` 非空（`3207-3213`），不检查 `repo`/`release`/`revision` 是否存在或非空。
   触发场景：源为 2 个 shard，row 01 `verify_files` 返回 `{"verified": True, "files": ["model-00000-of-00002.safetensors"]}` 时，`_verify_source_files` 返回 `verified=True`，manifest 记录 `verified_files` 仅第一个 shard，`validate_fixture` 通过，第二个 shard 实际未被验证；返回 `{"status": "passed"}` 时 manifest 会记录 `verified_files: ["status"]` 并通过校验。这样 sliced 来源可在未完整验证源文件甚至伪造 source 元数据时静默通过，违背 R1/A8/§4.3.3“sliced 仅在 `verify_files` 验证后切片并记录 verify 文件与 source 信息”的契约。

2. **`load_fixture` 未完整校验 manifest，损坏或伪造 provenance 的 manifest 可静默加载** — `rl_engine/models/glm_loop/fixture.py:2814-2834`（`FixtureArchive.__init__`）与 `fixture.py:2919-3046`（`_load_manifest_checked`）。
   问题：`_load_manifest_checked` 的必需字段清单（`fixture.py:2932-2960`）不含 `layout`，也未验证 `layout == list(_slot_layout(config))`、`seed_policy == SEED_POLICY`、synthetic manifest 不应带 `source`、sliced manifest 必须带非空/合法 `source` 块；这些检查只在 `validate_fixture` 的确定性 manifest 比较和 `_validate_sliced_source_block` 中发生。`load_fixture` 文档/A6 要求“懒读取并校验 manifest/config/index”，但直接使用 `load_fixture` 的下游会收到未校验的 manifest。
   触发场景（已在临时 fixture 上确认）：将 `fixture_manifest.json` 的 `layout` 改为 `[7,4,1,4]`、`seed_policy` 改为 `"tampered"` 后，`load_fixture(root)` 仍成功返回；将 `provenance` 改为 `"sliced"`、`synthetic=false`、`seed=null` 并删除 `source` 块后，`load_fixture(root)` 仍成功且 `archive.manifest.provenance == "sliced"`，没有任何 source 信息。只有在随后调用 `validate_fixture` 才失败。这违背 A6/§4.4 step 2“load_fixture 懒读取并校验 manifest、sliced 必须带 source info”，并使裸 loader 暴露被篡改的 layout/provenance。

3. **Full 15-layer 合成生成器峰值 host RAM 超过设计 ≤8 GiB 预算，`CapacityReport` 的 host_ram 预算不准确** — `rl_engine/models/glm_loop/fixture.py:1692-1723`（`generate_logical_fp32`）、`fixture.py:2601-2620`（`_write_sharded_fixture`）、`rl_engine/models/glm_loop/capacity.py:36,528-536`。
   问题：`generate_logical_fp32` 先用 `torch.randn` 分配完整 FP32 tensor，再做 out-of-place `x = x * scale`（`fixture.py:1702-1707`），因此在乘缩放时同时存在两份完整 FP32 tensor；同时 `_write_sharded_fixture` 在判断并 flush 当前 shard 之前就调用 `provider(name)`（`2602` 先于 `2616-2617`）。schema 排序后的前两个 unit 是 `lm_head.weight` 与 `model.language_model.embed_tokens.weight`，各为 `[154880, 6144]`（3.545 GiB FP32 / 1.772 GiB BF16）；生成第二个 unit 时 current 仍保留第一个 shard 的 1.772 GiB BF16，峰值约为 `1.772 + 2 × 3.545 = 8.86 GiB`（尚未计 PyTorch 进程/allocator 开销），超过设计 §4.7.1/S1 的生成器 `host <8 GiB` 预算；而 `CapacityReport` 的 `host_ram.generator_peak_gib` 固定报告 8.0 并标注“shard<=2GiB streaming”。full `build --formats bf16/mxfp8` 在小内存节点上可能 OOM，且预算报告低估实际峰值。
   建议：用 `x.mul_(...)` 原地缩放，或在大 unit 生成前按预留上限 flush/分块生成；同时让 `capacity.py` 的 host RAM 预算反映实际流式峰值（或给出随生成策略修正的 notes/测试）。

## 非阻断建议

1. **提交的 golden manifest 缺显式 synthetic/provenance 标记** — `rl_engine/models/glm_loop/fixture.py:2007-2038` 与 `rl_engine/models/glm_loop/fixture_manifest.json`。设计 §4.3.3 列出的 manifest 字段包含 `synthetic` flag，而仓库提交的 golden `fixture_manifest.json` 只有顶层 `seed`/`seed_policy` 和各 `formats.*`，没有顶层 `provenance`/`synthetic`（`config_sha256`/`schema_sha256` 也只在 `formats.*` 下）；`write_fixture` 生成的每个 fixture manifest 有这些字段。建议给 committed golden 增加 `"provenance": "synthetic"`、`"synthetic": true` 并明确 multi-format golden schema，避免被误读为非 synthetic 或与设计字段清单不一致。

2. **可选的 per-tensor hash report 被拒绝** — `fixture.py:3403-3408`。设计 §4.3.3 写 build report 中“每个 tensor 的 sha256（可选）”，但 `validate_fixture` 在 report 没有 `tensors` 却带 `payload_sha256` 时直接抛错；此时 `check_weights=True` 已有实际 `tensor_hashes`，可以重算并比较 `payload_sha256`，或明确在文档/校验中要求 `payload_sha256` 必须配套 per-tensor hashes。

3. **`roundtrip_fixture` 强制要求源 build report** — `fixture.py:3549-3553`。`validate_fixture(require_hashes=False)` 允许缺 `fixture_build_report.json`，但 `validate --allow-missing-hashes --roundtrip` 会先通过 validate 再在 roundtrip 因缺 report 失败；可从源 tensor 重算 payload 摘要，或让 CLI 明确该组合不支持。

4. **`_normalize_scale_map` 对非字符串/非 tensor 值过于宽松** — `fixture.py:1816-1837`。映射值若是 `None` 或其他对象会被当作“tensor 值”分支，直接返回 `{weight: f"{weight}_scale_inv"}`；若 row 01 `map_scales` 用 `None` 表示缺 scale，fixture adapter 会掩盖错误。建议要求 value 为字符串或 `torch.Tensor`，并对 `None` 报错。另外 `_compat_map_scales`（`fixture.py:1864-1889`）未拒绝 `weight_map` 中额外的非 scale weight 名（`validate_fixture` 的 index 检查会拦，但直接调用 `map_scales` 不会）。

5. **`tiny_reference_forward` 对序列 `input_ids` 静默转换浮点/布尔值** — `rl_engine/models/glm_loop/tiny_reference.py:363-365`。非 Tensor 输入直接 `torch.tensor(list(input_ids), dtype=torch.long)`，例如 `[0.9, 1.1]` 会被截断为 `[0, 1]`，`[True, False]` 会被接受为 `[1, 0]`；而 Tensor 输入路径会拒绝非整数 dtype。建议对序列逐元素校验为非 bool 整数后再构造 tensor。

6. **sliced source 结构校验未覆盖 `repo`/`release`/`revision` 且 `_verify_source_files` 丢弃返回的 repo/revision** — `fixture.py:2508-2549`、`3192-3251`。生成时 `source_info` 的 `repo` 依赖可选 `--source-repo`，row01 `verify_files` 返回的 `repo`/`revision` 未从结果中提取（只从 `RELEASES[release]` 取 revision）；`_validate_sliced_source_block` 不要求这些键存在或非空。建议从 verify 结果/`RELEASES` 统一回填，并在 validate 中要求必要 source 身份字段。

7. **死代码/元数据小问题** — `fixture.py:2355-2357`、`fixture.py:3249-3251` 为无操作 `pass`/死分支；`fixture.py:2648` index metadata 写入 `"format": metadata.get("format", "")`，而 `write_fixture` 只传 `rlk_fixture`，实际落盘为 `"format": ""`；建议删除死分支并去掉/正确填充该字段。

8. **CLI 健壮性** — `tools/weights/build_glm54_fixture.py:37-45` 的 `_format_roots` 在 `--formats both` 输出目录仅剩一个格式子目录时仍会静默只校验该格式；`tools/weights/build_glm54_fixture.py:191-198` 的 `main` 只捕获 `FixtureError`，`budget` 路径的 `ValueError`/`JSONDecodeError`（非法 `--device-gb` 或 `--measured-json`）会输出 traceback。建议对 expected-both 布局做存在性检查（或显式告警），并统一捕获转换错误。

9. **损坏 manifest 字段类型可能抛出非 `FixtureError`** — `fixture.py:2985-3031` 对 `source_layout`/`layer_map`/`expert_map` 等直接 `list(...)`/`int(...)`；例如 `layer_map: 5` 会抛 `TypeError` 而非 `FixtureError`，CLI 的 `FixtureError` 捕获不到。建议先做类型/结构校验再转换。

10. **性能小优化** — `fixture.py:2333-2339` 对非 router tensor 也先计算 `raw_sha = tensor_sha256(raw)`，随后又计算 `tensor_sha256(sliced)`（两者对非 router 相同），full sliced 会对大权重重复哈希；可只在 router 分支计算原始 hash。

## 结论

需要修改

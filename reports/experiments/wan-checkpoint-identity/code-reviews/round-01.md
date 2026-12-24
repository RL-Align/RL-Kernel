# Code review Round 01 — 实现代码零上下文审阅

- 审阅对象：base `dcfea9a2` → HEAD `e46cc656`（工作区干净）
- 审阅者：独立零上下文 worker（`deepseek,deepseek-flash`，effort `max`）
- 输入：任务要求 + 设计文档 `docs/architecture/wan-checkpoint-identity.md` + 代码 diff/改动文件
- 结论：**不通过**（3 阻断 / 7 非阻断）

## 阻断问题

1. **Manifest 自检未强制 VAE / scheduler `raw_fields` 的精确 key set，并可能泄漏原生 `KeyError`**
   - 位置：`rl_engine/models/wan/checkpoint_identity.py:116-175`（已定义 `_VAE_KEYS_*` / `_SCHEDULER_KEYS_*` 但后续未使用）、`:630-631`、`:632`、`:646-651`、`:1777-1791`、`:1811-1823`；测试 `tests/models/wan/test_checkpoint_identity.py:125-130`。
   - 问题：设计 §4.1 固定了每个 profile 的 VAE（11/19 键）与 scheduler（26/28 键）精确 key set，§4.4/§5.1 要求 manifest 自检与测试覆盖。实现只比较键数量，然后把自身 `raw_fields` key set 作为 `expected_keys` 传回 `_normalize_vae_config` / `_normalize_scheduler_config`，自检退化为恒真：把 `dropout` 或 `solver_p` 替换为 `bogus` 后 `load_checkpoint_profile` 仍成功；删除 `_class_name` / `flow_shift` 并补假键时直接抛 `KeyError` 而非契约要求的 `CheckpointIdentityError`。
   - 修复方向：按 `checkpoint_id` 选择 `_VAE_KEYS_1_3B/5B`、`_SCHEDULER_KEYS_1_3B/5B` 做 `_require_exact_keys` 校验后再 normalize；访问 `_class_name`/`flow_shift` 前确保必需键存在；补 manifest 中 VAE/scheduler 未知键、缺键与异常类型反例测试。

2. **`expected_transformer_schema` 未实现 `cross_attn_norm=false` 时省略 `norm2` 的显式条件**
   - 位置：`rl_engine/models/wan/checkpoint_identity.py:552-553`、`:759-776`；测试 `tests/models/wan/test_checkpoint_identity.py:536-692`、`:932-939` 未覆盖该字段。
   - 问题：设计 §4.2 明确 `norm2.{weight,bias}` 仅在 `cross_attn_norm=true` 时存在，并规定 config 字段变化导致 schema 增减/改形的测试。实现接受 `false` 却仍推导出含 60 个 `norm2` 键的 825-key schema，公共 API `expected_transformer_schema` 给出错误结果；当前两个 pinned profile 均为 `true`，但违反公开推导契约。
   - 修复方向：block 循环中仅当 `cfg["cross_attn_norm"]` 为真时加入 `norm2.weight/bias`（或在 `_normalize_transformer_config` 显式拒绝 `false`）；增加 `cross_attn_norm=false` 的 schema 变化/拒绝单测。

3. **未确认的 fixture prompts/negative prompt/seeds 字面量已被无条件冻结，确认门禁不完整**
   - 位置：`rl_engine/models/wan/phase_a_fixtures.json:2,19,47,75`、`fixtures.py:314-362`；测试 `tests/models/wan/test_phase_a_fixtures.py:29-35,63-68,75-86,100-101`、`tests/models/wan/test_cli_offline_modes.py:79-103,122`。
   - 问题：设计 §4.6 与 §8 #4/#7 要求主人确认完成前不冻结 `fixture_identity_sha256`/三个 `fixture_fingerprint` golden，任务要求未确认项按门禁/参数化实现、不得静默冻结。实现仅把 `test_fixture_identity_and_fingerprints_golden_proposed` 置于 `WAN_FIXTURE_LITERALS_CONFIRMED` 门禁下；但 loader 测试、CLI summary golden、CLI 篡改测试仍无条件断言同一硬编码 `GOLDEN_FIXTURE_IDENTITY`，运行时 manifest 已存下提议字面量及其 identity。字面量与设计提议表一致、未编造，1.3B SDE 字段也正确未写入，但门禁只覆盖部分测试。
   - 修复方向：统一门禁/参数化所有 fixture 字面量 identity/fingerprint golden（loader 测试、CLI summary golden、篡改测试中的硬编码值），确认前默认只保留“由当前文档重算完整性 + 几何/类型校验”，或在确认配置中动态生成期望值；在 manifest/报告明确标注仍为 proposed，确认后更新 golden（必要时按设计升级 schema version）。

## 非阻断建议

1. `verify_snapshot` 的 transformer header 检查状态与实际 pin 不一致（`_read_headers` 在解析后立即记 `header.<shard>` passed，实际 pin 比较延后到 `verify_config_and_weights`）。
2. `verify_index_and_headers` 在 `_validate_index` 之前调用 `expected_transformer_schema`，直接 API 同时非法时首错来自 config 而非设计的 index 优先顺序。
3. fixture ID 与 checkpoint 的显式映射未强制（建议 `wan13-* -> wan2.1-t2v-1.3b`、`wan5-recipe -> wan2.2-ti2v-5b`）。
4. manifest role/`sha256_source` 与 remote 下载边界可再硬化；`load_checkpoint_profile` 只校验请求的 profile。
5. 未决/待确认项现状：实权重 BF16 digest 为 `null`（显式门禁，未伪造；合入前需补）；official Hub pins 待复核；BF16 digest scope（transformer-only）待维护者确认；fixture 字面量/1.3B SDE 待确认；aux header 范围已符合 Round 03 后设计。
6. 文档同步小问题：设计文档头部 Status 仍写“方案设计稿；未修改实现代码”；`review.md` 引用的实现报告尚未创建；上游 README 尾随空格与 pre-commit trailing-whitespace 需确认。
7. 其他小项：`bf16_digest.py` 的 `safetensors` import 未包装为 `CheckpointIdentityError`；`--download-transformer --verify-bf16-digest` 在 pin 为 `null` 时先下载完全部 shard 才报 unresolved；`_read_optional_file` 未使用。

已核对：`python3 -m pytest tests/models/wan -q` 为 63 passed / 3 skipped；`WAN_FIXTURE_LITERALS_CONFIRMED=1` 时 fixture 测试 15 passed；manifest/录制 headers/fixture identity/BF16 golden 独立重算一致。

## 结论

不通过

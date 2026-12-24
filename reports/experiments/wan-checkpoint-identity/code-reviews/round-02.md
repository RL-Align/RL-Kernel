# Code review Round 02 — 实现代码零上下文审阅

- 审阅对象：base `dcfea9a2` → HEAD `a23a7852`（工作区干净）
- 审阅者：独立零上下文 worker（`deepseek,deepseek-flash`，effort `max`）
- 输入：任务要求 + 设计文档 `docs/architecture/wan-checkpoint-identity.md` + 代码 diff/改动文件
- 结论：**通过**（0 阻断 / 6 非阻断）

## 阻断问题

无

## 非阻断建议

1. 畸形 manifest/config 值可泄漏原生异常而非统一 `CheckpointIdentityError`（如 `sha256_source` 为 list/dict 时 `not in` 抛 `TypeError`；`_is_number` 对超大 JSON 整数调用 `float()` 抛 `OverflowError`）。仅影响畸形/对抗性输入，正常 pins 不受影响。
2. 未确认项与门禁现状（已按要求门禁/报告，最终 PR 需明确）：fixture prompts/negative/1.3B seeds 为设计 §4.6 提案值，1.3B SDE 正确未写入，硬编码 golden 由 `WAN_FIXTURE_LITERALS_CONFIRMED=1` 门禁；实权重 `bf16_tensor_digest` 为 `null`，`--verify-bf16-digest`/`verify_digest=True` 失败报 unresolved，未伪造结果；`verify_snapshot` 在 `verify_digest=False` 时对 null pin 记 `skipped` 且 `ok=True`，最终合入/CI 应以 `--verify-bf16-digest` 或显式检查为门禁；official Hub pins、BF16 digest scope（transformer-only）已在实现报告列出待确认；建议报告补齐设计 §8 其余未决项（#5 shift、#6 seed 粒度、#8 text_tokens=512、#11 licence 证据、#15 非有限值策略等）。
3. `--root --verify-bf16-digest` 在 pin 为 null 时仍先完整计算 digest 才报 unresolved；`--download-transformer --verify-bf16-digest` 的早期 unresolved 检查在创建临时目录之后（自动临时目录可能残留，`--profile all` 要处理到对应 profile 才提前失败）。建议在耗时段/建目录前检查 pin。
4. 文档状态未完全同步：`wan-checkpoint-identity-onepager.md` 与 SVG 仍写“设计稿／实现代码未改动”，主设计文档 §2.1 有残留；建议同步状态并标注待确认项。
5. 规范与边界小项：`canonical_json_bytes` 未显式拒绝非字符串 dict key；`fixtures.py` 的 `derive_vae_geometry` 在“存在 `patch_size` 但缺失显式 `scale_factor_spatial`”的假设配置下 else 分支忽略 `patch_factor`（当前 1.3B/5B pinned 配置不触发）。
6. 测试与验证证据可再完善：实际运行 `python3 -m pytest tests/models/wan -q` 为 66 passed / 3 skipped（实现报告当时写 65 passed）；整套约 11.5 s，高于设计 §5.1 的 `<5 s` 目标；可选补测 manifest `revision/hf_repo/license` 篡改、remote 超长 Content-Length/缺失小文件和 allowlist 环境变量、CLI seed/geometry/checkpoint 错配、自动临时目录清理；`mkdocs build --strict` 因环境未安装 mkdocs 未运行；环境版本未记录；remote 第二次 range 从 0 重复读 8B prefix（多 136 B，可忽略）；`_read_headers` 在 header pin 失败时未记录 `weights.transformer_binding` skipped/failed 项。

已核对：`python3 -m pytest tests/models/wan -q` 为 66 passed / 3 skipped；`WAN_FIXTURE_LITERALS_CONFIRMED=1` fixture tests 通过；manifest/headers/fixture/BF16 golden 一致。

## 结论

通过

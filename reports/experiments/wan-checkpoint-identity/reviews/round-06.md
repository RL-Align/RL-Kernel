# Round 06 独立审阅记录（窄范围复审）

审阅对象：

- `docs/architecture/wan-checkpoint-identity.md`
- `docs/architecture/wan-checkpoint-identity-onepager.md`
- `docs/assets/rfc/wan/checkpoint-identity-onepager.svg`

审阅范围：仅确认 Round 05 的 3 个阻断项（B1/B2/B3）、第 6 轮前的 2 项最小文档修复，以及三份文档在相关章节的全文一致性（明显自相矛盾 / 未定义类型 / 不可执行命令）。本轮不提出扩张 scope 的新要求，不重新设计；审阅方式为静态文档核对（实现代码尚未创建，未运行测试或下载权重）。

## 阻断问题

无阻断问题。

### Round 05 阻断项复核

1. **B1（`preload_guard` 接口契约与默认全量 payload hash）— 已解决**
   - 签名/语义一致：`wan-checkpoint-identity.md` §4.3 line 318 声明 `preload_guard(profile, *, root=None, transformer_config=None, weight_headers=None, model_index=None, vae_config=None, index=None, verify_content=False) -> None`；line 337 的 root 模式内部调用为 `verify_snapshot(root=root, checkpoint_id=profile.checkpoint_id, scope="transformer", verify_content=verify_content, verify_digest=False, verify_fixtures=True, raise_on_failure=True)`，与 line 317 的 `verify_snapshot` 声明逐参数匹配（此前 `profile`/`root` 位置错位与漏 `checkpoint_id` 的问题已消除）。
   - 热路径默认不读 payload：签名默认 `verify_content=False`，内部调用固定 `verify_digest=False`，line 337 明确“热路径默认 `verify_content=False`、`verify_digest=False`（只做 size/header/schema/config/fixture，不读 payload；需要完整性哈希时显式 `verify_content=True`）”；§4.4 line 408–409 与 line 448 一致；测试 line 506、526 覆盖默认不读 payload 与显式 `verify_content=True` 读取。
   - 无状态 fail-closed 与缓存策略：line 337 要求必须提供 `root` 或显式 `transformer_config` + 非空 `weight_headers` 之一组、互斥冲突即抛、缺参不静默通过；`preload_guard` 不持有缓存状态、不提供缓存参数或 stat 缓存，缓存交由下游 row 18/19（line 337、409、448、§8 #12 line 659 一致）。
   - 全文未发现残留的 `cached_report` 参数、缓存键/失效规则或 stat 缓存实现描述；现存“缓存”表述均为“preload_guard 无状态/不提供缓存”或“下游 row 18/19 决定缓存”（line 188 的 `use_cache` 是 text_encoder config 字段，不是本机制）。

2. **B2（`text_encoder/config.json` 30-key `raw_fields` 与 `_class_name` 自相矛盾）— 已解决**
   - §4.1 line 188 明确 `text_encoder/config.json` 的 `raw_fields` 为完整 30 键（逐一计数为 30，且不含 `_class_name`），并注明 transformers config 用 `architectures`/`model_type` 判别；语义校验改为 `architectures == ["UMT5EncoderModel"]`、`model_type == "umt5"`、`d_model=4096`、`num_layers=24`、`vocab_size=256384` 与 `torch_dtype`（1.3B `float32` / 5B `bfloat16`）。
   - key set 表 line 199 与上述表述一致（“上述完整 30 键”）；§4.4 第 2 步 line 401 同步使用 `architectures=["UMT5EncoderModel"]`/`model_type="umt5"` 等语义字段，并注明“transformers config 无 `_class_name`”。
   - 其余 `_class_name` 出现位置均为 Diffusers config（`model_index`/`transformer`/`vae`/`scheduler`）或 §4.4 的一般描述，不再构成对 text_encoder 的 `_class_name` 要求。

3. **B3（“5B config + 1.3B weights”反例测试的失败阶段/首错字段冲突）— 已解决**
   - 比较顺序已固定：§4.3 line 336 与 §4.4 line 406 均规定 config-derived schema 的字段比较顺序为 `patch_embedding.weight` → `proj_out.weight` → 其余 key 按 UTF-8 字节序排序；`verify_index_and_headers` 顺序为（若提供 index）index 检查 → config 推导 schema vs 已提供 header → profile pin 校验；`verify_config_and_weights` 先 `verify_config_binding` 再 `verify_index_and_headers`（line 336）。
   - 直接 API 断言已明确：§4.7 line 502 固定 `profile = load_checkpoint_profile("wan2.2-ti2v-5b")`、真实 5B config + 真实录制 1.3B 2-shard `HeaderInfo`（734+91=825）、显式 `index=None/model_index=None/vae_config=None`，断言首错为 `patch_embedding.weight` shape mismatch（expected `[3072,48,1,2,2]` vs actual `[1536,16,1,2,2]`）且 loader spy 未调用；反向测试 line 503 对称；§5.1 line 527 同步。
   - index 优先级与端到端路径已拆清：line 504 单测直接验证 `verify_index_and_headers` 的 index 检查先于 config-derived schema/header/payload 且不读 payload；line 505 的 root/loader guard 测试改为断言“在 payload hash 与 tensor load 前失败（无 payload 读取、loader spy 未调用）”并记录实际失败阶段，不再把端到端首错硬编码为 index。
   - 失败发生在 payload hash 与 tensor load 之前：§4.4 第 4 步（line 403–407）先于第 5 步 payload SHA-256，line 407 明确任意不匹配在加载 tensor 或 hash payload 前抛 `CheckpointIdentityError`；§4.7 开头亦明确三处检查均在加载 tensor 与全量 payload hash 前拒绝。

### 第 6 轮前置最小修复复核

1. **移除 `preload_guard` 的 `cached_report`/stat 缓存机制 — 已完成**
   - `preload_guard` 签名（line 318）仅含 `verify_content: bool = False`，无 `cached_report` 或其他缓存参数；line 337 明确无状态 fail-closed、不持有缓存状态、不提供缓存参数或基于 stat 的缓存。
   - 相关测试（line 506、526）只断言无状态、每次调用执行检查、默认不读 payload；不再有“缓存命中”类要求。design/onepager/SVG 中未发现残留的 `cached_report` 或 `cache` 机制引用。

2. **定义 `PhaseAFixtures` 类型并同步 API/流程/测试 — 已完成**
   - §4.3 `fixtures.py` 接口（line 366–371）定义 `@dataclass(frozen=True) class PhaseAFixtures`，字段为 `fixtures: Mapping[str, PhaseAFixture]` 与 `identity_sha256: str`，并由 `load_phase_a_fixtures() -> PhaseAFixtures` 返回。
   - 流程 §4.4 第 7 步（line 410）明确 `load_phase_a_fixtures()` 返回 `PhaseAFixtures(fixtures=<id→PhaseAFixture>, identity_sha256=<stored fixture_identity_sha256>)`；测试 §5.1 line 532 同步断言 `PhaseAFixtures(fixtures, identity_sha256)` 及 `identity_sha256` 与存储值重算一致。未发现其他未同步的返回类型/字段引用。

### 全文一致性、类型与命令核查

- 三份待审文件在核心 pin、检查流水线、fixtures 表格与预算数字上一致；一页图与 SVG 未包含 `preload_guard`/缓存/`PhaseAFixtures` 内容，无需同步修改。
- 接口涉及的类型（`CheckpointProfile`/`PinnedFile`/`TensorSpec`/`HeaderInfo`/`CheckResult`/`VerificationReport`/`PhaseAFixture`/`PhaseAFixtures`/`VaeGeometry`/`Bf16TensorDigest`）均有定义或均为已定义类型的组合。
- §5.2 命令与 §4.3 的 CLI flag 定义交叉核对一致：`--remote-metadata` 允许 `--profile all`/单 profile；`--root` 只配单 profile 且与 `--profile all` 拒绝；`--download-transformer` 支持 `--profile all` 与 digest 标志；`python ci/run.py layout -q` 中 `ci/run.py` 以 `parse_known_args` 将 `-q` 透传 pytest，命令可执行。

## 非阻断建议

1. **`verify_digest=False` 的表述与显式模式边界**：§4.3 line 337 写“热路径默认 `verify_content=False`、`verify_digest=False`”，但 `verify_digest` 并非 `preload_guard` 签名参数（内部固定为 `False`）。建议实现时在 API 文档/注释中写明：`preload_guard` 仅暴露 `verify_content`（默认 `False`），digest 校验通过 `verify_snapshot(verify_digest=True)`/CLI 进行；同时说明显式模式传入 `verify_content=True` 时的行为（拒绝或忽略），以及 root 与 `model_index`/`vae_config`/`index` 同传时的处理。
2. **§4.4 第 4 步条目顺序与 §4.3 固定顺序的显式对齐**：§4.3 line 336 规定 config-derived schema 比较先于 profile pin；§4.4 line 406 的 transformer 分条目先列出 `shape == profile.tensors[key]`，line 407 才列出 `expected_transformer_schema` 比较。建议在 §4.4 标注“按 §4.3 line 336 的固定顺序执行（config-derived schema 先于 profile pin）”，或将 config-derived schema 条目提前，避免按 bullet 字面顺序实现时产生首错来源歧义。
3. **§4.4 第 2 步 `_class_name` 措辞限定**：line 401 中“config 文件按 `raw_fields` 精确 key set 比较（包含合法 `_class_name`/`_diffusers_version`；……）”可限定为“Diffusers config 包含合法 `_class_name`/`_diffusers_version`；text_encoder 见下”，进一步消除将其误读为对 text_encoder 要求的可能（正文已注明无 `_class_name`，当前不构成阻断）。
4. **index 优先级单测的首错确定性**：§4.7 line 504 用 1.3B index 配 5B profile 时，按 §4.3 line 336 的 index 内部顺序（`weight_map` key 集合 → basename 规范化 → `total_size` → shard 分配）很可能先在 shard 名/分片数不匹配处失败，未必到达 `total_size=5,675,987,200 != 19,999,150,848`。建议在测试中明确断言首个 index 错误字段，或另加一个“shard 名合法但 `total_size` 错误”的 index 用例以独立覆盖 `total_size`。
5. **下游用 `verify_snapshot` 作为 hot path guard 时的默认参数提示**：`verify_snapshot` 默认 `verify_content=True`（全量校验 API 合理），§4.7 line 508 允许 loader 使用 `verify_snapshot(..., raise_on_failure=True)`。建议在 loader 接入建议中写明热路径调用应显式传 `verify_content=False`（或优先用 `preload_guard`），避免下游误用默认值重复读取/hash 数十 GB 权重。
6. **§10 状态更新**：设计文档 line 714 当前仍写“第 6 轮窄复审尚未执行……最终已复审结论仍为 Round 05「不通过」”。本轮通过后请主人/owner 在后续文档更新中把 Round 06 结论同步到 §10 与 `wan-checkpoint-identity-review.md`（仅为审阅记录同步，不影响本方案通过判定）。

## 结论

**通过**。

Round 05 的 3 个阻断项（B1 `preload_guard` 契约/默认不 hash payload/缓存归下游，B2 text_encoder 30-key 语义校验去除 `_class_name` 矛盾，B3 5B config + 1.3B weights 反例的固定比较顺序、profile/index 断言与加载前失败）已落实；第 6 轮前的两项最小修复（移除 `cached_report`/stat 缓存保持无状态、定义 `PhaseAFixtures` 并同步引用）已完成。全文未见明显自相矛盾、未定义类型或不可执行命令；上述非阻断建议仅供实现阶段参考，不影响本轮通过结论。

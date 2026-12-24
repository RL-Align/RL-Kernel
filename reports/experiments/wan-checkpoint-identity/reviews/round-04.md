# Wan row 01 `checkpoint_identity` 方案审阅 — round 04

审阅基准：任务要求 + 以下三份方案文件（未阅读实现代码、测试、git 历史或其他文件）：

- `docs/architecture/wan-checkpoint-identity.md`
- `docs/architecture/wan-checkpoint-identity-onepager.md`
- `docs/assets/rfc/wan/checkpoint-identity-onepager.svg`

## 1. 阻断问题

### 阻断 1：`config_fingerprint` 的 `raw_fields` / `derived` 规则与示例自相矛盾，`vae.raw_fields` 与“精确 key set”规则不一致

- **位置**：`docs/architecture/wan-checkpoint-identity.md` §4.1 `checkpoint.json` 示例（`config_fingerprint.pipeline.derived`、`config_fingerprint.transformer.raw_fields`、`config_fingerprint.vae.raw_fields`）、§4.1 设计要点第 2 条（`raw_fields`/`derived` 规范）、§2.2“model_index 关键项”。
- **问题**：
  1. 示例把 `expand_timesteps`、`boundary_ratio`、`transformer_2` 放在 `pipeline.derived` 下；正文却规定“缺失的已知可选字段在 `raw_fields` 规范化视图中按文档化 Diffusers 默认值补齐（例如 1.3B `model_index.json` 无 `expand_timesteps`/`boundary_ratio`/`transformer_2`，按 `false`/`null`/`[null,null]` 补齐）”。§2.2 又写明 5B `model_index` “另有 `expand_timesteps: true`、`boundary_ratio: null`、`transformer_2: [null, null]`”，说明它们本来是 `model_index.json` 的原始文件字段，不是由其他原始字段推导出来的 `derived` 值。同一示例里 `transformer.raw_fields` 又把缺失的 `pos_embed_seq_len` 补成 `null` 放进 `raw_fields`，与 pipeline 的处理方式相反。
  2. 示例 `vae.raw_fields` 只有 `{"_class_name": "AutoencoderKLWan", "z_dim": 16}`；但正文要求 `raw_fields` 定义每个 config 文件的允许/必需 key set、未知/多余字段拒绝，并且 VAE 的 spatial/temporal stride 需要从 `dim_mult`/`temperal_downsample`/`scale_factor_spatial`/`scale_factor_temporal` 等字段推导/读取。示例既不是完整的精确 key set，也无法支撑它自己规定的推导与“拒绝多余字段”校验。`pipeline.raw_fields` 同样只展示了部分 key（如 `_diffusers_version` 未出现），读者无法判断哪些是省略、哪些是真实省略。
- **为什么会导致不可接受的问题**：`config_fingerprint` 是跨 rollout/trainer/后续 row 02/03/15 共享的 canonical identity。`raw_fields` 与 `derived` 的归属不明确会让不同实现生成不同的 canonical JSON/fingerprint；按示例实现则无法通过“精确 key set 拒绝未知字段”的自检（或对真实 `vae/config.json` 误报）；同时 `derived` 的“只存放推导值、不冒充文件字段”定义被示例自身破坏。
- **建议修复方向**：
  - 明确写出每个 config 文件（`model_index.json`、`transformer/config.json`、`vae/config.json`、`scheduler_config.json`、`text_encoder/config.json`）的规范化 `raw_fields` 完整 key set 与默认补齐表；
  - 将 `expand_timesteps`/`boundary_ratio`/`transformer_2` 统一归入 `pipeline.raw_fields`（1.3B 按默认值补齐，5B 按真实文件值），`pipeline.derived` 只保留真正推导值（或删除该处 `derived`）；`transformer.raw_fields` 的 `pos_embed_seq_len` 处理方式同步统一；
  - 示例中列出完整 `raw_fields`，或显式标注省略项但仍给出精确 key set 表；`vae.raw_fields` 明确包含参与语义校验/推导的字段，并注明 `latents_mean`/`latents_std` 等大数组只做类型/长度检查而非内联。

### 阻断 2：manifest `files` 规则与示例/组件清单不一致（`README.md` 不属于任何 component；transformer shard 的必填 pin 字段各章节互相矛盾）

- **位置**：§4.1 `checkpoint.json` 示例的 `components` 与 `files`；§4.1 设计要点（“`files` path 必须属于定义的 component 清单”“`license_source` 必须与 `files["README.md"]` 一致”“全部 17 个 safetensors shard 的 `files` 条目都 pin `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes`”）；§4.2 transformer header 观测段；§4.4 第 1 步与第 4 步。
- **问题**：
  1. **`README.md` 不在任何 component 中**：示例 `components` 只有 `pipeline`/`transformer`/`vae`/`text_encoder`/`tokenizer`/`scheduler`，没有任何条目包含 `README.md`，`files` 示例也没有 `README.md`；但设计要点要求 `files` 路径属于 component 清单，并要求 `files["README.md"]` 存在且与 `license_source` 完全一致。按字面实现，manifest 自检必然对必需的 `README.md` 报错，或需要未定义的例外。
  2. **transformer shard 的必填字段不一致**：§4.1 设计要点与 §4.4 第 1 步要求全部 17 个 safetensors shard 都具备 `tensor_layout_sha256` 和 `dtypes`；但示例中 transformer shard 只有 `header_bytes`/`header_sha256`/`tensor_count`，§4.2 对 transformer 也只说 pin 这三项，§4.4 第 4 步只对 aux shard 校验 `tensor_layout_sha256`/`dtypes`，对 transformer shard 未校验这两个 manifest pin 字段。若按示例/§4.2 生成 manifest，会被“全部 17 个 shard 必填五项”的自检拒绝；若自检放宽，则 manifest 中 transformer shard 的 `tensor_layout_sha256`/`dtypes` 没有任何校验路径，篡改不会被发现。
- **为什么会导致不可接受的问题**：manifest 生成器与自检无法确定精确必填字段集，会出现实现分歧、自检误拒，或存在被 pin 却从未校验的字段；`README.md` 路径被自检规则排除，licence 证据链断裂。
- **建议修复方向**：
  - 在 `components` 中增加根/许可条目（如 `"root": ["README.md"]` 或 `"license": ["README.md"]`），并在 `files` 示例补上 `README.md`（含 `role: "license"`/`role: "readme"`）；
  - 二选一并统一所有章节与测试：(a) 全部 17 个 shard 都必填 `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes`，并在 §4.4 第 4 步对 transformer shard 也核对 `tensor_layout_sha256`/`dtypes`；或 (b) 明确 transformer shard 必填前三项 + 显式 825 项 schema（由 `tensors`/`tensor_schema_sha256` 固定 names/shapes/dtypes），aux shard 必填五项；同步修改 §4.1/§4.2/§4.4 第 1、4 步及 `test_manifest_pins_and_schema` 的字段集断言。

### 阻断 3：fixture geometry 校验要求从 `vae/config.json` 推导 stride，但 API 签名无法拿到该文件，且 `--scope transformer` 明确允许该文件缺失

- **位置**：§4.3 `fixtures.py` 接口 `validate_fixture_geometry(fixture: PhaseAFixture, profile: CheckpointProfile) -> None`；§4.4 第 7 步；§4.6 推导与校验公式后的说明；§2.1 本地 snapshot scope；§4.3 模式 × 文件类矩阵（`--root --scope transformer` 下 `vae/config.json` 为可选）。
- **问题**：
  - §4.6 明确要求“fixture validator 必须从 `vae/config.json` 推导/读取 stride 并校验其与 profile 中 pin 值一致，不接受 manifest 硬编码绕过 config”；§4.4 第 7 步同样要求“按 §4.6 公式从 `vae/config.json` 推导 stride（而非仅读 manifest 硬编码）”；
  - 但 `validate_fixture_geometry` 只接收 `fixture` 和 `profile`（manifest 数据），没有任何参数能传入 `vae/config.json` 内容；`test_fixture_geometry` 计划要求“stride 必须由 `vae/config.json` 推导/校验一致”，同样无法通过该签名表达；
  - `--scope transformer` 的矩阵又明确 `vae/config.json` “可选；存在即校验”，缺失时整个流程根本没有 `vae/config.json` 可读。此时要么违背“不接受 manifest 硬编码”，要么在最小 snapshot 上误报缺文件。
- **为什么会导致不可接受的问题**：fixture geometry 是 Phase A 三个 fixture 的固定输入之一，其 stride 来源规则在两种模式下互相冲突；实现者只能自行打破其中一条约束，单元测试也无法同时覆盖“存在 vae config 时从 config 推导”和“transformer scope 缺 vae config”两种情况。
- **建议修复方向**：
  - 提供纯函数 `derive_vae_geometry(vae_config: Mapping[str, Any]) -> VaeGeometry`，从 `dim_mult`/`temperal_downsample`/`scale_factor_spatial`/`scale_factor_temporal`/`z_dim` 推导并校验一致性；
  - 将 `validate_fixture_geometry` 改为接受可选 `vae_config`（或 `vae_geometry`），并明确定义两种 scope：`vae/config.json` 存在（`full-repo`、`--remote-metadata`、或 `transformer` scope 中可选提供）时必须从文件推导并断言等于 profile pin；在 `transformer` scope 缺失时，明确是“仍校验 fixture 与 manifest pin 一致并记录 `skipped` 的 config 推导检查”，还是“fixture 校验要求 vae config、缺失即失败”，二选一写进 §4.3/§4.4/§4.6 与测试。

### 阻断 4：`verify_config_and_weights` / `preload_guard` 签名缺少 VAE config、model_index、index 输入，与 §4.4/§4.7 要求的交叉检查和测试断言不一致

- **位置**：§4.3 公开接口 `verify_config_and_weights(profile, *, model_index=None, transformer_config, weight_headers)`、`preload_guard(profile, *, root=None, config=None, headers=None)`；§4.4 第 4 步；§4.7 第 1–3 点与测试清单；§5.1 `test_rejects_5b_config_with_13b_weights`。
- **问题**：
  1. §4.4 第 4 步要求“若 `model_index`/VAE config 存在，要求 `model_index` 指向 `WanTransformer3DModel`、tokenizer 类名正确、`transformer_config.in_channels == VAE.z_dim == patch_embedding.weight.shape[1]`”；§4.7 第 3 点也把 5B `model_index` 的 `expand_timesteps`/VAE `z_dim=48` 与 1.3B weights 的不一致列为独立拒绝依据。但函数签名既不接收 `vae_config`（或 `z_dim`），`preload_guard` 也不接收 `model_index`/`vae_config`；实现只能绕过签名读取 profile 中硬编码值，无法验证调用方提供的 VAE config 文件内容。
  2. §5.1 的 `test_rejects_5b_config_with_13b_weights` 写明调用 `verify_config_and_weights`，并断言“shard key 集合/`total_size=5,675,987,200`/tensor 数匹配 1.3B”“错误来自预期 `patch_embedding.weight` shape mismatch”。但 `total_size` 与 shard 分配来自 transformer index，不在 headers 中，签名既不接收 index 也不接收 `total_size`；若改为走 `verify_snapshot`，第 4 步会先校验 index 的 `weight_map` basename/total_size（5B profile 期望 5 个 `...-of-00005` shard 与 19,999,150,848），在 1.3B index/headers 上会先触发 index/shard 不匹配，未必能得到测试要求的 shape mismatch 错误与错误顺序。
- **为什么会导致不可接受的问题**：接口无法执行方案反复强调的“config ↔ weights ↔ profile”三方绑定和“加载前拒绝”；测试要么需要未声明的额外参数，要么无法按方案断言错误来源与检查顺序，导致 5B config + 1.3B weights 验收点的实现与证据不一致。
- **建议修复方向**：
  - 重新定义稳定接口并写入 §4.3：例如将 `verify_config_and_weights` 扩展为接受 `vae_config` 与可选 `index`（或拆为 `verify_config_binding(...)` 与 `verify_index_and_headers(...)`），明确 index `weight_map` basename/`total_size`、model_index 类名、VAE `z_dim`、`transformer_config.in_channels`、`patch_embedding.weight.shape[1]` 的检查项及固定执行顺序；`preload_guard` 同样列出可传入的 `model_index`/`vae_config` 或明确必须通过 `root` 提供；
  - 在 §4.7 测试中区分两条路径：(a) 直接调用 `verify_config_and_weights`（传入真实 5B config + 1.3B headers）断言 shape mismatch；(b) 通过 `verify_snapshot`/`preload_guard`（含 index 与文件布局）断言任何 index/shard/shape 不匹配都在 payload hash 与 tensor load 前失败，并分别固定错误优先级；
  - 明确 `preload_guard` 参数全为 `None`、`headers` 的数据结构（tensor name → `{dtype, shape}` 还是 shard header）及必填约束，避免静默通过。

## 2. 非阻断建议

1. **§4.2 header 合计数字标签错误**：§4.2 第 4 条写“`text_encoder`：1.3B 5 shards 合计 52,120 B / 242 tensors”“5B 3 shards 合计 53,640 B / 242 tensors”。按 §9.3 明细，1.3B `text_encoder` 自身 header 合计是 `1,352+8,256+7,800+8,184+4,768 = 30,360 B`，`52,120 B` 是 VAE `21,760 B` + text_encoder `30,360 B` 的 aux 合计；5B text_encoder 自身是 `9,648+16,080+4,784 = 30,512 B`，`53,640 B` 是加上 VAE `23,128 B` 的 aux 合计。§2.2 与 §9.3 的总数（135,552/137,384/272,936 B）正确，但 §4.2 的标签会误导“How to review pins”，建议修正为“text_encoder 自身 30,360/30,512 B，aux（含 VAE）52,120/53,640 B”。

2. **§4.1 示例中缩写 `header_sha256` 与 §9.3 不一致**：示例 VAE `header_sha256` 写 `"959622a8...a21b"`，§9.3 完整值为 `959622a85cfaa21ba9f47215a2bd6b597ad7b248c1ca19dcf5fc9bd9fa41a6b1`（后缀为 `a6b1`）；示例 text_encoder shard1 写 `"3de4d0e9...0292"`，§9.3 完整值后缀为 `add1`。虽属示例占位，但建议统一使用 `前 8 位...后 4 位` 或显式写 `<fill-at-implementation>`，避免被当作真实 pin 引用。

3. **`--profile all` 允许模式表述冲突**：§4.3 说“`--profile all` 仅适用于 `--remote-metadata` 与 `--download-transformer`”，但同节 `--print-manifest-summary` 又说“单 profile 或 `all`”。建议把每个 flag 允许的 profile 组合（含 `--print-manifest-summary`）集中列成一张表或修正限制语句。

4. **manifest 体积估算不一致**：§4.1 估计约 100–200 KB，§6.1 估计约 150–250 KB；建议统一口径并明确包含哪些文件（例如是否含 17 个 header pin 与 2×825 tensor schema），并给出低于 pre-commit 500 KB/文件阈值的预期上限。

5. **明确 fixture 校验的调用入口与 CLI 集成**：§4.4 第 7 步列出 fixtures 校验，但 `verify_snapshot` 签名与 `verify_wan_checkpoint.py` flag 列表未说明 fixture 校验在哪里执行（`verify_snapshot` 内？独立 `verify_phase_a_fixtures()`？`--print-manifest-summary` 是否只打印 `fixture_identity_sha256` 而不做完整 geometry 校验？），以及 `--scope transformer` 下是否仍执行 fixture 校验。建议明确入口、`VerificationReport` 中 fixture checks 的命名与 skipped 语义，并补 CLI 级反例测试（prompt/seed/geometry/checkpoint 错配）。

6. **manifest/fixtures/index 的 JSON 解析硬化**：方案只明确对 safetensors header JSON 用 `object_pairs_hook` 拒绝重复 key；建议对 `checkpoint.json`、`phase_a_fixtures.json`、transformer index JSON 同样拒绝重复 key 与 `NaN`/`Infinity`（`parse_constant`），并校验 `fixtures` 映射 key 必须等于内部 `fixture_id`、顶层未知 key 拒绝。否则不同 JSON 解析器对重复 key/非标准常量的解释可能不同，削弱跨侧 fingerprint/digest 的一致性。

7. **§4.7 测试断言与实现入口对齐**：除阻断 4 所述 index 输入问题外，建议在测试说明中明确“shape mismatch”与“index total_size/shard 列表错配”分别由哪个入口抛出、错误消息优先级如何；补充一条端到端 `--root` / `verify_snapshot` 测试：目录同时放入 5B config、1.3B index 与 1.3B shard headers（或真实录制字节），断言在读取任何 payload/调用 tensor loader 前失败，并断言无 payload SHA-256 读取。

8. **`--remote-metadata` 的响应边界补充**：已覆盖 200 全文、错误 `Content-Range`/`Content-Length`、revision 变化；建议再明确 `Content-Encoding: gzip`/压缩传输、HTTP 416/429/5xx、以及重定向到非预期 host 的处理（应拒绝或显式白名单），并保留单次 range 响应字节上限测试。

9. **`preload_guard` 的输入形态与失败语义**：除阻断 4 的签名问题外，建议明确 `headers` 的结构、`root` 与显式 `config`/`headers` 同时提供时的优先/冲突规则，以及参数缺失时抛 `CheckpointIdentityError` 而非返回通过；避免下游 loader 误传空参数导致“守卫空转”。

10. **观察值来源标注一致性**：文首说明所有 pins 为 2026-12-24 经 `hf-mirror.com` 观察的暂定值，§9 也标明；但 §4.2“关键事实（已用两个真实 index 与全部 17 个 shard header 验证）”与 §5.1 测试数据描述读起来像已确认的官方事实。建议在 §4.2/§5.1 也加“mirror 观察值，需官方 Hub 复核”或统一 provenance 标记，避免审阅/PR 引用时误以为已经官方确认。

## 3. 结论

不通过

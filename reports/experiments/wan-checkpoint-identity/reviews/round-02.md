# 零上下文独立审阅 — Wan `checkpoint_identity` 方案（round 02）

- 审阅对象：
  - `docs/architecture/wan-checkpoint-identity.md`
  - `docs/architecture/wan-checkpoint-identity-onepager.md`
  - `docs/assets/rfc/wan/checkpoint-identity-onepager.svg`
- 审阅基准：任务原始要求（RFC #1352 row 01 验收点、Precision map、Phase A fixtures 表、How-to-contribute 规则）与上述三份文件。
- 审阅方式：仅阅读指定文件；对文档中的数值、公式、接口与测试/预算描述做交叉核算。

---

## 1. 阻断问题

无阻断问题。

---

## 2. 非阻断建议

1. **fixture fingerprint 的验证描述自相矛盾，且 per-fixture fingerprint 未落盘**
   - 位置：§4.4 第 1 步「fixture fingerprint 与 `fixture_identity_sha256` 一致」；§4.1 `phase_a_fixtures.json` 格式；§3「预留稳定的 `checkpoint_id`、digest、`fixture_fingerprint` 字段」；§5.1 `test_fixture_identity`。
   - 问题：`fixture_fingerprint` 是单个 fixture dict 的 canonical JSON 摘要，`fixture_identity_sha256` 是整份 fixtures 文档（去掉自身字段）的摘要，两者是不同对象，不可能「一致」。此外 JSON 中只存 `fixture_identity_sha256`，per-fixture `fixture_fingerprint` 只在运行时重算，下游 row 02/03 要引用时缺少一个可直接核对的已发布值；测试行也只写了「字段变化使 fingerprint 变化」，未像 manifest 那样明确硬编码 golden 值来钉死 prompt/seed 字面量。
   - 建议：把第 1 步改为「用不含 `fixture_identity_sha256` 的 canonical JSON 重算摘要，与存储值比对」；明确 per-fixture `fixture_fingerprint` 是派生值还是写入 JSON（若写入需定义排除规则）；在 `test_fixture_identity` 中硬编码 `fixture_identity_sha256` 与三个 `fixture_fingerprint` 的期望 golden，防止改字面量后顺带重算哈希绕过测试。

2. **sampler 子对象「精确 key set」与 1.3B/5B 字段集不同存在歧义**
   - 位置：§4.1 注释「顶层与子对象（`seeds`/`pixels`/`latent`/`sampler`）都定义精确 key set，缺键/多键拒绝」；§4.1 示例与 §4.6 表。
   - 问题：`wan13-short`/`wan13-long` 的 `sampler` 当前是 3 个 key（steps/shift/cfg），`wan5-recipe` 是 7 个 key（含 `sde_type`/`noise_level`/`sde_window_size`/`sde_window_range`）。若按字面理解为全局单 key set 会自相矛盾。
   - 建议：明确按 fixture 定义允许 key set（例如 `wan13-*` 与 `wan5-recipe` 各自的精确 key 列表），并补一句：若 1.3B 确认采用 SDE 字段，则升级 `schema_version` 并重算 fingerprint。

3. **`config_fingerprint`「精确 key set」与原始 config 字段、派生字段的边界不清**
   - 位置：§4.1「`config_fingerprint` 使用精确 key set」及示例 JSON。
   - 问题：示例 transformer/vae fingerprint 未出现原始 `transformer/config.json` 通常携带的 `_class_name`/`_diffusers_version`，但 `vae` fingerprint 又混入了并非文件字段的 `latent_spatial_stride`/`latent_temporal_stride`；同时 VAE config 还包含 `latents_mean`/`latents_std` 等数组及 `base_dim`/`num_res_blocks` 等字段。实现若严格「未知/多余字段拒绝」，很容易把合法原始字段判为多余，或把派生字段当作原始字段比较。
   - 建议：在 manifest schema 中显式区分每个 config 文件的「允许/必需原始字段」与「由原始字段推导出的字段」（derived 字段单独命名空间或标注）；把 `_class_name`/`_diffusers_version` 纳入允许字段并说明是否 pin 其值；`latents_mean`/`latents_std` 等大数组建议只由文件 SHA-256 覆盖并校验类型/长度，不整数组内联进 fingerprint。

4. **`--remote-metadata` 未防御服务端忽略 `Range` 返回 200 全量响应**
   - 位置：§4.3 模式矩阵、§6.2 网络预算「< 1 MB」、§5.1 `test_cli_streaming_and_remote_modes`。
   - 问题：方案假定 header 只需 ≤ 2 次 range 请求且不下载 payload；若 Hub/CDN/镜像忽略 `Range` 返回 `200 OK` 全文，实现若直接读完响应体就会意外拉取 GB 级权重文件，直接违反预算与「metadata-only」语义。
   - 建议：明确只接受 `206 Partial Content`，校验 `Content-Range`/`Content-Length` 与期望字节区间相符，否则中止并限制单次最大读取字节数；测试矩阵补充 200 响应、错误 `Content-Range`、超大 `Content-Length` 反例。

5. **header-only 录制 fixtures 必须保留原始字节（含 8B 前缀）**
   - 位置：§4.1 `tests/data/wan/headers/*.json`；§4.2/§5.1 `test_real_header_recordings`；§4.1 `header_sha256` 定义。
   - 问题：`header_sha256` 定义为 `8B length prefix + raw JSON header bytes` 的 SHA-256。若 fixture 以普通 JSON 存储并在加载时重新序列化（键序、空格变化），将无法复现 `header_sha256` 与 `header_bytes`，离线 golden 证据会失效。
   - 建议：明确规定 fixture 保存原始 header 字节（例如 base64/hex 封装并含 8B 前缀，或二进制文件），并让测试从原始字节重算 `header_bytes`/`header_sha256` 与 manifest pin 比对。

6. **BF16 digest 的字节序与转换后非有限值边界**
   - 位置：§4.5「输出为 C-contiguous、小端字节序的 BF16 tensor」、`add_source_tensor` / `add_bf16_tensor` 描述。
   - 问题：`add_bf16_tensor` 若直接读取 torch 张量内存/`tobytes()` 得到的是 native-endian 字节，大端主机上会与规范不符；另外输入 F32 全部 finite 时，极端大值在舍入到 BF16 后仍可能变成 Inf，而当前只描述了对输入的 finite 检查。
   - 建议：序列化层显式保证小端（或在文档/测试中声明仅支持 little-endian 主机并加断言）；`add_source_tensor` 在转换后再次校验 BF16 结果全部 finite，并补充对应单测。

7. **manifest 自检与反例测试可补全的完整性检查**
   - 位置：§4.4 第 1 步；§4.1 manifest 示例；§5.1 `test_manifest_pins_and_schema`。
   - 问题：自检列出了 `tensor_payload_bytes == sum(prod(shape)×dtype_bytes)`，但未明确检查 `precision_map.bf16_payload_bytes == tensor_payload_bytes // 2`、`license_source` 与 `files["README.md"]` 的 size/sha 一致、`tensors` key 数与 index/weight_map 一致、`files` path 唯一且落在对应 component 清单内等。
   - 建议：把这些规则写入 manifest 自检清单并各配一个反例测试（篡改 `bf16_payload_bytes`、重复 path、`license_source` 与 README pin 不一致、`files` 混入 component 之外路径）。

8. **辅助权重（UMT5/VAE/tokenizer）的 header schema 范围需在实现前定稿**
   - 位置：§2.1、§4.3 模式矩阵、§8 #3。
   - 问题：当前默认只校验 transformer header；issue 原文「Check tensor names, shapes and dtypes from the safetensors headers」未明说范围，若维护者要求覆盖 VAE/UMT5，当前 manifest schema、测试及下载预算（+37.5 GB）需要提前设计，避免实现后返工。
   - 建议：此项已在 §8 #3 披露，建议在实现 PR 前作为必须确认项解决；也可预留 `--component` 级别的 header-only 扩展点（仅 metadata，成本很低），说明何时启用。

9. **fixture 字面量与 sampler 来源的标注/风险表可更完整**
   - 位置：§4.6 表与映射、§8 #5/#7；SVG 与 onepager。
   - 问题：5B 的 `shift=5.0` 由 recipe 默认/scheduler `flow_shift=5.0` 推得，任务给定事实未显式给出该值，但 §8 只讨论了 1.3B 的 `flow_shift=3.0` vs `shift=5.0`；1.3B 的 seeds `135201`/`135202`、三条 prompt、negative prompt `" "` 都是提案（§8 #7 已披露）。此外建议明确区分「RFC/recipe 直接给定」与「提案」字段，便于主人审阅。
   - 建议：在 §8 补充 5B `shift=5.0` 的来源确认项（可与 #5 合并）；fixture 表可加一列 provenance（说明性内容，不进入 fingerprint），避免后续误把提案当 RFC 事实。

10. **「5B config + 1.3B weights 不会自然报错」表述过强**
    - 位置：SVG 背景列；main doc §1 的表述则较严谨（「只按 tensor name 或 layer 数检查不会报错」）。
    - 问题：标准 `load_state_dict` 对 shape mismatch 通常会报错，但发生在模型分配/读取权重之后；lazy/meta loader 或自定义 loader 可能延迟到 forward 才失败，甚至被宽松加载路径掩盖。「不会自然报错」字面上不准确。
    - 建议：SVG/onepager 改为「不会在加载前以显式 checkpoint identity 错误拒绝；错误可能发生在分配/读取权重之后或前向阶段，也可能被宽松 loader 忽略」。

11. **metadata/header 校验与 torch 依赖解耦**
    - 位置：§3（Magi2 纯 stdlib 先例）、§4.3 接口（`Bf16TensorDigest` 及 `torch.Tensor` 类型注解）。
    - 问题：若 `checkpoint_identity.py` 顶层 `import torch`，则 `--remote-metadata`、manifest/header 校验也依赖 torch 安装，与「纯 metadata 审计」及纯 stdlib 先例不完全一致；测试环境无 torch 时也会失败。
    - 建议：manifest/config/header 校验保持纯 stdlib；`Bf16TensorDigest` 及 torch 相关类型在函数内或独立子模块延迟 import，并加一个「无 torch 时 metadata 校验可用」的断言/测试。

12. **`--remote-metadata` 应校验 revision 解析出的 commit sha**
    - 位置：§4.4 第 2 步、§4.3 `--remote-metadata`、§5.1 `test_cli_streaming_and_remote_modes`。
    - 问题：文档只说「按 pinned revision 读取并核对 revision」，未明确校验 Hub/镜像解析出的实际 commit sha 等于 pin；mirror/代理返回不同 snapshot 或 tag 移动时可能误判通过。
    - 建议：明确把 revision 解析为 commit id 并断言等于 pinned commit；测试加入「返回其他 sha/revision」的反例。

13. **测试对「真实录制 header」与 row 06 交叉校验的依赖方式**
    - 位置：§4.7 测试描述「（或合成完整 header fixture）」；§4.4 第 7 步「检查 `tokens`/`text_tokens` 与 row 06 测试/scene 约定一致」；§5.1。
    - 问题：5B/1.3B 混配测试允许使用合成 header，可能掩盖 toy schema 问题；另外把 fixture 校验与 row 06 测试文件耦合（若实现时 import 或复刻其常量）会在 row 06 调整时造成无关失败。
    - 建议：5B config × 1.3B weights（及反向）优先使用真实 config 与 7 个真实录制 header；row 06 的 `(width, tokens)` 组合只作为 provenance 说明或测试中的独立常量断言，不作为运行时校验依赖。

14. **文档链接与 mkdocs 导航（实现前核对）**
    - 位置：文档头部与 §10 引用 `docs/architecture/wan-checkpoint-identity-review.md`；§5.2 `mkdocs build --strict`；§4.1/§7 变更范围包含 `docs/architecture/reviews/wan-checkpoint-identity/*.md`。
    - 问题：`docs/.nav.yml` 的 `architecture/*` 只覆盖顶层文档，嵌套的 `reviews/wan-checkpoint-identity/` 不一定进入 nav；同时被引用的审阅摘要文件需在构建前生成，否则 `mkdocs build --strict` 会因缺页/断链失败或告警。
    - 建议：明确摘要文件（`wan-checkpoint-identity-review.md`）的创建时机与内容，并核对/补充 `.nav.yml` 对嵌套审阅目录的处理（显式 nav 条目或排除规则），在实现 PR 中记录 `mkdocs build --strict` 结果。

15. **`VerificationReport` 与 `--print-manifest-summary` 的输出契约未定义**
    - 位置：§4.3 `verify_snapshot(...) -> VerificationReport`、CLI `--print-manifest-summary`；§5/§7 PR evidence。
    - 问题：返回对象的字段、失败时包含哪些信息、summary 输出格式未定义，PR 证据与下游（row 02/03/15）难以对齐。
    - 建议：定义最小稳定字段（如 `checkpoint_id`、`checks` 列表含 name/status/expected/actual、`ok`）及 summary 的 JSON/文本格式，并纳入 golden 测试。

---

## 3. 结论

通过

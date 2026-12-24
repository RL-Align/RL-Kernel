# Wan row 01 `checkpoint_identity` 审阅记录 — Round 03

审阅对象：
- `docs/architecture/wan-checkpoint-identity.md`
- `docs/architecture/wan-checkpoint-identity-onepager.md`
- `docs/assets/rfc/wan/checkpoint-identity-onepager.svg`

## 1. 阻断问题

### 阻断 1：验收点 2 的 safetensors header 覆盖范围未闭合（UMT5/VAE 被默认排除）

- **位置**：§2 验收映射表第 2 行；§2.1 “完整 payload 校验与 header schema 校验聚焦 transformer weights”；§4.2/§4.3 模式矩阵；§8 #3。
- **问题**：issue row 01 原文要求 “Check tensor names, shapes and dtypes from the safetensors headers”，并未限定只检查 transformer。方案默认只对 transformer 的 825 个 tensor 做 key set/shape/dtype schema 检查；VAE、text_encoder 的 safetensors 只做 path/size/SHA-256 pin；§2.1 把 “VAE/UMT5 的 tensor header 是否需要 schema 校验” 列为待确认，§8 #3 甚至标注 “实现 PR 前必须解决”。§2 验收映射表却直接把该验收点写成“对 transformer 的 825 个 tensor 做 exact key set + shape + dtype(F32) 检查”，没有把与 issue 原文的范围差异列为已确认决策。
- **为什么违反要求 / 风险**：验收点 2 目前只是部分覆盖，且是方案自己标注的实现前未决门禁；若维护者按 issue 字面要求覆盖 repo 内全部 safetensors（1.3B 有 transformer 2 + VAE 1 + text_encoder 5 个 shard，5B 有 transformer 5 + VAE 1 + text_encoder 3 个 shard），manifest schema、header-only 录制 fixtures、CLI、测试与网络/存储预算都需要改动。以“待确认”状态无法宣称完整覆盖验收点。
- **建议修复**：进入实现前关闭该问题，二选一并写入方案与验收映射：
  1. 默认纳入 VAE/text_encoder/tokenizer safetensors 的 header-only 校验（无需下载 37.5 GB payload；本地或 HTTP range 读取 header，固定 `header_bytes`/`header_sha256`/`tensor_count`，并对 names/shapes/dtypes 做 schema pin 或至少校验 key/shape/dtype 记录），同步更新 manifest、测试与预算；或
  2. 取得维护者明确确认 row 01 的 “safetensors headers / weights” 仅指 transformer 权重，将确认结论记录为已确认范围（而非 open question），并在 §2/§5.3 验收映射中说明依据。

### 阻断 2：`full-repo` 对辅助权重的必需性自相矛盾

- **位置**：§2.1 “本地 snapshot 两种 scope”；§4.3 CLI 说明；§4.3 “模式 × 文件类矩阵”中 `UMT5/VAE/tokenizer 的 LFS 权重 shards` 行；§5.1 `test_snapshot_scope_and_inventory`。
- **问题**：§2.1 写 `full-repo` “20/21 个 pin 文件全部必需；UMT5/VAE/tokenizer 的 LFS 权重是否计算全量 SHA-256 由 `--include-auxiliary-weights` 显式开启”；§4.3 CLI 写 “`full-repo` 要求 20/21 个 pin 文件”；§5.1 测试写 “`full-repo` 缺任一 pin 文件拒绝”。但 §4.3 矩阵中同一类文件在 `--root --scope full-repo` 下写的是 “仅 `--include-auxiliary-weights` 时要求存在并校验 size/SHA；否则不读取（仅保留 manifest pin）”。两者对“不传该 flag 时 aux 权重 shard 是否必须存在、是否校验 size”给出相反答案。
- **为什么是阻断**：同一命令的规范存在两种互斥行为，实现与 §5.1 测试不可能同时满足；且 `--include-auxiliary-weights` 究竟控制存在性/size 还是只控制 payload SHA-256 也不明确，容易导致错误实现或测试断言相反。
- **建议修复**：统一并写死语义。推荐：`full-repo` 要求 20/21 个 pinned 路径全部存在并校验 size（aux LFS 权重默认不读取 payload、不计算 SHA-256），`--include-auxiliary-weights` 额外校验 aux 权重 payload SHA-256。同步修改 §2.1、§4.3 CLI 说明、§4.3 矩阵行、§5.1 测试描述与一页图。若设计意图是无 flag 时 aux 权重可缺失，则需修改所有“20/21 全部必需”的表述并重定义 `full-repo` 名称/语义。

### 阻断 3：核心错配反例测试的 shard 数量写错

- **位置**：§4.7 测试列表 `test_rejects_5b_config_with_13b_weights`：“用真实 5B config + `tests/data/wan/headers/*.header.bin` 中真实录制的 1.3B 7 个 shard header……”
- **问题**：§4.2 与 §9.1 明确 1.3B transformer 只有 2 个 shard（734 + 91 = 825 tensors），7 个 shard 是 1.3B（2）+ 5B（5）的合计。按该文字构造测试会把 5B 的 5 个 header 混入 1.3B 权重检查。
- **为什么是阻断**：这是验收点 5（5B config 与 1.3B 权重配对必须拒绝）的核心反例测试规格；错误的输入集合可能触发无关的 shard/key 错误，或掩盖真正的 `patch_embedding.weight`/FFN/proj_out shape mismatch，不能可靠证明“加载前拒绝”。
- **建议修复**：明确使用 1.3B 的 2 个 shard header 录制文件（并断言其 shard key 集合与 `total_size`/tensor 数匹配 1.3B），反向测试使用 5B 的 5 个 shard；断言错误来自预期的 shape mismatch（例如 expected `[3072, 48, 1, 2, 2]` vs actual `[1536, 16, 1, 2, 2]`）。

### 阻断 4：`--root` 与 `--profile all` 的本地 snapshot 布局未定义

- **位置**：§4.3 CLI 的 `--profile {wan2.1-t2v-1.3b,wan2.2-ti2v-5b,all}` 与 `--root PATH`；§5.2 阶段 2 命令 6b(b) 的 `--profile all --root <snapshot-dir> --scope transformer --verify-bf16-digest`；§5.1 `test_cli_offline_modes`；§4.1 manifest 使用 repo 相对路径。
- **问题**：`--root` 只接受单个 PATH，而两个 Diffusers repo 拥有相同相对路径（`README.md`、`model_index.json`、`transformer/...` 等），无法在一个目录中同时无歧义存放 1.3B 与 5B snapshot。方案没有定义 `--profile all --root <snapshot-dir>` 的映射规则（单 profile 一目录？`<root>/<checkpoint_id>/...`？）。
- **为什么是阻断**：阶段 2 复核命令是 PR body 必须自附的证据；按当前文字该命令不可执行/无法判断校验的是哪个 checkpoint。实现与测试可能各自假设不同布局，导致误校验或稳定失败。
- **建议修复**：明确 CLI 契约：
  - 方案 A：`--root` 指向单个 checkpoint repo snapshot，禁止与 `--profile all` 组合，6b(b) 改为分别运行两个 `--profile`；或
  - 方案 B：定义 `<root>/<checkpoint_id>/...` 布局及对应路径映射、缺少目录时的错误行为。
  同步更新 §4.3、§5.2 6b、§5.1 测试以及 `--remote-metadata`/下载模式的路径语义。

### 阻断 5：`verify_snapshot` 的失败语义（抛异常 vs 返回 report）未定义

- **位置**：§4.3 `verify_snapshot(...) -> VerificationReport`、`CheckResult.status: passed|failed|skipped`、`VerificationReport.ok`；同节末段 “错误统一抛 `CheckpointIdentityError`”；§4.4 第 4/6 步“任意不匹配……抛 `CheckpointIdentityError`”。
- **问题**：没有说明 `verify_snapshot` 在发现 mismatch 时是收集全部 checks 后返回 `VerificationReport(ok=False)`，还是遇到首个失败就抛 `CheckpointIdentityError`。若抛异常，`ok=False`/`failed` 状态何时出现、CLI 如何得到 checks 与退出码未定义；若返回 report，又与“错误统一抛”冲突。
- **为什么是阻断**：这是下游 row 18/19 loader、CLI 与测试共同依赖的“最小稳定契约”；语义不明确会导致调用方一部分 `try/except`、一部分检查 `.ok`，或无法在 fail-fast 时保留结构化错误信息。
- **建议修复**：明确分层语义并写测试。例如：输入/格式错误抛 `CheckpointIdentityError`；校验 mismatch 默认收集为 `VerificationReport(ok=False)` 供 CLI/审计，另提供 `raise_on_failure=True`（或 `verify_*_or_raise`）抛异常，异常携带 report；或者统一抛异常并把 report 附在异常上。同时说明 `--metadata-only`/skipped 检查对 `ok` 和退出码的影响。

## 2. 非阻断建议

1. **一页图与主方案的校验顺序不一致（建议优先修正）**：`wan-checkpoint-identity-onepager.md` §③ 第 3–5 步和 SVG 的流水线框把 “文件 size → SHA-256” 放在 “safetensors header schema” 之前；主方案 §4.3/§4.4 的顺序是 size → index/header/schema 与 config↔weights 绑定 → payload SHA-256，并强调错误 config/shape 在 25 GB payload hash 之前被拒绝。建议把一页图统一为 “size → header/index/schema + config↔weights → payload SHA-256（适用时）→ BF16 digest/fixture”，并区分 metadata SHA 与 payload SHA。

2. **一页图内容缺项/与主方案不一致**：SVG 中 `wan5-recipe` 的 sampler 备注漏了 `dance_sde`（Markdown 版有）；两版一页图 fixture 表都未列 prompt 字面量（任务明确要求固定 prompts）；一页图的模块清单漏了 `bf16_digest.py`（主方案 §4.1 将 torch digest 放在独立模块）。建议补齐或在表中显式引用主方案，并在辅助 header 范围决策变化后同步更新。

3. **`header_bytes` 是否包含 8B prefix 应显式定义**：§4.1 仅说明 `header_sha256` 覆盖 `8B length prefix + raw JSON header`，未定义 `header_bytes` 口径；示例与 §9.1 的 74,368 以及文件大小等式表明它是不含 8B prefix 的 JSON header 长度。建议在 schema、parser API 与边界测试中明确写出两者口径，避免 off-by-8 歧义。

4. **区分 manifest 自身一致性与跨文件校验**：§4.4 第 1 步把 `tensors` key set vs index `weight_map`、fixture `checkpoint_id`/`fixture_identity_sha256` 都归入 “Manifest 自身一致性”，但这些需要读取 index/fixtures 外部文件，`load_checkpoint_profile` 若只读 manifest 无法完成。建议拆分为纯 manifest self-check（无 I/O）与 §4.4 第 4/7 步的 cross-file checks，并同步一页图 “manifest 自洽 + fixture cross-ref” 的措辞。

5. **config fingerprint 的 `raw_fields`/`derived` 与默认值规则需明确**：§4.1 示例把 1.3B `model_index.json` 缺失的 `expand_timesteps`/`boundary_ratio`/`transformer_2` 放在 `derived`，正文又说缺失可选字段按文档默认值补齐；`_diffusers_version` 声称“可记录但不作为语义断言”，而 `raw_fields` 又做精确 key set 比较；示例也未展示 scheduler/VAE/text_encoder 的完整 raw_fields。建议定义 normalized view、默认值归属、`_diffusers_version` 是否参与比较，并确保示例/测试覆盖真实完整 key set；同时考虑补充 `text_encoder/config.json` 的语义校验（UMT5 类名、hidden size=4096）和 tokenizer 类名校验。

6. **manifest 相对路径与 index `weight_map` basename 的规范化规则**：manifest `files/shards` 使用 `transformer/...` 相对路径，而 Diffusers index 的 `weight_map` 值是 shard basename；当前未定义映射。建议明确 basename ↔ 相对路径规范化规则，拒绝绝对路径、`..`、重复 basename，并定义 `tests/data/wan/headers/*.header.bin` 到 shard path 的命名映射及测试。另建议明确 `full-repo` 中 Hub snapshot 可能存在的 `.gitattributes`/`assets/`/`examples/` 等排除文件是允许存在还是拒绝。

7. **precision map 自检与 BF16 规范细节**：§4.4 第 1 步只查 `bf16_payload_bytes` 与 digest 64-hex；建议补充校验 `precision_map_id`/`source_dtype`/`target_dtype`/`rounding`/`scope`/`tensor_count`/`bf16_digest_spec` 的允许值，并让 `Bf16TensorDigest` 绑定 profile 中的 `bf16_digest_spec`（避免默认参数与 manifest 不一致），加篡改测试。BF16 转换建议补充位级 RNE 规则说明（subnormal、`-0.0`、F32→BF16 overflow 成 Inf 被拒绝）、FTZ/DAZ/`torch.set_flush_denormal` 影响与 PyTorch/CPU 环境记录；可加入一个纯位运算参考实现对照测试，CUDA 一致性继续作为可选证据。

8. **5B VAE spatial stride 的推导公式**：§2.2/§4.6 用 `dim_mult=[1,2,4,4]` 推导 1.3B spatial stride 8，但 5B 同一 `dim_mult` 下列出 `scale_factor_spatial=16`、`patch_size=2`，未写明 16 的推导来源（`scale_factor_*` 还是由 `dim_mult`/`temperal_downsample`/`patch_size` 组合）。建议明确推导式及与 VAE config 字段的一致性校验，避免 fixture geometry 使用 manifest 硬编码 stride 而绕过 `vae/config.json`。

9. **CLI/remote 模式边界与反例补充**：建议为 `--remote-metadata` 增加 Hub 报告的 size/LFS SHA 与 pin 不一致、`Content-Range` total/长度异常、README licence 缺失/错误等反例；明确并测试 flag 互斥/组合（`--metadata-only` + `--verify-bf16-digest`、`--include-auxiliary-weights` + `--scope transformer`、`--print-bf16-digest` + `--verify-bf16-digest`）。`test_cli_offline_modes` 提到 `--print-bf16-digest` 用 synthetic tensors，但 CLI 说明只把它列在 `--download-transformer` 下，建议明确 offline `--root` 是否支持打印 digest 并补测；并说明 `verify_snapshot` 参数 `verify_content`/`verify_digest` 的语义。

10. **fixture 字段语义与 golden 归一化**：建议明确 `sde_window_range=[0,5]` 的闭/半开区间语义（与 “first 5” 的对应关系）及 JSON 类型（int 数组 vs recipe 原字符串）；明确 `PhaseAFixture` dataclass → fixture dict 的 canonical 归一化规则（字符串 key、`allow_nan=False`、排除字段）以确保 `fixture_fingerprint` golden 与运行时一致；将 1.3B SDE 字段与 prompt/seed/negative literal 的确认作为 schema/fingerprint golden 冻结前的门禁（§8 #4/#7 已披露，建议在 §4.6 的冻结流程中明确体现）。

11. **“加载前拒绝”的调用边界与 loader spy 测试**：§4.7 的 loader spy 测试应落在具体 API 边界上；`verify_config_and_weights` 接收已解析 headers，本身不能阻止调用方随后调用 Diffusers/torch loader。建议定义一个下游 pre-load guard/包装接口并在该边界做 spy 测试，同时明确未调用 verifier 的 loader 不在 row 01 保证范围内。

12. **架构事实的覆盖边界**：RFC 中的 tanh GELU FFN 与 “DiT linear 有 bias”：bias 可由 schema 的 weight/bias key 覆盖，但 activation 不在 safetensors header 中。建议明确哪些架构事实由 header schema 检查、哪些由 pinned config/参考代码定义（若 config 含 `activation_fn` 则纳入 fingerprint），避免读者误以为 headers 验证了 activation。

## 3. 结论

不通过

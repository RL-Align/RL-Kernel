# Round 05 独立审阅记录

审阅对象：`docs/architecture/wan-checkpoint-identity.md`、`docs/architecture/wan-checkpoint-identity-onepager.md`、`docs/assets/rfc/wan/checkpoint-identity-onepager.svg`。

## 1. 阻断问题

### B1. `preload_guard` 的接口契约与实际语义互相矛盾，且默认在每次加载前做全量 payload hash

- **位置**：`wan-checkpoint-identity.md` §4.3「建议的公开接口」（`verify_snapshot` / `preload_guard` 签名，约 line 311–312）与 `preload_guard` 说明 bullet（约 line 331）；对照 §4.5「下游消费与检查频率」及 §4.4 第 6 步。
- **问题**：
  1. `verify_snapshot` 的声明是 `verify_snapshot(root: Path, *, checkpoint_id: str, ...)`，但 `preload_guard` 的说明写成内部调用 `verify_snapshot(profile, root, scope="transformer", ...)`，既把 `profile` 当成了 `root` 位置参数，又把关键字的 `checkpoint_id` 漏掉，按声明无法调用。
  2. `preload_guard` 的声明没有 `verify_content` 参数，但同一 bullet 写「如调用方已缓存验证结果可显式传 `verify_content=False`」，调用方在声明的 API 上无处可传。
  3. bullet 明确 root 模式固定内部传 `verify_content=True`，意味着下游 loader 在每次调用 `preload_guard(profile, root=...)` 时都要对完整 transformer 权重做流式 SHA-256（1.3B 5.676 GB / 5B 19.999 GB）。这与 §4.5「在 load/weight sync 边界检查一次并缓存结果……不每个 training step 重复 hash 10 GB 权重」以及「pre-load guard」应快速拒绝错配的定位相冲突；如果下游每次 load 都调用，就是重复数十 GB 的磁盘读取。
- **为什么必须修改**：`preload_guard` 是 row 01 承诺的「加载前拒绝 5B config + 1.3B weights」的核心边界（§4.7 也要求 loader spy 测试）。接口签名、可传参数、默认是否 hash payload、缓存语义四处不一致，实现者无法同时满足方案文字，且按字面实现会引入不可接受的加载延迟或让「跳过缓存验证」的文档能力不存在。
- **建议修复方向**：统一为一套可实现的签名与语义，例如：
  - 明确 `preload_guard(profile, *, root=None, transformer_config=None, weight_headers=None, model_index=None, vae_config=None, index=None, verify_content=False, cached_report=None, ...)`；说明 `verify_content` 默认值（建议热路径默认只做 size/header/schema/config/fixture 或使用缓存的 `VerificationReport`/digest，全量 payload SHA 作为显式 opt-in），并说明缓存键与失效规则。
  - 内部调用改为 `verify_snapshot(root=root, checkpoint_id=profile.checkpoint_id, scope="transformer", verify_content=verify_content, verify_digest=False, verify_fixtures=True, raise_on_failure=True)`（或相应明确参数）。
  - 在测试矩阵中增加 `preload_guard` 的 `verify_content=False`/缓存命中时「不读取 payload」断言，以及 root 与显式输入互斥的断言。

### B2. `text_encoder/config.json` 的精确 30-key `raw_fields` 与「校验 `_class_name`」自相矛盾

- **位置**：`wan-checkpoint-identity.md` §4.1 design bullet（约 line 188）与 config `raw_fields` key set 表（line 196、199）；§4.4 第 2 步（line 390）。
- **问题**：该 bullet 写明 `text_encoder/config.json` 的 `raw_fields`「包含全部 30 个键（`_name_or_path`, `architectures`, ... `vocab_size`）」，枚举出的 30 个键中**没有** `_class_name`；但同一句紧接着要求「语义上至少校验 `_class_name`/`architectures=["UMT5EncoderModel"]`、`d_model=4096`、...」。精确 key set 允许 30 键且无 `_class_name`，同时语义校验又要求读取 `_class_name`，两者不能同时成立。对于 transformers 的 `UMT5EncoderModel` config，判别字段通常是 `architectures` 与 `model_type`，而 `_class_name`/`_diffusers_version` 是 Diffusers config 的字段。
- **为什么必须修改**：`raw_fields` 精确 key set 拒绝未知/多余字段，是整个 config fingerprint 校验的核心。按字面实现，要么在真实 pinned config（若确实只有 30 键、无 `_class_name`）上因缺 `_class_name` 误拒绝，要么放宽 key set 破坏「精确 key set」语义；也会影响 remote/local 两种模式下对所有真实 config 的校验结果。
- **建议修复方向**：在该 bullet 与 §4.4 第 2 步中删除对 text_encoder `_class_name` 的校验要求，改用 `architectures == ["UMT5EncoderModel"]`（必要时加 `model_type == "umt5"`）作为类名/模型类型校验；确认 30 键列表与真实文件一致并在测试中同时断言「精确 key set + 语义字段」；如果真实文件确有 `_class_name`，则必须把它加入列表并修正键数（31），不能维持现状的 30 键表述。

### B3. 「5B config + 1.3B weights」反例测试的失败阶段与「首个 mismatch 字段」断言同固定校验顺序不一致

- **位置**：`wan-checkpoint-identity.md` §4.7 测试清单（约 line 490–492：`test_rejects_5b_config_with_13b_weights` / `test_rejects_5b_config_with_13b_index_root`）；§4.4 第 2–4 步（line 390–396）；§4.3 对 `verify_config_and_weights` / `preload_guard` 的执行顺序说明（line 330）；§4.7 line 485。
- **问题**：
  1. **端到端路径**：测试描述为「本地目录放入真实 5B config（+ 可选 model_index/VAE config）、1.3B transformer index 与 1.3B 2-shard headers」，然后断言「index check 的 `weight_map`/shard/`total_size` 不匹配优先」。但按 §4.4 固定顺序：
     - 若 profile 取 5B，第 3 步（inventory/size）要求 5B 的 5 个 pinned shard 路径都存在且大小等于 pinned size；目录中是 1.3B 的 2 个 shard/header，会被「未 pin 的 transformer 路径」或「缺失 pinned 文件」拒绝，根本到不了第 4 步 index check；
     - 若 profile 取 1.3B，第 2 步 config fingerprint 会先因 5B config（`num_attention_heads`、`ffn_dim`、`in_channels` 等）失败，也到不了 index check。
     只有如 §4.3 line 330 所说，构造「完整 5B 目录布局（5 个 pinned 路径且 size 等于 5B pin）+ 1.3B index」才能让第 4 步 index check 先失败；但 §4.7 测试描述写的是「1.3B 2-shard headers」，与完整 5B 布局不相容，也没有说明如何构造 5B pinned-size 占位文件（如 sparse file）以及 header 从何处来。
  2. **直接 API 路径**：测试断言错误消息必须来自 config 推导 schema 的 `patch_embedding.weight` shape mismatch（expected `[3072,48,1,2,2]` vs actual `[1536,16,1,2,2]`），但 §4.4 第 4 步只规定「错误列出首个 mismatch 字段」，未定义比较顺序（config-derived schema 构造顺序、shard 顺序还是 header 内 key 顺序）。1.3B 与 5B 共享全部 825 个 key 名，shape/dtype 不匹配的 key 多达数百个；若按常见 safetensors header 的 key 顺序或按 `weight_headers` 遍历顺序比较，首个 mismatch 很可能是 `blocks.0.attn1.norm_k.weight`、`blocks.0.attn1.to_q.weight` 等 `blocks.*` 字段，而不是 `patch_embedding.weight`。此外测试描述未显式写明调用时 `profile` 必须为 5B（若传 1.3B profile，`verify_config_binding` 会先报 config fingerprint mismatch，而不是 shape mismatch）。
- **为什么必须修改**：反例测试是 row 01 验收点「5B config + 1.3B weights 在加载前被拒绝」的直接证据，必须自洽、可执行，并能证明错误发生在 payload hash 与 tensor load 之前。按当前文字，测试要么在更早阶段失败而与断言不符，要么迫使实现按测试硬编码错误优先级，掩盖真实的「固定顺序、首个 mismatch」语义。
- **建议修复方向**：
  - 为端到端测试明确写出 root 目录完整构造与所用 profile，并让断言与 §4.4 顺序一致：例如构造 5B pinned 路径、pinned size 的占位文件（不读取 payload）加 1.3B index 以命中 index check；或对 index 错误直接用 `verify_index_and_headers` 单测，端到端只断言「在 payload hash 与 tensor load 前失败」并记录实际失败阶段（config fingerprint / inventory / index）。
  - 为 direct API 测试明确 `profile = wan2.2-ti2v-5b`、`index=None/model_index=None/vae_config=None`，并二选一：定义确定性的 mismatch 遍历顺序（例如按 `expected_transformer_schema` 的构造顺序/排序后的 schema key 顺序，断言首个 mismatch 为 `patch_embedding.weight`），或改为断言「发生 shape mismatch 且 error 包含 expected/actual 对 `patch_embedding.weight` 的期望值」并另用单元测试验证 schema 比较本身，不把整条 825-key 比较的首错字段绑死在某一个 key 上。
  - 两种路径均保留 loader spy / 未读取 payload 的断言。

## 2. 非阻断建议

1. **RoPE 上限与 token 公式的精度**（§4.6 公式，约 line 452–459）：`axes: latent_frames, latent_h, latent_w <= transformer.rope_max_seq_len (1024)` 的维度口径不对。Wan 的 3D RoPE 表通常按 patch 后的网格坐标索引（`ppf = latent_frames // p_t`、`pph = latent_h // p_h`、`ppw = latent_w // p_w`），对当前 `patch_size=(1,2,2)` 而言空间维度检查严格了 2 倍；同时 `tokens = latent_frames * (latent_h // p_h) * (latent_w // p_w)` 漏了 `latent_frames // p_t`（当前 `p_t=1` 无影响）。现有三个 fixtures 均远小于上限、结果正确，但建议把公式改成通用形式并补一个边界测试。
2. **`--remote-metadata` 的 tokenizer 文件集与「< 1 MB」预算口径**（§4.3 模式×文件类矩阵、§6.2 网络预算）：按方案自身列出的数字核算，两 repo 各 4 个 tokenizer 文件合计约 21,454,609 B（§9.2 也注明 `spiece.model`/`tokenizer.json` 为 LFS），而两模型非 tokenizer 小 metadata 逐项相加约 234,858 B，与 §6.2 的「小 metadata 合计约 373 KB」对不上。请明确 `--remote-metadata` 只下载非 LFS 的 2 个 tokenizer 小文件、LFS tokenizer 仅用 Hub 发布的 size/LFS SHA 核对而不下载，并重新拆分/校准 373 KB 与 < 1 MB 预算；否则该命令在按字面下载 tokenizer 文件时会突破预算。
3. **Remote 模式的 LFS CDN 重定向白名单**（§4.3 `--remote-metadata` 与 §5.1 `test_cli_streaming_and_remote_modes`）：官方 Hub 的 `/resolve/` 对 LFS 文件通常会 302 到 CDN host（如 `cdn-lfs.*` / `cas-bridge.*`），而方案写「默认仅允许与 pinned repo 相同的 host，重定向需显式白名单」，却没有给出 CLI flag/env/config 来配置白名单。请明确白名单的提供方式与默认安全 CDN host 集合（或改用 `huggingface_hub` 的受控下载接口并校验最终 host），并测试「允许的白名单重定向」与「非白名单重定向拒绝」两条路径，否则官方 Hub 上的 remote-metadata 验证命令可能无法运行。
4. **aux shard `dtypes` 校验应要求精确相等**（§4.1 line 183、§4.4 第 4 步 line 395）：第 4 步写实际 dtypes「属于 `dtypes` pin」，若 pin 是集合则可能接受仅含子集的 shard。建议改为「实际 dtypes 集合 == pin（按排序去重后精确比较）」，或明确定义多 dtype 允许集合的语义并加反例测试。
5. **`read_safetensors_header` 在 remote 场景的 `file_size` 来源**（§4.3 line 306）：签名只有 `blob_or_path` 与 `label`，而 `HeaderInfo` 要求 `file_size`；remote range 读取只有 pinned size，没有本地 `stat`。建议让签名显式接收 `expected_file_size`（或返回不含 file_size 的结构再由 `validate_safetensors_header` 传入 pinned size），并要求 `Content-Range` 总长度等于 pinned size。
6. **`validate_fixture_geometry` 的 skipped 上报机制**（§4.3 line 363、367）：函数返回 `None` 且没有 `report` 参数，但文字说缺 `vae_config` 时把 config 推导项「记录为 skipped（report 可见）」。建议让该函数返回 `list[CheckResult]` 或由 `verify_snapshot` 显式包装并记录 skipped，避免接口与报告语义脱节。
7. **config→schema 推导公式与条件要写成显式规则**（§4.2 表、§4.3 `expected_transformer_schema`）：表格给出了观测到的 shapes，但对任意传入 config 的推导规则还不够显式（例如 `time_proj` 输出维度 `6*inner_dim`、`proj_out` 输入/输出 `out_channels * prod(patch_size)`、bias 规则、`norm2` 仅在 `cross_attn_norm=true` 时存在、`image_dim`/`added_kv_proj_dim` 非 null 时拒绝）。建议列出公式与条件并配「篡改 config 字段后 schema 相应变化/拒绝」的单测，防止实现退化为查 manifest 或硬编码 1.3B/5B 数值。
8. **直接 API 与 snapshot 的 config 覆盖范围不一致**（§4.3 API、§4.4 第 2 步）：§4.4 第 2 步在 snapshot 模式校验 scheduler 与 text_encoder config，但 `verify_config_binding`/`verify_config_and_weights`/`preload_guard` 均无 `scheduler_config`/`text_encoder_config` 参数。建议明确「直接 API 只覆盖 transformer/model_index/VAE，scheduler/text_encoder 语义仅由 `verify_snapshot`/CLI 读取本地或远程文件校验」，或增加可选参数；否则下游显式调用路径会漏掉这两类 config 语义。
9. **`--include-auxiliary-weights` 的预算行口径**（§6.2 表最后一行）：「再 +37.5 GB（总计 63.13 GB 本地）」写在「下载量」列，但 `--root --scope full-repo` 本来就要求本地已有 20/21 个文件（约 63.13 GB），aux payload hash 增加的是读取/哈希 I/O 与耗时，不是下载量或额外磁盘。建议把「下载量 / 本地磁盘 / 读取哈希量」拆开表述。
10. **digest CLI 单测的 synthetic snapshot 与 pinned manifest 隔离**（§5.1 `test_cli_offline_modes`）：方案要求用 synthetic snapshot 测试 `--print-bf16-digest`/`--verify-bf16-digest`，但 `load_checkpoint_profile` 只从包内 manifest 读取 real pins（含真实 `bf16_tensor_digest`）。请明确测试如何注入临时 manifest/profile（避免改包内 pinned JSON），并补充「缺完整源 shards 时 `--verify-bf16-digest` 报错」「digest 不匹配非零退出」等用例。
11. **一页图 SVG 的版式渲染检查**：SVG 与设计文档的数值/字段目前一致，但按 15px/12px 字号估算，第一列长句、第二列任务条目以及 fixtures 表最右列 `wan5-recipe` 的 sampler 文本接近或可能超出卡片右边界。建议用 SVG 渲染器（如 `rsvg-convert`/浏览器）实际渲染检查无文字溢出/裁切，并保持 SVG 与 `wan-checkpoint-identity-onepager.md`、设计文档同步。

## 3. 结论

不通过

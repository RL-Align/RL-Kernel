# QW4-39 Qwen4 WS2 Runtime Provenance and Readback

Status: Design for local CUDA-track implementation, target branch `test-qwen4-35b-a3b`.

- Issue: [RFC #923](https://github.com/RL-Align/RL-Kernel/issues/923), row
  `QW4-39 qwen4_ws2_runtime_provenance`
- Extension source: [RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415), WS2 row
  `ws2_runtime_provenance` (extends `#338/#352/#360`)
- Scope: CUDA track (ROCm half open). Platform-neutral schema for `cuda`/`rocm`; no ROCm
  hardware validation claimed.
- Related rows: QW4-02 trace, QW4-01 fingerprint, QW4-05 precision profiles, QW4-10/11 PLE,
  QW4-12/13 HC, QW4-14–19 GDN, QW4-20/21/22–25 QSA, QW4-26–28 MoE, QW4-32/33/34/35/36/48
  WS2/integration, QW4-37/38/53.

## 1. Goals and non-goals

Goals: one-side/one-rank runtime readback record with version `QWEN4_RUNTIME_PROVENANCE_SCHEMA`,
canonical SHA-256 fingerprint, fail-closed `from_dict`/strict `from_json`; device/process-group
topology for required axes `fsdp, ep, sp, ple, tp, cp, dp` incl. ordered global membership;
structural GDN/QSA/PLE cache readback with WS2 head ownership; per-role/sub-stage/phase operator
readback (requested/actual backend, platform, kernel, schedule, accumulator, quant recipe, split
policy, fallback, production/reference, layer scope, auxiliary evidence); fail-closed strict
verdict with stable issue codes.

Non-goals: per-layer trace/content hashes (QW4-02); new kernels/operators/adapters/cache
allocation/weight loading or hashing; named precision-profile policy (QW4-05; strict verdict is
an evidence gate paired with `PrecisionPair.check_gate`); MTP/vision; **collective provenance,
invocation tracker, and hook contracts** (deferred to a follow-up proposal and owner scope
confirmation; see §2.9); backward operator provenance (owned by QW4-02/18/31); cross-rank
aggregation or binding; replacing cross-config `RuntimeProvenance` (separate
comparison-attempt schema; a QW4-39 fingerprint may be referenced as evidence).

**v1 quantized-cache scope**: strict-profile BF16+NVFP4 QSA KV (E4M3FN per-16, QW4-21),
diagnostic BF16 QSA KV (`BF16_KV_FP4_OFF`, passes this evidence gate but is rejected by
QW4-05 `PrecisionPair.check_gate(release=True)`), and BF16 indexer/PLE are supported.
`training_fp4_roundtrip` dequantized K/V must be `bfloat16` for strict; FP16/FP32 emit
`PROFILE_UNSUPPORTED_V1`. FP8 indexer (paged or training `fp8_recorded`) and FP8 PLE are
**recorded** in v1 (with observed scale/rounding/layout fields); strict emits
`PROFILE_UNSUPPORTED_V1` for them (malformed/placeholder recipe IDs emit
`OPERATOR_QUANT_RECIPE_UNKNOWN` first). SM100 FlashInfer swizzled NVFP4 fails closed
(unknown layout/axis enum construction `ValueError`, or known layout with wrong two-plane
shape/dtype strict `OPERATOR_QUANT_RECIPE_MISMATCH`) until QW4-25 adds explicit layout
values. Recorded low-bit expert recipe IDs on
`moe.experts`/`moe.shared_expert` are carried as observed evidence and strict emits
`PROFILE_UNSUPPORTED_V1` (the schema has no expert weight-format field); FP8 checkpoints have
no v1 checkpoint-format field and are rejected by QW4-05 `PrecisionPair.check_gate` as before.
Release gates pair this verdict with QW4-05 `check_gate`; QW4-39 does not claim to encode
expert weight formats or checkpoint formats. **PR acceptance scope:** this row lands the
schema, readback helpers, fail-closed validator, and CPU fixtures. On this branch the
qualified identity catalog contains only `ple.hash` ATen identities and no real Qwen4 record
can pass strict until the named operator rows populate `QWEN4_QUALIFIED_OPERATOR_IDS`;
strict-positive tests are explicitly synthetic (fixture catalog monkeypatched +
metadata-only tensors allowed only in tests), and no production strict pass is claimed.
This limitation is called out in the PR description and owner confirmation list.

## 2. Fields

All fields are observed actual values; requested values only in named fields. Constructors
validate types/shape/consistency; `from_dict` enforces exact keys, derived summaries and
fingerprint.

### 2.1 Model identity

`checkpoint_source`, `checkpoint_revision`, `config_sha256`, `tokenizer_sha256`,
`weight_sha256`, `weight_hash_evidence` (non-empty source description token matching
`[A-Za-z0-9][A-Za-z0-9_.:/-]*`, for example `qw4-04-loader-receipt`). Official
source/revision vocabulary is exactly `spec.REVISIONS`: `checkpoint_source` must be a key
`"huggingface"` or `"modelscope"` and `checkpoint_revision == spec.REVISIONS[source]`;
strict requires `config_sha256 == spec.CONFIG_SHA256`, `tokenizer_sha256 ==
spec.TOKENIZER_SHA256`, non-placeholder `weight_sha256` (not all-zero or a single repeated
hex digit), and evidence free of placeholder deny tokens
`unidentified`/`unknown`/`placeholder`/`unbound`/`none`/`auto` and reference-like tokens
(invalid identity/pin/hash/evidence emits `MODEL_IDENTITY_UNPINNED`).
`Qwen4ModelIdentityReadback.from_metadata(source,
revision, config_bytes, tokenizer_bytes, *, weight_sha256, weight_hash_evidence,
trust_remote_code=True)` calls existing `Qwen4Spec.from_metadata` (verifies pinned source/
revision/observed config+tokenizer bytes/architecture) and hashes those observed bytes;
factory pin failures raise `ValueError`. Dataclass construction/`from_dict` enforce only
exact keys/types and 64-lowercase-hex hash syntax, leaving placeholder/reference-token and
official-pin checks to strict so raw negative records remain constructible (see §2.11).
QW4-39 does not hash weights.

### 2.2 Device and topology

`RuntimeTopologyReadback`: `platform` (`cuda`/`rocm`), `architecture`, `device` (device
name string), `device_index`, `torch_version`, `world_size`, `rank`,
`distributed_initialized`, `groups`, `sp_layout`. Architecture normalization: CUDA default probe uses device capability
`(major, minor)` -> canonical `sm{major}{minor}` (for example `sm90`, `sm103`; regex
`^sm[0-9]+$` for CUDA); ROCm default probe reads `gcnArchName`, strips any `:...` suffix
(for example `gfx942:sramecc` -> `gfx942`; regex `^gfx[0-9a-z]+$` for ROCm). Injected
probes must return already-normalized architecture strings. Architecture syntax is
constructor/`from_dict`/`read_qwen4_topology` `ValueError`-only (no strict issue code; see
§2.11); platform enum is `cuda`/`rocm`.

`sp_layout`: required when `groups["sp"].size > 1`; must be `None` when SP axis size == 1
(including sentinel/uninitialized; no SP=1 layout is stored). Fields: `sp_rank`, `sp_size`,
`total_tokens` (>0), `shard_lengths` (non-negative tuple length `sp_size` summing to
`total_tokens`; zero-length shards allowed), `local_token_start`,
`local_token_end` (cumulative contiguous range of `sp_rank`:
`local_token_start == sum(shard_lengths[:sp_rank])` and `local_token_end == local_token_start
+ shard_lengths[sp_rank]`), and `cross_rank_sha256`. v1 defines the verified digest payload
explicitly (QW4-33 coordination gate to emit the same payload or use the adapter): canonical
JSON object with exact keys `{sp_rank, sp_size, total_tokens, shard_lengths,
local_token_start, local_token_end, sp_members}` where `sp_members` is the ordered topology
sp-axis membership; encoding is shared canonical JSON (§3). `SpLayoutReadback` itself has
exact seven fields `{sp_rank,sp_size,total_tokens,shard_lengths,local_token_start,
local_token_end,cross_rank_sha256}`. `SpLayoutReadback.from_dict(mapping)` parses exactly
those seven serialized keys/types (`sp_members` is NOT a stored field; field semantics are
validator-owned for raw records). `SpLayoutReadback.from_mapping(mapping, *, sp_members)`
is the producer factory: `mapping` must have exactly the six non-digest keys (any extra key
including `cross_rank_sha256`/`sp_members` raises `ValueError`), `sp_members` must be a
nonnegative unique ints with length == `sp_size` > 1 and valid structural
totals/cumulative start/end (else `ValueError`); world-range/global-rank membership is
validated only in strict against topology `groups["sp"].members`, and it assembles the
seven-key digest payload `{six fields,
sp_members}` and computes `cross_rank_sha256`. It has no digest input and does not inspect a
topology; ordered-membership
verification happens in strict: `cross_rank_sha256 == canonical_sp_layout_sha256(topology)`
where `canonical_sp_layout_sha256(topology: RuntimeTopologyReadback) -> str` builds that
seven-key payload from topology.sp_layout's six non-digest fields and
`list(topology.groups["sp"].members)`. Strict checks topology `groups["sp"]` membership
validity/length under `TOPOLOGY_MEMBERSHIP`, and checks `sp_rank/sp_size` equal topology sp
axis, `total_tokens > 0`, length sum/cumulative range consistency, non-placeholder digest,
and recomputed digest equality under `TOPOLOGY_SP_LAYOUT` (any tampered layout/membership
digest mismatch emits `TOPOLOGY_SP_LAYOUT`). `sp_layout` must be non-None iff
`groups["sp"].size > 1`: non-None at SP size 1 (including explicit size-1 groups) and None
at SP>1 both emit `TOPOLOGY_SP_LAYOUT`. A
proposed QW4-33 producer adapter (gated until QW4-33 lands; `UlyssesSPTopology` and its
`local_tokens`/`token_range`/`to_dict`/`cross_rank_dict` names are provisional coordination
vocabulary, not an API present on base) must convert that vocabulary into these six fields
and pass topology `sp_members`; exact QW4-33 key mapping is confirmed at that merge gate and
tests use the canonical mapping fixture. This records and verifies the observed token-shard
layout (including unequal/zero shards) and rejects missing/inconsistent/tampered layouts
under SP>1 with `TOPOLOGY_SP_LAYOUT`.

Required axes: `fsdp, ep, sp, ple, tp, cp, dp`; every axis passed explicitly
(`read_qwen4_topology` missing/unknown key error). Probe protocol (`RuntimeTopologyProbe`)
pins attributes/methods: `platform`, `architecture`, `device_type`, `device_name`,
`device_index`, `torch_version`, `hip_version`, `cuda_available`, `device_count`,
`distributed_available`, `distributed_initialized`, `world_size`, `rank`,
`current_device()`, `get_rank(group)`, `get_world_size(group)`, `get_backend(group)`,
`get_process_group_ranks(group)`. Default probe wraps `torch.version.hip`/`torch.cuda`/
`torch.distributed` (`device_type` is device.type, `device_name` is device name); injected
CPU probes provide all fields so no torch monkeypatching is required. Checks:
`(probe.hip_version is not None) == (platform == "rocm")`; `probe.cuda_available` true;
`probe.device_type=="cuda"`; `RuntimeTopologyReadback.device` stores `probe.device_name`;
if `device_index is None` resolve `probe.current_device()`; reject explicit index outside
`[0, probe.device_count)`; `distributed_initialized`/world/rank/group methods match the live
probe. `device_index` is recorded; strict tensor device checks expect
canonical `cuda:<device_index>`.

Default probe failure is never silently converted into a single-rank sentinel: if
`torch.distributed.is_initialized()` raises, `_DefaultTopologyProbe` propagates a
`ValueError` instead of setting `distributed_initialized=False`/`world_size=1, rank=0`.
Strict cross-checks actual execution topology evidence in operator `auxiliary_evidence`:
aux keys whose dotted tail is `<axis>_world_size` or `<axis>_rank` for axes
`fsdp/ep/sp/ple/tp/cp/dp` must equal the corresponding topology axis size/rank; common
aliases (`tensor_parallel_size`/`context_parallel_size` etc.) and bare `world_size`/`rank`
under row-ownership (`token_row_ownership`/`cp_row_ownership` -> CP axis) or
`topology`/`execution`/source-top-level/`operator_readback.provenance` top-level
(-> global topology world/rank) are also checked; packed `execution.sequences[*].operator`
topology fields (and sequence-level/nested sequence fields) are checked against
outer/mutually-consistent values and lifted into aux
(`<prefix>.execution.sequences_operator.<axis>_<kind>` plus nested sequence paths) for
strict topology comparison; aux tails are matched case-insensitively;
malformed integer evidence fails closed, and `dispatch.pcp_cp_world_size`/`dispatch.pcp_cp_rank`
must equal topology `groups["cp"]` (`TOPOLOGY_MEMBERSHIP`). Requested/configured topology fields
(path segments such as `request`, `requested`, `config`, `contract`, `sharding`, `spec`,
`plan`, or explicit `requested_*` key names) are explicitly not compared to actual topology,
so configuration values are distinguished from recorded live execution evidence. List
traversal keeps the semantic path segments (for example `topology`/`config`) for
requested-vs-actual and global-vs-axis recognition while emitting a separate numeric index
segment in aux keys (`<prefix>.topology.0.world_size`), so `topology=[{"world_size":4}]`
is lifted and checked by strict while `execution.config=[{"tp_world_size":4}]` remains
requested configuration like its mapping form. Adapters
semantically walk nested provenance mappings and lists (including packed sequence containers)
before flattening hashes depth>=3 mappings, lift detected topology fields into aux keys so
strict still compares them against topology axes (malformed integers and conflicting
outer/nested/sequence values raise `ValueError`), stripping surrounding whitespace from each
lifted aux key segment (case preserved) so legal keys such as `" TP_World_Size "` normalize
identically to `tp_world_size` in strict instead of producing invalid aux keys, and skip opaque
`semantic_instance`/`deterministic_projection` and requested/config subtrees.

Axis `{size, rank, transport, members}` has two distinct forms:
- **Unsharded sentinel** (`None` input): exactly `{size:1, rank:0, transport:"none",
  members:[]}`. Identified by `transport=="none"` and empty `members`; any sentinel with
  other size/rank/members/transport is semantically invalid and emits
  `TOPOLOGY_TRANSPORT` (transport/form) or `TOPOLOGY_MEMBERSHIP` (size/rank/members) in
  strict. No explicit-group form may use `transport=="none"` or empty members.
- **Explicit group** (`ProcessGroup` input): at read time requires initialized
  `torch.distributed`, `get_rank(group) >= 0`, positive `get_world_size(group)`, non-empty
  actual backend, and `members = list(get_process_group_ranks(group))` **in group-rank
  order (not sorted)**. Strict validation over serialized axes: `len(members)==size`,
  unique ranks in `[0, world_size)`, `members[rank]==global_rank`, and transport is not
  `"none"` (membership failures emit `TOPOLOGY_MEMBERSHIP`; transport failures emit
  `TOPOLOGY_TRANSPORT`). Explicit size-1 groups have `members=[global_rank]` and real
  backend (e.g., `gloo`/`nccl`).
- Not initialized -> all seven axes serialize as the unsharded sentinel
  `{size:1, rank:0, transport:"none", members:[]}` (never null/omitted), `world_size=1`,
  `rank=0`; `groups` always has all seven axis keys; `groups["sp"].size` is therefore always
  defined. If initialized with `world_size>1`, at least one axis must be an explicit group;
  axis sizes <= world_size, ranks valid (strict `TOPOLOGY_MEMBERSHIP`).
- SP+CP hard gate: v1 strict does not support simultaneous SP and CP sequence parallelism;
  if `groups["sp"].size > 1` and `groups["cp"].size > 1`, strict emits
  `PROFILE_UNSUPPORTED_V1` at path `topology.groups` (topology remains constructible/
  recordable; strict fails closed).
- Strict transport normalization: lowercase, strip device suffix/index (`nccl:0` -> `nccl`);
  for explicit groups with `size > 1`, CUDA accepts `nccl`; ROCm accepts `nccl`/`rccl`;
  other transports (Gloo) rejected (`TOPOLOGY_TRANSPORT`). For explicit `size == 1`, any
  non-empty actual backend (including `gloo`/`nccl`/`rccl`) is allowed; sentinel is the
  only form with `"none"`. `TopologyAxisReadback` construction only enforces exact
  keys/types; the validator owns all forms/transport/membership checks (see §2.11).

### 2.3 Head ownership (`HeadShardingReadback`)

Fields: `full_heads`, `local_heads`, `local_head_ids` (tuple local order), `axis`
(`none`/`tp`/`sp`/`tp_sp`), `replication_factor` (`R`), `shard_order` (v1: `contiguous` only;
cyclic/interleaved rejected as schema extension at construction/`from_dict`). Strict requires official full_head
geometry per role: GDN `key_heads.full_heads==16`, `value_heads.full_heads==32`; QSA
`query_heads==16`, `kv_heads==2`, `indexer_query_heads==4`, `indexer_kv_heads==1` (mismatch
emits `HEAD_SHARDING_MISMATCH`); relative sharding math alone is insufficient. Constructor/
`from_dict` enforces only exact keys/types/enums plus `tuple` id shape; all cardinality,
official geometry, active-axis, replication/local-id math, and alignment checks are
validator-owned (`HEAD_SHARDING_MISMATCH`/`TOPOLOGY_MEMBERSHIP`/`PROFILE_UNSUPPORTED_V1`;
see §2.11).

Strict: active head axes `A = {a in {tp,sp}: topology.groups[a].size > 1}`; QW4-33 defines
`sp` as Ulysses head/sequence sharding, while sequence-only parallelism is `cp`. `axis` must
list exactly `A` (none, tp, sp, or tp_sp): both tp and sp active always requires
`axis="tp_sp"` and orthogonal groups; there is no TP+SP `axis="tp"` or overlap exception.
`G` = product of listed axis sizes (1 for none); combined linear rank for `tp_sp` =
`tp_rank + tp_size*sp_rank`. For `axis="tp_sp"` strict requires both tp and sp sizes > 1,
`world_size % (tp_size*sp_size) == 0`, and local group memberships orthogonal at the current
rank: `set(tp.members) & set(sp.members) == {topology.rank}` (identical or otherwise
overlapping TP/SP groups are rejected with `TOPOLOGY_MEMBERSHIP`, since the combined linear
rank/head partition would be ambiguous). Full cross-rank product verification is a QW4-33/34
merge gate; a one-rank record cannot observe other ranks' group memberships. TP with
sequence-only context parallelism (`tp` head axis, `cp` > 1, `sp` size 1) uses `axis="tp"`
with CP handled by `cp.ag_rs` and CP owner ranges.
Partial replication supported: any divisor `R | G`, `S=G//R`, `full_heads % S == 0`,
`local_heads == full_heads // S == full_heads * R // G` (vLLM TP4 KV2: `R=2, local_heads=1`).
`shard_index = linear_rank // R` (contiguous replica groups); expected
`local_head_ids == range(shard_index*local_heads, (shard_index+1)*local_heads)`; record must
match (wrong order/IDs/axis rejected). Cross-head alignment is required:
- QSA: in all alignment predicates `q`/`v`/`k` denote **global head IDs** taken from the
  respective `local_head_ids` tuple (not local positional indices), so rank>0 shards are
  checked correctly. For every local query head `q`, its global GQA KV group
  `q // (16 // 2) = q // 8` must be present in `kv_heads.local_head_ids`; extra replicated KV
  heads are allowed only when `kv_heads.replication_factor == G` (full KV replication). This
  rejects unaligned cyclic partial KV replication (rank 1 owning q4-7/group0 with KV head1)
  and misaligned shard orders; the cyclic TP4/KV2 case is a negative test; rank>0 TP4/KV2
  partial-shard alignment is positive-tested.
- GDN: formal local key/value coverage predicate uses global head IDs from
  `local_head_ids`: `local_value_heads == (HV/H) * local_key_heads == 2 *
  local_key_heads`, every local value head `v` has its global key group
  `v // (32 // 16) = v // 2` in `key_heads.local_head_ids`, and every local key head `k`
  has both paired value heads `2k` and `2k+1` in `value_heads.local_head_ids` (no unused key
  heads). Reject partial/inconsistent local groups; rank>0 TP alignment is positive-tested.
- SP indexer gate: until QW4-22/23/33 qualify SP for the QSA indexer, strict rejects SP head
  sharding for `indexer_query_heads`/`indexer_kv_heads` when `topology.groups["sp"].size > 1`
  (they must be fully replicated, `R == G`, with `PROFILE_UNSUPPORTED_V1` if sharded).

### 2.4 GDN cache

30 `linear_attention` layers. Per layer: `layer_id`, `layer_type="gdn"`, `key_heads` (full 16),
`value_heads` (full 32) as `HeadShardingReadback`, `slots` (`== conv_state.shape[0] ==
recurrent_state.shape[0] > 0`), `active_slots` (sorted unique in `[0, slots)` or None; strict
observed), `conv_state`, `recurrent_state` (`TensorObservation`), `conv_layout` (`dim_first`
`[slots,width,3]` / `state_len_first` `[slots,3,width]`), `conv_channel_order` (enum of six
group permutations `{q_k_v, q_v_k, k_q_v, k_v_q, v_q_k, v_k_q}`; unknown/grouped/interleaved
orders fail construction/from_dict). Readback records any of the six permutations; v1 strict
supports only `q_k_v` and emits `PROFILE_UNSUPPORTED_V1` for other permutations (explicit
owner-confirmed QW4-14/33 limitation until local channel mapping against QW4-33
proposed QW4-33 `GDNHeadSlicing.local_channel_ranges` (provisional name to be confirmed at
the QW4-33 merge gate) is implemented; not a silent schema extension),
`recurrent_layout` (`v_major`/`k_major`, explicit attestation).

Geometry derived from `spec.OFFICIAL_FINGERPRINT` (`H=16,HV=32,K=V=128,W=4,history=3`) and
validated via `GDNContract` full/local; local width `2*key_heads.local*K +
value_heads.local*V`; recurrent shape `[slots, value_heads.local, 128, 128]` in `v_major`
(`HV,V,K`) or `k_major` (`HV,K,V`; identical dims for Qwen4) and conv width per layout;
dtypes float32/bfloat16. Conv layout naming maps to the reference: QW4-39 `dim_first`
`[slots,width,3]` == reference `dim_first=True` (`[slots, dim, state_len]`), and
`state_len_first` `[slots,3,width]` == reference `dim_first=False`/"SD" layout
`[slots, state_len, dim]`. `K==V` makes recurrent layout adapter-attested; tiled layouts
must expose logical view or fail closed.

`GDNCacheReadback` exact keys: `layers` (list sorted ascending `layer_id`; each entry exact
per-layer fields above), `state_dtype`, `conv_dtype`, `complete`, `missing_layer_ids`.
Non-empty layers use unique official GDN IDs and uniform summaries; empty layers set
`state_dtype=None`, `conv_dtype=None`. Formally: `complete = set(present_ids) ==
set(official_30_gdn_ids)` and `missing_layer_ids = sorted(set(official_30_gdn_ids) -
set(present_ids))` (empty -> complete False, missing all 30; partial -> complete False,
missing remaining; full -> complete True, missing []).

### 2.5 QSA cache

10 `full_attention` layers. Per layer: `layer_id`, `layer_type="qsa"`, `query_heads` (full16),
`kv_heads` (full2), `indexer_query_heads` (full4), `indexer_kv_heads` (full1) as
`HeadShardingReadback`; `kv_cache_dtype` (`nvfp4`/`bfloat16`); `kv_cache_layout`
(`vllm_nvfp4_paged_row`, `paged_bf16_kv`, `training_fp4_roundtrip`, `training_bf16`);
`kv_axis_order`; `indexer_cache_dtype` (`bfloat16`/`fp8`); `indexer_cache_layout`;
`indexer_quant_rounding_id`, `indexer_scale_dtype`, `indexer_scale_group_size` (None for BF16;
required non-empty/positive for FP8 recorded; strict emits `PROFILE_UNSUPPORTED_V1`);
`quant_scale_rounding_id`, `scale_dtype`, `scale_group_size`; `page_size`, `num_pages`,
`used_pages`; `kv_tensors`; `kv_packed`; `kv_scales`; `indexer_cache`.

nvfp4 scale rules: `scale_dtype` canonical `"e4m3fn"`; `scale_group_size == 16`;
`quant_scale_rounding_id` must match QW4-05 `e4m3-per16/<id>` syntax via local validator
(non-empty `<id>`, no placeholder/reference tokens) and strict requires QSA cache and
`qsa.attention.*`/`qsa.kv_quant` entries to carry the **same exact** syntax-valid ID;
actual scale tensors dtype `float8_e4m3fn` or `uint8` (QW4-21; `float8_e4m3fnuz` rejected).
BF16 requires recipe/scale fields None. Exact `TensorObservation` dtype names
(`float8_e4m3fn`) stay separate from `scale_dtype` vocabulary (`e4m3fn`). No hardcoded
new recipe ID is required: QW4-05's fixture `e4m3-per16/rounding-v1` (and any QW4-05
syntax-valid ID consistent across cache/operators) is strict-valid; `QWEN4_KV_FP4_RECIPE_ID
= "e4m3-per16/qwen4-qsa-nvfp4-v1"` is only a proposed coordination constant, not enforced
until QW4-05/QW4-21 owners explicitly confirm it (merge gate only).

FP8 indexer recorded vocabulary: `indexer_quant_rounding_id` matching
`^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*$` (namespaced form such as
`e4m3-per16/<id>` allowed; placeholder/reference tokens rejected; exact owner IDs confirmed
with QW4-22/25/35 merge gate), `indexer_scale_dtype` canonical in
`{"e4m3fn", "float32"}`, `indexer_scale_group_size` positive int; all required for FP8 and
all None for BF16 (constructor/`from_dict` enforces presence/type only, accepting any
non-empty string recipe ID so malformed/placeholder IDs remain parseable for strict). Strict
validates the FP8 recipe ID syntax/deny tokens; malformed/placeholder/reference emits
`OPERATOR_QUANT_RECIPE_UNKNOWN` at the cache field (precedence before profile), while a
syntax-valid FP8 ID emits `PROFILE_UNSUPPORTED_V1` regardless of exact value.

Cross-field schema combinations (constructor/`from_dict` `ValueError`; no strict issue code):
`kv_cache_layout`↔`kv_cache_dtype` pairing (`vllm_nvfp4_paged_row`/`training_fp4_roundtrip`
require `nvfp4`; `paged_bf16_kv`/`training_bf16` require `bfloat16`); `kv_cache_layout`↔
`kv_axis_order` (`vllm_nvfp4_paged_row` requires `pages_page_kvheads_row`; `paged_bf16_kv`
requires one of the three paged axis orders; training layouts require one of the two
training axis orders); `kv_packed`/`kv_scales` present only for `training_fp4_roundtrip`
(must be None otherwise); `indexer_cache_dtype`↔`indexer_cache_layout`
(`bfloat16` requires `paged_compressed_block_bfloat16`/`training_recorded`/`none`; `fp8`
requires `fp8_recorded`); `paged_compressed_block_bfloat16` requires a paged KV layout,
`training_recorded`/`none` require a training KV layout; BF16 QSA requires
`quant_scale_rounding_id`/`scale_dtype`/`scale_group_size` None, while NVFP4 requires
`scale_dtype=="e4m3fn"`, `scale_group_size==16`, and a present recipe string (its
syntax/deny-token check is strict-owned `OPERATOR_QUANT_RECIPE_UNKNOWN`); BF16/NVFP4 layout
required page fields: paged layouts require positive `page_size`/`num_pages` with
`page_size % compress_ratio == 0`, `used_pages` None or in `[0,num_pages]`; non-paged
layouts require `page_size=num_pages=used_pages=None` (strict separately requires
`used_pages` observed for paged layouts). BF16 KV tensor shapes and BF16/FP8 indexer tensor
shapes/ranks/dtypes plus paged indexer shape[0]==num_pages are constructor/`from_dict`
checks; FP4 KV tensor shapes,
packed/scales pair/leading shapes, and paged NVFP4 two-plane shape/dtype are strict
`OPERATOR_QUANT_RECIPE_MISMATCH` as detailed below.

Layouts (`kv_tensors` two matching `(k,v)` observations; packed/scales two or empty):
- `vllm_nvfp4_paged_row` (`nvfp4`): `kv_axis_order="pages_page_kvheads_row"`; two `uint8` rank-4
  `(num_pages,page_size,kv_heads.local,144)`; packed/scales `None`; requires `qsa.kv_quant`
  with `auxiliary_evidence["qsa.kv_quant.kind"]="paged_cache_write"`. Two-plane K/V shape is
  v1 assumption for QW4-25. SM100/SM103 FlashInfer swizzled NVFP4 has no v1 layout/axis
  value: there is no architecture-based trigger; any swizzled descriptor uses an unknown
  layout/axis enum (constructor/`from_dict` `ValueError`) or a known layout with wrong
  two-plane shape/dtype (strict `OPERATOR_QUANT_RECIPE_MISMATCH`) and fails closed until
  QW4-25 adds explicit layout values.
- `paged_bf16_kv` (`bfloat16`): two `bfloat16` rank-4 tensors (K and V) in axis order
  `pages_page_kvheads_head`: `[num_pages,page_size,kv_heads.local,256]`;
  `pages_kvheads_page_head`: `[num_pages,kv_heads.local,page_size,256]`;
  `kvheads_pages_page_head`: `[kv_heads.local,num_pages,page_size,256]`; K/V shape and
  device equal; packed/scales `None`; scale/recipe None; no `qsa.kv_quant`. vLLM actual
  pair-axis/packed-tail KV tensors must be normalized by the caller/adapter into these two
  canonical K/V observations (the adapter records normalized observations; non-contiguous
  views allowed).
- `training_fp4_roundtrip` (`nvfp4`): `kv_axis_order` `tokens_kvheads_head` (`[T,kv_local,256]`)
  or `batch_kvheads_seq_head` (`[B,kv_local,S,256]`); dequantized K/V dtype observed in
  `INPUT_DTYPES` (strict requires `bfloat16`; FP16/FP32 emit `PROFILE_UNSUPPORTED_V1`).
  `kv_packed`/`kv_scales` are optional all-or-none structural FP4 evidence: both `None`, or
  both present as `(k,v)` `uint8` last dim 128 and `(k,v)` `float8_e4m3fn`/`uint8` last dim
  16; exact shape equalities: for `tokens_kvheads_head`, dequantized K/V are `[T,kv_local,
  256]`, packed K/V `[T,kv_local,128]`, scales K/V `[T,kv_local,16]`; for
  `batch_kvheads_seq_head`, dequantized `[B,kv_local,S,256]`, packed `[B,kv_local,S,128]`,
  scales `[B,kv_local,S,16]`; K and V observations in each pair must have identical shape
  and device, and packed/scales leading shapes must exactly equal that layout's dequantized
  leading shape; one present/one None or any leading/shape/pair mismatch emits
  `OPERATOR_QUANT_RECIPE_MISMATCH`. Requires `qsa.kv_quant` with
  `auxiliary_evidence["qsa.kv_quant.kind"]` in `{"fused_roundtrip",
  "quantize_dequantize"}` and matching recipe (mandatory whether or not packed/scales are
  present); missing/invalid kind/evidence emits `OPERATOR_QSA_EVIDENCE`. Issue precedence:
  (1) absent/invalid `qsa.kv_quant` kind/evidence on any kv_fp4 layout ->
  `OPERATOR_QSA_EVIDENCE`; (2) valid kind but recipe syntax invalid -> `OPERATOR_QUANT_RECIPE_UNKNOWN`,
  recipe mismatch -> `OPERATOR_QUANT_RECIPE_MISMATCH`; (3) one-of packed/scales present,
  packed/scales/tensor shape or dtype violation -> `OPERATOR_QUANT_RECIPE_MISMATCH`;
  (4) all evidence valid with FP16/FP32 dequantized tensors -> `PROFILE_UNSUPPORTED_V1`;
  (5) all evidence valid with BF16 tensors -> passes. Missing packed/scales is valid (both
  None) when kind/recipe evidence is valid.
- `training_bf16` (`bfloat16`): allowed `kv_axis_order` values are exactly
  `tokens_kvheads_head` `[T,kv_local,256]` or `batch_kvheads_seq_head`
  `[B,kv_local,S,256]`, both K/V tensors `bfloat16`, matching shape and device equality;
  packed/scales `None`; recipe/scale fields None; no `qsa.kv_quant`.

Indexer: BF16 layouts `paged_compressed_block_bfloat16` (paged; requires `indexer_cache`
tensor dtype bfloat16, rank 3 `(num_pages, blocks_per_page, 128)` or rank 4
`(num_pages, blocks_per_page, indexer_kv_heads.local, 128)`, where
`compress_ratio = qwen4_qsa_block_select_contract(spec.OFFICIAL_FINGERPRINT).compress_ratio`
(derived, not a hardcoded 4) and `blocks_per_page = page_size // compress_ratio`, matching
the QSA paged page fields), `training_recorded` (allowed only with training KV
layouts; `indexer_cache` is None or a rank>=2 bfloat16 tensor with last dim 128), or `none`
(allowed only with training KV layouts; `indexer_cache` must be None). FP8 layout
`fp8_recorded` is allowed with either paged or training QSA KV layouts; requires
`indexer_cache` rank>=2 `float8_e4m3fn`/`uint8` last dim 128, and when the QSA KV layout is
paged requires `shape[0] == num_pages`; readback valid but strict emits
`PROFILE_UNSUPPORTED_V1`. Indexer layout/dtype must match: BF16 indexer uses a BF16 layout,
FP8 indexer uses `fp8_recorded`. Paged QSA layouts require `page_size %
compress_ratio == 0`, positive `page_size`/`num_pages`, `0 <= used_pages <= num_pages`
(constructor/`from_dict` `ValueError`); strict requires `used_pages` observed for paged
layouts (`CACHE_OCCUPANCY_MISSING`). Non-paged
training layouts require `page_size = num_pages = used_pages = None` (constructor). Compressed-block
paging is v1 assumption for QW4-22/25; swizzled layouts fail closed.

`QSACacheReadback` exact keys: `layers` (list sorted ascending `layer_id`), `kv_fp4`,
`kv_cache_dtype`, `kv_cache_layout`, `kv_axis_order`, `quant_scale_rounding_id`,
`scale_dtype`, `scale_group_size`, `indexer_cache_dtype`, `indexer_cache_layout`,
`indexer_quant_rounding_id`, `indexer_scale_dtype`, `indexer_scale_group_size`, `page_size`,
`num_pages`, `used_pages`, `complete`, `missing_layer_ids`. Summary `kv_fp4` is strictly
equal to summary `kv_cache_dtype=="nvfp4"`; per-layer entries expose `kv_cache_dtype` (no
per-layer `kv_fp4` field); non-empty layers use unique official IDs
and uniform summary dtype/layout/recipe/page fields matching every layer; empty layers set
`kv_fp4=False` and all summarised
dtype/layout/recipe/page fields `None`. Formally `complete = set(present_ids) ==
set(official_10_qsa_ids)` and `missing_layer_ids = sorted(set(official_10_qsa_ids) -
set(present_ids))` (empty/partial/full per the GDN rule). Per-layer `kv_tensors` serializes
as a list of exactly two TensorObservation dicts;
`kv_packed`/`kv_scales` are `None` when absent or a list of exactly two observations when
present; `indexer_cache` is `None` when its layout allows absence.

### 2.6 PLE cache

Layer 2 only (`layer_id=2`, `layer_type="ple"`). Per layer exact keys: `layer_id`,
`layer_type`, `placement`
(`ple_parallel`, `pinned_host`, `safetensors_stream`; exclusive active path), `storage_dtype`
(`bfloat16`/`fp8`), `storage_quant_rounding_id`, `storage_scale_dtype`,
`storage_scale_group_size` (always present; all None for BF16; for FP8 required non-empty
id matching `^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*$` including optional
namespaced form, placeholder/reference tokens rejected; scale dtype in `{"e4m3fn", "float32"}`,
positive group size; constructor/`from_dict` enforces presence/type only (any string recipe
ID accepted so malformed/placeholder IDs remain parseable); strict
validates FP8 recipe ID syntax/deny tokens -> malformed/placeholder/reference emits
`OPERATOR_QUANT_RECIPE_UNKNOWN` at the layer field, precedence before profile, while a
syntax-valid FP8 ID emits `PROFILE_UNSUPPORTED_V1`; exact owner IDs confirmed
with QW4-11/35 merge gate), `frozen` (strict true),
`shard_count`, `shard_index` (constructor: positive count, `0 <= index < count`),
`table_metadata_source` (`loaded_tensor`, `safetensors_header`, `loader_state`), `table`,
`conv_state`, `conv_layout`, `slots` (`== conv_state.shape[0] > 0`), `active_slots` (strict
observed).

Rules with explicit strict issue cross-product:
`pinned_host` requires table present with `loaded_tensor`, device `"cpu"`, shard count 1/
index 0; `ple_parallel` requires table present `loaded_tensor`, device topology device,
`128 % count == 0`; `safetensors_stream` requires table None and source `safetensors_header` or
`loader_state`, shard count 1/index 0. Strict cross-checks topology `groups["ple"].size`/`rank`
against layer placement/shard:
- `ple size > 1`: placement must be `ple_parallel` (pinned_host/safetensors_stream emit
  `PLE_PLACEMENT_MISMATCH`), `shard_count == ple_size`, and `shard_index == ple_rank`
  (mismatch emits `PLE_SHARD_MISMATCH`).
- `ple size == 1`: pinned_host/safetensors_stream require count1/index0
  (`PLE_SHARD_MISMATCH` otherwise); `ple_parallel` with size 1 requires count1/index0
  (`PLE_SHARD_MISMATCH` on count/index mismatch).
Contiguous logical shard ownership is adapter-attested QW4-35 assumption.

Geometry derived via QW4-10 `PleHashLayout.from_config(..., ple_layer_index=0)` for layer_id=2
with config scalars `vocab_size=248320, eos_token_id=248044, ngram_vocab_size_base=10_000_000`,
cached by `(layer_id, ple_layer_index)`: 16 head rows = `(ngram_size-1)*heads_per_ngram`; row
dim `2048//16=128` (~20.48B params); logical rows `160_003_086`; rounded-up logical rows
`160_003_584` (512-aligned, `128 × 1_250_028`); 128 shards of `1_250_028`; physical
row-stride `1_250_304` (fully materialized padded rows would be `128 × 1_250_304 =
160_038_912`, so ~41 GB BF16). Table validation: BF16 dtype (or FP8 recorded dtype
`float8_e4m3fn`/`uint8`); 2-D `(rows,128)` rows `local_shards*1_250_028` or `*1_250_304`; 3-D
`(local_shards,stride,128)` stride in `{1_250_028,1_250_304}`; `local_shards = 128//count`
(participating) or 128 (pinned host). Conv validation: `dim_first` `[slots,2048,3]` /
`state_len_first` `[slots,3,2048]`, dtypes bfloat16/float32 (`ple_embed_dim=2048`,
history `ple_conv_kernel_size-1=3`).

`PLECacheReadback` exact keys: `layers` (list of 0 or 1 layer dict, unique ID subset `{2}`),
`placement`, `storage_dtype`, `storage_quant_rounding_id`, `storage_scale_dtype`,
`storage_scale_group_size`, `frozen`, `complete`, `missing_layer_ids`. It reports `complete`
(layer 2 present) and `missing_layer_ids` (`[2]` when empty). When empty, all summary fields
(`placement`, `storage_*`, `frozen`) are `None` and precision `ple_*` fields are `None`; when
non-empty they are copied from the uniform layer and must be consistent (including FP8 scale
fields; precision `ple_quant_rounding_id` derives from `storage_quant_rounding_id`). Absent
`table` is `None`. Strict requires complete (`PLE_CACHE_INCOMPLETE` otherwise).

### 2.7 Derived precision summary

`precision` derives `gdn_state_dtype`, `gdn_conv_dtype`, `qsa_kv_fp4`,
`quant_scale_rounding_id`, `qsa_indexer_dtype`, `qsa_indexer_quant_rounding_id`,
`ple_storage_dtype`, `ple_quant_rounding_id`, `ple_frozen`, `ple_placement`. Derivation
table (deterministic, used by `from_dict` recomputation):
- Non-empty GDN cache: `gdn_state_dtype = gdn_cache.state_dtype`, `gdn_conv_dtype =
  gdn_cache.conv_dtype`; empty GDN cache: both `None`. Partial non-empty cache uses the
  uniform observed summaries; `complete`/`missing_layer_ids` are separate cache fields.
- Non-empty QSA cache: `qsa_kv_fp4 = qsa_cache.kv_fp4`,
  `quant_scale_rounding_id = qsa_cache.quant_scale_rounding_id`, `qsa_indexer_dtype =
  qsa_cache.indexer_cache_dtype`, `qsa_indexer_quant_rounding_id =
  qsa_cache.indexer_quant_rounding_id`; empty QSA cache: `qsa_kv_fp4 = False`, all other
  QSA-derived fields `None`. Partial non-empty cache uses uniform observed summaries.
- Non-empty PLE cache: `ple_storage_dtype = ple_cache.storage_dtype`,
  `ple_quant_rounding_id = ple_cache.storage_quant_rounding_id`,
  `ple_frozen = ple_cache.frozen`, `ple_placement = ple_cache.placement`; empty PLE:
  all `None`.

Fields whose names exist in QW4-05 `AXES` (`gdn_state_dtype`, `qsa_indexer_dtype`,
`ple_storage_dtype`) use that vocabulary only for observed non-`None` values (AXES imported
read-only); `None` means "not observed/empty cache" and is explicitly outside AXES
vocabulary. The remaining fields are contract-derived (`gdn_conv_dtype`, `qsa_kv_fp4`,
recipe IDs) and not claimed to be QW4-05 AXES entries. A local `validate_kv_recipe_id` has
parity tests against QW4-05 `Endpoint` on valid fixture IDs/syntax only (local deny-token
checks deliberately stricter; not full acceptance-set parity; QW4-39 does not modify QW4-05
files); `from_dict`
recomputes the table above and verifies. Not a full `Endpoint`/`PrecisionPair`; consumers
augment with QW4-05/04/37 facts before `PrecisionPair.check_gate`. Mapping to
`spec.TEXT_SEMANTICS` documented (`qsa_kv_fp4` <> `kv_cache_dtype=="fp4"`, `e4m3fn` <>
`kv_scale_dtype=="e4m3"`, group 16). FP8 indexer/PLE readback and low-bit expert recipes
are recorded but strict emits `PROFILE_UNSUPPORTED_V1`; checkpoint format is outside QW4-39
and remains QW4-05 `PrecisionPair.check_gate` scope.

### 2.8 Operators: roles, phases, layer scope, split, fallback

Top-level: `execution_side in {training, rollout, standalone}` (`standalone` is a QW4-39
extension beyond existing ScoreSide/OperatorReadback target values `training`/`rollout`);
`observed_phases` sorted non-empty unique subset
of `{prefill, chunked_prefill, decode}`.

Role catalog / `layer_scope` / allowed phases:

| Scope | Roles | Allowed phases |
| --- | --- | --- |
| `gdn_layers` | `gdn.conv.prefill`, `gdn.gates_norm.prefill`, `gdn.recurrent.prefill` | `{prefill, chunked_prefill}` |
| `gdn_layers` | `gdn.conv.decode`, `gdn.gates_norm.decode`, `gdn.recurrent.decode` | `{decode}` |
| `qsa_layers` | `qsa.indexer.prefill`, `qsa.block_select.prefill`, `qsa.attention.prefill` | `{prefill, chunked_prefill}` |
| `qsa_layers` | `qsa.indexer.decode`, `qsa.block_select.decode`, `qsa.attention.decode` | `{decode}` |
| `qsa_layers` | `qsa.kv_quant`, `qsa.qk_norm`, `qsa.mrope` | all `observed_phases` |
| `ple_layers` | `ple.hash`, `ple.lookup`, `ple.gate_conv` | all `observed_phases` |
| `all_layers` | `hc.combine_norm`, `hc.lowrank_mix`, `moe.router`, `moe.experts`, `moe.shared_expert`, `moe.combine`, `gemm` | all `observed_phases` |
| `embedding` | `embedding` | all `observed_phases` |
| `output` | `hc.reduce`, `final_norm`, `logp`, `lm_head` | all `observed_phases` |

Generic `norm`/`rope` are removed from the catalog: QSA has `qsa.qk_norm`/`qsa.mrope`, GDN has
`gdn.gates_norm`, HC has `hc.combine_norm`, and the output RMSNorm is `final_norm`. Unknown
roles are rejected.

Required: all above except conditional `qsa.kv_quant` (required iff QSA kv_fp4 true, forbidden
when BF16) and conditional `lm_head`, evaluated per observed phase: strict requires each `logp`
entry's `logp.fused_lm_head` auxiliary value to be exactly `"true"` or `"false"` (missing or
other value emits `OPERATOR_PHASE_MISMATCH`). The unique `logp` entry covering phase `p`
(complete role with a missing phase cell -> `OPERATOR_PHASE_MISMATCH`; no `logp` entry at all
-> `OPERATOR_ROLE_MISSING`; overlapping logp entries -> `OPERATOR_ROLE_CONFLICT`) determines
phase `p`: `"true"` forbids `lm_head` coverage of `p`, `"false"` requires it. A `lm_head`
entry covering a forbidden phase or absent from a required phase emits
`OPERATOR_PHASE_MISMATCH`. Phase-suffixed roles are required for the phases observed:
`*.prefill` roles when `prefill` or `chunked_prefill` is in `observed_phases` (and only for
those observed allowed phases); `*.decode` roles when `decode` is observed. Non-suffixed roles
cover every observed phase. Phase-scoped evidence rule: **phase-suffixed roles always
require explicit `phase_scope="phase:<p>"`** (canonical key includes `@phase=<p>`) for each
observed allowed phase; `phase_scope="all"` is forbidden for every phase-suffixed role.
Non-suffixed role `phase_scope="all"` entries require phase-agnostic provenance (no
single-phase `attention_phase`/`attention_mode`/`mode`/counts/chunked marker or
`captured_attention_phases`); if a producer supplies single-phase markers, emit `@phase=<p>`
entries instead (mismatch raises `ValueError`/emits `OPERATOR_PHASE_MISMATCH`). Adapters
have all needed context from explicit `role`/`phase_scope` (no `observed_phases` adapter
argument); strict validator re-runs static phase/selector rules on serialized entries and
enforces adapter-recorded attestation aux keys below.

Call-site catalog (repeated sublayer/operator callsites): `hc.combine_norm` and
`hc.lowrank_mix` execute for both `hc_sublayers = ("attention","moe")` from
`spec.TEXT_SEMANTICS`, so `CALLSITE_CATALOG[role] = ("attention","moe")`; all other roles
have singleton default call site (`callsite_scope="all"` only, `@callsite` forbidden). These
roles may represent either one homogeneous `callsite_scope="all"` entry covering all required
call sites (semantic fields/aux must be identical; otherwise conflict) or exact per-callsite
entries using `@callsite=<label>` with unique labels covering all required call sites.
Mixing all+per-callsite or missing/unknown call site emits `OPERATOR_ROLE_CONFLICT`/
`OPERATOR_LAYER_COVERAGE`. Other roles with multiple internal GEMM/projection callsites use
a homogeneous `callsite_scope="all"` aggregate only in v1; heterogeneous per-callsite
split/fallback/backend observations for those roles require a future callsite-catalog
schema extension and fail closed rather than silently merging.

Operator key grammar: `role` or selectors `@layer=<id>`, `@phase=<phase>`, `@callsite=<label>`
in canonical order `role@layer=<id>@phase=<phase>@callsite=<label>` (`role@layer=5`,
`role@phase=decode`, `role@layer=5@phase=decode@callsite=attention`). Entry fields carry
`layer_scope` (mapping scope or `layer:<id>`, with `<id>` in scope layer IDs; embedding/output
scopes disallow `@layer`), `phase_scope` (`all` or `phase:<phase>`), and `callsite_scope`
(`all` or `callsite:<label>`). Key selectors and entry scope fields must correspond exactly:
no `@layer` <=> base mapping scope, `@layer=<id>` <=> `layer_scope="layer:<id>"`; no `@phase`
<=> `phase_scope="all"`, `@phase=<p>` <=> `phase_scope="phase:<p>"`; no `@callsite` <=>
`callsite_scope="all"` (or for multi-callsite roles aggregate all), `@callsite=<label>` <=>
`callsite_scope="callsite:<label>"`; base role scope must match. Any mismatch emits
`OPERATOR_LAYER_SCOPE`/`OPERATOR_PHASE_MISMATCH`/`OPERATOR_LAYER_COVERAGE`; adapters derive
the key from validated fields and reject a supplied key that differs. Every adapter accepts
keyword-only `callsite_scope="all"` (required explicit for multi-callsite roles per-callsite
entries; default `"all"` permitted only when homogeneous across catalog call sites).
Coverage is over Cartesian product of scope layers × observed allowed phases × callsite cells
(singleton `default` represented by all/all): each entry covers all or one layer, all or one
phase (subject to phase-scoped rule), and all or one catalog call site. Entries must
partition required cells exactly: overlaps conflict (`OPERATOR_ROLE_CONFLICT`), missing cells
emit `OPERATOR_LAYER_COVERAGE`/`OPERATOR_PHASE_MISMATCH`. Heterogeneous kernels use exact
selectors without ambiguity.

`aggregate_role_readbacks(role, entries, *, observed_phases)` is allowed only when the
selector-partitioned input entries exactly partition the base role's full canvas (Cartesian
scope layers × observed allowed phases × callsite catalog cells, no gaps/overlaps);
partial-subset aggregates raise `ValueError`. It compares operator semantics excluding
selector fields `layer_scope`/`phase_scope`/`callsite_scope`, fallback evidence, and
selector-dependent phase-attestation aux keys. `is_selector_dependent_aux_key` applies the
shared strip/lowercase dotted-segment normalization (`normalize_field_segments`) and then
matches an exact normalized dotted-tail set (never substring/suffix matching):
`{"attention_phase","attention_mode","phase","mode","framework_layout",
"captured_attention_phases","prefill_request_count","decode_request_count",
"chunked_prefill_attested"}`, plus normalized exact `dispatch.actual_backend_source` and
`dispatch.pcp_*` keys (so mixed-case aliases such as `Attention_Phase` are dropped
consistently with strict phase validation). `operator_readback.execution_mode` is route
metadata and is explicitly NOT selector-dependent (its tail is `execution_mode`), so differing
execution modes are semantic divergence, not silently merged:
`requested/actual/platform/kernel/schedule/accumulator/quant/split(non-fallback fields)/
production_ready/reference_only` must match; entry `fallback`, `fallback_reasons`,
`prior_rejections`, and `split_policy.fallback`/`split_policy.fallback_reasons` are excluded
from equality and merged by ORing both entry and split fallback with sorted union reasons/
prior rejections. Selector-dependent aux keys are excluded from equality/merge and omitted
from the aggregate aux; all other aux entries are merged with conflict detection. Returns an
aggregate entry with `layer_scope` = base role's mapping scope, `phase_scope="all"`,
`callsite_scope="all"` only after full-partition verification. Phase-suffixed roles are not
aggregated in v1 (`aggregate_role_readbacks` raises `ValueError` for them; use per-phase
entries) because `phase_scope="all"` is invalid for multi-observed suffixed roles. Any
semantic divergence or partial partition raises.

Before merging, `aggregate_role_readbacks` validates each input entry independently:
entry/split fallback invariants (reasons present iff fallback, split fallback propagated to
entry reasons, no mismatched auxiliary fallback evidence), role-required aux evidence on
every entry (QSA domain/producer/fixed attention evidence/`qsa.kv_quant.kind`,
`logp.fused_lm_head`, and qualified catalog `required_aux` keys/values), active split
`split.plan_backend` presence/absence and flattened split-plan evidence consistency, and
all phase-attestation rules (including PCP completeness/metadata) before any
selector-dependent aux key is dropped. It also runs the same shared auxiliary key-policy
validator used by serialized strict validation (`_validate_aux_policy_evidence`, built on
`normalize_field_segments`/`normalize_field_key` shared with raw extraction and readback),
covering nested flag-subtree paths, malformed backend/capability paths, malformed empty
dotted key segments, conflicting case/dotted auxiliary aliases, platform/route policy,
`profile_only`, fallback-like keys, and auxiliary actual-backend evidence with identical
case/dotted/nested field recognition. All strict/aggregation aux lookups for split plan
backend, `logp.fused_lm_head`, QSA evidence, `operator_readback.implementation`/
`platform_source`, and qualified catalog required aux use the same normalized-key lookup
(`_normalized_aux_value`/`_normalized_aux_matches`) instead of exact-case/exact-dot gets;
aggregation also detects normalized alias conflicts while merging aux entries. PCP aux keys are rejected in aggregation
because dropping them would erase topology/phase evidence; malformed phase markers, missing
per-entry required aux keys, requested-backend policy aux (for example
`requested_backend="rl_kernel"` requires `operator_readback.implementation="rl_kernel"`),
or illegal fallback reasons raise `ValueError` instead of being filled from another entry
or discarded. Consequently a strict failure present in a raw input entry cannot disappear
through a legal aggregation, including failures attached to selector-dependent keys such as
`vllm.reference_only.mode=true`, `actual_backend.mode`, or
`capability.implementation_kind.mode` that are filtered from the aggregate aux map.

Entry fields: `requested_backend`, `actual_backend`, `platform`, `kernel_id`, `schedule_id`,
`accumulator_dtype`, `quant_scale_rounding_id`, `split_policy`, `fallback`, `fallback_reasons`,
`prior_rejections`, `production_ready`, `reference_only`, `layer_scope`, `phase_scope`,
`callsite_scope`, `auxiliary_evidence`.

- `accumulator_dtype`: normalized; contract/plan enum values map `fp32->float32`,
  `bf16->bfloat16`, `fp16->float16` before storage/validation (plan adapter converts
  `acc_dtype`); null for no-accumulation roles
  `ple.hash`, `ple.lookup`, `qsa.block_select.prefill/decode`, `qsa.mrope`, `embedding`;
  others float32/bfloat16/float16, strict requires float32.
- `fallback_reasons` sorted unique non-empty iff fallback; `prior_rejections` sorted unique
  diagnostic strings. Every reason/diagnostic entry must be a string whose `.strip()` is
  non-empty: constructors and `from_dict` reject `""`/whitespace-only entries with
  `ValueError` while preserving accepted text verbatim (never stripping, so stored reasons
  and hashes stay stable). Entry/split constructors canonicalize reasons sorted unique; strict
  emits `OPERATOR_FALLBACK` for entry fallback/reasons disagreement and
  `OPERATOR_SPLIT_MISMATCH` for split fallback/reasons disagreement.
- `auxiliary_evidence`: exact scalar-only mapping: keys non-empty matching
  `[A-Za-z0-9][A-Za-z0-9_.-]*`, values non-empty printable ASCII scalar strings only (bool
  canonical `"true"`/`"false"`, ints decimal strings, enums `.value`); nested mappings/lists/
  null are rejected (auxiliary-evidence validation itself never hashes/invents values;
  callers supply scalar keys or the documented adapter flattening, which may automatically
  hash structured subfields under explicit `*_sha256`/`*_fingerprint` keys). Fallback scan
  is shared between raw provenance and auxiliary/serialized evidence
  (`classify_fallback_key`/`aux_fallback_violation`/`scan_fallback` in `readback.py`):
  keys in the closed policy/negation whitelist (`allow_fallback`, `no_fallback`,
  `disable_fallback`, `fallback_policy`, `fallback_enabled`, `fallback_allowed`,
  `fallback_supported`, `fallback_guard`, `fallback_budget`, `fallback_count`,
  `fallback_strategy`, `fallback_mode`, `enable_fallback`, `forbid_fallback`,
  `fallback_config`) are never direct fallback assertions regardless of value (`"true"`,
  `"error"`, strategy values, etc.), while their nested mapping/list children are still
  recursively scanned for occurrence keys; other keys whose lowercased tokens (split on
  non-alphanumeric) contain `fallback` (or end `_fallback`/`.fallback`) are reason keys when
  their final token is `reason`/`reasons` and occurrence keys otherwise. Reason values count
  only when non-blank/non-false-like/non-empty container; occurrence values count for bool
  true, non-zero numbers, non-empty containers, or non-blank non-false-like text. The shared
  false-like text set is `{"", "false", "0", "no", "off", "none", "null", "nil", "n/a",
  "na", "disabled", "disable", "unused", "not_used", "never", "not_applicable", "[]", "{}"}`
  (case-insensitive after strip). Values under non-fallback-like keys are never value-token
  scanned, so required booleans such as `qsa.block_sparse="true"`,
  `qsa.indexer_required="true"`, `logp.fused_lm_head="true"`, and flattened provenance
  `*.fallback="false"` pass. Separately, exact values in
  `{"fallback","fallback_used","used_fallback"}` are rejected globally for every non-policy
  aux key (value-only deny set, tested under both fallback-like and non-fallback-like keys).
  Scalar-only values prevent hidden nested flags;
  adapters scan nested source provenance for truthy fallback-like keys before flattening.
- Placeholder deny tokens (case-insensitive token match) for actual_backend/kernel_id/
  schedule_id/plan backend (requested policy keywords exempt per requested-policy rule):
  `unidentified`, `unknown`, `placeholder`, `unbound`, `none`, `auto` (except requested
  policy `auto`).
- Reference/module-path classifier: one shared function applied to `actual_backend`,
  `kernel_id`, `schedule_id`, requested backend, split plan backend/source, and semantic
  implementation/concrete implementation (as applicable).
  Normalization: operator IDs must be lowercase printable ASCII without
  whitespace, path separators (`/`, `\`), `::`, uppercase letters, or `.py` suffix. Define
  `is_raw_module_or_class_path(value)`: contains `/`, `\`, `::`, whitespace, `.py`, uppercase
  ASCII, starts with `rl_engine.`/`tests.`/`torch.`/`pytorch.`, any dotted segment starts
  uppercase, or first dotted segment is in `{rl_engine,tests,torch,pytorch}`. Raw
  Python module/class references (e.g.,
  `rl_engine.backends.cuda.gemm.det_gemm.DetGemmOp`, `rl_engine.ops.ffn.qwen3.Qwen3FFNOp`,
  `rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp`, `DetGemmOp`) are rejected as
  operator IDs (`OPERATOR_POLICY_INVALID` for operator fields; plan equivalents) and may
  appear only in auxiliary evidence fields such as semantic
  `concrete_implementation`/`implementation_reference`/`factory_reference` or flattened
  provenance implementation paths. Raw paths in aux are recorded evidence and never
  production identity; reference-like status for aux paths is determined by the token
  classifier only (not the raw-path predicate), so expected `semantic_registry` module/class
  paths such as `rl_engine.ops.ffn.qwen3.Qwen3FFNOp` do not force reference flags (explicit
  flags required), whereas `rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp`
  contains `pytorch` and forces `reference_only=True, production_ready=False` (contradictory
  explicit flags raise). Raw paths in actual/kernel/schedule identity fields are always
  rejected. Dotted canonical
  semantic IDs are allowed if they pass that grammar and are not reference-like (for example
  `rlkernel.attention.flash_attention4.num_splits1.v1`, `rlkernel.det_gemm.sm90.v1`,
  `aten.ple_hash.cuda`). For classification, `low = value.lower()`; tokenize on
  `[^a-z0-9]+` (bounded tokens; no substring matching); reference-like iff: `low` is in the
  lowercase known set `{reference, contract_reference, torch, native, pytorch,
  pytorch-oracle, rlkernel.attention.deterministic_core.v1,
  rlkernel.attention.reference.v1, rlkernel.cuda.deterministic_attention,
  rlkernel.rocm.deterministic_attention, rlkernel.triton.deterministic_attention,
  deterministicattentionop, torch_distributed_balanced_tree}` applied to the whole
  lowercased value, its terminal dotted segment, and each token; or `low` starts with
  `pytorch-`/`pytorch.`/`pytorch_`/`torch.`/`torch_`/`reference.`/`reference_`; or any token
  is in `{"reference", "torch", "pytorch", "native"}`. Raw class paths whose terminal class
  name is a known reference name (for example `...DeterministicAttentionOp` ->
  `deterministicattentionop`) are therefore reference-like. For auxiliary implementation/reference
  paths the same token classifier is applied only to derive reference-like evidence; a raw
  path is never accepted as a production identity. Production wrappers must report canonical
  wrapper IDs plus explicit flags/core evidence, never raw Python module/class paths or
  reference-named packages. `torch_distributed_balanced_tree` is reference/diagnostic, not
  production. Repo-approved-route note: the existing WS2 selected-logprob backend
  `pytorch-vocab-parallel-logp-ws2` (used by vLLM/Megatron/Vime wrappers and accepted by
  existing `FrameworkOperatorIntegration.assert_strict_ready` prefix matching) matches the
  `pytorch-` reference rule and remains reference-like under QW4-39; strict rejects it
  (catalog/policy/reference codes) until QW4-48/50/53 and integration owners publish a
  production wrapper identity (for example `rlkernel.linear_logp.bitwise.v1` or production
  vocab-parallel IDs) or explicitly confirm an exact owner-approved alias; v1 adds no
  implicit alias exemption. Production flags from capability `implementation_kind`:
  production->(True,False), reference->(False,True), deterministic->(False,False); callers
  may not contradict; explicit flags required without capability/plan evidence;
  reference/placeholder IDs never production-ready. Precedence: a reference-like ID always
  wins: capability `deterministic` with a reference-like ID becomes
  `reference_only=True, production_ready=False` (for example registry
  `pytorch-deterministic-cp-attention-reference` whose name is reference-like); capability
  `production` with a reference-like ID is contradictory and emits/raises
  `OPERATOR_REFERENCE_ONLY` (adapter `ValueError`). Platform compatibility is enforced both
  by the canonical identity catalog (`identity.platforms` vs topology platform) and by
  platform token scan; wrong-platform canonical IDs emit `OPERATOR_PLATFORM_MISMATCH`.
- ATen-backed required roles: `ATEN_PROVIDER_POLICY` is an exact mapping
  `role -> tuple[ATenProviderIdentity(actual_backend, kernel_id, schedule_id, platform,
  required_aux, production_ready, reference_only, accumulator_dtype)]`; it gives canonical
  production provider identities because the repo documents direct PyTorch ATen calls, not
  an RL-Kernel registry entry. v1 entry `ple.hash` (QW4-10/11/35 direct ATen call) installs
  identities in `QWEN4_QUALIFIED_OPERATOR_IDS`: platform `cuda` -> backend
  `aten.ple_hash.cuda` / kernel `aten.ple_hash.v1` / schedule `aten.direct_call.v1` with
  platforms `{"cuda"}`, platform `rocm` -> backend `aten.ple_hash.rocm` with same kernel/
  schedule and platforms `{"rocm"}`; both have `required_aux={}`, `production_ready=True`,
  `reference_only=False`, accumulator null. Strict requires exact platform identity/flags/
  accumulator via the catalog;
  `pytorch*`/`torch*` IDs stay reference-like and are rejected; `aten.*` IDs are accepted
  only when matched by a catalog identity (any other ATen role/ID emits deterministic
  `OPERATOR_POLICY_INVALID` until its owner publishes an identity). QW4-10/11/35 confirm this
  identity; other ATen-backed roles must be added by their owners before strict acceptance.
- Strict requested policy and codes: exact case-sensitive match to `actual_backend` is
  accepted; otherwise lowercased/stripped policy keywords in `{auto, production, rl_kernel}`
  are allowed and are explicitly **exempt from placeholder/reference-token denial** (`auto`
  is a valid requested-backend policy even though it is a placeholder deny token for
  actual/kernel/schedule fields). Checks: `production` requires production_ready
  true/reference_only false; `rl_kernel` requires
  `auxiliary_evidence["operator_readback.implementation"] == "rl_kernel"` (direct
  non-integration entries lacking it cannot claim it); `auto` resolves to actual backend
  and requires production-ready/reference-free evidence. Keyword check failures emit
  `OPERATOR_POLICY_MISMATCH`; exact-backend mismatch without fallback emits
  `OPERATOR_POLICY_MISMATCH`. `requested_backend` that is empty/whitespace, unsupported
  keyword (including `reference`/`deterministic` for every role and consistently for logp),
  `none`/placeholder, or reference-token emits `OPERATOR_POLICY_INVALID`; tests cover
  `auto`, `AUTO`, `none`, unsupported keywords, exact actual backend, and registry
  `requested_backend="auto"`. No silent deterministic fallback is accepted in strict mode.
- Per-role quant recipe table: when QSA kv_fp4 is true, roles `qsa.attention.prefill`,
  `qsa.attention.decode`, `qsa.kv_quant` must carry the same QW4-05-syntax
  `e4m3-per16/<id>` `quant_scale_rounding_id` as the QSA cache (syntax validated; no
  hardcoded new ID; QW4-05 fixture `e4m3-per16/rounding-v1` accepted); `qsa.kv_quant`
  aux `auxiliary_evidence["qsa.kv_quant.kind"]` must equal `paged_cache_write` for `vllm_nvfp4_paged_row` or one of
  `fused_roundtrip`/`quantize_dequantize` for `training_fp4_roundtrip` (missing/invalid kind
  emits `OPERATOR_QSA_EVIDENCE`); when BF16 they must be `None` (and `qsa.kv_quant` absent).
  `qsa.indexer.prefill`/`decode` must equal the QSA cache `indexer_quant_rounding_id` when
  FP8 (strict emits `PROFILE_UNSUPPORTED_V1`) and must be `None` when BF16; mismatch emits
  `OPERATOR_QUANT_RECIPE_MISMATCH`. Roles
  `moe.experts` and `moe.shared_expert` may record a non-empty observed low-bit recipe ID
  matching `^[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*$`; strict emits
  `PROFILE_UNSUPPORTED_V1` (recorded evidence, not strict-qualified) unless
  malformed/placeholder/reference-token (`OPERATOR_QUANT_RECIPE_UNKNOWN`). Every other role
  must have `quant_scale_rounding_id is None` in v1; non-None emits
  `OPERATOR_QUANT_RECIPE_MISMATCH`, malformed emits `OPERATOR_QUANT_RECIPE_UNKNOWN`.
- Attention domain gate and qualified-ID policy: no standard-softmax attention readback
  adapter or duplicated binding-validation helper is shipped in v1 (existing
  `AttentionRuntimeReadback`/`bind_attention_runtime_readbacks` stay untouched; a future
  owner-approved shared pure-predicate extraction may add one). Any entry carrying
  `auxiliary_evidence["attention.readback_domain"]="standard_softmax"` is rejected by strict
  for **every** QW4-39 operator role (`OPERATOR_DOMAIN_MISMATCH`; the catalog has no
  standard-softmax role), so dense readbacks cannot be relabeled as QSA. Generic adapters
  accept explicit `readback_domain` (`None`, `"standard_softmax"`, or `"qwen4_qsa"`); it is
  mandatory when constructing a `qsa.*` entry and dense sources must mark `"standard_softmax"`
  (never relabel as QSA). Strict `qsa.*` entries must carry QSA producer evidence
  independently of the identity catalog: all QSA roles require
  `qsa.readback_domain="qwen4_qsa"` and non-empty `qsa.producer` matching
  `[A-Za-z0-9][A-Za-z0-9_.-]*` free of placeholder/reference tokens (missing/malformed
  emits `OPERATOR_QSA_EVIDENCE` even if an identity's `required_aux` omits `qsa.producer`;
  a published identity's `required_aux` may pin the owner value);
  `qsa.attention.prefill`/`decode` additionally require `qsa.domain="qsa_block_sparse"`,
  `qsa.block_sparse="true"`, `qsa.output_gate="sigmoid"`, `qsa.indexer_required="true"`, and
  `qsa.kv_precision` equal to the QSA cache `kv_cache_dtype` (missing/mismatch emits
  `OPERATOR_QSA_EVIDENCE`). **Fail-closed qualification catalog:** `qwen4/common.py` defines
  versioned `QualifiedOperatorIdentity(actual_backend, kernel_id, schedule_id, platforms,
  required_aux, production_ready, reference_only, accumulator_dtype)` (frozen dataclass;
  `platforms` non-empty frozenset subset of `{"cuda","rocm"}`; `required_aux` exact scalar
  key->value map; `production_ready`/`reference_only` bools; `accumulator_dtype` normalized
  string or None for no-accumulation roles) and
  `QWEN4_QUALIFIED_OPERATOR_IDS: Mapping[str, tuple[QualifiedOperatorIdentity, ...]]` keyed
  by exact role name (base role including phase suffix; selectors stripped). The catalog
  contains **every required role key**; unpublished roles map to an empty tuple `()`.
  `required_aux` lives only inside each `QualifiedOperatorIdentity` (no separate policy
  record): for `qsa.attention.*` the fixed required QSA keys above are also enforced
  independently, and for other QSA roles at least `qsa.readback_domain="qwen4_qsa"` plus the
  identity's `required_aux` must match. Strict identity matching requires entry `platform`
  in `identity.platforms`, exact backend/kernel/schedule equality, every `required_aux`
  key/value present and equal, and entry `production_ready`/`reference_only`/
  `accumulator_dtype` equal to the identity's fields (mismatch ->
  `OPERATOR_NOT_PRODUCTION_READY`/`OPERATOR_ACCUMULATOR_DTYPE`/`OPERATOR_POLICY_MISMATCH`). Missing catalog key and empty tuple both emit
  `PROFILE_UNSUPPORTED_V1`, with distinct canonical paths/messages (`catalog key missing`
  vs `catalog empty`; tests assert distinction); nonmatching identity emits
  `OPERATOR_POLICY_MISMATCH` (`OPERATOR_QSA_EVIDENCE` for `qsa.*` roles); mismatched
  platform emits `OPERATOR_PLATFORM_MISMATCH`. On this branch the catalog contains only the
  documented `ple.hash` ATen identities (from `ATEN_PROVIDER_POLICY`); all other role keys
  (including all QSA roles) map to empty tuples until their owners (QW4-21/22/23/24/25 and
  other operator rows) publish qualified identities. Tests monkeypatch a complete fixture
  catalog (all keys populated) to exercise strict-positive paths and assert the default
  base-branch catalog rejects unpublished roles with distinct missing/empty behavior. This
  closes arbitrary self-attested production-looking IDs and wrong-platform canonical IDs;
  publishing identities is an explicit owner merge gate.
- Strict entry rules: production_ready true, reference_only false, not reference/placeholder;
  fallback false/reasons empty; fallback-like auxiliary keys (per shared key-token rule
  above; fail unless shared false-like or policy-whitelisted); platform equals topology.
  Platform token scan uses a closed whole-token classifier: lowercase alphanumeric tokens
  match exact tokens in the CUDA set `{cuda, nv, nvidia, cublas, cublaslt, cudnn, cutlass,
  nvrtc, nvtx, cudart, cupti, cusparse, cusolver, nccl, tensorrt, trt, sm, hopper, ampere,
  ada, blackwell}` or ROCm set `{rocm, hip, hipblas, hipblaslt, rocblas, rocblaslt, rccl,
  rocsolver, rocfft, miopen, aiter, rocm_mfma, mfma, hsa, hipify, gfx, mi300, mi250, cdna}`,
  with digit-suffixed architecture tokens (`sm90`, `gfx942`) matching their alpha base.
  Under `platform=="cuda"` any ROCm token is forbidden; under `platform=="rocm"` any CUDA
  token is forbidden; values containing both sets mismatch; neutral/unrecognized tokens
  (for example `triton`, `flashinfer`) are not platform evidence and return no mismatch;
  unknown platform values retain fail-closed mismatch. Scan applies only to identity fields (`actual_backend`,
  `kernel_id`, `schedule_id`, requested backend, split plan backend) and aux keys whose
  exact or dotted tail is `platform`/`runtime_platform`
  (such aux values must equal topology platform exactly `"cuda"`/`"rocm"`), not semantic
  implementation/reference paths or free-text notes; any forbidden token or both platform
  sets emits `OPERATOR_PLATFORM_MISMATCH`; role/phase/layer coverage; accumulator/split/
  recipe checks. `operator_readback.provenance` platform reconciliation is normalized by
  its adapter (below) so helper-injected `runtime_platform="cuda"` on ROCm is never emitted
  as a conflicting aux value; strict still scans every emitted platform/runtime_platform
  aux key against topology platform and requires `operator_readback.platform_source` (when
  present) in `{"authored_platform","runtime_platform","helper_injected_runtime_platform"}`
  with `helper_injected_runtime_platform` only valid on topology platform `"rocm"` and no
  conflicting runtime_platform aux. Strict additionally fails closed on truthy
  `profile_only` aux, source `production_ready=false`/`reference_only=true` aux, malformed
  or contradictory source flag aux, and conflicting flattened actual-backend aux
  (`OPERATOR_REFERENCE_ONLY`/`OPERATOR_PLACEHOLDER`/`OPERATOR_POLICY_MISMATCH`), while
  allowing a non-reference `execution.actual_backend` wrapper to differ from component
  evidence; actual execution topology fields are checked against topology axes while
  requested/config/contract topology fields are ignored (§2.2). The shared strict/aggregation
  auxiliary validator (`_validate_aux_policy_evidence`) also mirrors raw source-field evidence
  across all aux/serialized paths: auxiliary `kernel_id`/`strict_core_id`/`core_id`,
  `schedule_id`/`strict_schedule`, `requested_backend`, accumulator dtype aliases
  (`accumulator_dtype`/`acc_dtype`/`accum_dtype`/`split_kv_accum_dtype`), and packed-sequence
  per-row `actual_backend` fields (`...sequences.<idx>.actual_backend`) must agree with the
  entry fields (`OPERATOR_POLICY_MISMATCH`/`OPERATOR_ACCUMULATOR_DTYPE`); all backend-evidence
  tails (`implementation_reference`, `concrete_implementation`, `factory_reference`,
  `concrete_backend`, `actual_backend`, `gemm_backend`, `backend_id`) reject blank/reference/
  placeholder values; malformed dotted suffixes over these fields fail closed. Raw and aux
  field recognition share the same documented scopes and additionally inspect opaque/hashed
  nested subtrees (`semantic_instance`/`deterministic_projection` and depth>=3 mappings that
  flattening would hash), while nested scopes outside them (for example `provider.requested_backend`
  under `provider`) are ignored consistently on every path. Path normalization strips only
  recognized aux source prefixes (`registry`/`vllm`/`megatron`/`vime` or
  `operator_readback.provenance`) and never strips arbitrary numeric segments; only list
  indices immediately following `sequences` are treated as packed-sequence indices (so raw
  dotted `provider.details.0.kernel_id` and its flattened aux key agree, and
  `execution.0.kernel_id` is ignored consistently on both paths). Only exact
  `execution.sequences[.<idx>].actual_backend` / `.operator.actual_backend` positions are
  same-level direct backend evidence; nested component paths (`...operator.core.actual_backend`,
  `provider.sequences.actual_backend`, `command.sequences.actual_backend`) remain
  component-scoped reference/placeholder-only evidence, and `gemm_backend` comparison to
  `actual_backend` applies only at top-level `gemm_backend` / `execution.gemm_backend`.
  Raw-field
  extraction of the scalar `execution.operator`/`operator` backend aliases collects all
  normalized occurrences before selecting a value, rejecting conflicts regardless of mapping
  key insertion order and using fixed `execution.operator` > `operator` precedence, so
  payload key order cannot change the verdict.

Split policy (`SplitPolicyReadback`: `split_kind`, `requested_mode`, `requested_split_size`,
`actual_mode`, `actual_split_size`, `splits`, `boundaries`, `total_units`, `merge_order`,
`downcast_at`, `source`, `fallback`, `fallback_reasons`):
- v1 supports **single-plan** split evidence only; Plan-set summary mode, `plan_set_sha256`,
  `split_plan_sets` external validation, and `operator_backend_from_attention_plan_set` are
  deferred to a follow-up proposal (owner scope confirmation). Strict requires `splits` to
  be a positive int (1 disabled), never None; constructor/`from_dict` parsing is permissive
  per §2.11 so raw strict-negative records remain parseable.
- `split_kind` in {none, kv_tokens, reduction_k, vocab_shards}; `ALLOWED_SPLIT_KINDS_BY_ROLE`:
  `qsa.attention.*` {none, kv_tokens}; `gemm`, `moe.*`, `ple.gate_conv`, `hc.lowrank_mix`,
  `qsa.indexer.*` {none, reduction_k}; `logp` {none, vocab_shards}; `lm_head` {none,
  reduction_k, vocab_shards}; roles without split capability (`ple.hash`, `ple.lookup`,
  `embedding`, `final_norm`, `hc.reduce`, etc.) only `none`. Strict requires role membership;
  kind `none` is valid only when both requested and actual modes are disabled, `splits=1`,
  `boundaries=None`, `total_units=None`, `source=None`, `merge_order=None`, `downcast_at=None`,
  and `split.plan_backend` aux key absent (presence emits `OPERATOR_SPLIT_KIND_MISMATCH`).
  The only split-plan aux key is `split.plan_backend`; source is carried solely in
  `split_policy.source`. Strict rejects any serialized `split.*` auxiliary key other than
  `split.plan_backend` (including `split.plan_source`) with `OPERATOR_SPLIT_MISMATCH`.
- Strict requires `requested_mode` observed (disabled/fixed/auto; None emits
  `OPERATOR_SPLIT_REQUESTED_MISSING`/is parsed by the permissive constructor per §2.11),
  `requested_split_size` positive iff fixed else None; `actual_mode` non-None (None emits
  `OPERATOR_SPLIT_MISMATCH`); `actual_split_size` positive iff actual fixed else None.
- `fallback` bool and `fallback_reasons` sorted unique non-empty tuple iff fallback else empty
  tuple (every reason entry must be a non-blank string; blank/whitespace entries are rejected
  by constructors/`from_dict`); entry/split constructors canonicalize reasons sorted unique, while strict checks the
  invariants: entry fallback/reasons disagreement emits `OPERATOR_FALLBACK`; split
  fallback/reasons disagreement emits `OPERATOR_SPLIT_MISMATCH` (with split fallback true also
  `OPERATOR_FALLBACK`). A split fallback must propagate into the enclosing operator entry
  (`entry.fallback = True`, all split reasons included in `entry.fallback_reasons`); an
  entry fallback true with split fallback false is allowed when caused by non-split
  fallback (for example gemm auto fallback); requested/actual mode/size mismatch is
  structurally accepted only when
  `split_policy.fallback is True` (strict rejects `OPERATOR_FALLBACK`); otherwise
  `OPERATOR_SPLIT_MISMATCH`. Plan adapter sets both split and entry fallback from the plan;
  caller/plan disagreement fails closed. `aggregate_role_readbacks` excludes split fallback
  fields from semantic equality and merges them; `fallback_free` requires entry fallback false
  and split fallback false.
- `merge_order` allowed vocabulary by `split_kind` (strict membership; required non-empty when
  `splits > 1` except kind `none`): `kv_tokens` {None, global_block_index}; `reduction_k`
  {None, k_ascending}; `vocab_shards` {None, global_vocab_shard_index}; `none` {None}.
- `source`: non-empty required for non-none kinds, None for none; strict requires
  `contract_exact` or `runtime_[a-z0-9_.-]+`; rejects reference-like/placeholder values.
  Blocking `source` reference/placeholder -> `OPERATOR_SPLIT_MISMATCH`.
- Split-plan backend allowlist: `QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS: Mapping[str,
  tuple[str, ...]]` keyed by platform (`cuda`/`rocm`; base branch entries empty until owner
  rows publish qualified IDs). Non-none non-fallback entries require `split.plan_backend`
  aux matching plan backend and passing canonical-ID checks, forbidden-phrase/token
  rejection, and platform allowlist membership. Forbidden matching normalizes separators
  (`[^a-z0-9]+` -> single `_`, lowercase) and rejects: token/subsequence `fallback`;
  adjacent `requested`+`only`; adjacent `deterministic`+`cp`+`fallback`; normalized exact
  `requested_only`/`deterministic_cp_fallback`/`contract_reference`; reference/placeholder
  tokens (`reference`, `unverified`, `native`, `torch`, `pytorch`, atomics). Forbidden rule
  applies even if a fixture allowlist includes the ID. Forbidden/placeholder/not-listed under
  populated catalog -> `OPERATOR_SPLIT_MISMATCH`; empty platform catalog ->
  `PROFILE_UNSUPPORTED_V1`. Adapter layer validates the same and raises `ValueError` before
  construction for non-fallback unqualified/forbidden/reference plans; validator reports
  issue codes for constructed/serialized entries. Plan-level `fallback=True` entries are
  diagnostic: allowlist/classifier checks skipped (structure validated),
  `split.plan_backend` recorded, fallback propagates, strict emits primary
  `OPERATOR_FALLBACK`.
- `downcast_at`: None or `final_write`; strict requires `final_write` for non-none kinds when
  `splits > 1` or actual_mode fixed.
- Single-plan coverage: `splits` positive int; kind `none` as above; non-`none` kinds require
  non-empty contiguous positive `boundaries` (positive end>start width, `boundaries[i][1] ==
  boundaries[i+1][0]`), `len==splits`, disabled exactly 1; fixed widths rule: when
  `actual_mode=="fixed"` with positive `actual_split_size=S`, every non-final boundary
  interval width `end-start == S` and the final interval width `<= S` (all widths positive);
  `total_units` required with `boundaries[0][0]==0` and
  `boundaries[-1][1]==total_units` for `reduction_k`, `vocab_shards`, and `kv_tokens`.
  Single-plan `kv_tokens` is valid at CP=1 only. When `topology.cp.size > 1` or
  `topology.sp.size > 1`, every `qsa.attention.*` entry must be kind `none` disabled
  (`splits=1`); active `kv_tokens` or plan backend aux at CP>1/SP>1 emits
  `PROFILE_UNSUPPORTED_V1` (plan-set/SP-extended split evidence deferred follow-up).
- Source split evidence binding: dispatch and `OperatorReadback` adapters recursively scan
  source mappings for actual `SplitKVExecutionPlan.to_dict()` fields
  (`requested_split_kv_policy`, `requested_split_kv_size`, `actual_split_kv_policy`,
  `actual_split_kv_size`, `actual_split_kv_count`, `actual_split_boundaries`,
  `split_kv_merge_order`, `split_kv_accum_dtype`, `split_kv_downcast_at`,
  `split_kv_backend`, `split_kv_plan_source`, `split_kv_fallback`,
  `split_kv_fallback_reason`), including nested `split_kv` maps and single-entry
  `actual_split_kv_plans`/`strict_core_row_plans` lists. Each plan is validated and
  cross-checked field-by-field (mode, size, count, boundaries, merge order, downcast,
  backend, source, fallback and fallback reason) against explicit `split_policy`; an
  active plan vs disabled policy conflict (or vice versa) raises `ValueError`, active
  evidence missing required fields fails closed (active plans require boundary evidence —
  structured boundaries or flattened boundary digest — so count-only active plans cannot
  bypass reconciliation), multi-plan lists and plan-set evidence
  (`actual_split_kv_plan_set`/`split_kv_runtime_plan_set`/`split_kv_plan_set`) raise
  `ValueError`, and a single consistent active plan backend synthesizes missing
  `split.plan_backend`. Legacy summary mappings carrying summary-level split fields (including
  requested-only summary fields without parent actual fields) plus a single complete nested
  `actual_split_kv_plans` entry are merged and conflict-checked rather than having parent
  requested evidence dropped (for example FlashInfer `_split_kv_provenance` shape with
  parent `requested_split_kv_policy=fixed` and a disabled plan fails closed without
  fallback); sibling requested-only summary mappings are also applied to actual plans and
  conflicting requested evidence fails closed. The actual-plan key set is derived from the
  single split field map (so every modelled field, including `split_kv_accum_dtype`, is
  extracted and conflict-checked); incomplete sibling field fragments (for example a
  sibling `split_kv={"split_kv_accum_dtype": ...}` map beside a plan list) are parsed and
  reconciled against every extracted plan, with conflicting or unmatched fragments failing
  closed. `split_kv_accum_dtype` values are normalized (`fp32`/`float32`, `fp16`...) before
  sibling/plan equality comparison so equivalent dtype spellings (for example plan `fp32`
  plus dotted `split_kv.split_kv_accum_dtype="float32"`) agree instead of conflicting. All nested values of split field keys,
  wrapper mappings, and list entries are recursively visited so a wrapped active plan or
  nested plan-set cannot hide behind a field value, list, or merged summary fields; direct
  unverified `actual_split_kv_plans_sha256`/`strict_core_row_plans_sha256` evidence is
  rejected rather than stripped (boundary digests must match a validated plan), and
  source/aux split field, list, set, and digest keys are matched case-insensitively after
  strip/lowercase (dotted tails, malformed dotted-suffix paths such as
  `actual_split_kv_plans_sha256.note`, and conflicting aliases fail closed) instead of
  being stripped as unknown keys. Validated plan fields are normalized into flattened
  aux (`<prefix>.split_kv.*`, single-plan list hashes omitted; unverified plan-list/plan-set
  aux keys fail strict). Requested-only `requested_split_kv_*` aux fields accompanying no
  actual plan field are treated as requested configuration and ignored rather than
  misclassified as an incomplete actual plan. Serialized entries re-derive plan evidence
  from flattened aux fields and `actual_split_boundaries_sha256`, compare against
  the structured split policy, and emit `OPERATOR_SPLIT_KIND_MISMATCH`/
  `OPERATOR_SPLIT_MISMATCH`/`OPERATOR_SPLIT_BOUNDARIES` on any conflict; a caller-declared
  disabled policy can no longer hide actual active split execution evidence. Flattened
  split aux emits both structured `actual_split_boundaries` and its digest; boundary digests
  are validated independently of structured boundaries (against the plan's own boundaries
  when present and against policy boundaries when the plan carries only a digest), and an
  unverifiable digest without any boundaries fails closed even for disabled plans, so a
  correct boundary list cannot mask a conflicting `*_boundaries_sha256`. Raw split boundary
  digest keys with malformed dotted suffixes (for example `*_boundaries_sha256.note`) fail
  closed even when the digest value matches, and malformed split field/list/set/digest
  suffix keys fail closed even when their value is `null`/`None`. Leading/trailing
  whitespace around flattened source key segments is stripped consistently so normalized
  aliases do not produce invalid auxiliary keys or depth-dependent acceptance.
- Strict: auto modes rejected, missing requested_mode rejected, non-none requires source,
  requested/actual mismatch without split fallback rejected, split fallback rejected,
  downcast and backend allowlist rules enforced.
- Constructor-vs-strict ownership: `SplitPolicyReadback` constructor/`from_dict` enforce
  only types/enum values/exact keys (allowing `requested_mode=None`,
  `actual_mode=None`, `splits=None`/nonpositive ints, ill-formed boundaries/merge/source
  values so strict-negative records remain constructible/parseable); **all cross-field
  semantic rules are validator-owned** and map deterministically:
  * kind not allowed for role / kind none with non-disabled fields / kind none with plan aux
    / non-none kind with both modes disabled -> `OPERATOR_SPLIT_KIND_MISMATCH`;
  * `requested_mode is None` -> `OPERATOR_SPLIT_REQUESTED_MISSING`; requested/actual auto ->
    `OPERATOR_SPLIT_AUTO`; `actual_mode is None`, split size not positive iff mode fixed,
    `splits` missing/nonpositive/disabled!=1, invalid/required-missing `merge_order`
    (required non-empty vocabulary when splits>1 non-none; None allowed non-none disabled
    splits1; non-None must be allowed vocabulary) -> `OPERATOR_SPLIT_MISMATCH`;
  * boundaries missing/not contiguous/len!=splits/disabled len!=1/nonpositive widths/fixed
    widths rule (all non-final widths == `actual_split_size`, final <=
    `actual_split_size` when actual_mode fixed)/total_units
    missing or start!=0/end!=total -> `OPERATOR_SPLIT_BOUNDARIES`;
  * source missing for non-none/invalid syntax/reference/placeholder; plan backend
    forbidden/not-qualified under populated allowlist; requested/actual mismatch without
    split fallback; split/entry fallback propagation disagreement -> `OPERATOR_SPLIT_MISMATCH`;
  * split fallback true or entry fallback true -> `OPERATOR_FALLBACK`; downcast violation ->
    `OPERATOR_SPLIT_DOWNCAST`; split-plan allowlist empty -> `PROFILE_UNSUPPORTED_V1`;
    active kv_tokens CP>1/SP>1 -> `PROFILE_UNSUPPORTED_V1`.
  Adapters reject only missing/ill-typed required arguments and documented plan-reference/
  fallback checks; tests assert validator codes by constructing/parsing raw records.

Adapters (`rl_engine/runtime/provenance/qwen4/adapters.py`, using model-neutral
extraction/classifier helpers in `readback.py`; one-way import qwen4 -> readback). Common
contract: every
adapter returns `OperatorReadbackRecord(operator_key, entry)`, where `operator_key` is the
canonical key derived from `role`/`layer_scope`/`phase_scope` and `entry` is serialized under
`operators[operator_key]`. Every adapter takes explicit `role`, `layer_scope`, and
`phase_scope` and derives the canonical operator key; every adapter also accepts optional
keyword-only `operator_key=None` and raises `ValueError` if a supplied value differs from the
derived canonical key; a `layer_scope`/`phase_scope` that disagrees with the key selectors or
a scope outside the role's catalog scope raises. Field sourcing is explicit per adapter:
- `kernel_id`/`schedule_id`: explicit required arguments for dispatch, gemm,
  operator-readback, attention-plan, and semantic adapters; no adapter
  derives them from an `AttentionRuntimeReadback`. Source cross-check paths (top-level,
  `execution`, `execution.operator`, `execution.sequences[*].operator`): `kernel_id` is
  cross-checked against source `strict_core_id`/`core_id`/`kernel_id`; `schedule_id` against
  `strict_schedule`/`schedule_id`; all present source values must agree and equal the
  explicit argument, else `ValueError`. Split plans/sets have no kernel/schedule fields and
  never invent them; invalid source values are rejected.
- `platform`: explicit verified against authored source platform keys `platform`/
  `runtime_platform` and nested `execution.platform`/`execution.runtime_platform`. For
  `operator_readback` provenance, reconcile in this exact order: (1) authored platform
  markers are top-level `provenance.platform` and nested `provenance.execution.platform`;
  every present authored marker must equal explicit platform (mismatch `ValueError`);
  (2) nested `provenance.execution.runtime_platform` is always authored and must equal
  explicit platform (mismatch `ValueError`); (3) top-level `provenance.runtime_platform`
  equals explicit platform normally, or is classified helper-injected only when explicit
  platform is `"rocm"`, its value is `"cuda"`, and nested `execution.runtime_platform` is
  absent (matching `runtime.py`, which injects top-level `runtime_platform="cuda"` for HIP
  tensors); any other top-level mismatch is `ValueError`; (4) `platform_source` is
  `"authored_platform"` when any authored platform marker exists (and all matched),
  `"runtime_platform"` when no authored platform exists and an emitted non-helper
  top-level or nested runtime_platform exists (and all matched), else
  `"helper_injected_runtime_platform"` for the top-level ROCm/cuda helper case; raise
  `ValueError` if no platform marker exists at any listed path. A top-level
  `runtime_platform` classified helper-injected is omitted from the flattened
  `operator_readback.provenance.*` aux map (not rewritten); all emitted platform keys must
  equal explicit platform so strict's aux scan accepts them. Real vLLM/Megatron
  `OperatorReadback` provenance with nested `execution.runtime_platform` is accepted as
  `platform_source="runtime_platform"`. ROCm payload `{platform:"rocm",
  runtime_platform:"cuda"}` with explicit platform `rocm` is accepted (`platform_source=
  "authored_platform"`) and strict-valid after flattening, as is a no-authored-platform HIP
  payload with helper-injected top-level `runtime_platform="cuda"` (`platform_source=
  "helper_injected_runtime_platform"`); authored platform mismatch raises. Other adapters
  compare all present platform/runtime_platform values to explicit platform.
- `accumulator_dtype`: explicit or plan `acc_dtype`; source cross-check paths
  (top-level/`execution`/`execution.operator`/sequence operator) are
  `accumulator_dtype`/`acc_dtype`/`accum_dtype`, plus `contract.reduction.acc_dtype` and
  `split_kv_accum_dtype` where present, normalized per mapping
  (`fp32->float32`, `bf16->bfloat16`, `fp16->float16`); all present source values must
  agree and equal the explicit/plan accumulator, else `ValueError`; null only for
  no-accumulation roles (source values for no-accumulation roles must be absent/null).
  Tests use real attention runtime provenance key `accum_dtype`.
- `split_policy`: explicit `SplitPolicyReadback` or built by attention-plan adapter for every
  split-capable role (`qsa.attention.*`, `gemm`, `moe.*`, `ple.gate_conv`, `hc.lowrank_mix`,
  `qsa.indexer.*`, `logp`, `lm_head`); missing raises `ValueError`. A role without split
  capability (allowed kinds exactly `{none}`) may default to disabled `none`; any other
  default is rejected.
- `requested_backend`: explicit unless recorded in dispatch provenance (recorded value must
  not be overwritten). Every adapter function accepts keyword-only `readback_domain=None`
  (`None`, `"standard_softmax"`, or `"qwen4_qsa"`), including dispatch/gemm/attention-plan
  adapters even where shorthand signatures below omit it; it is required when
  `role` starts with `qsa.` and is merged into aux as
  `attention.readback_domain="standard_softmax"` or `qsa.readback_domain="qwen4_qsa"`.
  `readback_domain="qwen4_qsa"` is rejected (`ValueError`) unless `role` starts with `qsa.`;
  strict rejects aux `qsa.readback_domain` on non-qsa roles with
  `OPERATOR_DOMAIN_MISMATCH`.
  Every adapter also accepts keyword-only `quant_scale_rounding_id=None` (including
  plan/gemm/operator-readback/semantic adapters; strict validates role/recipe
  rules; required for QSA attention/kv_quant with FP4 cache and allowed for
  `moe.experts`/`moe.shared_expert` recorded low-bit recipes). Every adapter also accepts
  keyword-only `callsite_scope="all"` (see §2.8 role/callsite rules). Every adapter also accepts
  `auxiliary_evidence=None` (scalar-only mapping, conflict-checked
  merge) and `source_producer=None`. Shared `STANDARD_ATTENTION_IDS` constant set (derived
  from contract constants in `contracts/operators/attention.py`, integration/registry IDs,
  and vLLM layouts; exported from `readback.py`) drives source-domain detection:
  - `interface` exact `{"vllm.attention.forward","megatron.attention.forward"}`;
  - `framework_layout` exact `{"vllm_paged_kv","vllm_dense_qkv_prefill",
    "megatron_sbh_zigzag_cp","megatron_thd_packed_zigzag_cp"}` or starts
    `vllm_pcp_interleaved_kv`;
  - `semantic_op == "attention"` (only when its own descriptor scope is NOT QSA-prefixed:
    QSA prefix exemption is evaluated per exact descriptor scope with the full matched field
    suffix stripped (so dotted underscore aliases such as `semantic.op` and `semantic.backend_id`
    resolve to the same scope, while a QSA-prefixed sibling sequence/list element or nested
    `semantic_instance` mapping cannot mask a separate non-QSA `semantic_op=="attention"`;
    ancestor/descendant scope merging is not used); QSA-prefixed backend_id/semantic_op/implementation_reference/
    factory_reference starts `qwen4.qsa.`/`qsa.` or semantic_op equals `qsa_attention`;
    QSA descriptors may reuse `semantic_op=="attention"` within that scope without being
    flagged, while standard descriptor IDs still flag) or contract mapping/`AttentionContract.to_dict()`
    `semantic_operator == "standard_softmax_attention"` (always standard regardless of
    descriptor prefix); `attention_backend == "flashinfer"`;
  - source is a standard `AttentionContract`;
  - identity/operator/actual_backend/kernel_id/schedule_id/`strict_core_id`/
    `attention_backend`/`requested_backend` in `STANDARD_ATTENTION_IDS` = exact contract
    core IDs (`rlkernel.attention.flash_attention4.num_splits1.v1`,
    `rlkernel.attention.rocm.aiter_ck_dense_mha.v1`,
    `rlkernel.attention.deterministic_core.v1`), schedules
    (`single_batch_flash_attention4_num_splits1`,
    `single_batch_aiter_ck_dense_mha_no_splitkv`,
    `single_batch_single_query_global_kv_blocks`,
    `single_batch_fa4_kernel_sm100_no_splitkv`,
    `rlkernel.attention.strict_ring_state.v1`), integration/CP/FlashInfer IDs
    (`rlkernel.attention.deterministic.v1`, `rlkernel.attention.reference.v1`,
    `rlkernel.attention.cp_reference`, `rlkernel_deterministic_cp_reference`,
    `deterministic_cp_fallback`, `flashinfer_qwen3_rope_paged_attention`,
    `flashinfer_layout_adapter`, `flashinfer_batch_<mode>_paged_kv` prefix
    `flashinfer_batch_`), registry IDs (`pytorch-native-attention-ws1`,
    `pytorch-native-kv-cache-attention-ws1`,
    `pytorch-deterministic-cp-attention-reference`), reference backends
    (`rlkernel.cuda.deterministic_attention`, `rlkernel.rocm.deterministic_attention`,
    `rlkernel.triton.deterministic_attention`), plus prefixes `rlkernel.cuda.attention.`,
    `rlkernel.rocm.attention.`, `pytorch-native-attention`, `flash_attention_4.`,
    `aiter.rocm.`, `flashinfer_batch_`.
  One shared detector is called by **every** adapter over its source payload; indicator
  field names (and QSA-prefix descriptor fields) are matched through the shared normalized
  dotted-path/suffix rule (`_iter_standard_attention_entries` plus
  `_descriptor_field_suffix_len`), so case, dotted-key, and nested-mapping aliases (for example `Attention_Backend`,
  `Framework_Layout`, `Semantic_Op`, `Semantic.Op`, or nested `execution.Framework_Layout`)
  are classified identically and cannot bypass the standard-vs-QSA domain check:
  dispatch scans top-level fields, `execution`, `execution.operator`,
  `execution.sequences[*].operator`, `semantic_instance`, `capability.backend_id`, and
  flattened equivalents; `operator_readback` scans `readback.backend_id` and all nested
  `readback.provenance` paths (`execution.*`, `semantic_instance.*`, `capability.*`, etc.,
  and flattened `operator_readback.provenance.*`); semantic scans `resolution.descriptor`
  (`backend_id`, `semantic_op`, `implementation_reference`), `resolution.trace`
  (`concrete_backend`, `implementation_reference`), and `instance` (`backend_id`,
  `concrete_implementation`, `factory_reference`); gemm scans `det_gemm_backend_id()`,
  explicit `kernel_id`/`schedule_id`/`requested_backend`; plan adapters scan explicit
  `actual_backend`/`kernel_id`/`schedule_id` and source plan backend/source. QSA-prefixed
  descriptors (`qwen4.qsa.*`, `qsa.*`, e.g. `qwen4.qsa.attention`, `qsa_attention`) are
  explicitly NOT standard indicators and are not misclassified by the bare
  `semantic_op=="attention"` rule; all other standard indicators (standard_softmax_attention,
  standard contract/schedule IDs, layouts, FlashInfer/CP-reference IDs, `attention_backend`)
  still apply. Every adapter also scans merged auxiliary evidence (base flattened aux plus
  caller `auxiliary_evidence`) with the same per-scope rule; aux source prefixes
  (`registry`/`vllm`/`megatron`/`vime`/`operator_readback.provenance`) are stripped before
  scope comparison, and QSA-prefixed descriptor anchors hidden inside hashed/opaque raw
  subtrees (`semantic_instance`/`deterministic_projection`/depth>=3 mappings) are lifted
  into aux keys so mixed nested/dotted encodings of one descriptor keep the raw exemption
  after flattening. Standard evidence supplied via `auxiliary_evidence` (for example
  `vllm.execution.operator.attention_backend=flashinfer`) follows the same domain decision as
  raw provenance; strict and aggregation independently reject standard-attention indicators
  anywhere in auxiliary evidence with `OPERATOR_DOMAIN_MISMATCH` for every role, including
  QSA. If any standard indicator is present, the
  adapter forces `attention.readback_domain="standard_softmax"` and raises `ValueError` for
  any `qsa.*` role (caller `readback_domain="qwen4_qsa"` cannot override); tests cover
  standard IDs/paths per adapter (dispatch, operator_readback, semantic, gemm, plan). For `qsa.*` roles,
  `readback_domain="qwen4_qsa"` and non-empty `source_producer` token matching
  `[A-Za-z0-9][A-Za-z0-9_.-]*` (non-placeholder/non-reference) are required (stored as
  `qsa.producer`; strict independently requires `qsa.producer`, and published identities
  may pin the owner-published producer value in `required_aux`); missing/contradictory
  values raise. QSA callers supply required QSA evidence keys
  (for example `qsa.domain`, `qsa.block_sparse`, `qsa.output_gate`, `qsa.indexer_required`,
  `qsa.kv_precision`) and qualified identities or validation fails closed. Missing required
  values raise `ValueError`; no placeholder/default is invented. Role,
  layer, and phase rules apply as in §2.8 (`role` may be phase-suffixed; a non-suffixed role
  uses `phase_scope="all"` unless phase partitioned via `@phase` selectors).
- `operator_backend_from_dispatch_provenance(provenance, *, role, layer_scope, phase_scope,
  platform, kernel_id, schedule_id, accumulator_dtype, split_policy,
  production_ready=None, reference_only=None, requested_backend=None,
  fallback_reason=None, provenance_source=None, target=None,
  quant_scale_rounding_id=None, auxiliary_evidence=None)`: reads registry/vLLM/Megatron provenance;
  `provenance_source` explicit wins; otherwise inference rules are evaluated:
  - `registry` when top-level `capability` and `contract` mappings exist with `actual_backend`;
  - `vllm` when `interface` is a string starting `vllm.`;
  - `megatron` when `interface` starts `megatron.`;
  - `vime` when `interface == "vime.selected_logprob_provider"`, or top-level `provider`
    mapping is present with `linear_logp`/`provider` keys, or the payload is a direct Vime
    provider result: top-level `capability`, `contract`, `actual_backend` mappings/scalars
    together with any of top-level `request`, `execution`, `cp_row_ownership`,
    `token_row_ownership`, `num_vocab_tiles` (real `logp.py`/`linear_logp_provider.py`
    shapes).
  Evaluate all rules; exactly one match uses that source, while more than one match (for
  example non-strict vLLM logp provenance containing both `capability`/`contract` and a
  `vllm.*` interface, or direct Vime ProviderResult provenance matching both `registry` and
  `vime`) raises `ValueError` requiring explicit `provenance_source` (direct Vime
  ProviderResult callers must pass `provenance_source="vime"`), as does no match;
  missing/ambiguous raises; valid `{"registry","vllm","megatron","vime"}` recorded as
  `dispatch.provenance_source`. Aux prefix is `registry.`/`vllm.`/`megatron.`/`vime.`
  accordingly. `requested_backend` override allowed only when provenance lacks it (or
  matches), never overwrites recorded value; capability cross-check and
  `implementation_kind`; absent capability and non-reference entries require explicit
  flags; extracts platform/runtime_platform. Real vLLM/Megatron/registry provenance shapes
  use a shared deterministic extractor/flattener:
  - Actual-backend selection and conflict checks (selected path recorded as
    `dispatch.actual_backend_source`): same-level direct evidence is collected from
    top-level `actual_backend` (registry dispatch), `execution.operator.actual_backend`,
    Megatron packed `execution.sequences[*].operator.actual_backend` (absent/empty sequences
    or all sequence mappings lacking `operator.actual_backend` fall through; any present
    entry requires all present and equal; partial/conflicting values raise `ValueError`),
    mapping `operator.actual_backend`, and `capability.backend_id`; all present direct
    values must agree regardless of which is selected, so a higher-priority field cannot
    hide a conflicting nested/sequence backend. `execution.actual_backend` is the sole
    wrapper-level field: it may legitimately differ from component evidence (vLLM FFN
    composite `det_gemm_swiglu` wrapping component `det_gemm.sm90.v1`, or packed attention
    wrapper vs per-sequence core), but wrapper and gemm component (`gemm_backend`/
    `execution.gemm_backend`, which must agree with each other) must be non-reference and
    non-placeholder; `core_actual_backends` rows must form a consistent non-reference list;
    for `gemm`/`moe.experts`/`moe.shared_expert` component evidence must also agree with
    same-level direct evidence. Selection precedence: top-level `actual_backend` >
    `execution.operator.actual_backend` > packed sequence backend > role-aware:
    for `gemm`/`moe.experts`/`moe.shared_expert` roles, `execution.gemm_backend` >
    `gemm_backend` > `execution.actual_backend`; for all other roles,
    `execution.actual_backend` > `operator.actual_backend` > `execution.gemm_backend` >
    `gemm_backend`; then
    `capability.backend_id` > scalar `execution.operator` > scalar `operator` >
    `semantic_instance.backend_id` > readback `backend_id`. Record-identity fallbacks
    (`semantic_instance.backend_id`, `backend_id`, `readback.backend_id`) are collected
    together and must agree or extraction raises `ValueError`. Scalar
    `execution.operator`/`operator` evidence is always blank/reference-like/placeholder
    checked even when higher-precedence direct evidence exists, and compares for equality
    only against its same-slot `operator.actual_backend`/
    `execution.operator.actual_backend` mapping plus other scalar alias occurrences; it is
    not forced equal to nested component or wrapper evidence (real vLLM/Megatron top-level
    wrapper scalar `operator` IDs differ from nested `execution.gemm_backend`/
    `execution.operator.actual_backend`/`execution.actual_backend`). The wrapper
    `execution.actual_backend` is present-path gated and only requires non-reference/
    non-placeholder identity. This makes vLLM FFN `gemm`
    roles record component `det_gemm` (`execution.gemm_backend`) rather than the composite
    `execution.actual_backend` (`rlkernel.<platform>.det_gemm_swiglu`), while attention
    roles use nested core `execution.operator.actual_backend`; wrapper scalar `operator` IDs
    never override an available nested execution backend. Packed
    `execution.sequences[*].operator` mappings are also inspected for completeness,
    reference/placeholder backend identity, `core_actual_backends` consistency/reference
    checks, phase markers (shared phase attestation rules), and topology fields consistent
    with outer execution evidence (lifted into aux for strict topology comparison as above);
    non-reference nested component `actual_backend`/`backend_id` paths remain component
    scoped while any reference/placeholder value fails closed. Both dispatch and
    OperatorReadback adapters semantically scan nested mappings (including maps that
    flattening would hash to `_sha256`) for `actual_backend`/`gemm_backend`/`backend_id`
    and semantic `implementation_reference`/`concrete_implementation`/`factory_reference`/
    `concrete_backend` reference or placeholder values (non-reference raw module paths
    remain allowed), nested `capability.implementation_kind` (non-top-level non-production
    kinds such as `reference` fail closed; top-level capability kind is resolved into entry
    flags and may not contradict explicit/source flags; capability mapping/field keys are
    normalized by strip/lowercase), non-mapping `capability`, duplicate capability fields,
    and `core_actual_backends` conflicts before hashing (including nested
    `semantic_instance`/`deterministic_projection` descriptors for backend identity
    reference checks while their raw mappings remain hashed for aux). Both adapters apply
    the same `capability.implementation_kind` flag resolution. Capability field keys are
    normalized in the actual-backend extractor as well, so a conflicting normalized
    `Backend_ID` (including nested/dotted capability paths and list containers) cannot
    bypass same-level direct backend agreement, and direct aux backend/flag/capability-tail
    matching is strip/lowercase normalized in strict. Field-name normalization and dotted
    path extraction are shared helpers in `readback.py` (`normalize_field_segments`,
    `normalize_field_key`, `collect_dotted_path_evidence`) reused by raw provenance
    extraction, serialized/readback validation, `OperatorReadback`, and aggregation
    prechecks. Source kernel/schedule/accumulator cross-checks, platform/target/
    requested-backend extraction, capability fields, and legacy scalar/`core_actual_backends`
    backend extraction use the same normalized nested/dotted path traversal
    (`iter_normalized_mapping_entries`), so case/dotted/nested aliases (including
    `Accumulator_Dtype`, `execution.operator.kernel_id`, `contract.Reduction.Acc_Dtype`,
    `Requested_Backend`, `execution.Platform`, and alias `core_actual_backends` maps) are
    cross-checked identically and conflicts fail closed; PCP execution metadata extraction
    and dispatch-source inference likewise accept normalized case/dotted aliases. Empty dotted path segments (for
    example `operator..actual_backend`, `actual..backend_id`, `dispatch..attention_phase`)
    fail closed in raw provenance, serialized strict aux, and aggregation prechecks. Packed
    `execution.sequences[*].operator.actual_backend` extraction uses the
    same normalized dotted-path rule, so sequence-level dotted keys
    (`"operator.actual_backend"`), case aliases (`"Actual_Backend"`/`"OPERATOR"`), direct
    sequence backend aliases, and standard-plus-alias conflicts all agree/fail closed
    across the dispatch and `OperatorReadback` adapters. Malformed dotted-suffix backend/
    semantic evidence paths (for example `backend_id.note`, `operator.actual_backend.note`,
    `implementation_reference.note`, `core_actual_backends.note`) fail closed in both raw
    adapters and strict auxiliary validation, and all `core_actual_backends` occurrences
    (outer, sequence, nested hashed maps, and serialized aux) must agree across occurrences
    or fail closed as conflicting evidence. Backend/capability evidence and source
    flags inside list containers are traversed (dotted path segments included), malformed
    dotted-suffix semantic paths (for example `backend_id.note`,
    `operator.actual_backend.note`, `capability.implementation_kind.note`, or
    `production_ready.note`) fail closed in adapters and strict aux, and
    mapping-valued `production_ready`/`reference_only` source flags fail closed as non-bool
    (strict also rejects nested flag-subtree aux). Source production/reference
    evidence (`production_ready`/`reference_only` bool keys found recursively in
    provenance, including dotted keys whose final segment is the flag name) must agree and
    be bool (conflicts/non-bool raise `ValueError`); explicit
    flags and capability-derived flags may not contradict source flags (dispatch and
    OperatorReadback adapters). Dotted semantic keys are inspected before flattening can
    hash them: truthy `profile_only` anywhere (any dotted segment) raises `ValueError` as
    it is not real execution evidence, and dotted backend evidence conflicts fail closed;
    strict also fails closed on truthy
    `profile_only` aux, source `production_ready=false`/`reference_only=true` aux
    (`OPERATOR_NOT_PRODUCTION_READY`/`OPERATOR_REFERENCE_ONLY`), and contradictory
    flattened actual backend aux evidence (`OPERATOR_REFERENCE_ONLY`/
    `OPERATOR_POLICY_MISMATCH`/`OPERATOR_PLACEHOLDER`) while allowing a non-reference
    `execution.actual_backend` wrapper to differ. Known same-level direct aux paths must
    equal entry `actual_backend`; nested/component `actual_backend`/`backend_id` paths and
    `operator_readback.backend_id` must be non-reference/non-placeholder (readback
    `backend_id` reference also raises at the adapter), flattened
    `core_actual_backends` JSON lists must be non-conflicting and non-reference, and aux
    keys carrying `semantic_instance` backend evidence are not exempt from reference/
    placeholder checks. `kernel_id`/`schedule_id` remain
    explicit required args; platform explicit cross-checked against top-level `platform`/
    `runtime_platform` and nested `execution.runtime_platform`; requested explicit or
    recorded provenance `requested_backend` (never overwritten). Target extraction paths
    are top-level `target`, `execution.target`, `execution.provider_target`,
    `provider.target`, `linear_logp.target`, `semantic_instance.target`, and
    `execution.semantic_instance.target` (the semantic_instance target is extracted before
    semantic_instance hashing on flatten); all present string values must agree and
    equal explicit keyword-only `target` when supplied, otherwise `ValueError`; the agreed
    value is recorded as aux `dispatch.target` (absent if no source value and explicit
    target None). Strict cross-checks route-target aux keys through the closed allowlist
    (exact `dispatch.target`, `semantic.target`, `operator_readback.target`; relative
    target paths `target`, `execution.target`, `execution.provider_target`,
    `provider.target`, `linear_logp.target`, `semantic_instance.target`,
    `execution.semantic_instance.target` under prefixes `operator_readback.provenance`,
    `registry`, `vllm`, `megatron`, `vime` or bare); unrelated suffixes such as
    `metrics.target` are not route evidence. Mismatch or any target on standalone emits
    `OPERATOR_ROUTE_MISMATCH`.
  - Fallback scan over original nested provenance (mappings and lists) uses the same shared
    key classification/false-like vocabulary as aux validation: policy/negation whitelist
    keys are exempt from direct assertions (children still recursively scanned); other
    `fallback`-token keys are reason keys when their final token is `reason`/`reasons`
    (collecting nested reason/message/error/detail/cause strings or canonical JSON into the
    sorted/deduplicated reason set) and occurrence keys otherwise (true bool, non-zero
    number, non-empty container, or non-blank non-false-like text). False-like text uses
    the shared `FALSE_LIKE_TEXT` set (`""`, `false`, `0`, `no`, `off`, `none`, `null`,
    `nil`, `n/a`, `na`, `disabled`, `disable`, `unused`, `not_used`, `never`,
    `not_applicable`, `[]`, `{}`); empty reason lists are omitted on flatten. A non-empty explicit
    `fallback_reason` sets fallback true and contributes its reason even when the nested scan
    found no fallback (empty/whitespace explicit reason raises `ValueError`); reasons are
    collected from nested `fallback_reason`/`fallback_reasons`, explicit `fallback_reason`,
    or (for registry dispatch) top-level `prior_rejections` list when fallback true; if
    fallback true and no reason is available raise `ValueError`. `prior_rejections` are also
    mapped to entry `prior_rejections` (sorted unique; entries must be non-blank strings)
    regardless of fallback. Registry
    `capability.implementation_kind` maps production/reference/deterministic to flags;
    explicit flags may not contradict.
  - Deterministic total flattening into scalar aux (prefix `vllm.`/`megatron.`/`vime.`) is defined
    per-child: `flatten(path, value, depth)` with root mapping depth 0, child mapping depth+1.
    `None` -> omit key; bool -> `"true"/"false"`; int decimal; float canonical JSON string;
    enum `.value`; non-empty printable-ASCII string as-is; empty/non-ASCII string as
    canonical ASCII-escaped JSON string, except an empty string at a `fallback_reason`/
    `fallback_reasons` tail is omitted like an empty reason list; empty mapping -> omit key.
    List/tuple elements that are `None` are scalar elements and encode as JSON `null` (for
    example `[None, None]` -> `"[null,null]"`). Mapping at `path`:
    if its last segment is `semantic_instance` or `deterministic_projection` -> hash raw
    mapping to `<path>_sha256`; else if depth < 3 and every key matches `[A-Za-z0-9_]+` ->
    recurse per child using `<path>.<key>`; else hash raw mapping to `<path>_sha256`.
    List/tuple at `path`: if last segment is `sequences` -> hash raw list to `<path>_sha256`
    (even when empty); else if empty and the dotted tail is `fallback_reason` or
    `fallback_reasons` -> omit key; else if every element is scalar (including `None`
    elements, which encode as JSON `null`, and an empty list/tuple for all other keys, which
    emits `"[]"`) -> compact canonical JSON array string; else hash raw list/tuple to
    `<path>_sha256`. Hashes are lowercase 64-hex
    SHA-256 of canonical JSON of raw value. For `provenance_source="registry"`, top-level
    mappings `capability` and `contract` are always hashed to `registry.capability_sha256`/
    `registry.contract_sha256`. Worked examples below are illustrative (not exhaustive
    exact key sets; tests derive expected aux from the total rule, including real extra
    keys such as `backend_enum`, `framework_layout`, `tp_world_size`,
    `runtime_platform`, `gate_up_projection`, `triton_used`):
    vLLM attention (`provenance_source="vllm"`): `vllm.interface="vllm.attention.forward"`,
    `vllm.operator`, `vllm.fallback`, `vllm.semantic_instance_sha256`,
    `vllm.execution.framework_layout="vllm_paged_kv"`,
    `vllm.execution.operator.actual_backend`,
    `vllm.execution.captured_attention_phases='["decode","prefill"]'` (no
    `vllm.execution.sequences_sha256` in vLLM attention).
    vLLM FFN (`interface="vllm.qwen3.mlp.forward"`): `vllm.execution.actual_backend`
    (composite), `vllm.execution.gemm_backend` (component authoritative for gemm roles),
    `vllm.execution.deterministic_all_reduce_backend`.
    Megatron (`provenance_source="megatron"`): `megatron.interface`,
    `megatron.operator`, `megatron.fallback`, `megatron.semantic_instance_sha256`,
    `megatron.execution.framework_layout`, `megatron.execution.triton_used`,
    `megatron.execution.deterministic_projection_sha256`, and only for packed batches
    `megatron.execution.sequences_sha256`. Depth counting is explicit: root depth 0,
    `provider`/`execution` depth 1, `contract`/`operator` depth 2, `sharding` depth 3 ->
    mapping at depth 3 hashed whole, so vIME logp provider provenance emits
    `vime.provider.contract.sharding_sha256` (not individual `vocab_shard_bounds`); depth 2
    scalar children (for example `execution.operator.actual_backend`) are emitted.
    Registry (`provenance_source="registry"`): `registry.requested_backend`,
    `registry.actual_backend`, `registry.platform`, `registry.fallback`,
    `registry.prior_rejections` (JSON array string), `registry.capability_sha256`,
    `registry.contract_sha256`, `dispatch.actual_backend_source="actual_backend"`.
    vIME logp (`provenance_source="vime"`): real `MegatronLogpOperator` provenance contains
    `provider` and `linear_logp` (no `semantic_instance`), flattened under `vime.provider.*`
    and `vime.linear_logp.*` per depth rules (for example
    `vime.provider.contract.sharding_sha256`); direct Vime `ProviderResult` provenance
    (`capability`/`contract`/`actual_backend` with `request`/`execution`/`cp_row_ownership`/
    `token_row_ownership`/`num_vocab_tiles`, no interface) matches both `registry` and
    `vime` inference, so callers must pass explicit `provenance_source="vime"`, and it
    flattens under `vime.*` (for example `vime.capability.backend_id`,
    `vime.execution.role`, `vime.request.tp_world_size`,
    `vime.num_vocab_tiles`, `vime.cp_row_ownership.layout`; ProviderResult/LinearLogpResult
    dataclass field `contract_id` is outside `.provenance` and is not flattened unless
    caller passes it explicitly as auxiliary evidence). The strict linear `_provider_impl`
    branch in `integrations/orchestrators/vime/providers/linear_logp_provider.py` builds
    provenance from `linear_logp.provenance` plus `execution`/`request` and may lack
    top-level `capability`/`contract`/`interface`/`provider`; it matches none of the
    inference rules and requires explicit `provenance_source="vime"` (flattened under
    `vime.*`).
    Any flattened-path collision (with another flattened path or caller aux) raises
    `ValueError`; unsupported Python types raise `ValueError`.
  - Platform/phase attestation paths are pinned for framework provenance. Platform:
    top-level `platform`/`runtime_platform` and nested `execution.runtime_platform` when
    present are all compared to explicit `platform`; any mismatch raises `ValueError`/emits
    `OPERATOR_PLATFORM_MISMATCH`. Phase-attestation rules are pinned for
    dispatch-provenance payloads and apply when
    `operator_backend_from_dispatch_provenance` extracts source provenance.
    `operator_backend_from_operator_readback` also inspects source provenance with the
    shared phase rules in optional-marker mode: provenance without any phase marker is
    accepted on explicit `phase_scope` (generic readback), while presence of any scalar
    phase marker/captured phases/chunked/count/PCP marker is validated against
    `phase_scope`; contradiction, mixed/unknown values, or ambiguous multi-captured markers
    raise `ValueError` (prefill/chunked chunked attestation is optional in this mode when
    absent but checked when present). It does not fabricate `dispatch.*` keys; source
    markers are flattened under `operator_readback.provenance.*`.
    `operator_backend_from_gemm_backend`, `operator_backend_from_attention_plan`,
    `operator_backend_from_semantic_instance`, and direct entries use explicit
    `phase_scope`/selector rules only and do not inspect source phase markers.
    Scalar phase markers (each top-level or under `execution.`; `attention_mode` also under
    `execution.operator`): `attention_phase`, `attention_mode`, `mode` (decode only),
    `prefill_request_count`, `decode_request_count`, `chunked_prefill_attested`,
    `captured_attention_phases`; map exact values `prefill`/`decode`/`chunked_prefill` only
    (unknown/ambiguous/mixed raises; `attention_mode` maps to
    `dispatch.attention_phase=p`). `framework_layout` is a layout/PCP indicator, not a scalar
    phase marker: real values include `vllm_paged_kv`, `vllm_dense_qkv_prefill`,
    `vllm_tensor_parallel`, `megatron_sbh_zigzag_cp`, `megatron_thd_packed_zigzag_cp`; only
    `vllm_pcp_interleaved_kv` is a phase-relevant PCP trigger, while other layout strings are
    recorded and are never phase errors, and phase-agnostic entries do not reject
    `framework_layout`. PCP detection: `framework_layout=="vllm_pcp_interleaved_kv"`
    or `attention_phase=="pcp"` or `"pcp"` in `captured_attention_phases`; PCP provenance
    requires an explicit inner `attention_phase` in `{"decode","prefill","chunked_prefill"}`
    matching phase_scope plus nested PCP metadata, else raises `ValueError` (mixed
    pcp/decode payloads without inner phase fail closed). Exact PCP metadata keys (all
    required when PCP marker present): `execution.cp_world_size` positive int,
    `execution.cp_rank` int in `[0,cp_world_size)`, `execution.kv_storage=="token_sharded"`,
    `execution.attention_queries=="disjoint_cp_partitions"`,
    `execution.attention_merge=="rank_ordered_output_gather_no_reduction"`; missing/conflict
    raises `ValueError`. Phase-scoped dispatch-provenance entries
    (`phase_scope="phase:<p>"`; phase-suffixed `all` forbidden) require explicit
    `attention_phase == p` (or `mode=="decode"` for decode), or explicit
    `attention_mode == p` (FlashInfer/VIME providers emit `attention_mode`; it maps to
    `dispatch.attention_phase=p`); PCP inner phase still requires explicit
    `attention_phase`; prefill/chunked also require `chunked_prefill_attested`
    `"false"`/`"true"` matching `prefill`/`chunked_prefill`. `attention_mode=="pcp"` is
    rejected (PCP detection uses `attention_phase`/`framework_layout`/captured pcp only).
    Only `operator_backend_from_dispatch_provenance` records attestation aux
    `dispatch.attention_phase` and `dispatch.chunked_prefill_attested` (for prefill/chunked),
    plus `dispatch.pcp_*` keys when PCP. Non-dispatch adapters (including
    `operator_backend_from_operator_readback`, gemm, attention-plan, semantic) and direct
    entries do not fabricate these keys and are accepted on explicit `phase_scope` without
    them.
    Strict validator re-checks dispatch phase aux on entries carrying
    `dispatch.attention_phase`, `dispatch.chunked_prefill_attested`, `dispatch.pcp_*`, or
    `dispatch.provenance_source`: phase-scoped values must match `phase_scope` (and chunked
    attestation); phase-agnostic entries may carry `dispatch.provenance_source` but none of
    the single-phase dispatch keys. It also re-checks flattened non-dispatch phase markers
    (aux keys whose path is a bare marker or under `<source>`/`operator_readback.provenance`
    after any depth without non-phase segments such as `request`/`config`/`contract`/
    `split`/`capability`, with `.mode` only on `provenance`/`execution`/`execution.operator`
    paths, for marker tails `attention_phase`/`attention_mode`/`mode`/
    `prefill_request_count`/`decode_request_count`/`chunked_prefill_attested`/
    `captured_attention_phases`): on phase-scoped entries markers must be non-mixed/known
    and match `phase_scope`/chunked/captured/count rules (`OPERATOR_PHASE_MISMATCH`), and
    `captured_attention_phases` with multiple phases requires a matching explicit phase
    marker (and each individual captured source must include it), matching raw adapter
    semantics; on phase-agnostic entries non-default
    single-phase markers are rejected (zero counts and `[]` captured are default no-ops).
    Non-phase `.mode` keys outside those paths (for example `split_kv.mode`,
    `request.mode`, or `contract.split_kv.mode`) are not phase markers. Adapters recursively
    inspect nested phase markers inside mappings that flattening would hash (including
    nested `sequences` containers and dotted source keys, while skipping requested/config
    and split subtrees), validate `captured_attention_phases` per source so one sequence
    cannot mask another sequence's conflicting phase list, and only treat `mode` as a phase
    marker on pinned paths (`provenance` top-level, `execution`, `execution.operator`, or
    sequence `operator`), ignoring unrelated nested/sequence metadata modes. Dispatch and
    OperatorReadback adapters also pre-validate the phase rules on the entry/aux they are
    about to emit so a raw payload cannot be accepted while its serialized record fails
    strict phase validation (for example a sequence-local explicit marker hidden behind
    `sequences_sha256` is rejected by readback, while dispatch's canonical
    `dispatch.attention_phase` attestation satisfies the same captured multi-phase rule);
    strict normalized dispatch marker/phase/PCP paths are case-insensitive
    (`dispatch.Attention_Phase`/`dispatch.PCP_*` are validated like canonical lowercase
    keys), `pcp` entries in `captured_attention_phases` require PCP auxiliary attestation,
    and uppercase default no-op markers (`CAPTURED_ATTENTION_PHASES=[]`,
    `PREFILL_REQUEST_COUNT=0`) remain accepted on phase-agnostic entries. Entries with no
    phase markers at all are accepted on explicit `phase_scope`; PCP metadata is validated and
    `dispatch.pcp_cp_world_size`/`cp_rank` must match topology CP axis. Missing/ambiguous
    marker, `mode/attention_phase/attention_mode="mixed"`, both
    `prefill_request_count>0` and `decode_request_count>0`, `decode` with
    `prefill_request_count>0`, `prefill`/`chunked_prefill` with `decode_request_count>0`,
    or `captured_attention_phases` with multiple phases and no matching explicit inner
    phase raises `ValueError`. Non-suffixed `phase_scope="all"` entries built from
    framework provenance require phase-agnostic provenance: they reject
    mixed/pcp-without-inner/unknown markers and raise if single-phase attestation markers
    (`attention_phase`, `attention_mode`, `mode`, `prefill_request_count`,
    `decode_request_count`, `chunked_prefill_attested`, per-phase/single-phase
    `captured_attention_phases`) are present, directing callers to emit `@phase` entries
    instead; zero `prefill_request_count`/`decode_request_count` values and empty
    `captured_attention_phases` arrays are default/no-op markers and are accepted on
    phase-agnostic entries; `framework_layout` is not a phase marker and is not rejected
    here. Current vLLM/Megatron provenance exposes `attention_phase`/
    `prefill_request_count` only on some ROCm paths; dense/non-ROCm and `pcp` payloads lack
    complete phase attestation and/or nested execution backend evidence, so those shapes
    fail closed for phase-scoped dispatch entries until QW4-34/48/50 expose complete markers
    and backend fields.
- `operator_backend_from_operator_readback(readback, *, role, layer_scope, phase_scope,
  platform, kernel_id, schedule_id, accumulator_dtype, split_policy, requested_backend,
  production_ready=None, reference_only=None, readback_domain=None,
  quant_scale_rounding_id=None, fallback_reason=None, auxiliary_evidence=None)`: accepted
  object is `integrations/common/runtime.py:OperatorReadback` or duck-typed Protocol with
  exact attributes `framework`, `target`, `module`, `case_id`, `implementation`,
  `backend_id`, `call_count`, `execution_mode`, `provenance` (mapping). Requires
  `call_count > 0`; `implementation` in `{"rl_kernel","production"}`. Actual backend uses
  the shared role-aware precedence extractor on `readback.provenance` (same ordering and
  gemm/moe exception as dispatch: top-level `actual_backend`, execution/operator nested
  paths, for `gemm`/`moe.experts`/`moe.shared_expert` `execution.gemm_backend` >
  `gemm_backend` > `execution.actual_backend`; otherwise `execution.actual_backend` >
  `operator.actual_backend` > `gemm_backend`; then `capability.backend_id`, scalar
  fallbacks, `semantic_instance.backend_id`), then `readback.backend_id`; exact aux keys
  `operator_readback.actual_backend_source`, `operator_readback.actual_backend`,
  `operator_readback.backend_id` record source and IDs. Fallback uses the shared nested
  scan over provenance;
  reasons extracted from nested `fallback_reason`/`fallback_reasons`, `prior_rejections`,
  or explicit `fallback_reason` (a non-empty explicit reason sets fallback true even when
  nested scan is false; `prior_rejections` contributes to `fallback_reasons` only when
  fallback is true and otherwise only populates entry `prior_rejections` (sorted unique);
  if fallback true and no reason, raise `ValueError`). The adapter runs the shared target
  extractor (including `semantic_instance.target`) over provenance and requires any
  extracted target to equal `readback.target`, else `ValueError`. Provenance flattened by
  the shared scalar-only rules under
  `operator_readback.provenance.*` with hash rules for structured subfields.
  Route metadata recorded in aux (`operator_readback.implementation`,
  `.framework`, `.target`, `.module`, `.case_id`, `.execution_mode`, `.backend_id`); QW4-39
  strict requires implementation `"rl_kernel"` (implementation `"production"` / framework-
  native route emits `OPERATOR_ROUTE_MISMATCH`; absent key means not integration readback).
  Route target cross-check: strict checks route-target aux keys from the closed route-target
  allowlist (including `operator_readback.target` and allowed flattened provenance target
  paths such as `operator_readback.provenance.linear_logp.target`, not unrelated suffixes
  like `metrics.target`) against
  record `execution_side` for `training`/`rollout`; any target on a `standalone` record emits
  `OPERATOR_ROUTE_MISMATCH`. Flag mapping has no
  capability consultation: if shared classifier marks actual backend/kernel/schedule
  reference-like, flags are forced `reference_only=True, production_ready=False` and any
  contradictory explicit flag raises `ValueError`; otherwise both `production_ready` and
  `reference_only` are required explicit arguments (missing raises). `platform` and
  `requested_backend` are explicit and cross-checked against provenance (recorded
  `requested_backend` at top-level/`execution`/`execution.operator` must agree and must
  equal the explicit value, never overwritten); `readback_domain` rules apply for qsa
  roles. Fail closed on missing fields.
- `operator_backend_from_gemm_backend`: lazily calls `det_gemm_backend_id()` /
  `det_gemm_fallback_reason()`; caller supplies explicit role/scope/phase/platform/kernel_id/
  schedule_id/accumulator_dtype/split_policy/requested_backend/fallback/fallback_reasons,
  keyword-only `quant_scale_rounding_id=None` (for recipe-bearing
  `moe.experts`/`moe.shared_expert` roles), and keyword-only
  `production_ready`/`reference_only` (same classifier rule: reference-like
  forces reference flags; otherwise both explicit required; no defaults). Semantics honor
  repo fallback signal: `det_gemm_backend_id()` returns the actual backend
  (`rlkernel.det_gemm.sm90.v1`, `rlkernel.det_gemm.cublaslt_nosplitk.v1`, ROCm
  `MFMA_GEMM_CONTRACT_ID`/`rlkernel.det_gemm.triton_tree_rocm.v1`); when
  `det_gemm_fallback_reason()` is non-None, entry `fallback=True` and
  `fallback_reasons` includes that exact reason (callers cannot clear it); strict rejects
  `OPERATOR_FALLBACK`. Thus default CUDA auto without the cuBLASLt startup contract reports
  fallback true (matching repo route reporting) and cannot pass strict; strict runs require
  explicit `RL_KERNEL_DET_GEMM_BACKEND=sm90` or configured `cublaslt_nosplitk` (or ROCm
  equivalents) so `det_gemm_fallback_reason()` is None. If helper reason is None, explicit
  `fallback` may still mark other failures; explicit fallback true requires
  `fallback_reasons`; actual non-qualified ID fails. When actual backend is
  `rlkernel.det_gemm.cublaslt_nosplitk.v1`, adapter verifies the startup contract via
  injectable `gemm_contract_probe` (default checks `CUBLAS_WORKSPACE_CONFIG==":16:8"`,
  `CUBLASLT_WORKSPACE_SIZE=="1"`, CUDA available, current device compute capability major
  == 9); unconfigured explicit `RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk` raises
  `ValueError` (not fallback-free production evidence); configured probe passes. When
  actual backend is `rlkernel.det_gemm.sm90.v1`, adapter verifies extension availability via
  injectable `gemm_sm90_probe` (default lazily imports
  `rl_engine.backends.extension` and resolves
  `marker = getattr(extension._C, "det_gemm_sm90_compiled", None)` with
  `extension._C` possibly `None`, requiring
  `extension._EXT_AVAILABLE and callable(marker) and marker()`, exactly mirroring
  `_require_sm90_backend`; it never accesses top-level `rl_engine._C` directly); unavailable
  extension raises `ValueError` (no fake production evidence); tests inject probe
  true/false. When actual backend is
  `MFMA_GEMM_CONTRACT_ID`, adapter verifies ROCm MFMA qualification via injectable
  `gemm_rocm_mfma_probe` (default lazily checks `torch.cuda.is_available()` and current
  device architecture `gfx942` using the same `_device_arch` predicate as
  `_mfma_supported`, and `det_gemm_backend()=="triton_mfma"`); unavailable/unqualified
  raises `ValueError`; tests inject true/false. `rlkernel.det_gemm.triton_tree_rocm.v1`
  requires no extra probe (observed backend is recorded; qualification is via
  platform identity catalog/split allowlist). Requested backend explicit recorded but does
  not change actual; tests monkeypatch env/helpers/probes for default-auto fallback,
  explicit sm90 configured/unconfigured, configured/unconfigured cublaslt, and ROCm MFMA
  probe configured/unconfigured.
- `operator_backend_from_attention_plan`: on Qwen4 accepts only
  `qsa.attention.prefill`/`qsa.attention.decode` (other roles raise); explicit
  role/scope/phase/requested_backend/platform/kernel_id/schedule_id/**actual_backend** args,
  keyword-only `accumulator_dtype=None`, `quant_scale_rounding_id=None` (required value
  for NVFP4 QSA attention; strict validates against cache/role), and keyword-only
  `production_ready`/`reference_only` required for all plans (missing
  raises `ValueError`; no defaults). `accumulator_dtype` is plan `acc_dtype` normalized
  (`fp32->float32`); if explicit is supplied it must normalize equal to plan `acc_dtype`
  else `ValueError`. `actual_backend` is the explicit runtime backend,
  distinct from the split-plan `backend` field (which is split-plan-specific and omitted
  for kind none); the shared classifier applies: reference-like actual_backend forces
  reference flags (contradictory explicit flags raise), otherwise explicit flags required.
  Optional keyword-only `expected_fallback: bool | None = None`: if supplied and unequal to
  plan.fallback raises `ValueError` (adapter-only check; no serialized expected_fallback
  field exists, so the validator has no corresponding issue). Plan fallback/reason are
  authoritative for split and entry fallback fields (no caller override). Requires
  actual_mode not None. Split-kind
  mapping: `split_kind="none"` iff `requested_mode` and `actual_mode` are both `disabled`
  and `fallback` is False (then `splits=1`, boundaries/total_units/source/merge_order/
  downcast_at None, and `split.plan_backend` omitted from aux as `none` requires); otherwise
  `split_kind="kv_tokens"` with plan boundaries (`boundaries[0][0]==0`,
  `total_units=boundaries[-1][1]` required), merge_order/downcast_at/source/backend, and
  requested/actual modes/sizes/splits from the plan. Accumulator is plan `acc_dtype`
  normalized (`fp32->float32`), cross-checked against explicit `accumulator_dtype` when
  supplied. It produces single-plan mode only;
  active `kv_tokens` at CP>1/SP>1 is rejected by the validator (`PROFILE_UNSUPPORTED_V1`;
  plan-set/SP-extended evidence deferred). For non-none plans propagates
  `fallback`/`fallback_reason` into both `split_policy` (`fallback_reasons` tuple) and the
  entry (`fallback_reasons` union, sorted), records `split.plan_backend` in auxiliary
  evidence (fallback plans record reference/unqualified diagnostic values too), and
  raises `ValueError` on plan/entry constructor disagreement before a record exists. If `plan.fallback is True`, the adapter constructs a
  diagnostic fallback entry (fallback true; reference/unqualified plan backend/source
  allowed; strict emits primary `OPERATOR_FALLBACK`). If `plan.fallback is False` and kind
  non-none, reference-like/placeholder/forbidden or not-qualified plan backend or
  reference/placeholder source raises `ValueError` before construction; adapter also raises
  when split-plan backend allowlist is empty/lacks platform entry, while validator reports
  `PROFILE_UNSUPPORTED_V1`/`OPERATOR_SPLIT_MISMATCH` for constructed/serialized entries.
  Disabled non-fallback plans construct strict-eligible kind-none entries with no split aux
  evidence.
- `operator_backend_from_semantic_instance(resolution, instance, *, role, layer_scope,
  phase_scope, platform, kernel_id, schedule_id, accumulator_dtype, split_policy,
  requested_backend, production_ready=None, reference_only=None, readback_domain=None,
  quant_scale_rounding_id=None, auxiliary_evidence=None)`: accepted objects are
  `semantic_registry.OperatorResolution` and `OperatorInstanceProvenance` (or exact
  attribute Protocols). Requires `resolution.strict is True`, `resolution.trace.strict is
  True`, `resolution.trace.status == "resolved"`, `resolution.trace.semantic_op ==
  resolution.descriptor.semantic_op`, `resolution.trace.concrete_backend ==
  resolution.descriptor.backend_id == instance.backend_id`,
  `resolution.trace.descriptor_fingerprint ==
  resolution.descriptor.descriptor_fingerprint == instance.descriptor_fingerprint`,
  `resolution.trace.implementation_reference ==
  resolution.descriptor.implementation_reference == instance.factory_reference`,
  `instance.semantic_op == resolution.descriptor.semantic_op`, `resolution.trace.target ==
  resolution.target == instance.target`, and non-empty SHA-256-shaped
  `instance.implementation_fingerprint`/`instance_fingerprint`.
  Actual backend = `instance.backend_id`; concrete implementation =
  `instance.concrete_implementation`. Exact aux keys (scalar strings; fingerprints lowercase
  64-hex, paths/IDs raw strings): `semantic.backend_id`, `semantic.semantic_op`,
  `semantic.concrete_implementation`, `semantic.implementation_reference`,
  `semantic.descriptor_fingerprint`, `semantic.implementation_fingerprint`,
  `semantic.instance_fingerprint`, `semantic.requested_backend`, `semantic.target`
  (strict cross-checks route-target aux keys in the closed allowlist, including
  `semantic.target`, `operator_readback.target`, and allowed flattened target paths, against
  `execution_side` for training/rollout; any target on standalone emits
  `OPERATOR_ROUTE_MISMATCH`). Fallback/prior:
  `fallback = bool(trace.fallback_attempts)`; `prior_rejections =
  sorted(set(trace.fallback_attempts))`; `fallback_reasons =
  tuple(sorted({f"semantic_resolution_fallback:{a}" for a in trace.fallback_attempts}))`;
  strict rejects fallback. Flag mapping via the shared classifier over actual backend,
  concrete implementation, implementation reference, kernel_id, and schedule_id (no
  substring rules; raw paths in aux classified by tokens only, not raw-path predicate):
  semantic_registry concrete implementation paths without deny tokens do not force
  reference; if any field has reference deny tokens or actual backend is reference-like,
  flags are forced `reference_only=True, production_ready=False` and contradictory explicit
  flags raise `ValueError`; otherwise both flags are required explicit arguments.
  Explicit `requested_backend` must equal `resolution.trace.requested_backend` (mismatch
  raises `ValueError`), with `trace.requested_backend` also recorded in aux
  `semantic.requested_backend`; no silent override. `readback_domain` rules apply for qsa
  roles; missing required args/fields raise.
- `aggregate_role_readbacks`: as above.
Existing registry provenance, plans, `OperatorReadback`, semantic registry, det_gemm helpers
reused; `AttentionRuntimeReadback`/`bind_attention_runtime_readbacks` are untouched and no
diagnostic attention-readback adapter/duplicated parity validator ships in v1 (deferred for
owner-approved shared pure-predicate extraction; v1 strict QSA attention evidence comes from
qualified direct entries/plan adapters). Cross-config `RuntimeProvenance` remains separate.
Lazy imports from `rl_engine.ops`; runtime modules import no `rl_engine.integrations` at
runtime (tested). QW4-05 and attention-binding files are not modified; local recipe validator
has syntax/valid-fixture parity tests against QW4-05 `Endpoint` (deny tokens stricter).

### 2.8.1 Unified v1 operator evidence semantics (bounded refactor)

The four operator-evidence paths (dispatch raw adapter, `OperatorReadback` raw adapter,
caller/serialized `auxiliary_evidence`, and `aggregate_role_readbacks` pre/post-merge) share
one typed evidence model instead of path-specific interpretation:

- Supported scalar evidence fields are exactly the documented aliases: kernel
  `strict_core_id`/`core_id`/`kernel_id`, schedule `strict_schedule`/`schedule_id`,
  accumulator `accumulator_dtype`/`acc_dtype`/`accum_dtype` (plus `split_kv_accum_dtype`),
  and `requested_backend`, at the documented scopes (`_SOURCE_FIELD_SCOPES`/
  `_REQUESTED_BACKEND_SCOPES`), inside the documented opaque hashed subtrees
  (`semantic_instance`/`deterministic_projection`), or in depth>=3 mappings that flattening
  would hash. Recognized backend tails (`actual_backend`, `gemm_backend`, `backend_id`,
  `implementation_reference`, `concrete_implementation`, `factory_reference`,
  `concrete_backend`, `core_actual_backends`), descriptor field-suffix aliases
  (`semantic_op`/`semantic.op`, etc.), split-plan fields/lists/sets/digests, capability
  `implementation_kind`, phase markers, and topology axis fields are recognized as
  documented. Field keys retain the documented strip/lowercase dotted expansion and the
  listed aliases only; unsupported alias combinations are not inferred. Any recognized
  evidence field extended by additional segments (for example `kernel_id.accumulator_dtype`,
  `accumulator_dtype.kernel_id`, `requested_backend.requested_backend`,
  `backend_id.semantic_op`, `framework_layout.note`, `tp_world_size.note`,
  `attention_phase.note`, `mode.note`, bare `world_size.note`/`rank.note`,
  `semantic_instance.operator.note`, `capability.kernel_id.note`,
  `dispatch.pcp_cp_world_size.note`, and extensions of documented aux leaf keys such as
  `qsa.producer.note`/`logp.fused_lm_head.note`/`platform.note`/`target.note`) fails closed
  before a leaf is collected, even when the final segment is itself a valid field or when
  the conflicting/aliased subtree would be hashed. Recognized `operator` namespace
  containers (`operator`, `execution.operator`, `execution.sequences[.<idx>].operator`) are
  allowed when followed by supported evidence fields; other field-like `operator` suffixes
  and their extensions fail closed. Unrecognized metadata outside these fields remains
  opaque metadata and does not participate in operator decisions. Raw adapters reject
  malformed/conflicting evidence with `ValueError` before flattening/hashing; auxiliary,
  serialized-strict, and aggregation paths report the documented issue codes
  (`OPERATOR_POLICY_INVALID` for malformed alias paths/conflicts,
  accumulator/phase/topology/split codes as applicable).
- Scalar evidence extraction/validation is shared (`_collect_raw_scalar_evidence`/
  `_collect_aux_scalar_evidence` feed `_evaluate_scalar_evidence`), including normalized
  dtype comparison and alias-conflict checks. Scalar `execution.operator`/`operator`
  backend aliases use shared `readback.py` helpers (`SCALAR_BACKEND_ALIAS_PATHS`,
  `register_scalar_backend_alias`, `validate_scalar_backend_aliases`,
  `scalar_backend_alias_value`) on both raw and auxiliary/serialized paths, rejecting blank
  values, reference-like/placeholder identities, and cross-alias conflicts regardless of
  insertion order, hashing, or source prefix; aux validation also rejects any
  reference/placeholder scalar under recognized source prefixes as
  `OPERATOR_REFERENCE_ONLY`/`OPERATOR_PLACEHOLDER`. Scalar aliases compare for equality
  only against same-slot `operator.actual_backend`/`execution.operator.actual_backend`
  mappings (and each other), never forcing wrapper/provider scalar IDs equal to
  `entry.actual_backend`; raw and aux classification shares
  `classify_backend_evidence_path`/`collect_backend_evidence` in `readback.py`.
  Raw adapters validate cross-source conflicts in the normalized union of raw and caller
  auxiliary scalar backend aliases before extraction/flattening, so conflicts split across
  sources cannot be erased by a hash-triggering raw subtree. Auxiliary-only conflicts
  remain on the strict issue-code path.
- Descriptor evidence is modeled as typed `(scope, field, value)` occurrences
  (`_DescriptorEvidenceEntry`/`_descriptor_conflicts`). Same-scope field aliases must agree
  before QSA-prefix exemption and hashing (`Backend_ID` vs `backend_id`,
  `semantic_op` vs `semantic.op`); conflicting aliases reject on both raw adapters and
  aux/serialized/aggregate paths, and a scope with an unresolved conflict forfeits QSA
  exemption. QSA-prefixed anchors remain lifted from hashed raw subtrees for post-hash
  strict checks, while raw descriptor evidence and cross-source conflicts in the normalized
  union of raw and caller auxiliary descriptor occurrences are validated pre-hash so
  hashing cannot erase a conflict. Recognized descriptor scalar values are extracted with
  the same scalar text rule as `flatten_provenance` (enum `.value`, bool/int/finite
  float/str textification) before raw and cross-source comparison; auxiliary evidence
  follows its existing scalar grammar (bool/int/enum textified to printable ASCII strings,
  floats rejected). Non-string raw values such as plain enums and integers therefore
  participate consistently with flattened strings whether or not hashing is triggered, and
  unsupported descriptor value types fail closed pre-hash. Recognized standard-attention
  indicator fields (`interface`, `framework_layout`, `attention_backend`, and the standard
  identity keys) use the same pre-hash scalar normalization so non-string indicators cannot
  be erased by hashing. Independent descriptor scopes (sequence indices, ancestor paths,
  capability vs execution) remain isolated.
- Auxiliary integer evidence uses bounded decimal parsing (`parse_evidence_int`,
  max 64 digits). Oversized digit strings in split counts/sizes, topology/phase/PCP fields,
  split boundary JSON, and serialized `@layer` operator keys/layer scopes fail closed
  through the verdict/issue/ValueError path instead of raising Python's integer
  string-conversion `ValueError`. Requested-only split aux fields are still
  syntax-validated (mode/positive integer/conflict) while remaining semantically inert
  without actual-plan evidence.
- Convergence is tested parametrically across raw/aux/serialized/aggregate paths, nested
  vs dotted vs case encodings, insertion-order permutations, pre/post-hash variants, JSON
  roundtrips, aggregation pre/post-merge checks, Python-equal alias types, non-string
  scalar descriptor encodings (plain enums/integers), independent descriptor scopes, and
  conflicts split across raw and caller auxiliary sources.

### 2.9 Collective provenance (deferred from v1 PR)

Collective invocation tracking, call-site ownership hooks, and strict collective
backend/schedule validation are **deferred to a follow-up proposal** (owner confirmation
required before expanding row scope). The v1 PR does not ship collective readback classes,
tracker helpers, hook contracts, or `collectives` record/validator fields. Topology and head
ownership/backend/split/fallback readback remain in v1, and neighbor rows retain their own
collective implementation responsibilities. A follow-up may add a versioned collective
schema/tracker once engine hook owners (FSDP/EP, Ulysses SP, training/vLLM TP, PLE, CP)
commit instrumentation.

### 2.10 TensorObservation and device matrix / strict cache evidence

`TensorObservation` is a model-neutral primitive with exact fields `shape` (tuple of
nonnegative ints), `dtype` (normalized lowercase PyTorch dtype name without `torch.` prefix;
constructor accepts only the canonical set `{"bfloat16", "float32", "float16", "uint8",
"float8_e4m3fn"}`—FP16 is accepted for diagnostic `training_fp4_roundtrip`; `float8_e4m3fnuz`
and other names rejected), `device` (`cpu`, `cuda:<index>`, or `meta`), `is_contiguous`
(bool), and `storage_kind` (`live` or `metadata`).
`TensorObservation.from_tensor(tensor)` is the only sanctioned factory setting
`storage_kind="live"` (reads shape/dtype/contiguity/device; no tensor values stored);
`TensorObservation.metadata(...)` always sets `storage_kind="metadata"`. Direct constructor
and `from_dict` parse serialized observations with either `storage_kind` value (metadata is
parsed so strict can reject it; live is parsed as trusted producer attestation). Strict
defaults to requiring `storage_kind=="live"` for every tensor observation and emits
`TENSOR_OBSERVATION_UNVERIFIED` for `metadata`, including metadata claiming `cuda`;
`allow_metadata_only=True` is test-only and allows metadata fixtures. Tests cover: metadata
observation strict rejection; serialized metadata rejection; tampering metadata JSON to
`storage_kind="live"` without updating fingerprint rejected by `from_dict`/fingerprint; and
document that a hand-forged record with `storage_kind="live"` and recomputed fingerprint is
inside the trusted-producer trust boundary and not cryptographically detectable (same trust
boundary as self-attested kernel IDs).

Device matrix (live observations): GDN conv/recurrent, QSA kv_tensors + packed/scales when
present + indexer_cache, PLE conv -> `cuda:<device_index>`. PLE table: pinned_host -> `cpu`,
ple_parallel -> `cuda:<index>`, safetensors_stream -> absent. Live CPU tensors are allowed
only for pinned_host tables; live CPU tensors for GPU-required fields fail strict; `meta`
never strict-valid. Strict requires observed occupancy: non-null active_slots GDN/PLE and
used_pages for paged QSA. Contiguity policy: strict requires `is_contiguous=True` for GDN
conv/recurrent, PLE conv/table, and training QSA/indexer tensors (layout formulas assume
contiguous rows); paged NVFP4/BF16/indexer tensors may be non-contiguous views and strict
validates shape/dtype/device but does not require contiguity. `TensorObservation` device
strings must match `cpu`, `cuda:<index>`, or `meta`; strict enforces the matrix. The official
pinned-host PLE table is ~41 GB (160,003,584 × 128 BF16), so CPU tests use a metadata-only
fixture under `allow_metadata_only=True` for that oversized shape (explicitly test-only),
while live `from_tensor` CPU capture/contiguity policy is tested with small tensors; live
pinned-host tables remain valid for real producers.

### 2.11 Construction vs strict validation ownership

`Qwen4RuntimeProvenance.from_dict`/component `from_dict`/constructors raise `ValueError` only
for the structural/schema-shape failures below; the strict validator owns all cross-field
profile/semantic checks and emits the listed issue codes. This keeps every strict issue code
reachable from a record constructible/parseable by public APIs (tests construct raw
negatives for each code).

| Component | Constructor/`from_dict` `ValueError` only | Strict validator-owned issue codes |
| --- | --- | --- |
| Common/container | exact keys/types, schema literal, enum/literal membership (platform, layout, axis order, placement, conv order, dtype vocabulary, execution_side, phases, split kind/modes), tuple/list length/type normalization, sorted/deduplicated canonical ordering, `from_dict` exact-key parse, container uniform-summary and derived-precision recomputation, fingerprint verification, duplicate-key/NaN/Infinity JSON rejection | all catalog/profile/coverage/semantic rules below |
| Model identity | exact keys/types, 64-lowercase-hex hash syntax; `from_metadata` official source/revision/byte pins | official source/revision/config/tokenizer pin, non-placeholder weight hash, evidence token grammar/deny tokens -> `MODEL_IDENTITY_UNPINNED` |
| Topology/axes/`sp_layout` | exact keys/types, platform enum, architecture regex (`^sm[0-9]+$`/`^gfx[0-9a-z]+$`, constructor-only; no strict code), ints, groups exact seven keys and axis value types, `sp_layout` None/`SpLayoutReadback`; `SpLayoutReadback.from_mapping` input-only `sp_members` length/structural/digest factory checks; `read_qwen4_topology` probe consistency/device index/live backend reads | sentinel vs explicit forms, transport normalization/allowed transports -> `TOPOLOGY_TRANSPORT`; world/rank/axis membership/groups sp membership length/orthogonality -> `TOPOLOGY_MEMBERSHIP`; sp_layout fields/cumulative range/digest against topology ordered members -> `TOPOLOGY_SP_LAYOUT`; SP+CP>1 -> `PROFILE_UNSUPPORTED_V1` |
| `HeadShardingReadback` | exact keys/types, axis/shard_order enums, tuple int ids | official full-head geometry, active-axis matching, replication/divisibility/local IDs/order/alignment, SP indexer gate, GDN/QSA group alignment -> `HEAD_SHARDING_MISMATCH` (or `PROFILE_UNSUPPORTED_V1`/`TOPOLOGY_MEMBERSHIP` where specified) |
| GDN/QSA/PLE caches | exact keys/types/enums; list/layer-id uniqueness and known official IDs; TensorObservation exact fields/dtype set/device grammar/shape tuple; container uniform summary/derived precision; GDN/PLE shape/width/table geometry; QSA layout↔dtype/axis-order/packed-presence/indexer-layout-dtype-paging/recipe-scale-presence cross-field combinations, page field positivity/bounds/paging vs non-paging presence, BF16 KV/indexer tensor shape/rank/dtype and paged indexer shape[0]; unknown swizzled layout/axis enum; FP8/quant recipe field presence/type | layer completeness -> `*_CACHE_INCOMPLETE`; `metadata` storage -> `TENSOR_OBSERVATION_UNVERIFIED`; device matrix/contiguity -> `CACHE_DEVICE_MISMATCH`; occupancy missing -> `CACHE_OCCUPANCY_MISSING`; PLE frozen/placement/shard -> `PLE_NOT_FROZEN`/`PLE_PLACEMENT_MISMATCH`/`PLE_SHARD_MISMATCH`; head ownership; QSA NVFP4/PLE/indexer recipe syntax/deny tokens malformed -> `OPERATOR_QUANT_RECIPE_UNKNOWN` (precedence before profile); QSA FP4 packed/scales one-of/shape/dtype/pair and paged NVFP4 two-plane shape/dtype -> `OPERATOR_QUANT_RECIPE_MISMATCH`; valid FP8 indexer/PLE, FP16/FP32 training FP4, non-`q_k_v` conv order, low-bit recipes -> `PROFILE_UNSUPPORTED_V1` |
| `SplitPolicyReadback` | exact keys/types/enums only (no component fingerprint); permissive cross-field parse (see §2.8 ownership list) | all split semantic rules -> `OPERATOR_SPLIT_KIND_MISMATCH`/`OPERATOR_SPLIT_AUTO`/`OPERATOR_SPLIT_REQUESTED_MISSING`/`OPERATOR_SPLIT_MISMATCH`/`OPERATOR_SPLIT_BOUNDARIES`/`OPERATOR_SPLIT_DOWNCAST`/`OPERATOR_FALLBACK`/`PROFILE_UNSUPPORTED_V1` |
| Operator entries/record | exact keys/types, entry enum values (`platform` cuda/rocm, accumulator normalized enum/null, bools/tuples), auxiliary scalar-only mapping grammar, canonical parseable operator-key grammar, operators mapping key strings; no scope/catalog/split/aux semantics | role/callsite/scope/key equivalence, coverage, phases, domain/QSA evidence, catalog/policy/platform/route/flags/accumulator/recipe/split/fallback/aux-fallback scan, route target -> all operator issue codes |
| Top-level record/verdict | exact top-level keys, schema literal, observed_phases sorted unique non-empty subset, operators mapping values, precision equals derived summary, canonical ordering, fingerprint | `complete`/`fallback_free`/`passed` and all strict rules |

Adapter construction failures (ambiguous provenance source, conflicting source
kernel/schedule/platform/accumulator/target, missing required args, source-domain forcing
`standard_softmax` for `qsa.*`, missing `readback_domain`/`source_producer`, plan
`expected_fallback` mismatch, plan/entry constructor disagreement, non-qualified non-fallback
plan backend, forbidden plan backend/reference source, missing flags, conflicting explicit
flags, unqualified sm90/cublaslt/MFMA probe) raise `ValueError` before a record exists and
have no validator issue code; validator issue codes apply only to records that were
constructed/parsed. `from_dict`/fingerprint canonicalization runs before validation.

## 3. Interface and data format

- `rl_engine/runtime/provenance/readback.py`: model-neutral primitives/helpers
  (`TensorObservation`, topology/sp-layout/head/split/operator primitives, canonical
  JSON/fingerprint, reference/module-path classifier, provenance extractor/flattener, local
  `validate_kv_recipe_id` syntax/valid-fixture parity-tested against QW4-05 `Endpoint`,
  local deny-token checks stricter). Imports neither the `qwen4` package nor
  `rl_engine.integrations`; the Qwen4 package imports it one-way.
- `rl_engine/runtime/provenance/qwen4/`: Qwen4-specific provenance subpackage with an
  explicit public re-export entry point (`__init__.py`) over acyclic focused modules:
  `common.py` (issue codes, roles/catalog/policy, architecture constants derived from
  `rl_engine/models/qwen4/spec.py`), `schema.py` (dataclasses/canonical JSON/precision
  summaries), `evidence.py` (scalar/descriptor evidence), `topology.py` (topology,
  head-sharding, and cache validators), `split.py` (split policy/plan evidence), `aux.py`
  (auxiliary evidence validation), `validate.py` (strict validator/assert entrypoints),
  `adapters.py` (dispatch/readback/GEMM/plan/semantic adapters), and `aggregate.py` (role
  aggregation). `__init__.py` re-exports the pinned public `__all__` surface with no
  monkeypatch forwarding logic; mutable configuration globals live in `qwen4/common.py`
  and probe hooks in `qwen4/adapters.py`, so overrides target the owning module.
  Architecture constants (`GDN_*`, `QSA_*`, `PLE_*`, NVFP4 row widths) derive from
  `qwen4_spec.OFFICIAL_FINGERPRINT`/`TEXT_SEMANTICS`/`LAYER_TYPES`; provenance-owned
  validation constants without a spec field (e.g. pinned PLE table row counts and hex/digest
  grammar) stay local to the validating module.
- No edits to QW4-05 or shared attention-binding files; only new provenance modules (plus
  tests/design doc). No `attention_parity.py` module is shipped in v1.

Top-level record exact keys: `schema` (literal `QWEN4_RUNTIME_PROVENANCE_SCHEMA`), `model`,
`topology`, `gdn_cache`, `qsa_cache`, `ple_cache`, `precision`, `execution_side`,
`observed_phases`, `operators`, `provenance_sha256` (no `collectives` key in v1; deferred
follow-up). `execution_side` extends
existing `ScoreSide`/`OperatorReadback.target` (`training`/`rollout`) with `standalone`;
`observed_phases` is the sorted unique phase tuple. `RuntimeProvenanceIssue` has exact fields
`code`, `path` (canonical location such as `model.weight_sha256`,
`operators["gemm"].fallback`, `operators["qsa.attention.prefill"].split_policy`), and
`message` (non-empty); issues are sorted by `(path, code, message)`.

Public interface names/shapes (pinned):
- `rl_engine/runtime/provenance/readback.py`: `TensorObservation`,
  `SpLayoutReadback` (exact fields `sp_rank`, `sp_size`, `total_tokens`, `shard_lengths`,
  `local_token_start`, `local_token_end`, `cross_rank_sha256`;
  `SpLayoutReadback.from_mapping(mapping, *, sp_members)` and
  `SpLayoutReadback.from_dict(mapping)`),
  `canonical_sp_layout_sha256(topology: RuntimeTopologyReadback) -> str`,
  `HeadShardingReadback`,
  `SplitPolicyReadback`, `TopologyAxisReadback`, `RuntimeTopologyReadback`,
  `read_qwen4_topology(*, groups: Mapping[str, ProcessGroup |
  None], sp_layout: SpLayoutReadback | None = None, probe=None) -> RuntimeTopologyReadback`
  (`groups` must have exact 7 axis keys; default probe wraps `torch.cuda`/`torch.version.hip`
  and `torch.distributed`, injected probe exposes the full RuntimeTopologyProbe protocol
  from §2.2 including `architecture`/`device_type`/`device_name`/`hip_version`/
  `cuda_available`/`device_count`/`distributed_available`/`current_device`),
  `RuntimeProvenanceIssue`, canonical JSON helper, and shared field-name normalization /
  dotted-path evidence extraction helpers (`normalize_field_segments`,
  `normalize_field_key`, `has_malformed_field_segments`, `collect_dotted_path_evidence`,
  `iter_normalized_mapping_entries`), bounded integer parsing (`MAX_EVIDENCE_INT_DIGITS`,
  `parse_evidence_int`), and shared scalar backend-alias helpers
  (`SCALAR_BACKEND_ALIAS_PATHS`, `register_scalar_backend_alias`,
  `validate_scalar_backend_aliases`, `scalar_backend_alias_value`).
- `rl_engine/runtime/provenance/qwen4/` (public entry point re-exporting):
  `Qwen4RuntimeProvenance` (top-level class with
  exact top-level fields and `to_dict`/`from_dict`/`from_json`/`fingerprint`),
  `Qwen4ModelIdentityReadback`, `GDNCacheReadback`, `QSACacheReadback`, `PLECacheReadback`,
  `Qwen4PrecisionSummary`, `Qwen4OperatorEntry`, `OperatorReadbackRecord(operator_key:
  str, entry: Qwen4OperatorEntry)`, `Qwen4ProvenanceVerdict(passed, complete,
  fallback_free, issues: tuple[RuntimeProvenanceIssue, ...])`, issue-code constants,
  `QWEN4_QUALIFIED_OPERATOR_IDS`, `QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS`,
  `QWEN4_KV_FP4_RECIPE_ID` (proposal constant), `QWEN4_OPERATOR_PROVENANCE_SCHEMA`,
  `ATEN_PROVIDER_POLICY`, `QualifiedOperatorIdentity`, `ATenProviderIdentity`,
  `operator_backend_from_dispatch_provenance(provenance, *, ...)`,
  `operator_backend_from_operator_readback(readback, *, ...)`,
  `operator_backend_from_gemm_backend(*, ...)`,
  `operator_backend_from_attention_plan(plan: SplitKVExecutionPlan, *, ...)` (plan
  positional-or-keyword, all following arguments keyword-only; duck-typed plan attributes
  per §2.8), `operator_backend_from_semantic_instance(resolution, instance, *, ...)`
  (positional-or-keyword objects, following args keyword-only),
  `aggregate_role_readbacks(role, entries, *, observed_phases)`, geometry/catalog helpers.
- `from_dict`/`from_json` live on `Qwen4RuntimeProvenance`; component classes expose
  `to_dict`/`from_dict` exact-key parsers and validate derived summaries.

API: validation `validate_qwen4_runtime_provenance(provenance: Qwen4RuntimeProvenance |
Mapping[str, Any], *, allow_metadata_only=False) -> Qwen4ProvenanceVerdict`;
mapping input is parsed via `Qwen4RuntimeProvenance.from_dict`. `assert_qwen4_runtime_provenance`
takes the same keywords, calls validate, raises `AssertionError` with sorted issue summary
unless `verdict.passed and verdict.complete and verdict.fallback_free`, and returns the
verdict. No external tracker/plan-set inputs are required in v1 (collective tracker and
plan-set digest deferred). `from_dict`/`from_json` perform structural/type/exact-key checks,
derived-summary recomputation, canonicalization, and fingerprint verification; strict
validation uses module catalogs/record evidence only. The `allow_metadata_only=True` keyword
is test-only (see §2.10) and never serialized; its type is checked strictly
(`type(allow_metadata_only) is bool`), so non-bool values such as `"false"` raise
`ValueError` rather than being interpreted by Python truthiness. Issue codes stable:
`MODEL_IDENTITY_UNPINNED`, `PROFILE_UNSUPPORTED_V1`, `TOPOLOGY_TRANSPORT`,
`TOPOLOGY_MEMBERSHIP`, `TOPOLOGY_SP_LAYOUT`, `TENSOR_OBSERVATION_UNVERIFIED`,
`GDN_CACHE_INCOMPLETE`, `QSA_CACHE_INCOMPLETE`, `PLE_CACHE_INCOMPLETE`, `PLE_NOT_FROZEN`,
`PLE_PLACEMENT_MISMATCH`, `PLE_SHARD_MISMATCH`, `OPERATOR_ROLE_MISSING`,
`OPERATOR_ROLE_UNEXPECTED`, `OPERATOR_ROLE_CONFLICT`, `OPERATOR_PHASE_MISMATCH`,
`OPERATOR_LAYER_SCOPE`, `OPERATOR_LAYER_COVERAGE`, `OPERATOR_DOMAIN_MISMATCH`,
`OPERATOR_QSA_EVIDENCE`, `OPERATOR_FALLBACK`, `OPERATOR_NOT_PRODUCTION_READY`,
`OPERATOR_REFERENCE_ONLY`, `OPERATOR_PLACEHOLDER`, `OPERATOR_POLICY_INVALID`,
`OPERATOR_POLICY_MISMATCH`, `OPERATOR_PLATFORM_MISMATCH`, `OPERATOR_ROUTE_MISMATCH`,
`OPERATOR_ACCUMULATOR_DTYPE`, `OPERATOR_SPLIT_KIND_MISMATCH`, `OPERATOR_SPLIT_AUTO`,
`OPERATOR_SPLIT_REQUESTED_MISSING`, `OPERATOR_SPLIT_MISMATCH`, `OPERATOR_SPLIT_BOUNDARIES`,
`OPERATOR_SPLIT_DOWNCAST`, `OPERATOR_QUANT_RECIPE_MISMATCH`,
`OPERATOR_QUANT_RECIPE_UNKNOWN`, `HEAD_SHARDING_MISMATCH`, `CACHE_DEVICE_MISMATCH`,
`CACHE_OCCUPANCY_MISSING`.

Strict rule-to-issue mapping (implementation/tests follow this table):
- Identity/profile: official identity pins -> `MODEL_IDENTITY_UNPINNED`; unsupported profiles
  (FP8 indexer/PLE/storage, low-bit expert recipe IDs, FP16/FP32 training FP4, non-`q_k_v`
  conv channel order, SP+CP topology at `topology.groups`) -> `PROFILE_UNSUPPORTED_V1`.
- Caches/head: missing layers -> `*_CACHE_INCOMPLETE`; PLE frozen/placement/shard ->
  `PLE_NOT_FROZEN`/`PLE_PLACEMENT_MISMATCH`/`PLE_SHARD_MISMATCH`; QSA NVFP4/PLE/FP8-indexer
  recipe ID malformed/reference/placeholder -> `OPERATOR_QUANT_RECIPE_UNKNOWN` at the
  cache layer field (`qsa_cache.layers[i].quant_scale_rounding_id`,
  `qsa_cache.layers[i].indexer_quant_rounding_id`,
  `ple_cache.layers[i].storage_quant_rounding_id`; precedence before profile); valid
  syntax but operator/cache mismatch -> `OPERATOR_QUANT_RECIPE_MISMATCH`; valid FP8 recipe
  -> `PROFILE_UNSUPPORTED_V1`; unbacked metadata ->
  `TENSOR_OBSERVATION_UNVERIFIED`; device matrix -> `CACHE_DEVICE_MISMATCH`; occupancy ->
  `CACHE_OCCUPANCY_MISSING`; head ownership -> `HEAD_SHARDING_MISMATCH`; topology ->
  `TOPOLOGY_TRANSPORT`/`TOPOLOGY_MEMBERSHIP`/`TOPOLOGY_SP_LAYOUT`.
- Operators: coverage -> `OPERATOR_ROLE_MISSING`/`OPERATOR_ROLE_UNEXPECTED`/
  `OPERATOR_ROLE_CONFLICT`/`OPERATOR_LAYER_COVERAGE`; BF16 QSA with `qsa.kv_quant` present
  -> `OPERATOR_ROLE_UNEXPECTED`; selector/scope disagreement -> `OPERATOR_LAYER_SCOPE`/
  `OPERATOR_PHASE_MISMATCH`; missing/invalid `logp.fused_lm_head` or wrong per-phase
  `lm_head` coverage -> `OPERATOR_PHASE_MISMATCH`; domain/QSA evidence ->
  `OPERATOR_DOMAIN_MISMATCH` (standard_softmax marker) / `OPERATOR_QSA_EVIDENCE` (missing or
  invalid QSA producer evidence/qualified identity for populated policy); native production
  route -> `OPERATOR_ROUTE_MISMATCH`; policy/platform/accumulator -> matching codes.
  Identity catalog: missing/empty role catalog -> `PROFILE_UNSUPPORTED_V1` (for QSA roles
  also `PROFILE_UNSUPPORTED_V1`); populated catalog nonmatch -> `OPERATOR_POLICY_MISMATCH`
  (`OPERATOR_QSA_EVIDENCE` for `qsa.*`); wrong platform -> `OPERATOR_PLATFORM_MISMATCH`;
  unregistered `aten.*` -> `OPERATOR_POLICY_INVALID`. Reference-like entry/placeholder/not-
  production/fallback -> `OPERATOR_REFERENCE_ONLY`/`OPERATOR_PLACEHOLDER`/
  `OPERATOR_NOT_PRODUCTION_READY`/`OPERATOR_FALLBACK`. Quant: malformed/unknown recipe ->
  `OPERATOR_QUANT_RECIPE_UNKNOWN`; indexer/attention recipe mismatch or non-null recipe on
  non-recording role -> `OPERATOR_QUANT_RECIPE_MISMATCH`; missing/invalid
  `qsa.kv_quant.kind` or absent/invalid `qsa.kv_quant` evidence on kv_fp4 layouts ->
  `OPERATOR_QSA_EVIDENCE`; valid kind but invalid recipe syntax -> `OPERATOR_QUANT_RECIPE_UNKNOWN`,
  recipe mismatch -> `OPERATOR_QUANT_RECIPE_MISMATCH`; one-of packed/scales present or
  packed/scales/tensor shape/dtype violation, or paged NVFP4 two-plane shape/dtype
  violation -> `OPERATOR_QUANT_RECIPE_MISMATCH`; all
  evidence valid with FP16/FP32 dequantized tensors -> `PROFILE_UNSUPPORTED_V1`; recorded
  FP8/low-bit recipes with valid recipe syntax -> `PROFILE_UNSUPPORTED_V1`; malformed/
  placeholder/reference FP8-indexer/PLE recipe IDs -> `OPERATOR_QUANT_RECIPE_UNKNOWN`
  (precedence over profile unsupported).
- Split: kind/disabled rules -> `OPERATOR_SPLIT_KIND_MISMATCH`; auto modes ->
  `OPERATOR_SPLIT_AUTO`; missing requested mode -> `OPERATOR_SPLIT_REQUESTED_MISSING`;
  intervals/coverage -> `OPERATOR_SPLIT_BOUNDARIES`; downcast -> `OPERATOR_SPLIT_DOWNCAST`;
  split fallback -> `OPERATOR_FALLBACK`. Source syntax/classifier, split-plan
  forbidden/not-qualified backend under populated allowlist, requested/actual size/mode
  mismatch without split fallback, forbidden `split.*` auxiliary keys other than
  `split.plan_backend` (including `split.plan_source`), and split fallback true not
  propagated to entry fallback/reasons -> `OPERATOR_SPLIT_MISMATCH`; empty split-plan backend
  allowlist for a non-none non-fallback plan -> `PROFILE_UNSUPPORTED_V1`; active `kv_tokens`
  at CP>1 or SP>1 -> `PROFILE_UNSUPPORTED_V1` (plan-set/SP split evidence deferred).
  Adapter construction failures (including caller/plan `expected_fallback` disagreement,
  semantic-reference flags neither explicitly supplied nor derivable, mixed/unknown
  framework phases, and plan/entry constructor disagreement) raise `ValueError` before a
  record exists and have no validator issue code; validator issues apply to
  constructed/serialized records only.
Multiple applicable issues are all emitted; primary-code precedence for tests is
role/selector/coverage -> domain/QSA evidence -> policy/route/platform/accumulator ->
reference/placeholder/fallback/production -> split -> quant. Reference/placeholder split
plan backend/source always maps to `OPERATOR_SPLIT_MISMATCH` (not
`OPERATOR_REFERENCE_ONLY`, which is reserved for entry flags).

Verdict `(passed, complete, fallback_free, issues)`:
`complete` = all 30 GDN + 10 QSA + PLE layer 2 caches complete AND every required operator
cell (Cartesian layer/phase/callsite cells) covered exactly once with no unexpected roles/
overlap/coverage issue; `fallback_free` = those coverage conditions hold and every operator
fallback false (including `split_policy.fallback is False`) with no fallback-like auxiliary
true; `passed` iff no issues.

### 3.1 Serialization

Serialization: schema literal `QWEN4_RUNTIME_PROVENANCE_SCHEMA =
"rlkernel.qwen4.runtime_provenance.v1"`; canonical JSON is UTF-8 compact
`json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
allow_nan=False)` (shared by fingerprint and `sp_layout.cross_rank_sha256`); the
`ensure_ascii=False` setting is part of the stable hash contract, while auxiliary
flattening/escaping deliberately uses `ensure_ascii=True` for printable-ASCII aux text
(both behaviors are intentional and regression-tested);
fingerprint is lowercase 64-hex SHA-256 of canonical JSON without `provenance_sha256`.
Canonical sorting applies to layers/operator keys/axes/aux keys, missing IDs,
phases, and reasons/prior rejections (sorted unique). Exact keys per object; partial layers/
operators deserialize with partial summaries and fail strict; unknown roles/keys
rejected; `from_dict` recomputes derived summaries and canonicalizes order before fingerprint
comparison; a serialized `provenance_sha256` must be a 64-lowercase-hex string equal to the
computed digest (empty string/None/wrong digest rejected; the programmatic constructor's
unset default only applies when the argument is omitted). `from_json` rejects duplicate keys
and NaN/Infinity. TensorObservation dtypes use
the normalized PyTorch name spelling above (no `torch.` prefix); accumulator uses normalized
contract names. The programmatic complete
fixture is the normative strict-positive schema test; no abbreviated example is normative
(partial-missing lists and every negative case are tested separately).

## 4. Coordination

- QW4-02 owns per-layer trace/hash; QW4-39 owns runtime readback. Join interface is a
  **gated proposal only** in this PR (no join builder/validator code shipped; QW4-02 trace
  schema is not on base). The proposal is synchronized against open QW4-02 PR #1002 and
  records field mappings so the same run does not receive divergent verdicts:
  - Layer type: QW4-02 uses `embedding`/`output` (not QW4-39's earlier `global`); the join
    adopts `layer_type in {"gdn","qsa","ple","embedding","output"}`.
  - Layer ID: QW4-02 assigns numeric IDs to embedding/output records (embedding `0`; output
    tail-layer record as defined by PR #1002), while QW4-39 runtime roles use null-layer
    scopes `embedding`/`output`. The join keeps QW4-02's numeric `layer_id`; runtime entry
    coverage is checked through `runtime_role` scope (`embedding`/`output` null layer cells)
    rather than by reinterpreting the numeric trace layer ID.
  - Sublayer: QW4-02 uses finer concrete names (for example `gdn_scan`,
    `qsa_sparse_attn`) than QW4-39's coarse role scopes; `sublayer` remains QW4-02-owned and
    maps to `runtime_role` in `provenance.operators`; explicit mapping tables are pinned when
    QW4-02 confirms them.
  - Accumulator: QW4-02 `accumulation_dtype` maps directly to QW4-39 entry
    `accumulator_dtype` (same normalized `float32`/`bfloat16`/`float16` vocabulary).
  - Split: QW4-02 trace carries split as a string while QW4-39 stores structured
    `SplitPolicyReadback`; the join carries `runtime_role` and reads structured fields from
    `operators[runtime_role]`; no lossy string flattening for validation (a string consumer
    may project `split_kind`/modes only after field-level comparison).
  - Requested backend: QW4-39 admits policy tokens (`auto`, `production`, `rl_kernel`) when
    the entry is production-ready/reference-free; QW4-02 PR #1002 now also permits
    `auto`/`default` requested policies whose resolved actual backend differs from the policy
    token. To avoid divergent verdicts, QW4-39 still owns the operator strict verdict for
    requested-policy resolution (including `production`/`rl_kernel` and fallback
    requirements); QW4-02/join must accept a resolved `auto`/`default`/policy
    `requested_backend` backed by QW4-39 production evidence (or defer to the QW4-39 verdict)
    and compare `actual_backend`/kernel/schedule/accumulator/recipe directly; QW4-39 strict
    itself accepts only the literal policy tokens `auto`, `production`, and `rl_kernel`, so
    any QW4-02 `default` token must be normalized before a QW4-39 entry is constructed. This
    join mapping remains a proposal/merge gate with QW4-02 before enabling any join emitter.
  Proposed join schema literal `rlkernel.qwen4.qw4_02_join.v1` with exact keys: `schema`;
  `layer_id` (QW4-02 numeric ID; null only if QW4-02 emits null for embedding/output until
  confirmed); `layer_type` in `{"gdn","qsa","ple","embedding","output"}`; `sublayer`
  (QW4-02-owned concrete vocabulary mapped to `runtime_role`); `phase` in
  `{"prefill","chunked_prefill","decode"}`; `callsite` in
  `{"default","attention","moe"}` matching the role's CALLSITE_CATALOG (HC roles concrete
  label; other roles `default`); `hc_stream` int 0..3 or null for non-HC; `tensor_role`
  non-empty token matching `[a-z][a-z0-9_.-]*` (exact vocabulary owned/confirmed by QW4-02
  trace); `runtime_role` exact canonical operator key from §2.8 grammar (`role`,
  `role@layer=<id>`, `role@phase=<phase>`, `role@layer=<id>@phase=<phase>`, optionally
  `@callsite=<label>`), present in `provenance.operators`, whose entry coverage includes the
  join record's `layer_id`/`phase`/`callsite` (exact selector match when selectors are
  present; base scope/observed phase/all-callsite aggregate coverage otherwise; concrete
  callsite must be in catalog; embedding/output records use the runtime role's null-layer
  scope); and `runtime_provenance_sha256`. The hash is a **per-operator digest**
  (not whole-record fingerprint):
  `SHA-256(canonical_json({"schema":"rlkernel.qwen4.operator_provenance.v1",
  "operator_key":runtime_role,"entry":operators[runtime_role].to_dict(),
  "execution_side":execution_side,"observed_phases":sorted observed_phases,
  "topology":topology.to_dict(),"precision":precision.to_dict()}))`. The whole-record
  fingerprint remains separate. QW4-02 confirmation gates emitter/schema adoption.
- QW4-33 `sp_layout` digest semantics: `cross_rank_sha256` includes `sp_rank`, local token
  range, and ordered `sp_members`, so different ranks normally produce different digests.
  It is a local layout-integrity digest for one rank/topology record, not a rank-independent
  common digest; downstream cross-rank comparison must use a separately defined global-common
  summary rather than comparing `cross_rank_sha256` across ranks.
- QW4-53 / logprob gate split: QW4-39 supplies single-side, single-rank runtime evidence;
  QW4-53 checks both sides, weight revision/version, and actual logprob bits. Whole-record
  provenance fingerprints on the two sides are not expected to be equal (topology,
  `execution_side`, and local layout differ); compare mapped fields and per-operator digests.
- Reuse: registry provenance, `SplitKVExecutionPlan` (single-plan), `OperatorReadback`,
  semantic registry, det_gemm helpers, QW4-05 AXES (read-only import; local recipe validator
  syntax/valid-fixture parity-tested against `Endpoint`, deny tokens stricter). Existing
  `AttentionRuntimeReadback`/`bind_attention_runtime_readbacks` are untouched; no diagnostic
  attention-readback adapter or duplicated parity validator ships in v1. QW4-39 modifies no
  QW4-05 or attention-binding files. Deferred follow-up scope (requires owner confirmation):
  collective provenance/tracker/hooks, `SplitKVRuntimePlanSet` summary/digest, QW4-02 join
  code, and any engine instrumentation.
- Coordination/merge gates: QW4-02 join schema/module path (including key selector/scope
  equivalence); QW4-10/11/35 PLE geometry/shard/conv assumptions; QW4-21/22/25 QSA
  two-plane/indexer paging/FP8/SM100 assumptions and publishing qualified QSA kernel/schedule
  IDs (direct QSA entries have no allowlist until then); QW4-24/25 QSA sparse readback and
  required `qsa.domain`/`qsa.block_sparse`/`qsa.output_gate`/`qsa.indexer_required`/
  `qsa.kv_precision` producers; QW4-05/21 alignment of observed recipe ID selection
  (`QWEN4_KV_FP4_RECIPE_ID` proposed, not enforced strict until confirmed); QW4-33/34
  head ownership/shard_order/DP, QW4-33 `sp_layout` canonical payload/cross_rank digest
  emission adapter and TP/SP orthogonal-group full cross-rank verification, QSA indexer SP
  gate, SP+CP hard gate (`PROFILE_UNSUPPORTED_V1`); QW4-14/33 conv channel order;
  deferred collective hook/tracker ownership and `SplitKVRuntimePlanSet` split-plan digest
  follow-up require owner confirmation before implementation;
  QW4-48/50/53 producers of `auxiliary_evidence["logp.fused_lm_head"]` (`"true"`/`"false"`)
  on every logp entry (strict fails closed if absent), and QW4-48/50/53/integration owners
  to publish production wrapper identities (or confirm an exact owner-approved alias) for
  logp readbacks currently carrying reference-named `pytorch-vocab-parallel-logp-ws2`
  (strict fails closed as reference-like until then); QW4-21/22/23/24/25 and all other
  operator row owners to populate `QWEN4_QUALIFIED_OPERATOR_IDS` for every required role
  (default base catalog only `ple.hash`; unpublished roles fail strict closed) including
  platform/required_aux; QW4-10/11/35 confirmation of `ple.hash` ATen provider identity
  (`ATEN_PROVIDER_POLICY`) and other ATen-backed role identities; QW4-22/25/35 confirmation
  of FP8 PLE/indexer namespaced recipe ID vocabulary; operator row owners to populate
  `QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS` per platform with runtime-qualified split plan
  backend IDs (default empty fails strict closed; `requested_only`/`deterministic_cp_fallback`
  rejected); gemm owners to reconcile
  `det_gemm_fallback_reason()` auto-sm90 reporting (QW4-39 records it as fallback=true and
  strict rejects; strict runs require explicit sm90/cublaslt env or a future qualified-auto
  API change); QW4-33/34/48/50 dispatch phase attestation gate: framework provenance must
  expose explicit `attention_phase`/`chunked_prefill_attested`/prefill+decode request counts
  and per-phase execution payloads (`decode`, pure `prefill`/`chunked_prefill`, `pcp` inner
  phase; `mixed`/collapsed mixed batches cannot be attributed; current producers lacking
  complete markers fail closed). Integrations supplying runtime evidence must capture live
  tensors via `TensorObservation.from_tensor`; metadata-only observations are
  strict-rejected except the test-only validator flag.
  Layout/profile assumptions are documented qualification gates for those rows, not claims
  here.
- Fixture scope: strict is official 40-layer; this PR creates both the 40-layer synthetic
  fixture and an independent 4-layer partial joint fixture inside tests/runtime (three GDN
  layers 0/1/2 + one QSA layer 3 + layer 2 PLE; no dependency on absent QW4-03/02 fixture
  files); the four-layer fixture serialization-roundtrips and reports incomplete 40-layer
  cache/operator coverage as expected. QW4-02 join schema remains a gated proposal only.

## 5. CUDA implementation plan

No native `.cu`. Topology probe via torch.cuda/torch.version.hip + live torch.distributed incl.
`get_process_group_ranks`; ROCm execution open. Geometry reuse `spec.py`, `GDNContract`,
`PleHashLayout(ple_layer_index=0)`, `qwen4_qsa_block_select_contract`, `nvfp4_kv_quant`.
QW4-05 `AXES` imported read-only; local recipe validator syntax/valid-fixture parity-tested
against `Endpoint` (deny tokens stricter).
Adapters reuse existing provenance/contracts; runtime modules import no
`rl_engine.integrations`; ops imports lazy. Module dependency is one-way: the
`rl_engine/runtime/provenance/qwen4/` modules import `readback.py` primitives/helpers and
`qwen4/__init__.py` explicitly re-exports the public surface; `readback.py` imports neither
the `qwen4` package nor `rl_engine.integrations`;
no `attention_parity.py`/diagnostic attention adapter is shipped.

## 6. Test strategy

CPU-only (`tests/runtime/provenance`, `tests/runtime/test_provenance_readback.py`):
1. Geometry/schedule/PLE `ple_layer_index=0` constants; QW4-05 AXES/recipe; ATen
   `ple.hash` provider identity (`aten.ple_hash.cuda`/`rocm`, kernel/schedule, production
   flags) and rejection of `pytorch*`/`torch*` or unregistered `aten.*` roles.
2. Identity: `from_metadata` with `tests/models/qwen4/fixtures/{config.json,
   tokenizer_config.json}`; altered bytes/source/revision fail at factory; official
   source/revision vocabulary `spec.REVISIONS` (`huggingface`/`modelscope`) and strict
   raw-record negatives (unknown source/revision, wrong official config/tokenizer hash,
   zero/repeated weight hash, evidence grammar/placeholder deny-token/reference validation
   `placeholder`, `unknown`, `unidentified`, `auto`, reference-like rejected) emit
   `MODEL_IDENTITY_UNPINNED`.
3. Head ownership: TP4 KV2 partial replication R2 local1 **contiguous only** with aligned
   query groups (q0-3/q4-7 -> KV0; q8-11/q12-15 -> KV1; cyclic TP4/KV2 rejected); TP4 Q local4
   R1; indexer query 1/kv R4; TP2 KV local1 R1; SP2; TP+SP disjoint orthogonal groups
   (`axis` must be `tp_sp` whenever both active; `axis=tp` with sp>1 rejected); identical/
   overlapping TP/SP groups for `tp_sp` and non-divisible `world_size` rejected; TP head
   sharding with CP sequence-only (`sp` size 1, `axis=tp`) accepted; full R=G; official
   full_heads geometry required (GDN 16/32, QSA 16/2/4/1) with wrong-full-head negatives;
   GDN
   value->key group alignment; invalid R/local IDs/order/axis active/misaligned groups
   rejected; interleaved unsupported rejected; SP>1 indexer sharded rejected with
   unsupported-v1; six conv channel-order permutations constructible/readable, strict
   `q_k_v` only (others `PROFILE_UNSUPPORTED_V1`), unknown/grouped/interleaved rejected;
   QW4-33 channel-mapping gate documented; full_heads wrong values rejected.
4. Caches: GDN full/sharded shapes/layouts/uniformity/slots/active slots/device/metadata
   negatives; QSA NVFP4 paged two planes, e4m3fnuz rejected, BF16 paged axis orders, training
   FP4 packed/scales optional all-or-none pair (one present/one None rejected) and
   `auxiliary_evidence["qsa.kv_quant.kind"]` per layout (`paged_cache_write` for vllm NVFP4 paged;
   `fused_roundtrip`/`quantize_dequantize` for training_fp4_roundtrip, mandatory even with
   packed/scales; precedence tests: missing/invalid kind/evidence -> OPERATOR_QSA_EVIDENCE;
   valid kind + recipe mismatch/shape/dtype/one-of-pair violation, including paged NVFP4
   two-plane shape/dtype -> OPERATOR_QUANT_RECIPE_MISMATCH;
   valid evidence + FP16/FP32 -> PROFILE_UNSUPPORTED_V1; valid BF16 -> passes; recipe ID QW4-05 syntax valid including
   `e4m3-per16/rounding-v1`, cache/operator exact equality required; malformed/reference ->
   UNKNOWN, mismatch -> MISMATCH), summary kv_fp4 == summary kv_cache_dtype=="nvfp4"
   (per-layer kv_cache_dtype consistency), paged BF16 exact per-axis shape equations/KV
   normalization, training BF16 exact two allowed `kv_axis_order` values/shape equations,
   cross-field layout↔dtype/axis-order/packed-presence/indexer-layout-dtype-paging/recipe-
   scale-presence/page-field combinations rejected at construction/from_dict ValueError,
   FP8 indexer/PLE malformed recipe -> OPERATOR_QUANT_RECIPE_UNKNOWN precedence before
   valid-ID PROFILE_UNSUPPORTED_V1,
   compress_ratio/blocks_per_page derived from `qwen4_qsa_block_select_contract`, FP8 indexer recorded for both
   paged and training QSA layouts with scale/rounding fields/vocabulary and strict
   `PROFILE_UNSUPPORTED_V1`, swizzled/SM100 descriptor rejected via unknown layout/axis
   ValueError or known layout wrong two-plane shape strict OPERATOR_QUANT_RECIPE_MISMATCH,
   indexer layout/dtype/tensor/page-field
   matrix negatives (non-paged page fields required None; paged indexer rank-3/rank-4 shapes;
   FP8 paged shape[0]==num_pages), cache container exact keys/summary field names and
   absent tensor None/list representation, normalized TensorObservation dtype spelling,
   recipe/scale/page/head negatives incl. packed/scales leading-shape and K/V pair shape/
   device mismatches; FP16 TensorObservation accepted for diagnostic
   training_fp4_roundtrip while e4m3fnuz rejected; PLE
   placements/table presence/metadata source/BF16+FP8 recorded/strict unsupported-v1 (FP8
   vocab including namespaced recipe IDs), shard bounds, PLE placement x topology group
   size/rank cross-product (ple size>1 pinned_host/safetensors_stream ->
   PLE_PLACEMENT_MISMATCH; ple_parallel count/rank mismatch or size1 non-1/0 shard ->
   PLE_SHARD_MISMATCH), used_pages bounds, occupancy,
   pinned-host CPU table official ~41GB shape uses metadata fixture under test-only flag,
   small live CPU tensor capture tested, GPU table rejected, GPU-required CPU tensors
   rejected, meta never strict-valid, contiguity policy tested (required for GDN, PLE, and
   training QSA/indexer tensors; paged views allowed), FP8 indexer/PLE recipe syntax
   malformed -> `OPERATOR_QUANT_RECIPE_UNKNOWN` precedence before valid-ID
   `PROFILE_UNSUPPORTED_V1`, empty PLE
   summary fields all None including `storage_quant_rounding_id`/`storage_scale_dtype`/
   `storage_scale_group_size`; TensorObservation live/metadata storage_kind, default strict
   rejects metadata (including claimed cuda) with `TENSOR_OBSERVATION_UNVERIFIED`, test-only
   `allow_metadata_only=True` permits CPU schema fixtures, live small CPU tensors vs GPU
   fields matrix;
   empty/partial GDN and QSA caches derive precision fields per table (None/False for empty)
   and reconstruct/fingerprint deterministically.
5. Operators/split:
   - split kinds incl. lm_head {reduction_k, vocab_shards}, `none` disabled allowed for every
     role, role-specific kind/none membership; missing split_policy on any split-capable role
     raises (no default), default none only non-splittable roles; source required/allowlist/
     reference check; none disabled (no split.plan_backend/source aux); reduction_k/
     vocab_shards/kv_tokens total coverage start0/total_units; single-plan kv_tokens only
     CP=1; active kv_tokens at CP>1 or SP>1 or plan backend aux at CP>1/SP>1 emits
     `PROFILE_UNSUPPORTED_V1`; disabled none allowed at CP>1/SP>1; downcast final_write
     required for split reductions; fallback propagated to split+entry (`fallback_reasons`
     tuples) and strict rejected; split-plan backend qualified allowlist dual layer
     (adapters raise ValueError on empty/not-qualified; validator emits
     PROFILE_UNSUPPORTED_V1 empty / OPERATOR_SPLIT_MISMATCH; fixture catalog populated
     monkeypatched passes; forbidden phrase/token rejection takes precedence even if
     allowlist contains ID: repo-shaped `flashinfer_requested_only`,
     `deterministic_cp_fallback`, `contract_reference` rejected even with fallback=False);
     `operator_backend_from_attention_plan` split-kind mapping (disabled non-fallback -> none
     with no split.plan_backend/source aux and strict-eligible disabled fixture incl. default
     plan backend/source, otherwise kv_tokens), single-plan CP1 active accepted, fallback/
     source/backend propagation and explicit kernel/schedule/actual_backend; required
     explicit production/reference flags; reference/placeholder non-fallback plans raise
     before construction; fallback plan with default reference backend constructs diagnostic
     fallback entry (fallback true) and strict emits primary OPERATOR_FALLBACK; plan
     accum_dtype normalization fp32->float32 and explicit `accumulator_dtype` matching
     (mismatch raises ValueError); plan adapter records no dispatch phase-attestation aux
     and phase-scoped plan entries pass strict without them; plan quant_scale_rounding_id accepted/validated
     and strict-positive NVFP4 attention fixture constructed through plan adapter; deferred
     plan-set/digest APIs absent; raw strict-invalid SplitPolicyReadback records
     constructible/parseable and validator emits deterministic codes (missing/auto/actual
     mode/size/kind/boundaries incl. fixed-width non-final width != actual_split_size and
     final width > actual_split_size negatives/merge/source/fallback/downcast/plan backend);
     split.plan_source
     aux/reference absent; expected_fallback disagreement adapter-only ValueError (no
     validator code); rule-to-issue mapping negatives incl. policy invalid vs
     policy mismatch, qsa.kv_quant evidence codes, QSA cache recipe mismatch code, and code
     precedence.
   - phase selectors/prefill/decode/chunked_prefill, per-layer `@layer` vs aggregate conflict/
     coverage, key selector ↔ `layer_scope`/`phase_scope` exact equivalence and base-scope
     membership mismatch rejection, homogeneity helper full-partition requirement/partial
     aggregate ValueError, phase-attestation aux exclusion from equality/merge,
     `operator_readback.execution_mode` NOT selector-dependent (different execution modes
     in aggregate raise divergence), fallback OR
     semantics (including split fallback merge and `fallback_free`); adapter non-suffixed
     phase differences.
   - dispatch/OperatorReadback/gemm/semantic adapters (attention-readback adapter not
     shipped): registry/vLLM/Megatron shapes; registry top-level `actual_backend`/
     `capability.backend_id` and `prior_rejections` fallback reason mapping; requested
     override policy (no overwrite); capability implementation_kind; shared extractor
     actual-backend precedence incl. Megatron packed sequences (all-equal/missing/conflict),
     execution.gemm_backend vs composite execution.actual_backend role-aware selection
     against real vLLM FFN/attention/Megatron dicts and nested fallback scan, deterministic
     total flattening (None omission, empty mapping omission, empty scalar list emits `"[]"`
     except empty fallback_reason(s) lists omitted, empty fallback_reason(s) strings omitted,
     `[None, None]` encodes `[null,null]`, empty/non-ASCII strings,
     list-of-lists/tuple-of-tuples hashing, semantic_instance/deterministic_projection/
     sequences hashes, collision errors, illustrative-not-exhaustive examples against real
     extra keys) against real contract/dispatch payloads; optional operator_key consistency;
     dispatch nested platform/phase paths (execution.runtime_platform/framework_layout/
     captured_attention_phases/pcp inner phase) requiring explicit attention_phase/
     chunked_prefill_attested/counts; missing markers, mixed/pcp-without-inner/collapsed
     fail closed; source-domain detection forcing standard_softmax/rejecting qsa.* even
     with caller qwen4_qsa marker, required source_producer; platform token scan scope
     (identity/platform aux only; semantic/reference paths and notes exempt); aux fallback
     scan key-token rule (truthy fallback-like keys rejected; false flattened fallback/empty
     reason list allowed; non-empty fallback_reason(s) sets fallback; required QSA/logp true
     booleans pass; nested rejection);
     `accum_dtype`/`acc_dtype`/`accumulator_dtype`/`contract.reduction.acc_dtype`/
     `split_kv_accum_dtype` source cross-check on real attention runtime provenance;
     semantic
     `OperatorResolution`+`OperatorInstanceProvenance` fixtures,
     all relation/target/fingerprint checks, fallback_attempts mapping/strict rejection,
     classifier flag mapping; exact `OperatorReadback` fixture role-aware FFN/gemm precedence,
     flag/fallback-reason mapping,
     target/execution_side cross-check, and native/production route rejection; classifier
     exact normalization/known IDs/bounded tokens/path separators/uppercase/`rl_engine.` raw
     module-class rejection (aux paths classified only); identity catalog
     `QWEN4_QUALIFIED_OPERATOR_IDS` (`QualifiedOperatorIdentity` platforms/required_aux; all
     required keys present with empty tuples except default ple.hash; missing-key vs
     empty-tuple diagnostics; fixture catalog monkeypatched all roles; wrong-platform
     canonical ID rejected); QSA per-role required_aux; generic adapters require explicit
     `readback_domain` for qsa.* and standard_softmax marker rejected for every role
     including gemm/lm_head; ATen `ple.hash` identity and unregistered ATen deterministic
     `OPERATOR_POLICY_INVALID`; deterministic capability + reference-like ID
     (`pytorch-deterministic-cp-attention-reference`) maps reference flags, production+
     reference contradiction rejected; gemm det_gemm default-auto fallback=true with reason (strict
     rejects `OPERATOR_FALLBACK`), explicit sm90 fallback=false/configured probe passes and
     unconfigured sm90 probe raises (`_EXT_AVAILABLE`/callable/marker() predicate mirrored),
     configured cublaslt passes, unconfigured explicit
     cublaslt raises ValueError via monkeypatched env/helpers/probes, ROCm MFMA probe
     configured/unconfigured (MFMA contract id unavailable raises ValueError);
     aux scalar-only nested rejection; adapter `OperatorReadbackRecord(operator_key,
     entry)` return contract and missing-required-arg ValueError; placeholder deny-token
     handling incl. requested policy auto exemption; fallback token detection; reference
     names `torch_distributed_balanced_tree` and `pytorch-vocab-parallel-logp-ws2`
     rejected production; semantic_instance.target extraction/agreement in dispatch and
     operator_readback; non-fallback `prior_rejections` populates only entry
     prior_rejections and not fallback_reasons; Vime linear `_provider_impl` provenance
     requires explicit provenance_source=vime; split.* aux keys other than
     split.plan_backend (incl. split.plan_source) rejected; attention_mode phase-agnostic
     negative; rank>0 TP4/KV2 QSA and GDN global-head alignment positive tests.
   - adapter edge rules: semantic registry concrete implementation paths without deny
     tokens (`rl_engine.ops.ffn.qwen3.Qwen3FFNOp`) do not force reference (explicit flags
     required) while pytorch/native/reference paths force reference/contradiction; semantic
     trace.target relation; plan adapters explicit actual_backend distinct from split
     backend + expected_fallback mismatch raises + adapter ValueError vs validator issue
     codes for split backend allowlist; callsite_scope default/explicit; platform scan
     splits letter/digit (`sm90`,`gfx942`) and rejects wrong-platform tokens; dispatch
     provenance_source explicit/inference and accurate vLLM attention/FFN, Megatron,
     registry flatten examples; exact source-domain standard indicators do not misclassify
     `qwen4.qsa.attention`/`qsa_attention`; Megatron sequences absent/empty fallthrough vs
     partial/conflict ValueError; vLLM logp provenance matching both registry and vllm
     inference requires explicit provenance_source; vime provider/linear_logp shape and
     direct ProviderResult ambiguity: real `logp.py`/`linear_logp_provider.py`
     capability/contract/actual_backend + request/execution/cp_row_ownership/
     token_row_ownership/num_vocab_tiles payloads match both registry and vime inference,
     require explicit `provenance_source="vime"` (registry alone without explicit raises),
     and flatten under `vime.*`; real `MegatronLogpOperator` nested `provider.target`/
     `linear_logp.target` target extraction/agreement and explicit target kwarg; explicit
     non-empty fallback_reason sets fallback true even when scan false; flattened route
     target aux keys (`operator_readback.provenance.*target`) cross-checked against
     execution_side; explicit requested_backend must equal trace.requested_backend;
     attention_mode phase attestation and attention_phase aux mapping; empty fallback_reason
     string flatten omission; None scalar list JSON null; attention_mode inner phase;
     deterministic-attention raw class path terminal token reference-like; entry/split
     fallback_reasons invariant codes; operator_readback exact aux keys;
     phase-suffixed all forbidden vs phase-agnostic non-suffixed rules; chunked-only
     attestation markers; PCP exact metadata keys; validator re-checks aux
     dispatch.attention_phase/chunked_prefill_attested only on dispatch entries carrying
     those keys or dispatch.provenance_source (plan/gemm/semantic/operator_readback/direct
     phase-scoped entries pass without phase aux; operator_readback phase-scoped test
     confirms no fabricated phase aux); nested strict_core_id/
     strict_schedule/acc_dtype/accum_dtype mismatch raises; qwen4_qsa readback_domain on gemm/lm_head
     rejected; dispatch.target route mismatch/standalone rejected; ROCm-shaped
     operator_readback provenance (authored platform rocm vs injected top-level
     runtime_platform cuda, and no-authored-platform HIP helper injection) accepted through
     strict validator with exact platform_source value and conflicting top-level
     runtime_platform omitted from flattened aux; real vLLM/Megatron OperatorReadback with
     nested execution.runtime_platform accepted as platform_source runtime_platform; nested
     execution.runtime_platform conflict rejected; authored platform mismatch rejected;
     strict platform aux scan still rejects any conflicting emitted value on rocm;
     qsa.producer required independently in strict even when catalog required_aux omits it;
     FlashInfer/CP-reference/vime payloads detected; standard source detector
     called by every adapter rejects qsa.* using dense
     provenance/descriptor/gemm/plan IDs incl. registry `single_batch_fa4_kernel_sm100_no_splitkv`,
     while a QSA-prefixed descriptor using semantic_op="attention" is not flagged unless
     another standard indicator is present;
     gemm_sm90_probe default resolves backends.extension._C safely when extension absent
     (probe false -> ValueError, no rl_engine._C AttributeError).
   - role/phase/scope/callsite/conditional rules, HC CALLSITE_CATALOG attention/moe
     partition vs homogeneous all, mixed all+per conflict/coverage, singleton role @callsite
     rejected; phase-suffixed `phase_scope=all` forbidden (per-phase entries required),
     phase-suffixed explicit phase_scope only; non-suffixed phase_scope all phase-agnostic
     provenance requirement; accumulator null roles/mapping, recipe per role
     (BF16 QSA `qsa.kv_quant` unexpected; indexer FP8 recipe mirror/match and strict
     unsupported; low-bit expert recipe recorded/strict unsupported; malformed unknown),
     per-phase lm_head fused conditional against unique covering logp evidence (missing/
     invalid evidence and wrong per-phase coverage rejected), qsa.kv_quant conditional;
     phase/layer/callsite selector partition coverage and aggregate helper full-canvas scope
     semantics (phase-suffixed roles aggregation raises; non-suffixed phase-partition
     aggregate works; aggregate callsite_scope all; mode auxiliary excluded).
6. Topology: 7 axes, membership preserved in `get_process_group_ranks` order (fake accessor
   test; no `sort_ranks` kwarg), world>1 all None rejected, sentinel vs explicit size-1
   group forms validated (sentinel exactly size1/rank0/none/empty; explicit size1 requires
   members=[rank] and real backend != none; non-None sp_layout at explicit SP size 1 emits
   TOPOLOGY_SP_LAYOUT), transport normalization/platform checks,
   single-rank Gloo test initializes with explicit `MASTER_ADDR`/`MASTER_PORT` or file
   rendezvous env, full RuntimeTopologyProbe protocol injected on CPU (hip_version/platform
   consistency, cuda_available, device_type=="cuda", device_name storage,
   device_count/current_device resolution), uninitialized topology serializes all seven
   sentinel axes, architecture normalization (`sm{major}{minor}`, `gfx...` suffix
   stripping), `sp_layout` class fields/input-only `sp_members` from_mapping factory
   (six-key mapping exact, sp_members length/range/cumulative validation, digest computed,
   extra sp_members/cross_rank_sha256 keys rejected) and validation under SP>1
   (unequal/zero shards, `total_tokens > 0`, cumulative
   `local_token_start == sum(shard_lengths[:sp_rank])`, length sum,
   `canonical_sp_layout_sha256` recomputation/tamper/placeholder/membership digest
   mismatch -> TOPOLOGY_SP_LAYOUT; topology sp membership length -> TOPOLOGY_MEMBERSHIP);
   SP+CP >1 hard
   gate emits PROFILE_UNSUPPORTED_V1 at topology.groups; TP/SP
   orthogonal tp_sp check (both active requires tp_sp; identical/overlapping rejected,
   non-divisible world rejected); injected probe + real single-rank Gloo group test (Gloo
   operations real; probe injected on CPU host).
7. Schema/verdict: top-level exact keys/class names/`RuntimeProvenanceIssue` fields/schema
   literal and canonical JSON encoding; `assert_qwen4_runtime_provenance` semantics
   (AssertionError unless passed+complete+fallback_free); programmatic complete strict
   fixture passes with complete fixture identity catalog (monkeypatched for all roles),
   `ple.hash` default ATen identity, and test-only metadata flag (explicitly synthetic
   strict-positive scope; no production strict pass claimed on base; no external tracker
   or plan-set inputs exist in v1); with default catalog (only ple.hash) or with default
   metadata strict fails closed; `complete` requires exact required-cell
   coverage (partial cells -> complete false despite entries present); disabled single-plan
   attention `none` fixture pass; complete includes
   PLE (missing PLE -> complete false, empty PLE summary nulls incl. storage scale fields);
   live CPU tensors under CUDA topology fail; small live `from_tensor` CPU capture is a
   standalone test, while strict-valid PLE table uses metadata fixture for the official
   ~41GB pinned-host shape (no small live table can satisfy official table shape);
   empty/partial GDN and QSA caches precision derivation (`None`/`False`) reconstruct/
   fingerprint; roundtrip/fingerprint/canonicalization/from_json negatives (from_dict
   checks structural/derived summaries/fingerprint; strict uses module catalogs and record
   evidence only); metadata strict rejection, serialized metadata rejection, tampered
   storage_kind JSON without fingerprint update rejected; documented self-attestation
   limitation; BF16 KV diagnostic passes evidence gate while FP16 training round-trip emits
   `PROFILE_UNSUPPORTED_V1`; `e4m3-per16/rounding-v1` strict-valid when consistent; zero/
   repeated weight hash and placeholder evidence rejected; every issue code negative,
   including rule-to-issue mapping cases; construction-vs-strict ownership tests (table in
   §2.11): architecture regex/unknown enum/malformed schema, QSA layout cross-field
   combinations, BF16 KV/indexer shape equations, page-field combinations, QSA FP8/NVFP4
   recipe field presence/scale-dtype/group, split malformed types raise ValueError only
   (no strict code), while strict codes (topology transport/membership/sp_layout, head
   sharding, cache device/occupancy/profile/recipe, PLE placement/shard/frozen, split,
   operator policy/scope/split/fallback, identity pin) are exercised from raw records
   constructible/parseable via public constructors/from_dict; sp_layout sp_members not
   stored, digest mismatch emits TOPOLOGY_SP_LAYOUT, groups membership length emits
   TOPOLOGY_MEMBERSHIP.
8. Integration/import boundary: AXES/recipe validator syntax/valid-fixture parity with
   QW4-05 `Endpoint` (`e4m3-per16/rounding-v1` is syntax-valid and strict-valid when
   cache/operators agree; malformed IDs/reference tokens rejected by deliberately stricter
   local deny checks, cache/operator mismatch rejected),
   GDNContract, PleHashLayout,
   SplitKVExecutionPlan, fixtures; raw registry/vLLM/Megatron/vime provenance extraction and
   flattening;
   semantic `OperatorResolution`/`OperatorInstanceProvenance` fixtures, trace strict/
   non-strict/all relation fields/target/fingerprint/fallback_attempts mapping; exact
   `OperatorReadback` fixture native P/P route rejection, fallback reason extraction, flag
   mapping, execution_side target cross-check, zero-call rejection, rl_kernel accepted;
   standard_softmax marker is rejected for every role (including qsa.attention and
   gemm/lm_head) with `OPERATOR_DOMAIN_MISMATCH`, while direct Qwen4 entries with populated
   fixture qualified-ID policy and required QSA evidence keys pass; TensorObservation
   live-vs-metadata construction; assert runtime modules do not import
   `rl_engine.integrations` at runtime (no-QW4-05/attention-binding source-edit check is a
   PR diff/CI review check, not a brittle pytest file-hash assertion).

Review-39 regression tests cover: split plan vs disabled policy conflict (dispatch,
OperatorReadback, serialized records); backend/flag/profile-only conflicts (adapters and
serialized aux); OperatorReadback prefill/mixed phase misattribution; aggregation
pre-validation and non-disappearing strict failures; topology probe failure and
TP/CP execution/PCP topology conflicts with requested-vs-actual separation; plural/nested
fallback reasons; strict bool `allow_metadata_only`; complete SP2 unequal-shard positive;
four-layer joint fixture; and the full GPU guarded path.

GPU-guarded test: skipif no GPU; `read_qwen4_topology` incl. process group ranks/membership
with an actual single-GPU group if initialized or None axes; builds a complete strict record
with live official-geometry GDN/QSA observations, PLE `safetensors_stream`, checks live
evidence/serialization/wrong-device negatives, and includes a separate two-GPU
`skipif(device_count<2)` NCCL membership test (unrun in CPU-only CI).

Not run locally: no GPU (`torch 2.15.0+cpu`), GPU test skipped; ROCm/multi-rank/real engines/
real hashes/full PLE table not validated; SM100 swizzled NVFP4 and FP8 indexer/PLE marked
unsupported v1 (readback recorded, strict fails). Runtime test skips comprise one missing
optional dependency (`transformers` in `test_stateless_hf_integration.py`) and three
hardware-guarded tests (ROCm/aiter attention, CUDA/ROCm Qwen4 live evidence, and two-GPU
NCCL membership). QSA attention roles are phase-suffixed and not aggregatable in v1;
aggregation assertions are covered by GEMM entries.

Commands:
```bash
python3 -m pytest tests/runtime/provenance tests/runtime/test_provenance_readback.py -q
python3 -m pytest tests/runtime -q
python3 -m pytest tests/contracts/test_qwen4_precision_profiles.py tests/contracts/operators/test_attention_contract.py -q
python3 -m pytest tests/models/qwen4/test_arch_fingerprint.py tests/models/qwen4/test_ple_ngram_hash.py -q
python3 -m pytest tests/ops/quant/test_nvfp4_kv_quant.py tests/ops/attention/test_attention_cross_config_binding.py -q
python3 -m ruff check rl_engine/runtime/provenance/readback.py rl_engine/runtime/provenance/qwen4 tests/runtime/provenance tests/runtime/test_provenance_readback.py
python3 ci/run.py layout -q
mkdocs build --strict -f mkdocs.yaml  # if docs tooling installed
```

## 7. Risks/limitations

1. No live Qwen4 engine; adapters supply real tensors/groups; v1 layout assumptions (NVFP4
   two-plane, indexer paging, PLE sharding/conv, SM100/FP8 unsupported) gated with
   QW4-11/22/25/35. No collective instrumentation/tracker is shipped (deferred follow-up;
   requires owner scope confirmation).
2. Self-attested kernel/schedule/accumulator/recipe/production fields constrained by registry/
   plans/OperatorReadback/semantic/gemm helpers and qualified identity catalogs, but no kernel
   relaunch. `QWEN4_QUALIFIED_OPERATOR_IDS` base catalog contains only `ple.hash` ATen
   identities; strict fails closed for all unpublished roles until owners populate
   platform/required_aux/flags/accumulator identities; tests monkeypatch a complete fixture
   catalog only for synthetic populated-path positive tests.
3. GDN layout and head ownership v1 contiguous shard_order; interleaved needs schema extension.
4. Torch no group registry; None for existing group adapter error; membership/order recorded.
5. ROCm/multi-rank unexecuted; ROCm FP8 unsupported v1; FP16/FP32 QSA round-trip and FP8
   indexer/PLE recorded but fail strict as unsupported-v1 profiles.
6. Schema evolution: new roles/layouts/callsites/fields need version bump; unknown values fail
   closed.
7. Per-phase framework dispatch provenance requires explicit phase attestation
   (`attention_phase`/counts/chunked marker) from QW4-34/48/50; current incomplete shapes fail
   closed. Feature work outside row requirements (collectives/tracker, SplitKV plan-set summary/
   digest, QW4-02 join code, engine instrumentation) is deferred follow-up requiring owner
   confirmation.
8. Production `det_gemm_fallback_reason()` in default CUDA auto mode reports a reason that
   QW4-39 records as `fallback=True`; strict rejects `OPERATOR_FALLBACK` until gemm owners
   reconcile or strict runs use explicit qualified configuration. Explicit unconfigured
   `cublaslt_nosplitk` raises ValueError in the adapter.
9. Active `kv_tokens` split at CP>1/SP>1 is fail-closed (`PROFILE_UNSUPPORTED_V1`) because
   plan-set/SP split evidence is deferred; TP/SP full cross-rank orthogonality and
   `sp_layout` producer emission need QW4-33/34 coordination. `QWEN4_KV_FP4_RECIPE_ID` is a
   non-enforced proposal pending QW4-05/QW4-21 alignment (syntax-valid consistent IDs like
   `e4m3-per16/rounding-v1` are strict-valid).
10. TensorObservation strict validation requires live tensors by default; the
    `allow_metadata_only=True` keyword exists only for CPU schema tests and is never
    serialized. Official ~41GB pinned-host PLE table uses metadata fixture in tests; no small
    live table can satisfy official shape. `storage_kind="live"` is capture-time producer
    self-attestation (not cryptographically verifiable from JSON), relying on trusted runtime
    producers. QW4-02 join schema/per-operator digest is a gated proposal only (no join code
    shipped). GPU/ROCm/real-engine paths are unrun locally.
11. PLE `pinned_host` placement is producer attestation only: `TensorObservation` records
    shape/dtype/device/contiguity but not `is_pinned()`, so strict requires a CPU
    `loaded_tensor` observation but cannot independently prove pinned memory; adding
    explicit pinned readback requires a schema version bump. `sp_layout`
    `cross_rank_sha256` is a local ranked digest, not a cross-rank equality digest.
12. GDN/QSA/PLE geometry constants in `qwen4/common.py` derive from `qwen4_spec`
    (`OFFICIAL_FINGERPRINT`, `TEXT_SEMANTICS`, `LAYER_TYPES`): GDN 16/32 heads and 128 dims,
    QSA 16/2/4/1 heads and 256/128 dims, PLE layer/embed/head/shard/conv geometry, and NVFP4
    packed/scale/row bytes (256-dim head -> 128 packed + 16 scale = 144 bytes).
    `_GDN_CONTRACT`, `PleHashLayout`, `qwen4_qsa_block_select_contract`, and
    `ple_table_geometry()` remain instantiations/test checks over spec inputs. Validation
    constants that the model spec does not define (the pinned PLE table row/stride
    assertions and digest/hex grammar checks) stay local to the validating module. The
    Qwen4-specific modules are grouped under `runtime/provenance/qwen4/` with an explicit
    `__init__.py` re-export entry point and no monkeypatch forwarding.

## 8. Resolved notes

- `quant_scale_rounding_id` canonical; QW4-05 `kv_recipe_id` mapping documented; local
  validator syntax/valid-fixture parity-tested (deny checks stricter); no hardcoded new
  recipe ID enforced strict; proposed
  `QWEN4_KV_FP4_RECIPE_ID` coordination-only until owners confirm.
- CP/DP required explicit axes; execution_side uses `training/rollout/standalone`.
- Shared module path: `readback.py` + `qwen4/` package (no `attention_parity.py`; diagnostic
  attention-readback adapter/parity validator deferred); join record in §4; QW4-02
  confirmation gate. No edits to QW4-05 or attention-binding files.

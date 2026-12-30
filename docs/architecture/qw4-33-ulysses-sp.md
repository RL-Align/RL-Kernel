# QW4-33 Ulysses SP all-to-all for Qwen4 GDN and QSA heads

Status: design for a local implementation and test candidate on branch
`feat/qw4-33-ulysses-sp`, for [RFC #923][rfc923] work item **QW4-33**
(`qwen4_ws2_ulysses_sp`, `Ulysses SP all-to-all for GDN and QSA heads; equality with
SP1`). Maintainer scope:
[claim](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7653803096) and
[assignment](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7654360997)
limit this CUDA-track change to the Ulysses SP all-to-all / SP1-equivalence harness.

This environment has no CUDA or ROCm device: only CPU/Gloo validation is executable
here. **Acceptance status: NOT CLAIMED locally.** CUDA/ROCm hardware execution, GPU
SP1 arithmetic equality and target-device evidence are **unverified** and explicitly
out of scope for this local candidate; row acceptance requires the target-hardware
evidence in §8 and maintainer confirmation/waiver. This change makes no ROCm claim. The harness entry points are the library functions and
pytest modules below, accompanied by minimal suite input
`configs/suites/ws2/qw4-33-ulysses-sp.json` and local evidence
`reports/experiments/qw4-33-ulysses-sp.md`; no CLI wrapper or CI wiring is added
(maintainers may request a thin `tools/validation/distributed` runner).

## 1. Goals and non-goals

### Goals

1. Define the Ulysses sequence-parallel (SP) token/head layout for Qwen4-35B-A3B:
   - Gated DeltaNet (GDN): 16 key/query heads, 32 value heads, key/value head dim 128
     (key-head repeat factor `32/16 = 2`).
   - QSA attention: 16 query heads, 2 key/value heads, head dim 256 (GQA factor
     `16/2 = 8`).
2. Implement a bit-exact sequence-sharded <-> head-sharded all-to-all exchange for
   contiguous head groups, single-role and multi-role, with autograd (backward of either
   direction is the opposite data movement) and explicit participation rules for
   zero-token ranks and empty local losses.
3. Provide Qwen4 boundary helpers:
   - `Qwen4GDNSPLayout` exchanges pre-conv `q`, `k`, `v`, gated-norm gate `z`, and gate
     inputs `a`, `b` (QKVZ/a/b layout owned by QW4-14) and the `[T, 32/P, 128]` output.
   - `Qwen4QSASPLayout` exchanges post-QK-norm/post-mRoPE `q` and post-FP4-round-trip
     `k`, `v` and the `[T, 16/P, 256]` attention output.
4. Provide an SP1-equivalence harness comparing raw bits of single-rank and simulated SP
   executions: QSA actual-geometry strict attention, GDN canonical per-head recurrence +
   named ownership/no-exchange controls + batched actual-geometry diagnostic, QSA
   no-exchange control, multi-step GDN state handoff, negative controls.
5. Acceptance scope is exchange/head-layout byte preservation plus the CPU/Gloo
   SP1-equivalence harness; GPU arithmetic head-count invariance is owned by WS1
   operator rows (QW4-14..24) and requires separate GPU-side tests. CUDA hardware
   evidence is planned as unrun 2-rank and 4-rank exchange/autograd modules plus the
   supervised zero-shard probe; an SP4 CUDA platform claim requires running the 4-rank
   NCCL module successfully.
6. Test CPU/Gloo paths locally and keep GPU tests hardware-gated (skipped here).

### Non-goals

- WS1 arithmetic: no GDN/QSA device kernels, chunked scan, causal conv, gated RMSNorm,
  QSA sparse attention, indexer score/top-k selection, FP4 KV quantization, QK-norm,
  mRoPE, or output gate implementation. Those belong to QW4-14..24.
- QSA indexer MQA (4 query heads, 1 shared key head, d128, compress 4, 512 blocks =
  2048 tokens) and block-selection arrays are not sharded. Indexer SP policy is deferred
  to QW4-22/QW4-23. `require_qwen4_qsa_indexer_sp(sp_size)` is a no-op for `sp_size == 1`
  and raises `UlyssesSPError` for `sp_size > 1` as an unsupported-configuration refusal.
  `Qwen4QSASPLayout(topology, *, dense_proxy=False)` enforces it: at P>1 the default
  layout's `require_supported()` calls `require_qwen4_qsa_indexer_sp(P)` (raises), so
  the indexer guard is not dead policy; only explicit `dense_proxy=True` enables the
  dense causal attention-block proxy at SP2 (P divides 16 and 2) and skips the guard.
  The harness constructs `Qwen4QSASPLayout(..., dense_proxy=True)`; model/QSA-layer
  adapters still must call `require_qwen4_qsa_indexer_sp(sp_size)` and follow up
  QW4-24/48/50. Tests cover guard(1) no-op, guard(2)/guard(4) raising, default layout
  P>1 raising, and `dense_proxy=True` SP2 succeeding.
- QSA attention-block wrapper ceiling is SP=2 (2 divides both 16 and 2; SP4+ needs
  KV-head replication). **Full Qwen4 QSA layer/model execution is SP1-only** until the
  indexer/selection policy and QSA sparse attention (QW4-24) land. The hybrid Qwen4
  model is SP1 at model level; GDN SP2/SP4 harness cases are runnable proxies and GDN
  SP8/16 are layout/simulation extensibility only. Rollout/decode SP is out of scope
  (QW4-19/QW4-36).
- Non-exchanged metadata (`cu_seqlens`, state `indices`, document starts, global
  positions, QW4-23 selection arrays) is caller-owned and must be identical/identically
  ordered on every rank; it is **not part of the exchange API or validated here**. The
  harness generates its own metadata fixtures to drive the GDN/QSA references.
- Conv, gated RMSNorm, Q/K L2 norm, gates, QK-norm, mRoPE, FP4 round-trip and QSA sparse
  attention arithmetic are unverified dependencies. Gated RMSNorm is assumed head-local
  (per-V-head reduction over `V=128`) and QK-norm per query/key head over `D=256`; if
  QW4-15/QW4-20 differ, cross-head reduction/exchange must be added outside this layout.
  Landed base-branch entry points `rl_engine/reference/rope/mrope.py`/`NativeMRoPEOp`
  (QW4-20), `rl_engine/reference/quant/nvfp4_kv_quant.py` (QW4-21), and
  `rl_engine/ops/attention/qsa_block_select.py` (QW4-23) are **landed but
  unexercised/unintegrated** here (the exchange harness uses caller-replicated metadata
  and a dense causal stand-in; boundary negative tests cover shape/dtype/rank rejection
  where CPU-accessible, otherwise qualification is follow-up). QK-norm weight shape and
  replication are not fixed by this row (QW4-24); if shared across Q heads/tokens or
  replicated, the future QSA adapter must SP-reduce its gradient outside this layout,
  mirroring the GDN replicated-norm rule.
- Packed-varlen shard construction/FSDP2/verl binding, CUDA graphs/overlap,
  TP/EP/CP/PLE/MTP/vision composition, performance claims, ROCm hardware claims and CI
  registration are outside this row (QW4-32/34/35/36/50/51/66).

## 2. Layout, topology and wire format

`UlyssesSPTopology(sp_size, sp_rank, shard_lengths)` (frozen/immutable value object;
`sp_rank` is the **group-local**
rank within the SP process group/subgroup, not the global torch rank; `transport.rank`/
`group_rank` from `dist.get_rank(group)` use the same group-local convention):

- `sp_size`: positive Python `int`, bools rejected.
- `sp_rank`: nonnegative Python `int` `< sp_size`, bools rejected.
- `shard_lengths`: list/tuple of exactly `sp_size` nonnegative Python `int`s (bools
  rejected), stored as a tuple, with `T = sum(shard_lengths) > 0`. Rank `i` owns global
  token range `[sum_{k<i} S_k, sum_{k<=i} S_k)`.
- `UlyssesSPTopology.equal(total_tokens, sp_size, sp_rank) -> UlyssesSPTopology`:
  validates positive `total_tokens`/`sp_size` and `0 <= sp_rank < sp_size` (bools
  rejected), rejects `total_tokens % sp_size != 0` with `UlyssesSPError`, returns equal
  shards.
- `token_range(rank=None) -> (start, end)` half-open (default `sp_rank`; explicit rank
  must be a nonnegative non-bool Python int `< sp_size`).
- `local_heads(num_heads, *, name="num_heads") -> int`: positive int (bools rejected),
  requires `num_heads % sp_size == 0`.
- `head_range(num_heads, rank=None, *, name="num_heads") -> (start, count)` (validates
  `num_heads` positive non-bool int divisible by `sp_size` like `local_heads`; explicit
  rank validated as nonnegative non-bool int `< sp_size`).
- `to_dict() -> {"sp_size", "sp_rank", "shard_lengths", "total_tokens", "local_tokens",
  "token_range"}`; `cross_rank_dict() -> {"sp_size", "shard_lengths", "total_tokens"}`.

Tensors are 3-D `[tokens, heads, head_dim]` (`heads > 0`, `head_dim > 0`), strided
layouts only, activation dtypes FP32/BF16/FP16. Sequence-sharded: rank `r` holds
`[S_r, H, D]` (all heads, its tokens). Head-sharded: rank `r` holds `[T, H/P, D]` (full
sequence, contiguous head slice `[r*H/P, (r+1)*H/P)`), requiring `H % P == 0`.

Sequence-sharded -> head-sharded on rank `r` (P>1):

```text
send = local.reshape(S_r, P, H_local, D).permute(1, 0, 2, 3).contiguous()
             .reshape(P * S_r, H_local, D)          # flattened dim 0 is split axis
input_split_sizes  = [S_r] * P
output_split_sizes = [S_0, ..., S_{P-1}]
received on rank j: [T, H_local, D]                 # source-rank order = token order
```

Head-sharded -> sequence-sharded on rank `r` (P>1):

```text
send = head_sharded.contiguous()                    # materialize; [T, H_local, D]
input_split_sizes  = [S_0, ..., S_{P-1}]
output_split_sizes = [S_r] * P
received = [P * S_r, H_local, D]
    .reshape(P, S_r, H_local, D).permute(1, 0, 2, 3)
    .reshape(S_r, P * H_local, D).contiguous()      # global head order restored
```

The 4-D `[P, S_r, H_local, D]` view must not be passed directly to
`all_to_all_single` (dim 0 would be `P` vs split sum `P*S_r`). Pairwise split
compatibility holds for equal, uneven and zero shards: sender `r`'s split to `d` equals
receiver `d`'s split from `r`. The inverse is the exact transpose (permutation) of the
forward map; no arithmetic/casts.

- **P = 1**: validates `[T, H, D]` and returns the input unchanged when contiguous or a
  contiguous copy when strided; no collective, no `torch.distributed` access; `group` and
  `transport` arguments are ignored without inspection; no Ulysses exchange autograd node
  is created (a strided copy may create the standard PyTorch `.contiguous()` node). A
  P=1 call cannot detect a peer that chose P>1; callers agree on topology.
- **Zero-token shard** (`S_r = 0`, global `T > 0`): rank `r` still participates in every
  collective. Sequence->head sends zero rows and receives the full `[T, H_local, D]`;
  head->sequence sends its token segments and receives an empty `[0, H, D]`. No padded
  tokens enter recurrence/attention. Global `T == 0` is rejected by topology.
- **Autograd**: forward is one preflight collective plus one `all_to_all_single` per role.
  Each `Function` calls `ctx.set_materialize_grads(False)` in forward and saves on
  `ctx`: `op`, forward `direction`, topology, role specs `(name, global_heads,
  head_dim, dtype, original_shape)` plus input/output shapes/dtypes, resolved exact
  device, and the exact resolved `group`/`transport` objects (including a default
  transport created in forward); forward enters `torch.cuda.device(device)` when the
  common device is CUDA before observation/preflight/collective; backward reuses them
  and enters `torch.cuda.device(device)` when the saved device is CUDA. Backward reuses the saved group/transport objects but not a cached observation:
  it calls `transport.observe()` fresh inside the CUDA device guard before building the
  local record (observe exceptions folded as in forward); forward observation snapshots
  are not cached. **Backward preflight** is explicit: it constructs `UlyssesRoleObservation`s from
  the saved role specs with flipped direction (forward `seq_to_head` -> backward
  `head_to_seq`, and vice versa) and split arrays swapped accordingly; each output
  gradient tensor is validated against the saved output shape/dtype/device (a `None`
  unused-role gradient is locally zero-filled to that exact shape/dtype/device before
  observation); the same record schema/canonical comparison/pairwise split rules as
  forward apply, and failures map identically (`UlyssesSPPreflightError` synchronized,
  `UlyssesSPUnavailable` for collective/runtime failures). `Function.backward` enters
  one preflight plus one `all_to_all_single` per role; it never short-circuits on empty
  tensors or `needs_input_grad`; after the collective, inputs with
  `needs_input_grad=False` return `None`. All ranks must enter forward/backward with the
  same role set/order and actually enter backward (output connected or anchored). Every
  rank must have at least one role input with `requires_grad=True` to enter backward; if
  all inputs on a rank are detached, that rank's exchange output does not require grad
  and `ulysses_backward_anchor` cannot repair it (raises `UlyssesSPError`), while peers
  with grad-requiring inputs block in backward — this mixed-graph precondition is
  caller-owned and documented; the negative test covers same-rank all-detached behavior
  only (no bounded multi-rank mixed-graph timeout probe is added).
- **Backward gradient semantics**: backward of `seq_to_head` applies `head_to_seq` to
  output gradients and returns sequence-sharded input gradients; backward of
  `head_to_seq` applies `seq_to_head`. Raw-bit expected-gradient tests use an
  independent index-mapping reference (below) rather than the production pack helpers.
- **Backward anchor**: `ulysses_backward_anchor(tensor) -> Tensor` is a custom zero-
  gradient seeding `autograd.Function` whose forward returns `tensor.new_zeros(())`
  (no value arithmetic) and whose backward returns `torch.zeros(tensor.shape,
  dtype=tensor.dtype, device=tensor.device)`. It raises `UlyssesSPError` if `tensor` is
  not a Tensor or `not tensor.requires_grad`. It accepts both empty-shard outputs and
  nonempty-token outputs with empty/zero local loss: adding its scalar to a loss seeds
  the zero cotangent into the exchange graph so every rank enters backward without
  adding nonzero gradient contributions from the anchor path (bit-level accumulation of
  `+0.0` with other paths can still change signed-zero/NaN payload bits, so raw-bit
  signed-zero/NaN gradient tests must not combine the anchor with other paths; the
  anchor is not a substitute for a real nonzero loss and its forward output is zero). Double backward is unsupported for both the anchor
  and exchange Functions: each `backward` checks `torch.is_grad_enabled()` and raises
  `UlyssesSPError("double backward is unsupported")` when grad mode is enabled for
  create_graph/double-backward; tests assert `UlyssesSPError`.

## 3. Qwen4 layouts and ownership

GDN geometry comes from `rl_engine.models.qwen4.spec.OFFICIAL_FINGERPRINT` through
`gdn_head_slicing(num_k_heads, num_v_heads, key_dim, value_dim, sp_size, sp_rank,
channel_order=("q", "k", "v")) -> GDNHeadSlicing` (raises `UlyssesSPError`; all integer
arguments reject bools): positive ints for head counts/dims/`sp_size`,
`num_v_heads % num_k_heads == 0`, `sp_size` divides both head counts, nonnegative
`0 <= sp_rank < sp_size`, `channel_order` a list/tuple permutation of
`("q", "k", "v")`. Frozen result: geometry, `group_ratio = num_v_heads // num_k_heads`,
local head counts/ranges `(start, count)`, global channel ranges returned as
`(global_start, local_count)` (`local_count = count // sp_size`),
`channel_total` / `local_channel_total` counts, and
`local_channel_ranges() -> dict[str, (local_start, count)]` (cumulative local starts in
`channel_order`). Global channel bases are parameterized: group counts
`q: num_k_heads*key_dim`, `k: num_k_heads*key_dim`, `v: num_v_heads*value_dim`, each
group's global base is the sum of preceding groups in `channel_order`; local segment for
group `g` is `(base + sp_rank*(count//sp_size), count//sp_size)`. For default `q|k|v` at
Qwen4 geometry bases are `0`, `2048`, `4096`. `channel_order` describes the **global**
conv weight/bias/state/activation channel layout: global bases and local slices are
computed from it (the global channel axis order is exactly `channel_order`, not fixed
`q|k|v`). If a checkpoint/conv tensor is in canonical `q|k|v` order and
`channel_order != ("q","k","v")`, the adapter must first permute the global conv
weight/bias/state/activations into `channel_order`, call these helpers (which return
local slices concatenated in `channel_order`), then reorder local conv outputs to
canonical `q_local|k_local|v_local` before recurrence. Worked P=2 example at Qwen4
geometry (`q` 2048, `k` 2048, `v` 4096 global channels) with
`channel_order=("v","q","k")`: global bases `v=0`, `q=4096`, `k=6144`; rank 0 global
slices `v=[0,2048)`, `q=[4096,5120)`, `k=[6144,7168)` and local channel ranges
`v=(0,2048)`, `q=(2048,1024)`, `k=(3072,1024)`; rank 1 global slices `v=[2048,4096)`,
`q=[5120,6144)`, `k=[7168,8192)` and local ranges `v=(0,2048)`, `q=(2048,1024)`,
`k=(3072,1024)` (local order `channel_order`, global starts from `channel_order`).
Only group-level orders are representable; head-interleaved QW4-14 layouts require
adapter remapping of weights, conv state and activations. Channel order is an explicit
coordination item with QW4-14.

Parameter/activation ownership per rank `r`:

| Tensor | Sequence-sharded (`S_r` tokens, all heads) | Head-sharded (`T` tokens, local heads) | Persistent local ownership / notes |
| --- | --- | --- | --- |
| `q`, `k` | `[S_r, 16, 128]` | `[T, 16/P, 128]` | exchanged role; contiguous Q/K head shard, activation dtype |
| `v`, `z` | `[S_r, 32, 128]` | `[T, 32/P, 128]` | exchanged role; contiguous V head shard; `z` is gated-norm gate, not convolved |
| `a`, `b` | wrapper `[S_r, 32]`, wire `[S_r, 32, 1]` | wrapper `[T, 32/P]`, wire `[T, 32/P, 1]` | exchanged role; wrapper conversion changes only trailing dimension and preserves 2-D gradients |
| `A_log`, `dt_bias` | — (local slice only) | — (local slice only) | FP32 `[32/P]`, V-head slice (axis 0), persistent local, not exchanged |
| recurrent state | — (local slice only) | — (local slice only) | FP32/BF16 `[blocks, 32/P, 128, 128]`, V-head slice on dim 1; slots not sharded; logical V-major `[V, K]`, persistent local |
| conv weight/bias | — (local slice only) | — (local slice only) | local q/k/v channel slices; `[8192,W]` weight plus `[8192]` or `None` bias whose channel axis is in `channel_order` (adapter converts checkpoint order first); QW4-14 other shape/orientation must be canonicalized by adapter; persistent local |
| conv state | — (local slice only) | — (local slice only) | `[blocks, local_channels, W-1]` dim-first (`W=4` Qwen4 conv kernel); packed-document slots reset at boundaries; persistent local |
| gated-RMSNorm weight | — (local slice/replica only) | — (local slice/replica only) | head-local reduction over `V=128` assumed; `[128]` shared policy replicated on every rank (SP training must reduce its gradients across SP ranks or own it on one rank outside this layout); `[32/P,128]` per-head or flat `[4096]` per-V-channel (`[32,128]` semantics) V-head sliced; `slice_conv_parameters` does not slice norm weights — use `slice_norm_weight`; QW4-15 other shapes require adapter to one of accepted shapes |
| metadata (`cu_seqlens`, `indices`, positions, selection) | — | — | caller-owned; global/full-`T`, identical on every rank, not exchanged or validated here |

`Qwen4GDNSPLayout(topology, channel_order=("q", "k", "v"))` constructs successfully for
any valid topology and valid `channel_order`, including unsupported P (e.g., GDN SP=3),
so wrapper entry points can catch P-dependent errors and fold them into preflight; model
constants `num_k_heads`, `num_v_heads`, `key_dim`, `value_dim` are readable for any
topology; readable constants remain accessible, while P-dependent property access/
`local_contract`/`slice_*`/`reorder_local_conv_channels`/`simulate_*` call
`require_supported()` and raise `UlyssesSPError` when the layout as a whole is
unsupported (at P>1 distributed wrappers catch and fold it into preflight errors —
see §4). Construction only stores topology/channel_order and readable geometry
constants; `gdn_head_slicing` validation is deferred to `layout.require_supported()`
(called by every P-dependent wrapper, `simulate_*`, and `slice_*` entry) so unsupported
P (GDN SP=3, SP=32) does not raise in `__init__`; direct access to P-dependent
properties also calls `require_supported()`; `channel_order` is
rank-independent and validated in `__init__` (bad permutation/str/bytes raises
`UlyssesSPError`, a local programmer error not caught/folded by P>1 wrappers). Valid
but differing `channel_order` permutations across ranks have identical role shapes/
splits, so GDN wrappers include `layout_meta={"channel_order": list(channel_order)}` in
the preflight canonical comparison; mismatches raise synchronized
`UlyssesSPPreflightError` rather than silently diverging channel semantics.
`channel_order` is passed to `gdn_head_slicing`.

- `local_k_heads`/`local_v_heads` (integer counts); `k_head_range` (also exposed as
  `qk_head_range`; Q and K share heads), `v_head_range`, `q_channel_range`,
  `k_channel_range`, `v_channel_range` — all `(start, count)` (channel ranges use
  global starts); `local_channel_ranges() -> dict[str, (local_start, count)]` (note
  `token_range` uses the separate half-open `(start, end)` convention).
- Ownership slicing helpers: `slice_v_axis(tensor, axis)` requires non-bool integer
  `axis` (`0 <= axis < tensor.ndim`; negative/bool axis rejected), floating dtype
  FP32/BF16/FP16, validates global axis size `num_v_heads`, and returns the local
  V-head slice (generic helper); layout methods `slice_a_log(tensor)` and
  `slice_dt_bias(tensor)` slice axis 0 and enforce FP32 for those roles (BF16/FP16
  rejected as `UlyssesSPError`);
  layout methods `slice_state(state)` and `slice_initial_state(state)` slice V-major
  `[blocks,Hv,V,K]` state/initial state and route through module-level
  `slice_gdn_state_v_heads`, which validates trailing `(value_dim, key_dim)` axes so a
  V/K axis swap is rejected when K!=V; when K==V both orientations have identical shape,
  so shape validation cannot detect a V/K transposition — layout agreement is a
  caller/ABI precondition for K==V (independent oracle/harness comparisons still detect
  wrong slicing output). `slice_conv_state(tensor, state_layout=...)` is state-only and
  validates `blocks > 0` and state `[blocks,8192,W-1]`/`[blocks,W-1,8192]`;
  `slice_conv_parameters(weight, bias, state, state_layout=...)` validates canonical
  weight `[8192, W]`, bias `[8192]` or `None` (optional bias supported), and state
  `[blocks,8192,W-1]` (dim_first) or `[blocks,W-1,8192]` (sd) with `W` equal to the conv
  kernel dim (layout methods use Qwen4 `W=4` from `OFFICIAL_FINGERPRINT`; state tail is
  `W-1=3`; module-level `slice_gdn_conv_channels(..., conv_width)` takes an explicit
  kernel dim), `state_layout` literals `"dim_first"` or `"sd"`, and return local
  channel-ordered tensors (segments concatenated in `channel_order`) with state converted
  to dim-first; `slice_norm_weight(weight) -> (Tensor, str)` requires floating
  FP32/BF16/FP16 and accepts `[128]` (replicated, returns contiguous weight and policy
  `"replicated"`), `[32,128]` (narrow dim 0 to local V heads, policy
  `"per_head"`), or flat per-V-channel `[4096]` (reshaped `[32,128]` before narrowing,
  returned `[local_v_heads,128]`, policy `"per_head"`). QW4-14/QW4-15 have not landed; if
  their canonical weight orientation or norm shape differs from the accepted forms, an
  adapter must convert conv weight to `[8192,W]`/`[8192]` (or `None`) and norm weight to
  `[128]`/`[32,128]`/`[4096]` before calling these helpers (coordination item to confirm
  with QW4-14/QW4-15; `bias=None` and flat-norm paths are tested).
  The accepted conv/norm forms (`channel_order` permutations, SD conv state, flat
  `[4096]` norm, optional bias) are provisional pending QW4-14/QW4-15 contracts; confirm
  with those rows and adapt via adapter if they differ. For non-default `channel_order`,
  conv slices are returned in `channel_order`; the recurrence packing remains canonical
  `q|k|v`.
  Exact non-default channel-order conv adapter recipe: after exchange, flatten local
  `q_local` (`16/P*128` channels), `k_local` and `v_local` (`32/P*128`) and concatenate
  into conv input `[T, C_local]` in `channel_order` (for `("v","q","k")`: `v_local`,
  `q_local`, `k_local`); `slice_conv_parameters` returns weights/bias/state already in
  that same local `channel_order`, so the QW4-14 conv runs on matching order. Its
  output is in local `channel_order`; `Qwen4GDNSPLayout.reorder_local_conv_channels(
  tensor, *, channel_axis=1)` restores canonical `q_local|k_local|v_local` for gates/
  recurrence. It is for activation outputs only (rank 2 `[T, C_local]` or rank 3
  `[T, C_local, K]`, non-bool integer `channel_axis == 1`; other ranks/axes raise
  `UlyssesSPError`; `shape[channel_axis] == local_channel_total`) and does not reorder
  parameter weights (sliced directly in `channel_order`). Tested on synthetic channel
  tensors with explicit expected indices and the landed `CausalConv1dUpdateOp` fixture.
  Module-level helpers take a `GDNHeadSlicing`:
  `slice_gdn_state_v_heads(state, slicing) -> Tensor` requires 4-D state
  `[blocks, Hv, V, K]` with `blocks > 0`, `shape[1] == num_v_heads`, trailing dims
  `(value_dim, key_dim)`, floating dtype FP32/BF16, returning
  `[blocks, local_v_heads, V, K]` preserving dtype;
  `slice_gdn_conv_channels(weight, bias, state, slicing, *, conv_width,
  state_layout="dim_first") -> (local_weight, local_bias_or_None,
  local_state_dim_first)` requires a `GDNHeadSlicing` and `blocks > 0`, validates total
  channels against slicing geometry (Qwen4 `8192`, not a literal in module helpers),
  weight `[C, W]`, bias `[C]` or `None`, state
  `[blocks, C, W-1]` (dim_first) or `[blocks, W-1, C]` (sd) with `W == conv_width`,
  requires `conv_width` positive non-bool int, `state_layout` in `{"dim_first","sd"}`,
  weight/bias/state on one exact device, and returns contiguous channel-ordered local
  slices preserving each tensor's dtype: weight/bias allow floating FP32/BF16/FP16; conv
  state allows FP32/BF16 only (FP16 state rejected); weight/bias/state may differ in
  dtype. Layout methods `slice_state`/`slice_initial_state`
  delegate to `slice_gdn_state_v_heads`; `slice_conv_state(tensor,
  state_layout="dim_first") -> Tensor` is state-only (takes no weight/bias and
  validates only state shape/dtype/`C=8192`/`W=4` through a shared state-only internal
  helper), returning dim-first `[blocks, local_channels, W-1]`;
  `slice_conv_parameters(weight, bias, state, state_layout="dim_first") ->
  (local_weight, local_bias_or_None, local_state_dim_first)` uses Qwen4 `C=8192`, `W=4`
  and delegates
  validation/slicing to `slice_gdn_conv_channels`; since
  `Qwen4GDNSPLayout` geometry is fixed at K=V=128, layout methods are tested directly at
  Qwen4 geometry and the shared module helpers are separately tested with K!=V geometry.
- **Replicated-parameter gradients:** the `[128]` shared gated-RMSNorm weight (and any
  other replicated head-local parameter) is replicated on every rank, so SP training
  must reduce its gradients across SP ranks (or compute/own it on one rank) outside this
  layout and its exchange wrappers; input/output projection parameters run on
  sequence-sharded tokens likewise produce per-rank partial gradients requiring SP
  reduction (owned by FSDP2/QW4-32/50) outside this layout. The layout performs no
  parameter-gradient all-reduce.
- `local_contract(scale=None) -> GDNContract`: local heads/dims, `scale = key_dim**-0.5`
  default (`128**-0.5` for Qwen4); explicit `scale` must be a positive finite real
  (bools rejected; ints accepted as float) — an explicit Ulysses rule stricter than
  `GDNContract` (which accepts any finite real including 0/negative); reference helpers
  enforce the same positive rule; `GDNContract` errors are translated to
  `UlyssesSPError`.
- `to_head_sharded(q, k, v, z, a, b, *, group=None, transport=None) ->
  (q, k, v, z, a, b)` (order equals input/role order; output q/k/v/z `[T, local, D]`,
  a/b 2-D `[T, 32/P]`).
- `to_sequence_sharded(out, *, group=None, transport=None) -> Tensor`
  (`[T, 32/P, 128]` -> `[S_r, 32, 128]`; input dtype supported; no stored forward dtype
  check — caller/harness responsibility).
- `simulate_to_head_sharded(per_rank_inputs: Sequence[tuple[q,k,v,z,a,b]]) ->
  list[tuple[q,k,v,z,a,b]]` and `simulate_to_sequence_sharded(per_rank_outputs:
  Sequence[Tensor]) -> list[Tensor]`: single-process CPU-tensor simulation taking a
  list of length P of **wrapper-shaped** inputs/outputs in rank order (sequence-sharded
  q/k/v/z 3-D all heads, a/b 2-D; head-sharded q/k/v/z 3-D local heads, a/b 2-D); each
  returned element corresponds to the same simulated rank index and has the same
  container type (role tuple for head-sharded, tensor per rank for sequence-sharded).
  Bad length/type/shape/non-CPU inputs raise `UlyssesSPError`. The layout's
  `sp_size`/`shard_lengths` define the simulation and its `sp_rank` is ignored
  (per-rank ranges/channel slices computed for each simulated rank; a nonzero-rank
  layout yields the same simulation); validation/preparation helpers are shared with
  distributed wrappers, while exchange math uses the independent generic simulation
  functions in `rl_engine/distributed/algorithms/ulysses_sp.py` (not defined in the
  validation module): `simulate_all_to_all_single(per_rank_inputs:
  Sequence[Tensor], input_split_sizes: Sequence[Sequence[int]], output_split_sizes:
  Sequence[Sequence[int]]) -> list[Tensor]` (inputs split by source, chunks
  concatenated in source order at each destination; validates split-list length,
  nonnegative non-bool ints, sums equal input/output rows, and cross-rank pairwise
  compatibility `input_split[src][dst] == output_split[dst][src]`, raising
  `UlyssesSPError` otherwise; tested with malformed splits),
  `simulate_seq_to_head_sharded(per_rank_inputs: Sequence[Tensor], topology:
  UlyssesSPTopology, *, num_heads: int) -> list[Tensor]`, and
  `simulate_head_to_seq_sharded(per_rank_inputs: Sequence[Tensor], topology:
  UlyssesSPTopology, *, num_heads: int) -> list[Tensor]` (CPU 3-D tensors, exact
  shapes/validation as `UlyssesSPError`; a/b layout methods simulate their 3-D wire
  tensors and squeeze the trailing dim). Nonzero-rank layout equivalence tested.

GDN pipeline: projection produces pre-conv sequence-sharded `q,k,v,z,a,b`;
`to_head_sharded` exchanges; causal conv (QW4-14), gates/QK norm (QW4-15), recurrence
(QW4-16/17) and gated RMSNorm (QW4-15) run on head-sharded full sequence with local
slices and local conv/recurrent state; `to_sequence_sharded` restores sequence-sharded
`[S_r,32,128]` for output projection. No conv halo exchange is needed because full
sequence per local channel is present. Legacy `CausalConv1dUpdateOp` treats index 0 as
null; an adapter using it with slot-0 fixtures must insert a dummy block/translate (for
example private `+1`) or use positive slots (not a shared backend contract).

`Qwen4QSASPLayout(topology, *, dense_proxy=False)` (`dense_proxy` must be bool;
  Q=16/KV=2/d256 from
`OFFICIAL_FINGERPRINT`; block top-k 512 and selection width 2051 derived from
`qwen4_qsa_block_select_contract(OFFICIAL_FINGERPRINT)`; construction succeeds for any
valid topology, including unsupported P such as P=4/8/16; `layout.require_supported()`
at P>1 calls `require_qwen4_qsa_indexer_sp(P)` unless `dense_proxy=True` (which allows
only P dividing both 16 and 2), and is called by distributed wrappers and every
`simulate_*`/`slice_*`/`reorder_local_conv_channels`/`local_contract` entry; readable
constants stay accessible, while P-dependent property access also calls it; P>1 distributed
wrapper entry points catch and fold this into preflight errors):

- Readable constants `num_q_heads=16`, `num_kv_heads=2`, `head_dim=256`,
  `block_topk=512`, `selection_width=2051`; P-dependent `local_q_heads`,
  `local_kv_heads`, `q_head_range`, `kv_head_range`.
- `to_head_sharded(q, k, v, *, group=None, transport=None) -> (q, k, v)` (order q,k,v;
  q `[T, 16/P, 256]`, k/v `[T, 2/P, 256]`).
- `to_sequence_sharded(out, *, group=None, transport=None) -> Tensor`
  (`[T, 16/P, 256]` -> `[S_r, 16, 256]`).
- `simulate_to_head_sharded` / `simulate_to_sequence_sharded` as above.
- Default layout (`dense_proxy=False`) enforces the indexer SP guard: at P>1
  `require_supported()` calls `require_qwen4_qsa_indexer_sp(P)` and raises
  `UlyssesSPError`. Only explicit `dense_proxy=True` (used by the harness for the
  dense causal attention-block proxy at SP2) skips the guard while still requiring P
  divides both 16 and 2. Docstrings state the precondition and that no production model
  adapter exists yet (QW4-24/48/50 follow-up wires the adapter and adds an adapter
  assertion test).

QSA boundary: projection -> QK-norm/partial mRoPE on sequence-sharded tokens using
caller global position IDs (token/head-local; no position tensors exchanged) -> FP4 K/V
fake-quant round-trip returning activation dtype tensors (per-16 scale groups must be
token/head-local; packed NVFP4 `uint8`/FP8 cache bytes fail activation-dtype validation;
paged cache and indexer KV fail geometry/rank/head validation, and also dtype validation
if not an activation dtype) -> `to_head_sharded` -> QSA sparse attention on local heads over the
full sequence using caller-replicated metadata/selection -> `to_sequence_sharded` ->
sigmoid output gate on sequence-sharded tokens (gate shape/exchange owned by QW4-24;
head-sharded gating would need an explicit wrapper and is recorded as an unverified
dependency). QW4-23 selection column order is preserved verbatim; the dense causal
stand-in used by this row's harness does not certify QW4-24 sparse ordering. Head
sharding preserves GQA only under contiguous `repeat_interleave` groups of 8 (rank 0 Q
heads 0-7 map to KV head 0; rank 1 Q heads 8-15 map to KV head 1); non-contiguous or
interleaved QKV layouts require adapter/QW4-24 coordination and are an unverified
dependency. Qwen4 QK-norm weight shape/replication is unspecified in this row
(QW4-24); if shared across Q heads/tokens or replicated, its SP gradient must be
reduced by the future QSA adapter outside this layout (mirroring the GDN replicated
`[128]` norm rule).

## 4. Transport, observation and failure contract

Exceptions: `UlyssesSPError(Exception)`; `UlyssesSPPreflightError(UlyssesSPError,
ValueError)`; `UlyssesSPUnavailable(UlyssesSPError, RuntimeError)`. Callers may catch
`UlyssesSPError` for all Ulysses SP failures; all public topology/layout/slicing/
simulation helper validation failures (including wrapped `ValueError`/`TypeError`/
`GDNContract` errors) raise `UlyssesSPError`.

`UlyssesSPTransport` protocol: `rank`, `world_size`, `observe() -> dict` (designed
non-throwing, no collectives; adapters still catch exceptions and fold them into
`observe_error`), `preflight(local_record: dict) -> tuple[dict[str, Any], ...]` (one
`all_gather_object`, returns gathered plain-Python records in group-rank order; a
sequence of length `world_size` is accepted and normalized to a tuple), and
`all_to_all_single(input, *, input_split_sizes, output_split_sizes) -> Tensor`.
There is no `backend` protocol attribute: the local record is built from exactly one
`transport.observe()` snapshot and canonical `backend`/device fields are validated from
that same `record["transport"]` snapshot (a changing custom observation cannot be
validated against different data). A custom transport's `observe()` must return a dict
with the same canonical keys/schema as `TorchDistributedUlyssesTransport.observe()`
(`backend`, `backend_supported`, `backend_device_type`, `api_available`, `group_rank`,
`group_world_size`, `configured_device`, `current_cuda_device`, `observe_error` where
`observe_error` is `str|null`); its
`rank`/`world_size` attributes must be non-bool ints (`rank` in `[0,world_size)`,
`world_size` positive). Missing/malformed attributes or observation fields are recorded
as observation/preflight errors (`UlyssesSPPreflightError`); missing/non-callable
required methods on a supplied transport raise `UlyssesSPUnavailable`. A default
concrete transport missing `all_to_all_single` records `api_available=false` and fails
preflight.

`TorchDistributedUlyssesTransport(group=None, *, device=None, dist_module=None)`:
`dist_module` injects the distributed API (default `torch.distributed`). Required
callable methods at construction: `is_available()`, `is_initialized()`,
`get_backend(group)`, `get_rank(group)`, `get_world_size(group)`,
`all_gather_object(object_list, obj, group=...)`; `all_to_all_single(output, input,
output_split_sizes, input_split_sizes, group=...)` is required for transfer but if
absent/non-callable construction still succeeds and `observe()` records
`api_available=callable(getattr(dist_module, "all_to_all_single", None))` false
(preflight fails closed). Transport passes the caller's `group` (default `None`, PyTorch's default
group) directly to each function; no `WORLD` attribute is required or read and no direct
`group.rank()/size()` calls are made. Pass `group=None` and let PyTorch resolve the
default group; do not read `torch.distributed.group.WORLD` or a top-level `WORLD`
(after `init_process_group`, `group.WORLD` is a ProcessGroup object, while no
top-level `WORLD` exists), and tests exercise the default transport against real
PyTorch without injecting a fake `WORLD`.

- Constructor requires initialized distributed API with `all_gather_object` and
  readable group rank/world size; otherwise raises `UlyssesSPUnavailable`. Invalid
  `device` syntax (bools, other strings/objects, negative ints) raises `UlyssesSPError`
  at construction; valid-but-mismatched configured devices are observation errors (below).
  It stores `group`, `dist_module`, rank/world, and the optional `device`.
- `observe()` reports: normalized backend (raw lowercased; `torch.version.hip is not
  None` + `"nccl"` -> `"rccl"`; **supported for this CUDA-track row is
  `{"gloo","nccl"}`**; `"rccl"`/composite/other strings are recorded unsupported and
  fail closed through preflight pending ROCm qualification), `backend_supported`,
  `backend_device_type` (`gloo->"cpu"`, `nccl`/`rccl->"cuda"`, else `None`),
  `api_available`
  (`callable(getattr(dist_module, "all_to_all_single", None))`), `group_rank`, `group_world_size`,
  `configured_device` (normalized explicit `device` or `None`; accepted `None`, `"cpu"`,
  `torch.device("cpu")`, `"cuda"`, `torch.device("cuda")`, `"cuda:<idx>"`,
  `torch.device("cuda", idx)`, nonnegative int -> `cuda:<int>`; bools/other invalid),
  `current_cuda_device` (int for CUDA backends `nccl`/`rccl` when CUDA is available
  else `None`; never queried for Gloo/CPU or unknown backends so parent processes do
  not initialize CUDA before fork-started Gloo workers), `observe_error` (caught
  exceptions from backend/get_device).
- `preflight(record)` calls `all_gather_object`; runtime failure/timeout wraps as
  `UlyssesSPUnavailable`. `all_to_all_single` validates 1-D-or-higher contiguous input,
  split lists of length `world_size` with nonnegative Python ints (bools rejected):
  `input_split_sizes` must sum to `input.shape[0]`, while `output_split_sizes` defines
  the allocated output rows `sum(output_split_sizes)` and may differ (uneven/zero
  shards); cross-rank balance is enforced by preflight pairwise/split validation. It
  allocates
  output `[sum(output_split_sizes), *trailing]`, calls the PyTorch op, raises
  `UlyssesSPError` on invalid local arguments (shape/dtype/non-contiguous/splits), and
  wraps runtime failures as `UlyssesSPUnavailable`. Locally accepted transport dtypes
  are `{float32, float16, bfloat16, int32}` (all covered by CPU Gloo tests);
  bools/complex/other dtypes raise `UlyssesSPError` locally,
  backend-runtime rejections wrap as `UlyssesSPUnavailable`, and role validation still
  restricts exchange roles to activation dtypes.
- Device rules: `device_type` observation is the exact common device type of all role
  tensors; it must equal `backend_device_type`; NCCL/RCCL require CUDA tensors on the
  exact `current_cuda_device` (and equal to configured device when given); Gloo requires
  CPU tensors (configured device must be CPU/None and `current_cuda_device` is `None`
  because CUDA is never queried on the Gloo/CPU path). Explicit configured mismatches are
  recorded observation errors, not local raises. `device=None` therefore accepts CPU on
  Gloo and current CUDA on NCCL **only**; RCCL never reaches device rules because it
  fails closed as unsupported first.

Observation/preflight API for multi-role exchange:

```python
@dataclass(frozen=True)
class UlyssesRoleObservation:
    name: str                                    # unique nonempty role name
    tensor: torch.Tensor | None                  # wire tensor (3-D) or None/invalid
    expected_global_heads: int | None            # positive int; None = infer
    expected_head_dim: int | None                # positive int; None = infer
    original_shape: tuple[int, ...] | None = None
    error: str | None = None                     # wrapper-side validation error
```

Public multi-role helpers:
`ulysses_seq_to_head_sharded_many(observations, topology, *, op="generic",
general_errors=(), layout_meta=None, group=None, transport=None) -> tuple[Tensor, ...]`
and `ulysses_head_to_seq_sharded_many(...)` with the same keywords. `layout_meta`
defaults to `None` (stored as `{}`) and must be a mapping with string keys and
JSON-primitive/list/dict values; it is canonicalized to a plain dict **without
raising from record building** (invalid keys/objects folded into `general_errors`/
`validation_ok=false` for P>1 and raised as `UlyssesSPError` at P=1), and included in
the record/canonical comparison and saved `ctx` state, so wrappers pass the same
`layout_meta` forward and backward.
Single-role convenience wrappers
`ulysses_seq_to_head_sharded(tensor, topology, *, group=None, transport=None) -> Tensor`
and `ulysses_head_to_seq_sharded(...)` build one inferred `UlyssesRoleObservation`
with fixed role name `"tensor"`, default `op="generic"`, `layout_meta={}`, and call
the multi-role helpers.

For `P > 1`, each call builds one local record without raising for role/transport
validation problems:

```text
record = {
  op, direction ("seq_to_head"|"head_to_seq"),
  validation_ok: bool, general_errors: [str],
  topology: topology.cross_rank_dict(), sp_rank: topology.sp_rank,
  device_type: "cpu"|"cuda"|None,                # exact common tensor device type
  layout_meta: {...},                               # canonical JSON mapping (default {})
  roles: [{name, global_heads, head_dim, dtype, observed_shape,
           original_shape, error}],   # observed fields may be null only on malformed/error entries
  input_split_sizes: [...], output_split_sizes: [...],  # per-rank lists for P peers
  transport: transport.observe(),
}
```

`roles` is an ordered list of mappings; exact record keys are
`op, direction, validation_ok, general_errors, topology, sp_rank, layout_meta,
device_type, roles, input_split_sizes, output_split_sizes, transport` (missing/extra
keys fail record validation). Role entries store resolved inferred `global_heads`/`head_dim` (never `None` for a
valid role; `None` only on malformed role entries with an `error`);
`roles[*].dtype` and transport dtype strings are
canonical lowercase torch dtype names; `observed_shape`/`original_shape` are lists or
tuples of ints normalized to lists; `layout_meta` is recursively normalized JSON
(string keys, lists/dicts/primitives); there is no separate expected-dtype input. Canonical extraction paths are explicit:
`backend = record["transport"]["backend"]`, `device_type = record["device_type"]`,
`role specs = [(name, global_heads, head_dim, dtype)]`, `layout_meta = record["layout_meta"]`,
plus `op`, `direction`, and `topology`. The local record is validated against that same `record["transport"]`
snapshot; exceptions raised by a custom `transport.observe()` are caught and folded
into `record["transport"]["observe_error"]`/general errors (never allowed to escape a
single rank before preflight). `transport.observe()["observe_error"]` must be
empty/`None` and transport observations validated as below; `transport.rank ==
record["transport"]["group_rank"] == record["sp_rank"]` and `transport.world_size ==
group_world_size == topology.sp_size` are required (custom transports with inconsistent
attributes fail validation). Passing both `group` and `transport` non-None is an
observation error for `P>1` and raises local `UlyssesSPError` at `P=1` (a lone
supplied `group` or `transport` object is still ignored at `P=1` without inspection),
but the supplied `transport` performs the required preflight collective so all
reachable ranks still synchronize;
if the supplied transport has missing/non-callable required methods or cannot perform
preflight, `UlyssesSPUnavailable` is raised. Indexless CUDA `device`/`torch.device("cuda")` normalizes to the
current CUDA index at observation time (`configured_device = cuda:<current_cuda_device>`);
if CUDA is unavailable this records an observation error.

Local validation: for `P>1`, errors are recorded in `validation_ok`/errors and never
raised locally; at `P=1`, op/role/geometry/role-tensor-common-device-and-supported device type
(`"cpu"`/`"cuda"`)/`general_errors` checks
raise `UlyssesSPError` (including nonempty `general_errors`), while transport checks
below are **P>1 only** and are skipped at `P=1` without inspecting `group`, `transport`
or `torch.distributed`; the exception is that supplying both `group` and `transport`
non-None raises local `UlyssesSPError` at `P=1` too:
- `op` nonempty str; `observations` must be a nonempty sequence of
  `UlyssesRoleObservation` instances (wrong element type/empty sequence is an
  observation error for `P>1` and `UlyssesSPError` at `P=1`); unique nonempty role names;
  `expected_global_heads`/`expected_head_dim` positive Python ints (bools rejected) when
  set; `general_errors` are strings; `layout_meta` is `None` or a mapping whose keys
  are all strings and values are JSON primitives/lists/dicts (recursively); invalid
  keys/objects/`json_safe` `TypeError` are recorded observation errors for P>1 and
  `UlyssesSPError` at P=1;
- each role tensor is a `torch.Tensor`, `layout == torch.strided`, 3-D, supported
  activation dtype, `heads > 0`, `head_dim > 0`; `expected_global_heads` (when not None)
  positive and divisible by P; expected observed dim 1 is `global_heads` for
  `seq_to_head` and `global_heads // P` for `head_to_seq`; expected token count is
  `S_r` for `seq_to_head` and `T` for `head_to_seq`; inferred global heads are observed
  dim 1 (`seq_to_head`, which must be divisible by P) or dim 1 * P (`head_to_seq`);
  `expected_head_dim` matches dim 2;
  `original_shape` (when provided) must be a tuple of nonnegative non-bool Python ints
  and is reported; all role tensors share one exact device and any role `error` strings
  are reported;
- splits match §2 (`seq_to_head` input `[S_r]*P`, output `shard_lengths`;
  `head_to_seq` input `shard_lengths`, output `[S_r]*P`), checked against the
  topology-derived expected arrays for this rank;
- device_type must be `"cpu"` or `"cuda"` (other device types are observation errors);
- transport: `observe_error` empty; `observe()` fields present/typed per schema;
  validation re-applies canonical backend normalization (raw lowercased; if
  `torch.version.hip is not None` and normalized == `"nccl"` -> `"rccl"`), requires the
  record's `transport.backend` to equal that canonical name (custom transports must
  return already-canonical normalized `backend` lowercased with HIP `nccl->rccl`, and
  `configured_device` in `{None,"cpu","cuda:<idx>"}`; raw `"NCCL"`/indexless `"cuda"`
  are rejected, no coercion), recomputes expected
  `backend_supported`/`backend_device_type` (`supported = backend in {"gloo","nccl"}`;
  `gloo->cpu`, `nccl`/`rccl->cuda`, else `None`), and requires custom-reported
  `backend_supported`/`backend_device_type` to match exactly; then **require
  `backend in {"gloo","nccl"}` and `backend_supported is True` before any device
  check** (composite/unsupported strings, self-consistent custom `rccl`, and raw
  `"nccl"` on HIP fail closed); `api_available` must be true and
  `callable(getattr(transport, "all_to_all_single", None))`;
  `transport.rank`/`transport.world_size` non-bool ints,
  `transport.rank == group_rank == topology.sp_rank`, `transport.world_size ==
  group_world_size == sp_size`, `backend_device_type == record.device_type`; for a
  CUDA backend require `current_cuda_device` non-bool int >=0 (None fails observation)
  and configured device consistent (`None` or `cuda:<current>`); Gloo requires CPU
  tensors (configured device None/"cpu"; current_cuda_device may be None or int); custom `configured_device`
  must be normalized per the concrete schema (`None`, `"cpu"`, or `"cuda:<idx>"` with
  nonnegative int). Gathered records carry only `device_type`, not per-rank tensor
  device indices: records carry only `device_type` (never per-rank tensor device
  indices), and role entries carry **no device field** (exact role keys: `name,
  global_heads, head_dim, dtype, observed_shape, original_shape, error`; extra/missing
  role keys fail validation); the `transport.observe()` snapshot's
  `current_cuda_device`/`configured_device` fields are per-rank local metadata
  validated locally against that rank's tensors and are **not** compared for peer
  equality or cross-rank consistency (multi-GPU ranks have different indices);
  canonical cross-rank fields remain exactly the listed fields. `group` and
  `transport` not both supplied.

Preflight:
1. `gathered = transport.preflight(record)` (one collective; no cache). A custom
   transport must return a sequence of exactly `topology.sp_size` or its local
   `transport.world_size`/`group_world_size` dict records. Any other length,
   non-sequence, or non-dict element is a local transport-contract failure: raise
   `UlyssesSPUnavailable` locally (uniform custom transport is a precondition; peers
   may proceed/block, not synchronized). A return whose length equals
   `transport.world_size` but differs from `topology.sp_size` is **not** a structural
   error: that rank's record already has `validation_ok=false` for the world-size
   mismatch (and every rank's record is validated), so after preflight every rank sees
   the validation failure and raises synchronized `UlyssesSPPreflightError`.
   Missing/non-callable `observe`/`preflight`/`all_to_all_single` methods are checked at
   public-helper entry before any collective, yielding uniform local
   `UlyssesSPUnavailable`. If the return is structurally a sequence of permitted length
   of dicts, every rank validates all gathered records' field types/values below;
   malformed record contents or `validation_ok=false` raise `UlyssesSPPreflightError` on
   every rank (synchronized). Collection runtime exceptions wrap as
   `UlyssesSPUnavailable`.
2. If any gathered record has malformed field contents/wrong field types, or
   `validation_ok=false`, every rank raises `UlyssesSPPreflightError` with all per-rank
   errors **before** any canonical comparison (so malformed/`None` tensors never hit
   attribute errors).
3. Cross-rank canonical fields must match: `(op, direction, topology cross_rank_dict,
   roles [(name, global_heads, head_dim, dtype)], layout_meta, backend, device_type)`
   only (gathered records must provide list/tuple ints for topology `shard_lengths`,
   lists for splits, list/dict roles; tuples/lists are normalized before comparison);
   **per-rank split arrays are not compared for cross-rank equality**. Instead every
   gathered record's `input_split_sizes`/`output_split_sizes` are validated against the
   topology-derived expected arrays for that record's own `sp_rank` (its index in the
   gathered list) before pairwise compatibility
   `input_split[src][dst] == output_split[dst][src]` is checked across the gathered
   per-rank lists. Per-rank `sp_rank` must equal its index in the gathered list,
   `group_rank == sp_rank`, and `sp_rank`s permute `0..P-1`. Any mismatch raises
   `UlyssesSPPreflightError` on every rank.
4. Only after success are contiguous copies/packing and `all_to_all_single` performed.
   Any underlying collective runtime failure/timeout is wrapped as `UlyssesSPUnavailable`.
   The tensor returned by `all_to_all_single` is validated against shape
   `[sum(output_split_sizes), *input.shape[1:]]`, same dtype/device as input, strided
   layout; a malformed custom-transport return raises `UlyssesSPUnavailable` locally.

Distributed Qwen4 wrappers (`to_head_sharded`, `to_sequence_sharded`) first call
`layout.require_supported()` at entry, catching/folding its `UlyssesSPError` for P>1
into `general_errors` while still building observations from readable global constants
(GDN 16/32/128, QSA 16/2/256) and input tensor shapes/dtypes/device checks without
touching other P-dependent properties; this closes output-only unsupported-P loopholes
(QSA P4/8/16 output Q heads divisible by P, GDN P32 output V heads divisible by P).
Non-distributed layout APIs (`simulate_*`, `slice_*`, direct P-dependent property
access) call `require_supported()` and raise local `UlyssesSPError` (no preflight/
folding). Wrapper-side shape/dtype/device/common-dtype checks and caught
P-dependent layout errors (QSA default P>1 or dense-proxy P>2, GDN SP=3/32) are
folded into role `error`/`general_errors` (e.g., original 2-D `a`/`b` shape checks; wire tensors are 3-D
`[*,32,1]` only when original shapes are valid), so every rank can enter preflight even
when local geometry is unsupported; they call the multi-role helper once,
and squeeze only the trailing wire dimension (`a.squeeze(-1)`, `b.squeeze(-1)`, never
plain `squeeze()` so `T=1` is preserved). Wrapper common-dtype rules: GDN
`q,k,v,z,a,b` must all share one exact supported activation dtype and one exact device;
QSA `q,k,v` must share one exact supported activation dtype and one exact device; mixed
dtype/device is a wrapper role/general error (generic multi-role helpers still allow
per-role dtypes). The wrapper applies `a.unsqueeze(-1)`/`b.unsqueeze(-1)` before the
helper; backward receives wire 3-D gradients from the helper, autograd through
`unsqueeze` yields 2-D `a`/`b` input gradients, and saved `original_shape` is forwarded
in the backward observation as metadata only (wire gradient shape is validated
`[T,32/P,1]`, not compared to `original_shape`). Qwen4 wrappers pass canonical
`op="qwen4_gdn_sp"` (GDN) or
`op="qwen4_qsa_sp"` (QSA); GDN wrappers set `layout_meta={"channel_order":
list(channel_order)}`, QSA/generic helpers use `{}`; backward passes the same op/
layout_meta with flipped `direction`. For `P>1`, **P-dependent** layout/property `UlyssesSPError` after
successful construction (QSA default P>1 / dense-proxy P>2, GDN SP=3/32) is caught at
wrapper entry and folded into
`general_errors` so every rank enters preflight; constructor validation errors (invalid
topology, invalid `channel_order`) re-raise locally as programmer errors before any
collective (callers agree topology/channel_order across ranks). For `P=1` wrappers raise
`UlyssesSPError` locally from the helper's `P=1` validation branch (wrappers do not
have a separate early return). At
`P=1` the multi-role helper validates every observation locally without a collective and
returns contiguous identities; any invalid op/role/geometry/device/`general_errors` raises
`UlyssesSPError`.

Unpreventable failures (dist unavailable/uninitialized, missing `all_gather_object`,
unable to join group, supplied transport missing/non-callable `observe`/`preflight`/
`all_to_all_single`) raise `UlyssesSPUnavailable` locally; callers must establish a
uniform process group. Malformed returned observation/preflight records or inconsistent
transport attributes raise/record to `UlyssesSPPreflightError`. Locally invalid topology
construction (`T=0`, bad shards/rank) raises `UlyssesSPError` before preflight and is a
local programmer error; callers must agree the topology (T, shard lengths, sp_size, rank
assignment) across ranks before a collective call because peers may block if one rank
raises first. Individually valid but cross-rank-different topologies are detected by the
preflight canonical comparison (`topology` cross_rank_dict) and raise synchronized
`UlyssesSPPreflightError` on every rank.

## 5. SP1-equivalence harness

Generic helpers live in `rl_engine/validation/common/tensor_comparison.py`:
`metric_stats(observed, reference)`, `raw_bitwise_equal`, `raw_mismatch_stats` (raw comparison is contiguous raw-byte/bit-
pattern equality including NaN payloads and signed zeros; returns `bitwise_equal`,
`expected_shape`, `observed_shape`, `expected_dtype`, `observed_dtype`, `shape_match`,
`dtype_match`, `mismatched_elements`, `total_elements`, `first_flat_index`; exact shape
AND dtype AND device must match for equality — same-numel reshape, dtype
reinterpretation, or a cross-device pair is `failed`
(`bitwise_equal=false`, `mismatched_elements=None`, `first_flat_index=None`,
`total_elements=expected_count`) without raising PyTorch device-mismatch errors; for
matching shape/dtype/device counts are exact element
mismatch counts and `first_flat_index` is a 0-based flat element index in C order or
`None`;
empty equal tensors have `bitwise_equal=true`, but harness reports check status `empty`
when expected count is 0), `metric_stats` (requires matching floating dtype in `{float32,float16,bfloat16}`;
returns `shape_match`/`dtype_match` computed independently from the actual shapes/dtypes,
and all metric/nonfinite fields `None` on any shape/dtype/device mismatch or
non-floating/unsupported dtype; returns `{shape_match, dtype_match, max_abs_diff, max_rel_diff,
max_ulp_distance, finite_pairs, mismatched_nonfinite_elements,
nonfinite_bitwise_equal}` where ULP keys cover FP16/BF16/FP32 sign-magnitude bits;
differences
and ratios are computed by casting both tensors to `torch.float64`; `max_abs_diff`/
`max_rel_diff` are over finite pairs only with `max_rel_diff` denominator
`max(|reference|, 1e-6)`; a finite pair is an element where both values are finite;
`max_ulp_distance` is computed over finite pairs only from the order-preserving
sign-magnitude integer key of the **stored tensor dtype** including opposite signs and
signed zeros (`-0.0` vs `+0.0` distance 1), before any float64 cast (non-finite pairs are
excluded and handled by the nonfinite fields below); finite metrics are `None` when
`finite_pairs == 0`; non-finite elements are compared bit-exact:
`nonfinite_bitwise_equal` is true iff every
non-finite element in either tensor has identical bits in both (vacuously true when no
non-finite elements), `mismatched_nonfinite_elements` counts violations; on shape/dtype
mismatch `shape_match`/`dtype_match` report the individual mismatch and all
metric/nonfinite fields are `None`),
`within_tolerance(observed, reference, *, atol, rtol)` is true iff exact shape, dtype,
and device match with a floating dtype in `{float32,float16,bfloat16}` (non-floating inputs return
false for tolerance comparisons; raw-bit comparison still uses raw bytes), every finite
pair (cast to float64) satisfies elementwise `|observed - reference|
<= atol + rtol*|reference|` (relative tolerance scales with each reference element, not
the max), and `nonfinite_bitwise_equal` is true; zero finite pairs is vacuously true for
the elementwise part while nonfinite bit gating still applies; `atol`/`rtol` must be
nonnegative finite real numbers (bools rejected; ints accepted as float).
`metric_fields` is the `metric_stats` dict.
`within_dtype_budget(observed, reference) -> (passed, budget)` returns
`(bool, {dtype, atol, rtol})` using the expected/reference dtype (no override
parameter); the following truth table is authoritative for `metric_stats` and
`within_dtype_budget`:
| Case | shape_match / dtype_match | metric/nonfinite fields | tolerance / budget |
| --- | --- | --- | --- |
| matching supported floating (FP32/FP16/BF16) | true / true | computed | `within_tolerance` with table budget for expected/reference dtype; budget `{dtype: expected_name, atol, rtol}` |
| matching non-floating or unsupported float64 | true / true | all `None` | tolerance false; budget `{dtype: <name>, atol: None, rtol: None}` |
| shape-only mismatch | false / true | all `None` | tolerance false; budget = expected/reference dtype table budget if expected dtype supported else `{dtype: <expected_name>, atol: None, rtol: None}` |
| dtype-only mismatch | true / false | all `None` | tolerance false; budget = expected/reference dtype table budget if expected dtype supported else `{dtype: <expected_name>, atol: None, rtol: None}` |
| both shape/dtype mismatch | false / false | all `None` | same false/budget rule as shape-only mismatch |
| device-only mismatch (shape/dtype match) | true / true | all `None` | tolerance false; budget = expected/reference dtype table budget if expected dtype supported else `{dtype: <expected_name>, atol: None, rtol: None}` |
| empty equal floating tensors | true / true | finite metrics `None`, `finite_pairs=0`, nonfinite fields computed | elementwise tolerance vacuously true, nonfinite gating still applies; budget table entry |
Passing `within_dtype_budget` requires exact shape/dtype match, same device, and both
tensor dtypes in the supported floating set; a device-only mismatch returns false with
the dtype budget instead of raising; `budget.dtype` is always the expected/reference
dtype.
Dtype budget table (shared by `within_dtype_budget`; oracle tolerances are explicit
per-case overrides): `float32 {atol:1e-5, rtol:1e-4}`, `float16 {atol:1e-3,
rtol:1e-2}`, `bfloat16 {atol:1e-3, rtol:1.6e-2}`. These are **harness-local
dispatch-drift diagnostic budgets**, not operator precision-contract thresholds
(`ws1.json` operator tolerances are looser/harderware-facing; e.g. BF16 elementwise
`atol=2e-2`, reduction `5e-2`); they are calibrated to observed CPU per-head-vs-batched
reference drift (<= ~5e-4 BF16 state on O(1) fixtures) only for classifying diagnostic
status, never for stack/operator acceptance or pass gating.
`json_safe` (recursive: mappings to dicts with all-string keys (non-string key raises
`TypeError`), lists/tuples/`torch.Size` to lists, `torch.dtype` to canonical
unprefixed lowercase name via `str(dtype).removeprefix("torch.")`, `Enum` to `.value`,
non-finite
floats to `None`, other non-JSON objects rejected with `TypeError`; existing
`cross_config._execution.json_safe` and
`rl_engine/validation/reports/drift_report._json_safe` are not migrated in this
change), and
`single_thread_context` (saves/restores `torch.get_num_threads()`; sets 1 inside).

Harness module `rl_engine/validation/distributed/ulysses_sp.py`:

- `gdn_per_head_reference(mixed_qkv, a, b, A_log, dt_bias, state, indices,
  cu_seqlens, *, num_k_heads, num_v_heads, key_dim, value_dim, scale,
  use_qk_l2norm=True)`: validates `scale` as positive finite real (bools rejected,
  ints converted to float; overflow wrapped as `UlyssesSPError`), positive ints (bools
  rejected), requires `T > 0` and `state_blocks > 0`, integer ratio
  `num_v_heads % num_k_heads == 0`, full-geometry tensor/state/cu_seqlens shapes/dtypes/
  devices with `GDNContract(num_k_heads, num_v_heads, K, V, scale=scale,
  use_qk_l2norm=use_qk_l2norm).validate(...)`; explicitly checks all tensor
  `device.type == "cpu"` **before** contract validation/any tensor arithmetic, wraps
  any validation failure as `UlyssesSPError`, converts integer `scale` to float (bools
  rejected); layout role `A_log`/`dt_bias` slicing enforces 1-D `[num_v_heads]` FP32
  shapes (`slice_a_log`/`slice_dt_bias`), and enters `single_thread_context` internally
  (saving/restoring thread count); loops over value heads, runs
  `gated_delta_rule_sequence` with the per-head instance `GDNContract(1, 1, K, V,
  scale=scale, use_qk_l2norm=use_qk_l2norm)` and mapped key/query head `j // group`,
  returns packed output `[T, Hv, V]` in `mixed_qkv.dtype` (activation dtype) and state
  bank `[blocks, Hv, V, K]` in input `state.dtype` (asserted in oracle/proxy checks).
  `local_contract` is not passed to this helper; the helper constructs its own
  per-head contracts.
- **Independent GDN oracle self-check (pass-gated):** before harness comparisons the
  harness runs deterministic hand-checkable fixtures:
  - Closed-form one-token fixtures (all FP32, `T=1`, state_blocks=1, slot
    `indices=[0]` int32, `cu_seqlens=[0,1]` int32, packed canonical `q|k|v`, zero
    initial state `state[1,Hv,2,2]`, `a=zeros[1,Hv]`, `A_log=zeros[Hv]`,
    `dt_bias=zeros[Hv]`, `use_qk_l2norm=False`, `scale=1.0`): ratio-2
    `num_k_heads=2, num_v_heads=4, K=2, V=2`, `q`/`k` per QK head `(1,0)` and `(0,1)`
    (so `dot(k,q)=1` per matched pair), `q_h=k_h` per QK head; `v` uses
    `v_j[0]=2+2*(j//2)`, `v_j[1]=3+2*(j//2)` when `Hv % 4 == 0`, otherwise
    per-head distinct `v_j=(2+j, 3+j)`; `b` uses the first `Hv` entries of
    `[ln 3, ln 7, ln 5, ln 11, ln 13, ln 17]` when `Hv <= 6`, otherwise
    `b_j = ln(3 + 2j)`; tensors `mixed_qkv[1,2*2*2+Hv*2]`, `state[1,Hv,2,2]`,
    `a[1,Hv]`, `A_log[Hv]`, `dt_bias[Hv]`; ratio-3 uses `Hv=6` and the same `q`/`k`.
    A ratio-2/ratio-3 closed-form self-check verifies the mapping independently of
    the batched reference (tolerance `atol=1e-6, rtol=1e-5`).
    `gdn_per_head_reference` is compared against the closed-form formula
    `out_j = (v_j * sigmoid(b_j)) * dot(k[j//group], q[j//group])`,
    `state_j = outer(v_j * sigmoid(b_j), k[j//group])` via `within_tolerance`
    (`atol=1e-6, rtol=1e-5`), catching wrong V->QK mapping/ratio bugs independent of
    the batched reference.
  - An independent two-token loop (no `gated_delta_rule_sequence` call) implementing
    the documented `vllm_decode_v1` formula including the 32-wide fixed reduction (pad
    to multiple of 32, sum length-32 groups then group sums), `softplus20` threshold
    branch, FP32 gate arithmetic, and per-token state rounding. All oracle loops run
    inside `single_thread_context`; for `two_token_bf16_state` the loop mirrors
    `gdn_per_head_reference`'s exact op shapes/order (per value-head call contract
    `(1,1,K,V)`, gate `stack` shape `[1,1]`, 32-wide padded reduction, output from
    unreduced FP32 `h`, then per-token BF16 state cast). The independent loop
    reimplements the 32-wide reduction, softplus20 branch, L2 norm and gate arithmetic
    locally (does not import production `_chunked_sum`/`_softplus`/`_l2_normalize` or
    call `gated_delta_rule_sequence`); a test
    `test_gdn_oracle_independent_of_production_helpers` monkeypatches those production
    helpers to raise and asserts oracle targets still compute and pass.
  Oracle case-to-helper/shape table (authoritative):
  | cases | helper | per-call (Hk,Hv) / gate shape |
  | --- | --- | --- |
  | `one_token_ratio2`, `one_token_ratio3`, `two_token_fp32_state`, `two_token_bf16_state`, `packed_multislot_k40_fp32`, `qk_l2norm_kv_fp32`, `softplus_threshold_fp32` | `gdn_per_head_reference` | `(1,1)` / `[1,1]` inside per-head loop |
  | `batched_one_token_ratio2`, `batched_two_token_fp32_state` | `gdn_batched_reference` | fixture `(Hk,Hv)` / `[1,Hv]` (`[1,4]`) |
  | `actual_geometry_one_token_fp32` | `gdn_per_head_reference` | see fixture bullet below (Qwen4 16/32/128 one-token closed form) |
  | `actual_geometry_two_token_fp32` | `gdn_per_head_reference` | see fixture bullet below (Qwen4 16/32/128 seed-42 two-token independent loop) |
  All oracle targets are materialized in the observed tensor's dtype before
  comparison (`expected` = oracle target, `observed` = helper output; closed-form/FP64
  targets cast to observed dtype); `within_tolerance` shape/dtype matching uses that
  same expected tensor. Fixture uses
    `Generator().manual_seed(37)` drawing FP32 `A_log[4] randn*0.5`,
    `dt_bias[4] randn*0.1`, `initial_state[1,4,2,2] randn*0.2`, `mixed_qkv[T=2,
    2*2*2+4*2] randn*0.2`, `a[T,4] randn*0.3`, `b[T,4] randn` in that order, slot 0
    (`indices=[0]`, `cu_seqlens=[0,2]`), `num_k_heads=2, num_v_heads=4, K=2, V=2`,
    `use_qk_l2norm=False`, `scale=1.0`; this fixture uses **FP32 activation inputs and
    FP32 output** (only `initial_state`/carried state is BF16 in Case B). Case A keeps FP32 state and compares output/state
    against the independent loop with `atol=1e-6, rtol=1e-5`. Case B casts
    `initial_state` to BF16 with the loop emulating per-token `h.to(torch.bfloat16)`
    using the same 32-wide reduction and same-shaped FP32 torch ops; like the reference,
    each token's output is computed from the unreduced FP32 `h` before the state store
    rounds, and the rounded state is carried to the next token. Output (FP32) is compared
    with `atol=1e-5, rtol=1e-4` (explicit custom tolerance, not the BF16 budget table)
    and final BF16 state is compared **raw-bit equal** (`comparison="raw_bit"`) to the
    independent rounded loop. A pass-gated `rounding_discriminator` runs the independent
    loop without per-token rounding (FP32 carry, final cast only) and requires its final
    BF16 state bytes to differ from the rounded loop's; the discriminator is reported in
    `oracle_check_object.discriminators` and must pass. This pins per-token state
    rounding (a BF16 1e-3/1.6e-2 tolerance cannot distinguish an unrounded trajectory).
  - `packed_multislot_k40_fp32`: `Generator().manual_seed(38)` drawing FP32 `A_log[2]
    randn*0.5`, `dt_bias[2] randn*0.1`, `initial_state[2,2,4,40] randn*0.2`,
    `mixed_qkv[T=2, 2*1*40+2*4] randn*0.2`, `a[T,2] randn*0.3`, `b[T,2] randn`, two
    one-token sequences (`sequence_lengths=(1,1)`, `indices=[0,1]` int32,
    `cu_seqlens=[0,1,2]` int32), `num_k_heads=1, num_v_heads=2, K=40, V=4`,
    `use_qk_l2norm=False`, `scale=0.25`; the independent loop implements the K=40
    two-chunk 32-wide reduction and multi-slot state mapping; compare output/state FP32
    with `atol=1e-6, rtol=1e-5`.
  - `qk_l2norm_kv_fp32`: `Generator().manual_seed(39)` drawing FP32 `A_log[4]
    randn*0.5`, `dt_bias[4] randn*0.1`, `initial_state[1,4,2,4] randn*0.2`,
    `mixed_qkv[T=2, 2*2*4+4*2] randn*0.2`, `a[T,4] randn*0.3`, `b[T,4] randn`,
    `sequence_lengths=(2,)`, `indices=[0]` int32, `cu_seqlens=[0,2]` int32,
    `num_k_heads=2, num_v_heads=4, K=4, V=2`, `use_qk_l2norm=True` (eps `1e-6`),
    `scale=0.5`; the independent loop normalizes q and k in FP32 via
    `x / sqrt(sum(x*x over last dim using the same padded 32-wide reduction helper) +
    1e-6)` and applies `scale` only to q after norm (k never scaled); compare
    output/state FP32 with `atol=1e-6, rtol=1e-5`.
  - `actual_geometry_one_token_fp32`: Qwen4 actual geometry (`num_k_heads=16,
    num_v_heads=32, K=V=128, T=1`, zero state, `use_qk_l2norm=False`, `scale=1.0`,
    `A_log/dt_bias=0`, `a=0`, deterministic one-hot `q_h=k_h` per QK head at dim `h`,
    `v_j[0]=2+2*(j//2)`, `v_j[1]=3+2*(j//2)`, `b_j=ln(3+2j)`), compared against the
    closed-form one-token formula (`atol=1e-5, rtol=1e-4` FP32; exercises actual
    geometry mapping independently of the harness).
  - `actual_geometry_two_token_fp32`: `Generator().manual_seed(42)` drawing FP32
    `A_log[32] randn*0.5`, `dt_bias[32] randn*0.1`,
    `initial_state[1,32,128,128] randn*0.2`, `mixed_qkv[T=2, 2*16*128+32*128]
    randn*0.2`, `a[2,32] randn*0.3`, `b[2,32] randn`, `sequence_lengths=(2,)`,
    `indices=[0]`, `cu_seqlens=[0,2]`, Qwen4 `(16,32,K=V=128)`,
    `use_qk_l2norm=True`, `scale=128**-0.5`; independent loop implements the actual
    multi-chunk 32-wide reduction, gates/softplus, decay and state carry; compare
    output/state FP32 with `atol=1e-5, rtol=1e-4` (nondegenerate actual-geometry
    coverage beyond the one-hot case).
  - `softplus_threshold_fp32`: `Generator().manual_seed(40)` drawing FP32 `A_log[4]
    randn*0.5`, `dt_bias[4] randn*0.1`, `initial_state[1,4,2,2] randn*0.2`,
    `mixed_qkv[T=1, 2*2*2+4*2] randn*0.2`, `b[T,4] randn` and deterministic
    `a=[25.0, -25.0, 20.5, 0.0]` (deterministic literal, consumes no RNG; chosen so
    `a + dt_bias` exercises both the `>20` identity branch and the `<=20` softplus
    branch), `sequence_lengths=(1,)`,
    `indices=[0]`, `cu_seqlens=[0,1]`, `num_k_heads=2, num_v_heads=4, K=2, V=2`,
    `use_qk_l2norm=False`, `scale=1.0`; the independent loop must branch on
    `a + dt_bias > 20`; compare output/state FP32 with `atol=1e-6, rtol=1e-5`.
  Batched-reference checks: the closed-form `one_token_ratio2` fixture and the
  `two_token_fp32_state` fixture are also run through `gdn_batched_reference` and
  compared against the same closed-form/independent-loop targets as pass-gated cases
  `batched_one_token_ratio2` and `batched_two_token_fp32_state` with the same
  tolerances (catching batched wrapper/V-to-QK/slot-mapping bugs). The
  per-head-vs-batched actual-geometry comparison is not pass-gated; it is recorded as
  diagnostic `proxy_fidelity_sp1` using the dtype-aware metric fields below.
  Pass-gated self-check name is `self_checks["gdn_oracle"]`.
- `gdn_batched_reference(mixed_qkv, a, b, A_log, dt_bias, state, indices,
  cu_seqlens, *, num_k_heads, num_v_heads, key_dim, value_dim, scale,
  use_qk_l2norm=True)`: same positive-finite `scale` and argument validation/CPU enforcement/`UlyssesSPError`
  wrapping and internal `single_thread_context`; runs `gated_delta_rule_sequence` with
  `GDNContract(num_k_heads, num_v_heads, K, V, scale=scale, use_qk_l2norm=...)`.
- Generic simulation functions live in `rl_engine/distributed/algorithms/ulysses_sp.py`
  (signatures in §3): `simulate_all_to_all_single(per_rank_inputs,
  input_split_sizes, output_split_sizes)`, `simulate_seq_to_head_sharded(per_rank_inputs,
  topology, *, num_heads)`, `simulate_head_to_seq_sharded(per_rank_inputs, topology, *,
  num_heads)` implement row-split/order semantics with **direct index math**
  (independent of production send/receive packing). Qwen4 layout `simulate_*` methods
  and the harness call these functions (not module-local copies). Backward expected
  gradients use the same direct index-mapping math, not production pack helpers.
- `qsa_geometry_reference_attention(q, k, v, *, document_lengths, causal=True,
  scale=None, output_dtype=None) -> (out, lse)`: token-major `[T,H,D]`; requires a
  nonempty sequence of positive `document_lengths` (empty list or `T=0` rejected as
  `UlyssesSPError`), each document length `<= 2048` and total `T <= 2048` (conservative
  chosen harness compute caps; per-document 2048 is not the sparse boundary — selection
  width is 2051 so lengths `<=2051` remain dense-covered while `>2051` have a different
  attended set; the strict per-query CPU reference is `O(sum S^2)` and the total cap
  bounds runtime), validates `causal` bool,
  `scale` positive finite real (bools rejected; ints accepted as float) or `None`,
  `output_dtype` in `{FP32,BF16,FP16}` or
  `None` (same supported activation dtype set as the report), positive ints (bools
  rejected; `str`/`bytes` rejected) summing to `T`, and validates in order:
  `document_lengths`/`causal`/`scale`/
  `output_dtype` types and ranges, then CPU Torch tensors `q[T,Hq,D]`, `k[T,Hkv,D]`,
  `v[T,Hkv,D]`, then equal T/D and positive `Hq/Hkv/D`, `Hq % Hkv == 0`, all three
  sharing one dtype in `{FP32,BF16,FP16}` and one exact device; all type/shape/device/
  positive-int checks run before `%`/attribute use, and all violations (including
  reference `ValueError`s) wrap as `UlyssesSPError`; enters `single_thread_context`
  internally; splits documents at cumulative `document_lengths` and calls
  `DeterministicCPAttentionReferenceOp(strict_bitwise=True).forward_with_lse` on
  `[1,H,S,D]` with `output_dtype=output_dtype or q.dtype` and `cp_world_size=1`; returns
  output in `output_dtype` and FP32 LSE `[T,Hq]`. This is a dense causal stand-in for
  QW4-24, not a sparse/indexer claim.
  **Independent QSA oracle self-check (pass-gated):** a naive PyTorch per-document
  reference (explicit `repeat_interleave` GQA mapping, causal mask, default
  `scale = D**-0.5` (or explicit case scale), softmax, matmul and `logsumexp`, output
  computed in FP64 then cast to the comparison dtype, LSE computed in FP64 then cast to
  FP32), run inside `single_thread_context` on fixtures: (a) reduced fixture
  `Generator().manual_seed(35)` drawing FP32 `q[5,4,8]`, `k[5,2,8]`, `v[5,2,8]` in that
  order each `randn*0.5`, documents `(2,3)`, `Hq=4, Hkv=2, D=8`; for each case dtype
  FP32/BF16/FP16, cast all three inputs to that dtype and pass the identical cast
  tensors to both the helper and the naive oracle (exercising low-precision inputs and
  output; LSE stays FP32 in both); and (b) actual-geometry fixture
  `Generator().manual_seed(36)` drawing FP32 `q[2,16,256]`, `k[2,2,256]`,
  `v[2,2,256]` in that order each `randn*0.5`, documents `(2,)`, `Hq=16, Hkv=2,
  D=256`, tested with output_dtype FP32, BF16, and FP16 (same-dtype casts of q/k/v to
  both helper and naive oracle; default `scale = 256**-0.5`); plus (c) reduced Hkv=1
  fixture `Generator().manual_seed(41)` drawing FP32 `q[5,4,8]`, `k[5,1,8]`,
  `v[5,1,8]` `randn*0.5`, documents `(2,3)`, `Hq=4, Hkv=1, D=8`, output_dtype FP32.
  Compare against `qsa_geometry_reference_attention` output and FP32 LSE via
  `within_tolerance`: reduced FP32 output `atol=1e-5, rtol=1e-5`, BF16 output
  `atol=1e-3, rtol=1.6e-2`, FP16 output `atol=1e-3, rtol=1e-2`; actual-geometry FP32
  output/LSE, all reduced-case LSE (including FP32), actual-geometry BF16/FP16 LSE and
  `reduced_hkv1_fp32` output/LSE use `atol=1e-5, rtol=1e-5`; actual-geometry BF16
  output uses `atol=1e-3, rtol=1.6e-2` and FP16 output uses `atol=1e-3, rtol=1e-2`
  (dtype budgets, because one stored ULP exceeds 1e-5; a forced 1-ULP regression test
  pins the allowance); reported as pass-gated `self_checks["qsa_oracle"]`
  (`oracle_check_object` cases `fp32`, `bf16`, `fp16`, `actual_geometry_fp32`,
  `actual_geometry_bf16`, `actual_geometry_fp16`, `reduced_hkv1_fp32`). GDN batched
  oracle cases are FP32 with explicit `atol=1e-6, rtol=1e-5` (>1 FP32 ULP); the BF16
  state oracle is the per-head raw-bit case. The
  strict per-query CPU reference is expensive near length 2048; tests use bounded
  lengths.
- The **entire harness body** (fixture generation, SP1 references, exchange
  simulation, controls, diagnostics) and the oracle self-checks run inside a pinned
  numeric context: single thread, `torch.set_default_dtype(torch.float32)`, and CPU
  autocast disabled (previous values restored on exit). Every fixture/oracle tensor
  explicitly specifies CPU and its dtype (FP32/int32); changing the global default
  dtype does not change fixture bytes or oracle results (regression test included).
  `ambient_torch_num_threads` (captured before entering) and
  `execution_torch_num_threads` (=1) plus `torch_version`, `python_version`, `platform`
  and `cpu_capability` are recorded in `environment`.
  GDN fixtures are generated on CPU inside `single_thread_context` with **two separate
  FP32 RNG streams** (metadata never consumes either generator); QSA uses one stream
  (below):
  - `g_param = torch.Generator().manual_seed(seed)` draws fixed tensors once in order:
    `A_log[Hv] randn*0.5`, `dt_bias[Hv] randn*0.1`,
    `conv_weight[8192, W=4] randn*0.05`,
    `conv_bias[8192] randn*0.05`, `conv_state[state_blocks,8192,3] randn*0.1`,
    `initial_state[state_blocks,Hv,V,K] randn*0.1` (used only at step 1), then
    `norm_weight` `1.0 + 0.1*randn` shape `[128]` (shared) or `[32,128]` (per-head)
    (drawn after `initial_state` so norm-policy variants share initial state).
  - `g_step(k) = torch.Generator().manual_seed(seed + 1000 + k - 1)` draws only step-k
    inputs in order: `mixed_qkv[T, 2*Hk*K+Hv*V] randn*0.1`, `a[T,Hv] randn*0.5`,
    `b[T,Hv] randn`, `z[T,Hv,V] randn*0.1` (domain-separated from `g_param`).
  Casts: `mixed_qkv/a/b/z` -> activation dtype at draw time; `initial_state` -> state
  dtype; harness conv fixtures (`conv_weight`/`conv_bias`/`conv_state`) are sized by
  the independent geometry helper's `channel_total` (never the tested
  `layout.require_supported().channel_total`) and generated directly in the layout's
  global `channel_order` (not canonical q|k|v unless `channel_order=("q","k","v")`),
  and expected ownership slices use explicit global channel indices for that order;
  adapter checkpoint-order permutation is tested separately; `A_log`/`dt_bias` and
  conv/norm fixtures stay FP32. The single `initial_state`
  drawn from `g_param` (cast to `state_dtype`) is used only at step 1; later steps use
  carried state. `state_blocks = len(sequence_lengths)`, slots
  `indices = arange(B, dtype=int32)`, `cu_seqlens` CPU int32 prefix sums (derived
  arithmetically). Step hashes are **input/fixture-only** and never include carried
  state (carried state is validated by raw-bit state checks). Exact hash recipe:
  `meta_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":"),
  ensure_ascii=True).encode("utf-8")`; metadata includes `seed`,
  `sequence_lengths` (JSON list of ints), `activation_dtype`/`state_dtype` (canonical
  lowercase strings `"float32"|"float16"|"bfloat16"`), `norm_weight_per_head` (bool),
  `channel_order` (JSON list of strings), `steps` (int total step count), `input_seed`
  (int seed for this step), and ordered tensor descriptors `[{name, shape: [ints],
  dtype: <canonical string>}]` in fixed order: fixed params `A_log`, `dt_bias`,
  `conv_weight`, `conv_bias`, `conv_state`, `initial_state`, `norm_weight`; step
  inputs `mixed_qkv`, `a`, `b`, `z`; `tensor_bytes` concatenates each tensor's
  contiguous little-endian CPU raw bytes in exactly that descriptor order: `A_log`,
  `dt_bias`, `conv_weight`, `conv_bias`, `conv_state`, `initial_state` (present in
  every step hash even though only step 1 uses it), `norm_weight`, then that step's
  `mixed_qkv`, `a`, `b`, `z`; `sha256 =
  hashlib.sha256(meta_bytes + tensor_bytes).hexdigest()`; all hashed bytes are the
  **post-cast** fixture tensors in declared dtype (original FP32 draws are not
  hashed). QSA hash uses the same JSON
  parameterization with metadata
  `{seed, document_lengths, activation_dtype, tensor_descriptors q,k,v}` + q,k,v bytes
  in that order. Hashes are defined on little-endian hosts (`sys.byteorder ==
  "little"`); big-endian hosts are unsupported for pinned-hash checks (skip with
  explicit reason; no cross-endian hash claim, and no silent byte reinterpretation). Tests pin known sha256 hex strings for the default GDN
  step 1 and default QSA fixtures only on the allowlisted environment fingerprint
  (little-endian CPU, pinned torch version/platform/cpu_capability recorded in the
  evidence report); other hosts assert internal determinism/repeat-run equality and
  skip the pinned-value check with an explicit reason. The pinned constants are in
  `tests/validation/distributed/test_qwen4_ulysses_sp.py` (`PINNED_FIXTURE_SHA256`).
  `fixture = {generator: "two CPU torch.Generator streams: g_param seed, g_step(k)
  seed+1000+k-1; FP32 randn*scale fixed role order then casts", seed, sequence_lengths,
  activation_dtype, state_dtype, norm_weight_per_head, channel_order,
  step_hashes: [{step, input_seed, sha256}]}` (renamed from `steps` to avoid overloading
  `run_params.steps` int).
  Fixture generators use the caller's `seed`; 33 (GDN) and 34 (QSA) are pinned defaults
  only (`fixture.seed` and every step/input seed derive from the caller seed). Default
  Qwen4 GDN audit fixture: seed 33, packed sequences `(3,3)` (`T=6`; `(12,12)` `T=24`
  for BF16-state coverage; SP4 equal-shard fixture `(4,4)` `T=8`; uneven packed
  `sequence_lengths=(2,4)` `T=6` with explicit `shard_lengths=(1,5)` for SP2 or
  `(0,2,1,3)` for SP4), state blocks 2, slots `[0,1]`. Default QSA fixture: seed 34, documents `(4,4)`
  (`T=8`, divisible for SP2 equal shards), one `g =
  Generator().manual_seed(seed)` stream drawing `q[T,Hq,D] randn*0.1`,
  `k[T,Hkv,D] randn*0.1`, `v[T,Hkv,D] randn*0.1` and casting to `activation_dtype`;
  `fixture = {generator: "one CPU torch.Generator stream seed; FP32 randn*0.1 order
  q,k,v then cast", seed, document_lengths: [4,4], activation_dtype, sha256:
  sha256(canonical JSON metadata (seed, document_lengths, activation_dtype, tensor role
  names/shapes/dtypes) + little-endian contiguous CPU bytes of final q,k,v in declared
  dtype)}`. QSA self-check fixtures use seeds 35/36/41 as described above.

`run_qwen4_qsa_sp_equivalence(*, sp_size, shard_lengths=None, document_lengths=(4,4),
activation_dtype=torch.bfloat16, seed=34) -> dict`:

1. Validate all arguments (raise `UlyssesSPError` on invalid; bools rejected for ints;
   `list|tuple` accepted and normalized to tuple; `str`/`bytes` rejected):
   `sp_size in {1,2}` (other P raises, no `skipped` status); `document_lengths` nonempty
   sequence of positive ints each `<= 2048` and total `T <= 2048` (conservative dense
   stand-in compute caps);
   `shard_lengths` if None equal only when `T % sp_size == 0` (default `(4,4)` supports
   SP1/SP2) else raise requiring explicit shards; explicit `shard_lengths` length
   `sp_size`, nonnegative ints, sum equal `T`; `activation_dtype` in FP32/BF16/FP16;
   `seed` nonnegative non-bool int `< 2**63` (out-of-range/overflow wrapped as
   `UlyssesSPError`); `channel_order` not applicable here. Build
   `Qwen4QSASPLayout(topology rank 0, dense_proxy=True)`; explicit uneven
   case is `document_lengths=(4,4)` with `shard_lengths=(5,3)` (splits document 2);
   zero-token patterns allowed.
2. SP1 reference: `qsa_geometry_reference_attention` at full geometry (16/2).
3. For each rank `r`: expected token/head slices for ownership controls are computed by
   explicit rank arithmetic (direct token/head narrowing, independent of layout helpers
   under test). Slice its token shard of `q,k,v` and compare those local
   sequence-sharded inputs raw-bit to the matching SP1 token slice
   (`r<r>.step1.control.ownership.input.q`, `.input.k`, `.input.v`); run
   `layout.simulate_to_head_sharded` to get full-sequence local heads (`Hq/P`, `Hkv/P`)
   and compare post-exchange local q/k/v tensors raw-bit to SP1 full-`T` head slices
   (`r<r>.step1.control.ownership.head_sharded.q`, `.head_sharded.k`,
   `.head_sharded.v`); run strict attention at local geometry per document on both (a)
   directly sliced SP1 local-head tensors and (b) post-exchange local-head tensors ->
   `r<r>.step1.control.no_exchange_output` /
   `r<r>.step1.control.no_exchange_lse` must be bitwise equal; compare post-exchange
   local output/LSE raw-bit to SP1 head slices (`r<r>.step1.output.head_sharded`,
   `r<r>.step1.lse.head_sharded`); run `simulate_to_sequence_sharded` on local outputs.
   Two distinct checks use the restored sequence shard `[S_r,16,256]`:
   - capability-independent exchange round-trip `r<r>.step1.control.exchange_roundtrip.output`:
     expected sequence-sharded output is built by independent index math from all
     ranks' local head-sharded outputs (concatenate source-rank head chunks along the
     head axis at token ranges; transport outputs are full-`T` local heads collected
     across ranks in the single-process simulation), compared raw-bit to
     `simulate_to_sequence_sharded(local_outputs)[r]`; expected count `S_r*16*256`,
     `empty` iff `S_r==0`. This is an exchange/restore check independent of arithmetic
     drift. Accompanying control `r<r>.step1.control.expected_token_bounds` verifies
     that the explicit token bounds used for `output.sequence_shard` match the bounds
     used for head-slice/ownership comparisons (raw-bit SP1 slice equality), so an
     expected-slice/reference bug fails control rather than hiding as drift.
   - capability-dependent arithmetic comparison `r<r>.step1.output.sequence_shard`:
     compare restored sequence shard raw-bit to the SP1 output token slice using
     explicit token bounds computed from `shard_lengths` by independent rank arithmetic
     (not `topology.token_range()`/layout helpers); fails when local head arithmetic
     drifts (covered by the `unexpected_drift` policy).
   Rank shards together cover all tokens (no separate global reassembly check).
4. Checks use exact shape+dtype and are reported with **rank-qualified names**
   `r{rank}.step{step}.{name}` (e.g., `r0.step1.control.ownership.head_sharded.q`,
   `r1.step1.output.head_sharded`); controls are entries in `checks` and pass-gated.
   **Canonical check-name table** (full names are `r{r}.step{k}.<suffix>`; QSA `k=1`):
   - QSA ownership: `control.ownership.input.q|k|v`,
     `control.ownership.head_sharded.q|k|v`; output comparisons:
     `output.head_sharded`, `lse.head_sharded`, `output.sequence_shard`; controls:
     `control.no_exchange_output`, `control.no_exchange_lse`,
     `control.exchange_roundtrip.output`, `control.expected_token_bounds`.
   - GDN ownership (per-step for `input.*` and exchanged roles; persistent-parameter
     checks reported at step 1 only): `control.ownership.input.q|k|v|z|a|b`,
     `control.ownership.q|k|v|z|a|b` (post-exchange local roles),
     `control.ownership.A_log`, `.dt_bias`, `.state_initial`, `.conv_weight`,
     `.conv_bias`, `.conv_state.dim_first`, `.conv_state.sd`,
     `.conv_state_bf16.dim_first`, `.conv_state_bf16.sd`, `.norm_weight`,
     `.channel_order`, `.channel_total`, `.local_channel_total`,
     `.global_channel_range.q|k|v`, `.local_channel_range.q|k|v`,
     `.reorder_local_conv_weight`, `.reorder_local_conv_state`;
     outputs/states: `output.head_sharded`, `state.head_sharded`,
     `output.sequence_shard`; controls: `control.no_exchange_output`,
     `control.no_exchange_state`, `control.exchange_roundtrip.output` (restored
     sequence shard compared raw-bit to independent index-math reassembly of all
     ranks' local head outputs; capability-independent restore control).
   A check has `status` in `passed|failed|empty`; `empty` is set only when the
   topology-derived expected element count is 0 and both tensors are empty and raw-bit
   equal. Check classification for QSA diagnostics: every check whose suffix starts
   with `control.` (`control.ownership.*`, `control.no_exchange_*`,
   `control.exchange_roundtrip.*`) is a control check (failure -> `control_failure`);
   `output.head_sharded` and `lse.head_sharded` are capability-dependent arithmetic
   comparisons: their failure with all controls and self-checks passing ->
   `unexpected_drift` (requires at least one of these head-slice checks to have
   failed). `output.sequence_shard` failure **alone** (head-slice checks passing) is
   never accepted as dispatch drift; it is classified `output_mismatch` (a
   reference/token-range/mapping bug) and rejected by the consumer even on unvalidated
   hosts. `output.sequence_shard` expected slices use explicit token bounds from
   `shard_lengths` (not `topology.token_range()`/layout helpers). Self-check failure -> `oracle_failure`; any other
   non-control failed check -> `output_mismatch`. Self-checks live in a
   top-level `self_checks` map (`self_checks["qsa_oracle"]` is pass-gated). QSA
   SP1-vs-local head comparisons (`output.head_sharded`, `lse.head_sharded`) are
   raw-bit pass-gated but carry environment provenance. Exact QSA diagnostic objects
   (one emitted per precedence):
   - `unexpected_drift`: `{status: "unexpected_drift", failing_checks:
     [rank-qualified names], ranks: {"r<r>": {output: metric_fields, lse:
     metric_fields}}, cpu_capability, ambient_torch_num_threads,
     execution_torch_num_threads}`; `ranks` contains one entry per rank with a failed
     head-slice comparison (by construction nonempty for `unexpected_drift`; a
     sequence-shard-only failure is `output_mismatch`), each reference = SP1
     head-sharded slice and observed = post-exchange local output/LSE for that rank; top-level `report["notes"]` adds
     `"qsa_head_slice_invariance_not_established_on_dispatch"` (diagnostic objects do
     not carry a `notes` key).
   - `control_failure`: `{status: "control_failure", failing_controls:
     [rank-qualified names], checks: {<name>: check_object}, cpu_capability,
     ambient_torch_num_threads, execution_torch_num_threads}` (no generic output/lse
     metric fields; raw mismatch statistics live in the failed `check_object`s, which
     do not carry max/ULP/tolerance metrics).
   - `oracle_failure`: `{status: "oracle_failure", failing_cases: [case_names],
     failing_tensors: [case.tensor qualified names], failing_discriminators: [names],
     cpu_capability, ambient_torch_num_threads, execution_torch_num_threads}`.
   - `output_mismatch`: `{status: "output_mismatch", failing_checks: [qualified names],
     checks: {<check_name>: check_object}, cpu_capability, ambient_torch_num_threads,
     execution_torch_num_threads}`.
   All failures set report status failed (fail closed; no hidden tolerance); `notes`
   always carries the simulation, claim-scope and unverified-dependency notes, and the
   dispatch note is added only for `unexpected_drift`. Checks always run (no
   short-circuit after an oracle failure); diagnostic precedence when multiple failures
   occur is `oracle_failure` > `control_failure` > `unexpected_drift` > `output_mismatch`,
   with one object emitted. Expected-`empty` checks (zero-token shard expected count 0)
   count as passing for diagnostic-null, classification, aggregate status, and
   consumer assertions everywhere. QSA `diagnostic` is null iff all checks/self-checks
   are passed or expected-`empty`; QSA report status is `passed` iff all checks/
   self-checks are `passed`/expected-`empty` and `diagnostic is None`. GDN `diagnostic` is
   always the non-null per-step/oracle map even when passing (see GDN schema); GDN pass
   status comes from `checks`/`self_checks` only (expected-`empty` counts as passing);
   per-step diagnostic status is informational and never gates report status.
   **Common report schema for both ops** (JSON-safe; dtype strings are torch dtype
   names without the `torch.` prefix, e.g. `"float32"|"float16"|"bfloat16"|"int32"|
   "uint8"`; non-floating tensors have numeric metric/tolerance fields `None` and budget
   `{dtype:<name>, atol:None, rtol:None}` per truth table; shapes lists, floats
   finite; report builder converts tuple/torch.Size shapes to lists via `json_safe`
   and JSON round-trip preserves schema):
   `{schema_version: "qw4_33_ulysses_sp_equivalence/v1", op, claim_scope,
   exchange_execution: "in_process_simulation", topology: {sp_size, shard_lengths,
   total_tokens}, run_params, environment: {torch_version, python_version, platform,
   cpu_capability, byteorder, env_aten_cpu_capability: str|null,
   ambient_torch_num_threads, execution_torch_num_threads}, fixture,
   self_checks: {name: oracle_check_object}, checks: {name: check_object}, diagnostic:
   object|null, indexer_sp_policy: str|null, status: "passed"|"failed", notes:
   [str]}`. `exchange_execution` is always `"in_process_simulation"` and `notes`
   includes `"exchange_simulated_in_process_no_collective_ran"` (harness reports never
   claim a distributed collective ran; real collectives are covered by separate Gloo/NCCL
   tests). `op`/`claim_scope`/`indexer_sp_policy`:
   QSA `"qsa"` / `"qsa_dense_causal_reference"` (SP1) or
   `"qsa_dense_causal_exchange_proxy"` (SP>1) / `"unsupported_pending_qw4_22_23"` (SP>1)
   or `"not_applicable"` (SP1); GDN `"gdn"` / `"gdn_recurrence_reference"` (SP1) or
   `"gdn_recurrence_exchange_proxy"` (SP>1) / `null`. `run_params`: QSA `{document_lengths,
   shard_lengths, activation_dtype, seed}`; GDN `{sequence_lengths, shard_lengths,
   activation_dtype, state_dtype, seed, steps, norm_weight_per_head, channel_order}`.
   `run_params.shard_lengths` and `topology.shard_lengths` record resolved shard lists
   (when the caller passed `shard_lengths=None`, resolved equal shards are recorded,
   never null). `fixture`: QSA `{generator, seed, document_lengths, activation_dtype, sha256}`; GDN
   `{generator, seed, sequence_lengths, activation_dtype, state_dtype, step_hashes,
   norm_weight_per_head, channel_order}` (each `step_hashes` entry has `step`,
   `input_seed`, `sha256`; see fixture paragraph). `check_object`: `{status:
   "passed"|"failed"|"empty", expected_shape, observed_shape, expected_dtype,
   observed_dtype, shape_match, dtype_match, bitwise_equal, mismatched_elements,
   total_elements, first_flat_index}`. `metric_fields`: `{shape_match, dtype_match,
   mismatched_nonfinite_elements, nonfinite_bitwise_equal, finite_pairs, max_abs_diff,
   max_rel_diff, max_ulp_distance}` (the `metric_stats` dict). `oracle_check_object`:
   `{status: "passed"|"failed", cases: {<case_name>: {fixture: {seed: int|null,
   shapes: {<tensor_name>: [ints]}, dtypes: {<tensor_name>: str}, parameters: object},
   status: "passed"|"failed",
   tensors: {<tensor_name>: {expected_shape, observed_shape, expected_dtype,
   observed_dtype, shape_match, dtype_match, comparison: "raw_bit"|"within_tolerance",
   bitwise_equal, mismatched_elements, total_elements, first_flat_index, metrics:
   metric_fields, tolerance: {dtype, atol, rtol}|null, within_tolerance: bool|null,
   passed}}}}, discriminators: {<name>: {status:
   "passed"|"failed", condition: str, observed: bool}}}`. Each case carries its own
   `fixture` metadata (`seed` int or `null` for deterministic one-token fixtures,
   shapes, dtypes, deterministic `parameters` restricted to JSON primitives/lists/dicts
   with string keys and dtypes kept in the separate `dtypes` map) so the report alone
   reproduces every oracle fixture (`parameters` encode the exact deterministic
   one-hot/unit-vector or closed-form recipe literals, not only config flags);
   `oracle_check_object` has no single top-level `fixture` field (the
   common report still has its top-level `fixture`). A tensor entry passes iff
   shape/dtype match and either `comparison="raw_bit"` with `bitwise_equal=true`, or
   `comparison="within_tolerance"` with `within_tolerance=true` (the predicate includes
   non-finite bit gating; explicit `atol`/`rtol` recorded in `tolerance` are
   authoritative and override any dtype-budget lookup; `tolerance.dtype` records the
   reference/expected tensor dtype or budget category for provenance only). A case
   passes iff all tensor entries pass; top-level `status` passes iff all cases and all
   discriminators pass. GDN `two_token_bf16_state` uses tensor entries `output`
   (`within_tolerance`, explicit FP32 `atol=1e-5, rtol=1e-4`) and `state`
   (`raw_bit`), plus discriminator `rounding_discriminator` (condition
   `unrounded_fp32_carry_final_bf16_state_bits_differ_from_rounded`). Case
   names/tensor names: GDN
   `one_token_ratio2`, `one_token_ratio3`, `two_token_fp32_state`,
   `two_token_bf16_state`, `packed_multislot_k40_fp32`, `qk_l2norm_kv_fp32`,
   `softplus_threshold_fp32`, `actual_geometry_one_token_fp32`,
   `actual_geometry_two_token_fp32`, `batched_one_token_ratio2`,
   `batched_two_token_fp32_state` with tensors `output`, `state`; QSA `fp32`, `bf16`,
   `fp16`, `actual_geometry_fp32`, `actual_geometry_bf16`, `actual_geometry_fp16`,
   `reduced_hkv1_fp32` with
   tensors `output`, `lse`. `diagnostic`: `null` for QSA on full pass, otherwise one of
   the documented objects (`unexpected_drift`, `control_failure`, `oracle_failure`,
   `output_mismatch`); GDN per-step map `{"step<k>": {status, ranks: {"r<r>": {status, output:
   tensor_struct, state: tensor_struct, proxy_fidelity_sp_local: {output:
   tensor_struct, state: tensor_struct}}}, proxy_fidelity_sp1: {output: tensor_struct,
   state: tensor_struct}, cpu_capability, ambient_torch_num_threads,
   execution_torch_num_threads}, "oracle": {status: "passed"|"failed", failing_cases:
   [names], failing_tensors: [case.tensor qualified names], failing_discriminators:
   [names]}}`. `tensor_struct`: `{bitwise_equal, expected_shape,
   observed_shape, expected_dtype, observed_dtype, shape_match, dtype_match,
   mismatched_elements, total_elements, first_flat_index, mismatched_nonfinite_elements,
   nonfinite_bitwise_equal, finite_pairs, max_abs_diff, max_rel_diff, max_ulp_distance,
   within_dtype_budget, budget: {dtype, atol, rtol}}`.
   On shape/dtype mismatch or matching non-floating tensors, `tensor_struct` has all
   metric fields (`max_*`, `finite_pairs`, `nonfinite_*`) `None`,
   `within_dtype_budget=false`, and `budget` either the expected/reference floating dtype
   budget or `{dtype: <name>, atol: None, rtol: None}` for non-floating/unsupported. `notes` records for QSA: claim scope
   dense stand-in differs in arithmetic/accumulation order even below 2048 tokens,
   per-document length bound 2048 and total-token bound 2048 are enforced as harness
   element/memory caps, not runtime guarantees (longer rejected; strict single-threaded
   reference cost is O(sum S_i^2), tests stay far below the caps and large/at-cap calls
   are intentionally slow; the 2048 cap intentionally leaves the 2049-2051 dense-covered
   boundary untested; sparse selection width is 2051, so
   lengths `<=2051` remain dense-covered while `>2051` have a different attended set and
   are outside the QW4-24/QW4-23 sparse claim), unverified preprocessing dependencies
   (`qk_norm`, `mrope`, `fp4_roundtrip`, `output_gate`, `qsa_sparse_attention`), and
   contiguous-`repeat_interleave` GQA mapping (`head_local_gqa_mapping`) as a QW4-24
   coordination item; `indexer_sp_policy` is the top-level field above.

`run_qwen4_gdn_sp_equivalence(*, sp_size, shard_lengths=None, sequence_lengths=(3,3),
activation_dtype=torch.bfloat16, state_dtype=torch.float32, seed=33, steps=1,
norm_weight_per_head=False, channel_order=("q", "k", "v")) -> dict`:

1. Validate all arguments (raise `UlyssesSPError` on invalid; `list|tuple` accepted and
   normalized to tuple; `str`/`bytes` rejected): `sp_size in {1,2,4}`
   (harness scope tested SP1/2/4; layout supports all divisors of 16), `sequence_lengths`
   nonempty sequence of positive ints (bools rejected) with total `T <= 1024` and
   `len(sequence_lengths) <= 32`, `shard_lengths` if None use equal
   shards only when `T % sp_size == 0` else raise requiring explicit `shard_lengths`;
   explicit `shard_lengths` length `sp_size`, nonnegative ints (bools rejected), sum equal
   `T`; `steps` positive int (bools rejected) `<= 16`; these caps are element/memory
   bounds, not runtime guarantees (large/at-cap cases are slow; tests stay small);
   `seed` nonnegative non-bool int `< 2**63` (out-of-range/overflow wrapped as
   `UlyssesSPError`); activation dtype
   in FP32/BF16/FP16; state dtype FP32/BF16; `norm_weight_per_head` bool;
   `channel_order` a list/tuple permutation of `("q","k","v")` (strings/bytes rejected;
   a bare string `"qkv"` is invalid). Documented SP4 equal-shard fixture is
   `sequence_lengths=(4,4)` (`T=8`); default `(3,3)` supports SP1/SP2 equal shards only,
   so SP4 callers must pass `sequence_lengths=(4,4)` or explicit unequal shards
   (documented in runner docstring/report notes). Build
   per-rank layouts `Qwen4GDNSPLayout(UlyssesSPTopology(sp_size, r, shard_lengths),
   channel_order=channel_order)` for each simulated rank `r` (simulation methods ignore
   `layout.sp_rank`, while per-rank ownership slicing/local initial state use the layout
   with `sp_rank=r`); a nonzero-rank ownership-slicing harness test pins this. Claim
   scope is
   `gdn_recurrence_reference` at SP1 or `gdn_recurrence_exchange_proxy` at SP>1:
   fixture
   `q,k,v,z,a,b` are pre-conv projected tensors; recurrence reference consumes `q,k,v`
   without causal conv/SiLU/gated RMSNorm; `z` and conv/norm ownership are raw-bit
   controls; conv/SiLU/gated RMSNorm arithmetic are unverified dependencies
   (QW4-14/15), as are device gates/QK L2 norm kernels. Canonical per-head reference is
   the sole SP1 pass oracle; batched actual-geometry comparison is **strictly
   non-gating diagnostic information** (it never affects report `status`) with
   reference = SP1 batched slice and observed = local batched result; out-of-budget
   batched drift is reported in diagnostic statuses for inspection, not a hidden
   tolerance or pass claim.
2. SP1: `gdn_per_head_reference` at full geometry (16/32) and `gdn_batched_reference`
   (diagnostic reference). For each rank, SP1 local slices are the V/QK head ranges.
3. Expected SP1 slices for ownership controls are computed with explicit rank arithmetic
   by an independent validation-local geometry helper (`_independent_gdn_rank_geometry`:
   fixed global geometry + `rank`/`sp_size`/`channel_order` -> head/channel ranges,
   never calling `GDNHeadSlicing`/`global_channel_range`), independent of the
   layout/slicing helpers under test; fault-injection tests swap Q/K channel ranges,
   shift channel offsets, use wrong rank, ignore non-default channel order (including
   equal-width `("k","q","v")` Q/K swap), break local channel restoration, and inflate
   the tested `channel_total` by 128; all require failed ownership controls, and
   exceptions raised by tested ownership-check slicing helpers are recorded as failed
   checks rather than escaping the harness (recurrence-loop calls after ownership checks
   are not wrapped). Per-rank per-role metadata checks compare tested channel
   order, channel totals, global/local channel ranges and canonical local channel
   restoration (conv weight/state) against the independent geometry
   (`control.ownership.channel_order`, `.channel_total`, `.local_channel_total`,
   `.global_channel_range.q|k|v`, `.local_channel_range.q|k|v`,
   `.reorder_local_conv_weight`, `.reorder_local_conv_state`); observed per-rank slices
   use the rank-`r` layout
   (`sp_rank=r`, same topology/shards) so observed and expected refer to the same rank,
   and the rank-`r` layout supplies the rank-local initial state to recurrence; the
   input-slice checks verify the shard construction/simulation token partition (not
   exchange), while output/state checks verify exchange. Per rank: run
   `layout_r.simulate_to_head_sharded` on per-rank inputs; compare exchanged
   local q,k,v,z,a,b raw-bit to SP1 local slices (`control.ownership.q`, `.k`, `.v`,
   `.z`, `.a`, `.b`); pass-gated ownership checks (`r<r>.step<k>.control.ownership.<name>`
   for per-step role/input checks; persistent local checks reported at step 1 only as
   `r<r>.step1.control.ownership.<name>`) also compare local sequence-sharded input
   slices to SP1 token slices (`input.q`, `.input.k`, `.input.v`, `.input.z`, `.input.a`,
   `.input.b`), and persistent local slices `A_log`, `dt_bias`, `state_initial`
   (expected computed by explicit V-head dim-1 narrowing of the full SP1 state, not by
   the layout helper; observed is `layout.slice_initial_state`), conv
   weight/bias/state (`conv_weight`, `conv_bias`, `conv_state.dim_first`,
   `conv_state.sd`: `.dim_first`/`.sd` name the input layout; both checks compare
   dim-first helper output `[blocks, local_channels, W-1]` to expected dim-first local
   channel slices — for `.sd` expected = local slice of `state_sd.transpose(-1,-2)` in
   dim-first order, not an SD-shaped expected tensor), BF16-cast conv-state copies
   (`control.ownership.conv_state_bf16.dim_first`,
   `control.ownership.conv_state_bf16.sd`, same dim-first comparison rule), and norm
   weight
   (`norm_weight`: replicated `[128]` when `norm_weight_per_head=False`, per-head
   `[32,128]` when True; flat `[4096]` slicing is layout-helper-only, not generated by
   the runner; the global per-head fixture is `[32,128]` and expected ownership tensor
   is its explicit V-head local slice `[32/P,128]`; replicated `[128]` is unchanged).
   Run `gdn_per_head_reference` on local packed
   `q_local|k_local|v_local`, local a/b, local geometry and `scale =
   layout.local_contract().scale` (128**-0.5) as scalar arguments (not a contract
   object), local state -> local per-head output/state; compare raw-bit to SP1 per-head slices
   (`r<r>.step<k>.output.head_sharded`, `r<r>.step<k>.state.head_sharded`); run
   `simulate_to_sequence_sharded` on local outputs and compare each rank's
   sequence-sharded token slice raw-bit to the **SP1 per-head canonical** output token
   slice (not the batched diagnostic output)
   (`r<r>.step<k>.output.sequence_shard`, expected-empty for zero-token rank; all
   rank shards cover the full sequence without a separate global check). Local state
   slices cover all V heads across ranks (no separate merged `state.full` check).
4. No-exchange controls: run `gdn_batched_reference` at local geometry on (a) directly
   sliced SP1 local-head inputs and (b) post-exchange local inputs (full `T`, including
   zero-token ranks' local head slices); compare (a) vs (b) bitwise for output
   (`r<r>.step<k>.control.no_exchange_output`) and state
   (`r<r>.step<k>.control.no_exchange_state`). These compare local geometry to local
   geometry and must pass bitwise; SP1-batched vs local-batched is never a control.
   `r<r>.step<k>.control.exchange_roundtrip.output` compares restored sequence shard to
   independent index-math reassembly of all ranks' local head outputs (same restore
   control as QSA); failure is a control failure.
5. Batched diagnostic (`diagnostic["step<k>"]`): per rank `r`, compare post-exchange
   local batched reference (observed) against SP1 batched slice for rank `r`'s local
   head slice for output (activation dtype) and state (`state_dtype`); **granularity is
   per-rank** with rank-qualified entries `diagnostic["step<k>"]["ranks"]["r<r>"]`.
   Each rank entry has `output` and `state` structs plus `proxy_fidelity_sp_local`
   (local per-head vs local batched for that rank); top-level step diagnostic also has
   `proxy_fidelity_sp1` (SP1 per-head vs SP1 batched, identical on all ranks;
   computed once per step with control failure aggregated across all ranks),
   `cpu_capability`, `ambient_torch_num_threads`, `execution_torch_num_threads`.
   Per tensor struct fields: `{bitwise_equal, expected_shape, observed_shape,
   expected_dtype, observed_dtype, shape_match, dtype_match, mismatched_elements,
   total_elements, first_flat_index, mismatched_nonfinite_elements,
   nonfinite_bitwise_equal, finite_pairs, max_abs_diff, max_rel_diff, max_ulp_distance,
   within_dtype_budget, budget: {dtype, atol, rtol}}`. Proxy polarity: `proxy_fidelity_sp_local` reference =
   local per-head canonical, observed = local batched; `proxy_fidelity_sp1` reference =
   SP1 per-head canonical, observed = SP1 batched with `control_failure` applied if any
   rank has a step-control or persistent-ownership failure; each rank's per-step
   `output`/`state` diagnostic reference = SP1 batched slice, observed = local batched. A
   shape/dtype mismatch is always `unexpected_drift` (metric fields `None`,
   `within_dtype_budget=false`, `budget` still reports the expected dtype budget).
   Control checks are every `control.*` suffix (`control.ownership.*`,
   `control.no_exchange_*`, `control.exchange_roundtrip.output`); any control failure
   fails report `status` through the authoritative `checks` map; a persistent-parameter
   ownership failure reported at step 1 taints that rank's every step. Capability-
   dependent arithmetic check failures (`output.head_sharded`, `state.head_sharded`,
   `output.sequence_shard`) likewise fail report `status` through `checks`. The
   per-step diagnostic is informational only and never gates report status. Per-rank
   diagnostic status precedence:
   0. any control check failure for that rank (including persistent-parameter failure)
      -> `"control_failure"`;
   1. batched shape/dtype mismatch or `nonfinite_bitwise_equal` false for output or
      state -> `"unexpected_drift"`;
   2. both output and state `bitwise_equal` true -> `"bitwise_equal"`;
   3. both output and state `within_dtype_budget` true (elementwise
      `|observed - reference| <= atol + rtol*|reference|` on every finite pair in
      float64; non-finite pairs gated by `nonfinite_bitwise_equal`; `finite_pairs == 0`
      => `max_*=None` and budget vacuously true; one tensor may be raw-bitwise and the
      other budgeted) -> `"cpu_reference_dispatch_drift"`;
   4. otherwise -> `"unexpected_drift"`.
   Aggregate step diagnostic status worst-case order: `control_failure` >
   `unexpected_drift` > `cpu_reference_dispatch_drift` > `bitwise_equal` (any
   `control_failure` -> control_failure; else any `unexpected_drift` ->
   unexpected_drift; else all `bitwise_equal` -> bitwise_equal; else
   cpu_reference_dispatch_drift). This diagnostic status is informational; GDN report
   `status` is `passed` iff all `checks` and `self_checks` are passed/expected-empty.
   A batched out-of-budget result leaves report status unaffected; control/arithmetic
   check failures fail the report through `checks`. Budgets by dtype: float32 atol=1e-5 rtol=1e-4; float16
   atol=1e-3 rtol=1e-2; bfloat16 atol=1e-3 rtol=1.6e-2; output uses activation dtype,
   state uses `state_dtype`. The effect is head-count/vector-length dependent within a
   CPU dispatch (observed AVX512 SP2/SP4 and AVX2 SP4, BF16-state max abs up to ~5e-4
   on O(1) fixtures; no fixed AVX2 bitwise assumption). `proxy_fidelity_*` entries use
   the same per-tensor struct without pass-gate status.
6. `steps>1`: model parameters (`A_log`, `dt_bias`, conv weight/bias, norm weight),
   the fixed `initial_state` drawn from `g_param`, and the conv-state ownership fixture
   are fixed across steps. Only recurrence inputs (`mixed_qkv/a/b/z`) regenerate each
   step with `g_step(step) = torch.Generator().manual_seed(seed + 1000 + step - 1)` in
   the same fixed order; the single `g_param`-drawn `initial_state` is used only at
   step 1.
   Per-step recurrent state carry (explicit):
   | Arm | Step 1 initial state | Step k>1 state source |
   | --- | --- | --- |
   | SP1 per-head canonical | full SP1 initial state | its own previous state |
   | local per-head canonical (rank r) | rank slice of full initial state | its own previous local state |
   | SP1 batched diagnostic reference | full initial state | its own previous SP1 batched state |
   | direct-slice local batched control (a) | rank slice of full initial state | control (a)'s own previous state |
   | post-exchange local batched control (b) and diagnostic observed | rank slice of full initial state | control (b)'s own previous state |
   Both no-exchange controls start from the same initial slice and carry their own
   states; since controls pass bitwise at each step their carried states remain
   bitwise-equal, while SP1 batched vs local batched drift is confined to the diagnostic
   comparison. All step checks are named `r<r>.step<k>...` (step1 included); persistent
   ownership controls are reported once at step 1 and taint every step on failure; each
   step has its own `diagnostic["step<k>"]` (batched-comparison status plus controls
   precondition; `checks` is authoritative for non-control check failures). GDN report uses the common top-level schema
   above with `op: "gdn"`, `claim_scope: "gdn_recurrence_reference"` at SP1 or
   `"gdn_recurrence_exchange_proxy"` at SP>1,
   `self_checks` containing `gdn_oracle` only, `notes` listing unverified **device-
   kernel** dependencies (`conv_silu_device`, `gated_rmsnorm_device`,
   `gdn_gates_device`, `qk_l2norm_device`, `head_local_norm_assumption`) and fixture
   generation spec. Status passes iff all checks/self-checks are `passed`/expected-
   `empty`; diagnostic status never gates report status.

Report checks use the same check object schema as QSA (`status` in
`passed|failed|empty`, exact shape/dtype fields, raw stats). Harness report status is
`passed`/`failed`; unsupported SP/document configurations raise `UlyssesSPError`.
Tests also cover backward of the exchange through `ulysses_*_sharded_many` in both
directions and Qwen4 wrapper backward (`to_head_sharded` with 2-D `a`/`b` gradients,
`to_sequence_sharded` single output), with raw-bit expected gradients from the
independent simulation oracle, `None` unused-role gradients (zero-filled;
`grad.<role>.step<k>.unused_none`), mixed `requires_grad`, `S=[0,T]` with
`ulysses_backward_anchor`, multi-step, and a non-default subgroup backward. These are
asserted in pytest tests; backward is not part of the harness report dict.

## 6. Failure/exception summary

| Condition | P=1 | P>1 |
| --- | --- | --- |
| locally invalid topology construction (`T=0`, negative/bad shards, bad rank) | `UlyssesSPError` | local `UlyssesSPError` (caller must agree topology before call; a rank raising first can leave peers blocking — caller precondition) |
| invalid `channel_order` at layout construction | `UlyssesSPError` | local `UlyssesSPError` (not folded; caller must agree `channel_order` before collectives) |
| invalid role tensor/geometry/dtype/device (including nested tensors rejected via `is_nested` before any `.shape`/shape transform), wrapper shape, `expected_global_heads`; empty observations; `general_errors`/role `error` | `UlyssesSPError` | observation -> `UlyssesSPPreflightError` on every rank |
| nested output gradient passed to public `Tensor.backward` | N/A | PyTorch autograd rejects nested gradients before entering the custom backward (strided nested: `RuntimeError: Internal error: NestedTensorImpl doesn't support sizes...`; jagged may fail earlier with a shape-mismatch `RuntimeError`); documented caller precondition, not synchronized preflight |
| `TorchDistributedUlyssesTransport` invalid `device` syntax at construction | `UlyssesSPError` | `UlyssesSPError` |
| transport backend/API/device/group/configured mismatch; `observe_error`; malformed transport observation/attributes/inconsistent metadata | Ignored / N/A (`P=1` does not inspect transport or dist) | observation -> `UlyssesSPPreflightError` on every rank |
| `group` and `transport` both supplied | local `UlyssesSPError` | observation -> `UlyssesSPPreflightError` on every rank |
| simulation split/shape/type/CPU/nested-tensor errors | `UlyssesSPError` | `UlyssesSPError` |
| public topology/layout/slicing helper invalid input (including `slice_*`, `slice_norm_weight`, `reorder_local_conv_channels`, nested tensors) | `UlyssesSPError` | `UlyssesSPError` |
| dist unavailable/uninitialized, missing `all_gather_object`, cannot join group, supplied transport missing/non-callable `observe`/`preflight`/`all_to_all_single`, collective runtime failure/timeout | N/A (`P=1` ignores dist) | local `UlyssesSPUnavailable` |
| `require_qwen4_qsa_indexer_sp(sp_size)` | `1`: no-op | `>1`: `UlyssesSPError`; invalid int/bool: `UlyssesSPError` |
| QSA/P-dependent geometry unsupported (QSA default layout P>1 or dense-proxy P>2; GDN SP=3/32): construction succeeds | N/A (both geometries supported at P=1; invalid constructor args such as `channel_order` raise local `UlyssesSPError`) | direct property access/`simulate_*`/`slice_*` raise local `UlyssesSPError`; distributed wrapper entry catches and folds into observation -> `UlyssesSPPreflightError` on every rank |
| `ulysses_backward_anchor` non-Tensor or `requires_grad=False` | `UlyssesSPError` | `UlyssesSPError` |
| double backward (grad mode enabled inside exchange/anchor backward or anchor) | `UlyssesSPError` | `UlyssesSPError` |
| gathered record malformed field contents, invalid/non-JSON `layout_meta`, cross-rank canonical mismatch (including individually valid but differing topologies or `layout_meta`), split length/sum/pairwise incompatibility, `sp_rank`/`group_rank` permutation mismatch | `UlyssesSPError` (P=1 local validation) | observation/preflight -> `UlyssesSPPreflightError` on every rank |
| custom transport `preflight` returns non-sequence/wrong-length/non-dict structure, or `all_to_all_single` returns wrong shape/dtype/device/layout | N/A | local `UlyssesSPUnavailable` (uniform custom-transport precondition; not synchronized) |
| unsupported harness configuration (`sp_size`/`steps`/dtypes/channel_order/shard sums), invalid dense reference-helper arguments, non-CPU reference inputs, QSA `document_lengths` not summing to T | `UlyssesSPError` | `UlyssesSPError` (nested reference-helper inputs are outside the preflight contract and may raise PyTorch `RuntimeError`) |

## 7. Module placement and test strategy

Modules:

- `rl_engine/distributed/algorithms/ulysses_sp.py`: exceptions, `UlyssesSPTopology`,
  `UlyssesSPTransport` protocol, `UlyssesRoleObservation`, pack helpers, single/multi
  exchange with observation/preflight/autograd, `ulysses_backward_anchor`, simulation
  functions `simulate_all_to_all_single`, `simulate_seq_to_head_sharded`,
  `simulate_head_to_seq_sharded`.
- `rl_engine/distributed/transports/ulysses.py`: `TorchDistributedUlyssesTransport`.
  `algorithms/ulysses_sp.py` creates a default transport through a function-local lazy
  import of this module (avoiding an import cycle; transport imports protocol/errors
  from algorithms).
- `rl_engine/models/qwen4/ulysses_sp.py`: `GDNHeadSlicing`, `gdn_head_slicing`,
  `Qwen4GDNSPLayout`, `Qwen4QSASPLayout`, `require_qwen4_qsa_indexer_sp`. Reuses
  `OFFICIAL_FINGERPRINT`, `GDNContract`, `qwen4_qsa_block_select_contract`; no changes
  to QW4-43 or existing contracts/attention.
- `rl_engine/validation/common/tensor_comparison.py`: shared raw-bit/metrics/json/thread
  helpers.
- `rl_engine/validation/distributed/ulysses_sp.py`: harness references and runners, plus
  `load_qwen4_ws2_suite(path)` (validates manifest schema/fields and returns the dict)
  and `run_qwen4_ws2_suite(manifest)` (dispatches each case to
  `run_qwen4_qsa_sp_equivalence`/`run_qwen4_gdn_sp_equivalence` with its kwargs and
  returns `{case_name: report}`). Update the one-line
  `rl_engine/validation/distributed/__init__.py` docstring to mention library runners
  here alongside CLI runners in `tools/validation/distributed`.
- `configs/suites/ws2/qw4-33-ulysses-sp.json`: minimal WS2 suite manifest consumed by
  `load_qwen4_ws2_suite`/`run_qwen4_ws2_suite` and a pytest test:
  `{schema_version: "ws2_suite/v1", suite_id: "qw4-33-ulysses-sp", claim_scope: [...],
  hardware_gates: {cpu: "required", cuda_nccl: "hardware_gated"}, pytest_targets: [...],
  cases: [{name, runner, kwargs}, ...]}` with bounded default cases (`qsa_sp1`,
  `qsa_sp2`, `gdn_sp1`, `gdn_sp2`). Loader maps dtype strings
  (`"float32"|"float16"|"bfloat16"`) to `torch.dtype`, list-valued
  `document_lengths`/`sequence_lengths`/`shard_lengths`/`channel_order` to
  tuples, validates runner in
  the two allowed names and kwargs types, and rejects unknown fields/kwargs/invalid
  types with `UlyssesSPError` (including any `extra` kwarg; the consumer passes kwargs
  through without popping fields); required kwargs per runner (`sp_size` mandatory) and
  duplicate case names are rejected. Record schema/type rules are defined in §4.
  Consumer asserts schema + controls/self-checks pass;
  `status=="passed"` is asserted only when the recorded environment fingerprint (torch
  version, platform, `cpu_capability`, byteorder) matches an entry in an explicit
  machine-readable allowlist `MEASURED_CPU_FINGERPRINTS` (module constant schema:
  `[{torch_version, platform, cpu_capability, byteorder}]`) mirrored in the evidence
  report; the allowlist is stored in the harness test module/constant and validated by
  a test. On an unvalidated dispatch the consumer asserts schema,
  `self_checks` passed, and every `control.*` check passed or expected-`empty` (an
  expected zero-token count yields status `empty`; ownership, no-exchange,
  `control.exchange_roundtrip.output` restore). For
  QSA it accepts failed checks only within `{output.head_sharded, lse.head_sharded,
  output.sequence_shard}` when at least one of `output.head_sharded`/`lse.head_sharded`
  failed, all controls (`control.exchange_roundtrip.output`,
  `control.expected_token_bounds`, ownership/no-exchange) pass, `diagnostic.status==
  "unexpected_drift"`, and the dispatch note is present; any `control_failure`,
  `oracle_failure`, `output_mismatch`, sequence-shard-only failure, or other failed
  check fails the consumer. Output-only drift (head output
  and sequence_shard fail, LSE passes), LSE-only drift, and exchange-restore bugs
  (`control.exchange_roundtrip.output` failure -> `control_failure`) have dedicated
  tests. For GDN the batched diagnostic is strictly non-gating: the consumer asserts
  schema, `self_checks`, and all canonical/control/ownership/per-head/state/
  exchange-roundtrip checks pass (or expected-`empty`), and accepts any batched
  diagnostic status; any failed check fails the consumer. On allowlisted environments
  report `status=="passed"` is asserted; on unvalidated hosts GDN report status also
  follows checks/self-checks only.
  Forced-AVX2 runs are launched as a separate process with environment
  `ATEN_CPU_CAPABILITY=avx2` exported before Python/torch import (command
  `ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
  python3 -m pytest tests/validation/distributed/test_qwen4_ulysses_sp.py -q -rs`,
  run directly by the validation harness rather than re-exec from inside pytest);
  `environment.env_aten_cpu_capability` records `"avx2"` and `cpu_capability` records
  measured capability.
- `reports/experiments/qw4-33-ulysses-sp.md`: local evidence record (commands,
  environment, CPU/Gloo results, skipped GPU/ROCm items and unverified scope), filled
  from the final local validation run. Include the bounded 2-rank CPU Gloo
  wrapper-vs-simulation cross-check (from the transport/harness tests) in evidence so a
  passing in-process report is linked to a real collective; report `notes` include
  `"gloo_wrapper_crosscheck_reference"`.

Ownership note: `AttentionContract.ShardingSpec` cannot represent Ulysses head sharding
(local Q/KV counts derive from TP; `local_sequence_length` must be positive so zero
shards are unrepresentable; projection SP collectives are AG/RS not all-to-all). Do not
derive one from the other; `AttentionContract` is unchanged. Its existing
`sp_rank`/`sp_world_size` fields are provenance metadata only and do not derive local
heads/sequences. A negative test in
`tests/contracts/operators/` pins rejection of Ulysses local `(8,1)` heads under TP=1 and
zero local sequences. QW4-02/39 provenance may embed
`UlyssesSPTopology.cross_rank_dict()` plus `sp_rank`.

Tests (CPU local; GPU-gated):

- `tests/distributed/collectives/test_ulysses_sp.py` (`ws2`): topology invariants
  and methods (bool rejection, `equal` remainder/rank0, zero/uneven shards, P=1
  strided/lone ignored group-or-transport/group+transport conflict error, no dist
  access), simulation oracle and
  hand-computed P=4 permutation oracle (distinct values per token/head/dim), send/receive
  pack helpers, inverse round-trip and pack-helper comparison against the independent
  simulation oracle (raw comparison helpers are tested in `test_tensor_comparison.py`).
- `tests/distributed/transports/test_ulysses_sp_transport.py` (`ws2`): fake-distributed
  observe/preflight validation (backend composite/API/device/group, malformed/non-Tensor/
  `None` roles short-circuit, shape/dtype/device mismatch, one-rank-bad shape synchronized
  failure, collective failure wrapping, both concrete and protocol-only custom
  transports, `group`+`transport` conflict, malformed preflight returns, cross-rank role
  set/order/backend/device_type mismatches, split length/sum/pairwise incompatibility,
  `sp_rank`/`group_rank` permutation mismatch, backward preflight failure mapping,
  `set_materialize_grads(False)` unused-output `None` delivery, observe() exception
  capture, full fake `dist_module` API surface (exact calls, no `WORLD` attribute
  needed), default transport against real PyTorch without fake `WORLD`, local transport
  dtype acceptance/rejection (`int32` allowed; bool/complex rejected), asymmetric
  malformed custom `preflight` return local `UlyssesSPUnavailable` (bounded timeout),
  custom `all_to_all_single` malformed shape/dtype/device return, custom observation
  backend/device consistency recomputation, backward fresh observe/device ordering,
  original_shape backward metadata, rccl/HIP backend recorded unsupported, valid
  differing `layout_meta`/`channel_order` across ranks synchronized forward/backward
  preflight failure, differing valid topology
  `shard_lengths` across ranks synchronized preflight failure, inferred
  `global_heads`/`head_dim` differing across ranks (`expected_*=None`) synchronized
  preflight failure, custom-transport gathered peer split arrays validated against
  topology expectation, constructor failure paths
  (uninitialized dist, missing `all_gather_object`), double-backward `UlyssesSPError`
  rejection, all-detached-input/all-detached-output negative case); real CPU Gloo 2-rank
  and 4-rank tests (guarded like existing distributed tests with `WORLD_SIZE == 1` and
  Gloo availability. 2-rank tests: generic exchange equal/uneven/zero shards, QSA
  SP2 wrapper forward/backward using `Qwen4QSASPLayout(..., dense_proxy=True)` (dense
  proxy ceiling SP2), GDN SP2 wrapper forward/backward,
  oracle equality, autograd raw-bit transpose gradient check with independent index
  math, default transport saved/reused in backward, `S=[0,T]` forward+backward with
  anchor including detached error and nonempty zero-loss seeding. 4-rank tests: generic
  exchange equal/uneven/zero shards, GDN SP4 wrapper forward/backward, multi-role
  backward with `None`/mixed `requires_grad`/2-D a,b, non-default subgroup backward,
  and QSA SP4 wrapper unsupported-geometry negative; bounded 2-rank CPU Gloo
  end-to-end SP1-reference closed loop (SP1 full reference -> token shard -> real Gloo
  exchange -> local per-head GDN / dense QSA reference -> real inverse exchange ->
  SP1 output/state/LSE raw-bit compare); all-role raw-bit gradient checks for QSA/GDN
  wrappers and both exchange directions in FP32/BF16/FP16 from distinct asymmetric
  patterns; mixed `requires_grad`/unused-output `None` handling; 4-rank subgroup with
  group-local ranks; single-rank invalid CSR `a` and sparse-COO output-grad
  synchronized preflight rejection with bounded multi-process timeout; and
  gathered-record contradiction cases (`api_available`, `group_world_size`,
  `observed_shape`, `shard_lengths` containing `None`, role/general errors with
  `validation_ok=true`)).
- `tests/models/qwen4/test_ulysses_sp_layout.py` (`unit`): GDN/QSA geometry/channel
  ranges/local_channel_ranges/qk alias, `slice_v_axis`/`slice_conv_state`/
  `slice_conv_parameters`/`slice_norm_weight` ownership slicing (dim-first and SD,
  `bias=None`, flat `[4096]` norm), `slice_state`/`slice_initial_state` routing through
  `slice_gdn_state_v_heads` and validating `(value_dim,key_dim)` axes for K!=V (K==V
  layout agreement documented as caller/ABI precondition), `local_contract`
  default/error translation, unsupported geometry construction succeeds for GDN SP=3/QSA
  P=4 while property access/simulate/slice/single-output wrappers raise (fake
  distributed transport used for P>1 observation error folding), `gdn_head_slicing` and
  `slice_gdn_state_v_heads`/`slice_gdn_conv_channels` with K!=V dims and non-2 head
  ratio, non-default `channel_order`, indexer guard (guard(1) no-op, guard(2)/guard(4)
  error, bad input, default layout P>1 raises, `dense_proxy=True` QSA wrapper SP2
  succeeds), synchronized fake-distributed
  wrapper observation error folding for unsupported geometry at P>1 (QSA default P2/P4
  guard failure, dense_proxy P4, QSA P8/P16, GDN SP=3/32; output-only
  `to_sequence_sharded`/`simulate_*`/`slice_*` P32/P8/P16 loophole tests),
  construction tests for P8/P16,
  `reorder_local_conv_channels` synthetic explicit channel-index test, invalid
  `channel_order` construction rejection (including `str`/`bytes` in
  `gdn_head_slicing`/layout), mixed allowed weight/bias/state dtypes accepted and
  preserved, unsupported dtypes (including FP16 conv state) and mismatched devices
  rejected, `slice_norm_weight` policy-string returns,
  `slice_state` validation holes (ndim/dim1/K-V axes/dtype), QSA boundary packed
  NVFP4/FP8 dtype rejection and paged/indexer shape rejection, mixed wrapper
  dtype/device rejection, `T=1` wrapper forward/backward shape preservation,
  simulation bad-length/type/shape/non-CPU errors, nonzero-rank layout simulation
  equivalence, simulation/real wrapper unified input-contract negative matrix
  (wrong fixed head dims/head counts, int64/mixed dtype, sparse layout, non-CPU,
  bad token/2-D `a`/`b`/cross-rank dtype), and bounded SP8/SP16 layout
  geometry/channel-range/slicing/simulation-mapping tests (GDN divisors of 16).
- ShardingSpec negative limits are added as cases in existing
  `tests/contracts/operators/test_attention_contract.py` (no new contract test file);
  cases construct Qwen4 `(16,2)` geometry explicitly (the file's `_sharding()` helper
  hardcodes Q=32/KV=8) and pin rejection of Ulysses local `(8,1)` heads under TP=1 and
  zero local sequences.
- `tests/validation/common/test_tensor_comparison.py` (`unit`): raw bit compare,
  shape/dtype mismatch stats (same-numel reshape, dtype reinterpretation), ULP/relative
  metrics (opposite signs, signed zeros, matched/mismatched NaN/inf payloads,
  finite_pairs=0, max_ulp finite-only scope), `within_tolerance`/`within_dtype_budget`
  (elementwise rtol, non-finite gating, zero finite pairs, invalid tolerances
  including bool rejection, shape/dtype mismatch false with budget), json_safe
  non-finite sanitization, thread
  context save/restore.
- `tests/validation/distributed/test_qwen4_ulysses_sp.py` (`ws2`): GDN harness SP=1
  baseline and SP=2/4 (equal/uneven/zero, steps=2, activation FP32/BF16/FP16, state
  FP32/BF16, norm policy variants (replicated/per-head; flat layout-helper-only),
  non-default channel order, independent oracle self-check including actual-geometry
  GDN case; controls/diagnostic budget rules on current capability — assert only
  control/budget rules, never fixed capability-specific diagnostic status; negative
  controls including failed control with matching SP1 bits); QSA harness SP=1/2
  equal/uneven/zero across activation dtypes + no-exchange controls including failed
  control with matching SP1 bits; QSA fail-closed `unexpected_drift` path induced by
  monkeypatching a head-slice mismatch while controls pass (assert diagnostic/notes/
  failed status), never assuming `status=="passed"` on dispatches where invariance is
  not established; unsupported SP errors; report/check schema negative controls
  (same-numel reshape, dtype reinterpretation, empty status, oracle_check_object cases);
  nonfinite/signed-zero/NaN payload raw-bit and metric tests; QSA diagnostic
  `oracle_failure`/`output_mismatch` schema paths; actual GDN oracle raw-bit BF16 state
  + `rounding_discriminator`, `softplus_threshold_fp32` branch, uneven `(2,4)` packed
  fixture, QSA diagnostic total-precedence tests, GDN `diagnostic["oracle"]` schema
  test, QSA helper cross-tensor dtype/device/shape checks, BF16/FP16 ULP semantics;
  nondegenerate `actual_geometry_two_token_fp32` oracle case; QSA independent oracle
  self-check including actual-geometry cases;
  direct invalid-argument tests for reference helpers (using `meta` tensors for non-CPU
  rejection on CPU-only hosts; `causal` bool,
  `output_dtype` set, QSA document validation, empty docs/T=0, 2049/total>2048
  rejection), transport invalid `device` syntax, and invalid `layout_meta`
  (non-string key/object) one-rank-bad synchronized preflight failure/P=1
  `UlyssesSPError`; self-check pass-gated entries;
  report `exchange_execution`/simulation note and fixture determinism/hash including
  metadata fields and pinned default fixture SHA-256 constants on allowlisted
  fingerprints; independent GDN ownership geometry/fault-injection tests (Q/K channel
  swap, wrong rank, channel offset, ignored non-default channel order all fail
  ownership controls); global default-dtype isolation test (fixture hashes/oracle
  results unchanged under `torch.float64` default); suite manifest loader rejects malformed manifests/unknown kwargs and
  converts dtype strings/lists, the consumer runs bounded manifest cases and asserts
  schema + control/self-check pass plus `status=="passed"` only on measured
  environment-fingerprint allowlist entries (with forced-AVX2 subprocess env mechanism
  specified above); unvalidated-dispatch tests cover output-only drift, LSE-only drift
  (accepted via unexpected_drift with controls/self-checks passing), and restore-bug
  negative (control.exchange_roundtrip.output failure -> control_failure -> consumer
  fails); sequence-shard-only failure with head-slice/roundtrip controls passing is
  classified output_mismatch and rejected; GDN out-of-budget batched diagnostic leaves
  report status passed while setting diagnostic unexpected_drift; manifest pytest
  targets exist; GDN runner caps (`T>1024`/`len>32`/`steps>16`) rejected; batch oracle cases
  and QSA Hkv=1 case; helper dtype preservation; persistent control failure taints
  step2; non-control check failure with diagnostic bitwise_equal; full report
  `json.dumps`/round-trip; non-floating metric/budget fields. Parametrization is bounded (shorter sequences for non-audit cases)
  so the single-threaded CPU suite stays practical.
- `tests/distributed/transports/test_ulysses_sp_nccl.py` (`ws2`, hardware-gated 2-rank
  test plus always-collected CPU fixture-validity test): the hardware test skips unless
  `int(os.environ.get("WORLD_SIZE", "1")) == 1`, `torch.version.hip is None`, CUDA/NCCL
  available and `device_count() >= 2`. It launches its child through
  `run_supervised_probe` in a new session/process group with a bounded timeout and
  explicit success marker (child runs `mp.spawn` and writes the marker only after all
  ranks finish), so a collective/preflight hang cannot hang the GPU job.
  **GPU test scope:** device exchange/wrapper/autograd only — rank-local CUDA tensors
  are exchanged via generic helpers and `Qwen4*SPLayout`, moved to CPU without
  arithmetic, and compared raw-bit to independent CPU simulation; both exchange
  directions are covered over equal `(2,2)` and uneven `(1,3)` shards in
  FP32/BF16/FP16 with distinct per-rank/head/token input and output-gradient patterns,
  all-role QSA/GDN wrapper forward + inverse forward/backward gradient checks (QSA
  SP2 dense proxy; GDN SP2; 2-D a/b), and a non-default subgroup. A diagnostic-only
  (non-gating) CUDA QSA strict-reference head-slice check (`T=2`, docs `(2,)`,
  FP32 actual geometry, distinguishable per-rank/head/token inputs) compares each
  rank's owned q/v head slice against the full-geometry reference using
  `DeterministicCPAttentionReferenceOp(strict_bitwise=True)`, gathers every rank's
  record, and writes sidecar `qsa_cuda_reference_head_slice` with
  `status` aggregate over per-rank `ranks` entries (`output_bitwise_equal`/
  `lse_bitwise_equal`) under `scope="exchange_module_diagnostic_only"`; successful
  diagnostic completion records actual boolean values with `error: null`, while
  `error` stores the exception text only for a raised diagnostic failure; a mismatch
  does not gate exchange/autograd tests (CUDA GEMM head-shape algorithm changes can
  affect arithmetic independently of exchange). Pass-gating reference-op arithmetic
  invariance remains a separate WS1-owned hardware-gated test or maintainer waiver;
  GDN arithmetic stays CPU because `gated_delta_rule_sequence` is CPU-only. The CPU
  fixture-validity test checks the shared simulation patterns/shapes and runs locally.
  Zero-count NCCL behavior is verified only by the separate opt-in hardware-gated
  `test_ulysses_sp_nccl_zero_shard.py` parent-supervisor test, which spawns world-2
  and world-4 children (`num_heads=4` covering both worlds, shards
  `(0,...,0,4)`, forward + zero-loss anchor backward + nonzero per-rank-distinct
  gradient routing with explicit child success markers) in their own process groups
  under bounded subprocess timeouts, terminates the entire process group (SIGTERM
  grace then SIGKILL group even if the direct child exited, bounded pipe drain) and
  writes `artifacts/qw4-33-nccl-zero-shard.json` `zero_shard_probe: {world2:
  {forward, backward, status}, world4: {forward, backward, status}}`
  (`passed|failed|timeout`; diagnostic-only for equal/uneven acceptance, release gate
  for CUDA zero-token support; fail closed with no fallback if unsupported). A
  CPU fixture-validity test in the probe module checks the world-2/world-4 fixture
  geometry without GPU. Fake-child supervisor tests live in always-collected CPU module
  `test_ulysses_sp_zero_shard_supervisor.py` (passed/failed/timeout/descendant
  process-group termination with bounded wait/missing-marker). CPU test coverage also
  records that Gloo `all_to_all_single` works for equal/uneven/zero splits in
  FP32/BF16/FP16/int32 on PyTorch 2.15.0+cpu. Command:
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 -m pytest
  tests/distributed/transports/test_ulysses_sp_nccl.py -q -rs` (hardware test skipped locally).
- `tests/distributed/transports/test_ulysses_sp_nccl_sp4.py` (`ws2`, hardware-gated
  4-rank test plus always-collected CPU fixture-validity test): same hardware gates
  with `torch.cuda.device_count() >= 4`; launches its child through the bounded
  `run_supervised_probe` supervisor with explicit success marker. Covers generic
  4-rank exchange in both directions over uneven `(1,2,1,1)` shards in
  FP32/BF16/FP16 with distinct asymmetric gradient patterns, GDN SP4 wrapper
  forward/backward (all six roles' gradients raw-bit compared) and inverse
  forward/backward, non-default 2-rank subgroups (`[0,1]` and `[2,3]`) with
  group-local rank convention, and QSA SP4 wrapper unsupported-geometry negative
  synchronized over NCCL preflight; device-exchange/wrapper/autograd-only scope (no GPU
  arithmetic claim). The CPU fixture-validity test checks world-4 simulation
  shapes/patterns locally. Command:
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 -m pytest
  tests/distributed/transports/test_ulysses_sp_nccl_sp4.py -q -rs` (hardware test skipped locally).

**Authoritative local test-status matrix (after the independent implementation review):**

Earlier bullets in this section describe design targets; the table below distinguishes
what is implemented and locally verified from hardware-gated or deferred items.

| Area | Status |
| --- | --- |
| CPU/Gloo exchange both directions, equal/uneven/zero shards, FP32/BF16/FP16, all-role gradients | **verified** (real 2-rank/4-rank Gloo tests) |
| Real Gloo SP1-reference closed loop (GDN per-head, QSA dense reference, inverse exchange) | **verified** (2-rank Gloo) |
| Qwen4 wrapper forward + inverse backward | **verified** (2-rank Gloo QSA SP2 and GDN SP2, both directions; 4-rank Gloo GDN SP4 covers `to_head_sharded` forward/backward only — SP4 inverse is not covered) |
| Mixed `requires_grad` and unused outputs | **verified** (2-rank Gloo GDN SP2) |
| Non-default subgroup with group-local ranks | **verified** (4-rank CPU Gloo); CUDA **hardware-gated unrun** |
| GDN ownership oracle independent geometry + fault injection (incl. equal-width Q/K order swap, local channel restore, inflated `channel_total`) | **verified** |
| Single-rank invalid CSR `a` / sparse-COO grad / nested-tensor GDN+QSA synchronized preflight | **verified** (2-rank Gloo fork workers, bounded timeout) |
| Gathered record contradiction validation | **verified** |
| Default-dtype fixture isolation + pinned SHA-256 constants | **verified** on allowlisted fingerprints |
| Simulation/real wrapper unified input contract | **verified** |
| BF16/FP16 NCCL exchange/gradients/wrappers, both directions | **implemented, hardware-gated unrun** |
| GDN SP2/SP4 CUDA wrappers (incl. SP4 backward), QSA SP2 CUDA wrapper backward | **implemented, hardware-gated unrun** |
| CUDA QSA strict-reference diagnostic (per-rank distinguishable inputs, all-rank records) | **implemented (diagnostic-only), hardware-gated unrun** |
| CUDA zero-shard probe world 2/4 + CPU fixture-validity test | **implemented, hardware-gated unrun** |
| CUDA parent supervision + bounded process-group cleanup | **implemented**; CPU descendant regression verified; hardware unrun |
| Other design-target negative/harness combinations not listed above | **deferred / not claimed** |


Commands:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python3 ci/run.py layout -q
python3 -m pytest \
  tests/distributed/collectives/test_ulysses_sp.py \
  tests/distributed/transports/test_ulysses_sp_transport.py \
  tests/distributed/transports/test_ulysses_sp_zero_shard_supervisor.py \
  tests/models/qwen4/test_ulysses_sp_layout.py \
  tests/contracts/operators/test_attention_contract.py \
  tests/validation/common/test_tensor_comparison.py \
  tests/validation/distributed/test_qwen4_ulysses_sp.py \
  tests/distributed/transports/test_ulysses_sp_nccl.py \
  tests/distributed/transports/test_ulysses_sp_nccl_sp4.py \
  tests/distributed/transports/test_ulysses_sp_nccl_zero_shard.py -q -rs
mkdocs build --strict -f mkdocs.yaml   # if docs dependencies are available locally
pre-commit run --files docs/architecture/qw4-33-ulysses-sp.md \
  rl_engine/distributed/algorithms/ulysses_sp.py \
  rl_engine/distributed/transports/ulysses.py \
  rl_engine/models/qwen4/ulysses_sp.py \
  rl_engine/validation/common/tensor_comparison.py \
  rl_engine/validation/distributed/ulysses_sp.py \
  rl_engine/validation/distributed/__init__.py \
  configs/suites/ws2/qw4-33-ulysses-sp.json \
  reports/experiments/qw4-33-ulysses-sp.md \
  tests/distributed/collectives/test_ulysses_sp.py \
  tests/distributed/transports/test_ulysses_sp_transport.py \
  tests/distributed/transports/test_ulysses_sp_zero_shard_supervisor.py \
  tests/models/qwen4/test_ulysses_sp_layout.py \
  tests/contracts/operators/test_attention_contract.py \
  tests/validation/common/test_tensor_comparison.py \
  tests/validation/distributed/test_qwen4_ulysses_sp.py \
  tests/distributed/transports/test_ulysses_sp_nccl.py \
  tests/distributed/transports/test_ulysses_sp_nccl_sp4.py \
  tests/distributed/transports/test_ulysses_sp_nccl_zero_shard.py  # if installed
```

Suite manifest and local evidence live in `configs/suites/ws2/qw4-33-ulysses-sp.json`
and `reports/experiments/qw4-33-ulysses-sp.md`; these are local runs, `.github/workflows/`,
`ci/run.py` and existing suite configs are unchanged, and no CLI runner is added. The
`python3` executable is used because `python` is not on `PATH` locally.

## 8. Risks and limitations

Acceptance matrix (explicit claim scope; maintainer sign-off/waiver required on
unrun cells):

| Area | Required evidence | Status here |
| --- | --- | --- |
| Exchange byte equality (CPU/Gloo) | 2-rank and 4-rank Gloo exchange/autograd tests; SP1-equivalence harness | **verified locally** (recorded in evidence report) |
| Exchange byte equality (CUDA equal/uneven) | 2-rank CUDA NCCL device exchange/wrapper/autograd (both directions, FP32/BF16/FP16, GDN/QSA wrapper forward+backward) | **implemented; unrun** (hardware-gated test) |
| BF16/FP16 + subgroup + wrapper-backward CUDA coverage | 2-rank/4-rank NCCL tests with distinct inputs/gradients and non-default subgroups | **implemented; unrun** (hardware-gated tests) |
| CUDA zero-token support (forward+anchor backward, world 2/4) | isolated zero-shard NCCL probe sidecar passed | **unrun** (diagnostic for equal/uneven acceptance; release gate for zero-token claim) |
| CUDA arithmetic SP1 equality | WS1-owned pass-gated CUDA QSA strict-reference invariance test + WS1/QW4-14..24 GPU arithmetic head-count invariance evidence, or explicit maintainer waiver (exchange modules record `qsa_cuda_reference_head_slice` diagnostic only) | **unrun; production operator invariance waived/owned by WS1 rows** |
| ROCm qualification | RCCL transport and arithmetic qualification | **unqualified; rccl fails closed** |
| SP4 CUDA platform claim | 4-rank NCCL exchange test (`test_ulysses_sp_nccl_sp4.py`) | **unrun** (hardware-gated test; requires a recorded pass) |

- **No GPU/ROCm evidence; CUDA acceptance blocked on hardware run.** NCCL/RCCL
  transport, zero-count pairwise NCCL chunks, per-rank CUDA binding, GPU autograd and
  hardware timing are unverified locally; ROCm is not qualified and `rccl` fails closed
  (`backend_supported=false`). ROCm qualification follow-up is mapped to the
  maintainer/QW4-51/QW4-34 owner using the existing `rl_engine/distributed/transports/
  rccl.py`; no ROCm hardware path is enabled or claimed here. QW4-33's acceptance scope is exchange/head-layout byte
  preservation plus the CPU/Gloo SP1-equivalence harness; GPU arithmetic head-count
  invariance is owned by WS1 operator rows (QW4-14..24) and needs separate GPU-side
  tests (a CPU-exchanged CUDA tensor bit check does not prove CUDA arithmetic equality
  with CUDA SP1). Before QW4-33 can be accepted as a CUDA platform claim, the 2-rank
  and 4-rank CUDA NCCL test modules must be run and recorded on target hardware;
  4-rank CPU Gloo tests plus the unrun 4-rank NCCL module define the SP4 exchange
  evidence. This local candidate does not claim CUDA platform acceptance. The harness reports declare `exchange_execution:
  "in_process_simulation"` and a simulation note so they are not misread as distributed
  runs. The 2-rank CUDA NCCL main test covers with both exchange directions over equal
  and uneven shards, FP32/BF16/FP16, nonzero distinguishable gradients, GDN/QSA wrapper
  forward/backward and a non-default subgroup, and is launched through the bounded
  parent supervisor (`run_supervised_probe`, explicit marker required) like the 4-rank
  module. The zero-shard probe is a separate opt-in hardware-gated test module
  `tests/distributed/transports/test_ulysses_sp_nccl_zero_shard.py`, opt-in via
  `QW4_33_RUN_NCCL_ZERO_SHARD_PROBE=1` (hardware-test-level skip otherwise) plus the
  hardware gates; its always-collected CPU fixture test checks the shared world-2/4
  geometry (`num_heads=4`). Its pytest body is a parent supervisor: for each world size
  in `{2, 4}` it launches a child NCCL zero-shard probe via `run_supervised_probe`
  (`subprocess.Popen([...], start_new_session=True)`), waits via
  `communicate(timeout=...)`; on timeout it sends SIGTERM to the process group, waits
  a bounded grace period while polling entire-group liveness, then sends SIGKILL to the
  whole group even if the direct child already exited (descendants may hold pipes),
  and drains pipes with a bounded timeout, so blocked `mp.spawn` workers/GPU contexts do
  not leak or hang. The child runs forward zero-shard exchange, zero-loss anchor
  backward, and a second nonzero per-rank-distinct-gradient forward/backward for
  zero-shard and nonzero-shard ranks, and writes explicit per-rank success markers
  (`rank{rank}.json`) only after all complete; the parent marks `passed` only when exit
  code is 0 **and** the marker is present, else `failed`, and timeout -> `timeout`. It writes JSON sidecar
  `artifacts/qw4-33-nccl-zero-shard.json` (directory overridable by
  `QW4_33_EVIDENCE_DIR`) from the parent even on timeout as
  `zero_shard_probe: {world2: {forward: status, backward: status, status}, world4:
  {forward: status, backward: status, status}}` where aggregate `status` is `passed`
  only if forward/backward both passed; an external hard `timeout` is only a backstop.
  Device gating: always run world2; run world4 only when `device_count() >= 4`
  (otherwise record
  `world4.status="skipped_insufficient_gpus"`); pytest asserts `world2.status ==
  "passed"` and, when `device_count() >= 4`, `world4.status == "passed"` (failed/timeout
  fail the gate while still writing the sidecar). A 4-rank CUDA zero-token claim
  requires `world4.status == "passed"`; a 2-rank claim requires
  `world2.status == "passed"`. Fake-child supervisor tests
  (passed/failed/timeout, descendant cleanup, exit-0-with-missing-marker -> failed) live
  in an always-collected non-hardware-gated module
  `tests/distributed/transports/test_ulysses_sp_zero_shard_supervisor.py` included in
  the pytest command; only the real NCCL child path is opt-in/hardware-gated. The probe
  is diagnostic-only for equal/uneven exchange acceptance but the release gate for any
  CUDA zero-token support claim (forward and backward, world2 and world4); if
  unsupported, record it and fail closed (no alternate fallback). Sidecar consumer:
  evidence report/CI artifact reads `zero_shard_probe.world2.status`/
  `zero_shard_probe.world4.status` before any CUDA zero-token claim. Minimal suite input `configs/suites/ws2/qw4-33-ulysses-sp.json` and local
  evidence `reports/experiments/qw4-33-ulysses-sp.md` are included; CI/workflows stay
  unchanged and no CLI wrapper is added (library/pytest entry points are the intended
  interface unless maintainers request a thin runner). Record the hardware-gated NCCL
  run before acceptance.
- **QSA model SP is SP1-only; wrapper ceiling SP2.** Indexer/selection SP policy and
  QSA sparse attention (QW4-24) are needed before model-level SP>1; SP4+ needs KV
  replication. Dense causal stand-in does not certify sparse ordering or QW4-23 column
  order. Hybrid model SP is SP1; GDN SP2/4 harness and SP8/16 simulation/layout are
  proxies/extensibility only.
- **GDN harness is a recurrence-exchange proxy.** Conv/SiLU (QW4-14), gated RMSNorm,
  gates and Q/K L2 norm (QW4-15) arithmetic is not numerically certified; only CPU
  reference gates/L2 norm run inside the per-head reference. Device kernels need
  separate head-count-invariance qualification. Gated RMSNorm is assumed head-local.
  Mathematical argument for unexercised per-channel/head-local ops: causal conv is
  per-channel over full locally owned channels, SiLU/causal-conv are pointwise/channel-
  local, and gated RMSNorm is head-local per assumption, so the token/head partition
  preserves SP1 semantics under those assumptions; they remain unverified until
  QW4-14/QW4-15 land.
- **CPU head-width drift.** Batched GDN reference differs last-bit with head count/dispatch
  (local probes observed AVX512 SP2/SP4 and forced-AVX2 SP4); diagnostic budget/dtype
  rule bounds it and controls isolate exchange. QSA strict dense reference is bitwise
  head-slice invariant for tested PyTorch/CPU dispatches; other dispatches fail closed
  with diagnostics and dispatch notes rather than a hidden tolerance, and cross-dispatch
  hashes are not claimed equal. `reports/experiments/qw4-33-ulysses-sp.md` records only
  the CPU capability actually measured in the final run; AVX2/other dispatches are
  marked unverified unless re-run.
- **Metadata and conv ordering are caller-owned.** Global replicated metadata, QKVZ/a/b
  checkpoint ordering, conv channel order and SD->dim-first conv state conversion are
  integration responsibilities (QW4-14/15/22/23/24); adapters must map into the layout's
  head-contiguous order; only group-level channel orders are representable. GDN conv is
  assumed to operate on q/k/v only (8192 channels) with z not convolved (QW4-14 contract
  confirmation); QSA head sharding assumes contiguous `repeat_interleave` GQA groups
  (rank 0 Q heads 0-7 -> KV head 0; rank 1 Q heads 8-15 -> KV head 1; QW4-24
  coordination).
- **Cross-SP state resharding** (train SP2 vs rollout/restore SP1) is outside QW4-33
  (QW4-19/QW4-34). Packed-varlen shard construction/padding is QW4-50/32; `T=0` is
  rejected and short-circuited on all ranks.
- **Zero-token shards and distributed autograd.** Gloo supports zero-length splits;
  NCCL/RCCL zero-count pairs are unverified and probed separately in the hardware test
  (fail closed if unsupported; no fallback). Backward requires all ranks to enter and
  empty losses to use `ulysses_backward_anchor`; skipped backward/inconsistent graph
  state deadlocks like any distributed backward. Unjoinable process-group failures raise
  locally.
- **Transport/performance.** `torch.distributed.all_to_all_single` is experimental;
  composite backends fail closed; preflight adds one host collective per logical call and
  backward; no overlap/CUDA-graph/bandwidth claim.
- **CI/VeOmni conformance.** Tests are not registered in CI/workflows; minimal local
  suite input/evidence are included, and CLI wrapper/CI registration and VeOmni/verl
  Ulysses head ownership (KV split vs replication) remain follow-up for
  maintainers/QW4-50/51/34. Three JSON-normalizing helpers coexist
  (`validation/common`, `cross_config._execution`, `rl_engine/validation/reports/drift_report`) with
  differing non-finite float behavior; consolidation is left as reuse debt.

[rfc923]: https://github.com/RL-Align/RL-Kernel/issues/923

## 9. Known gaps and limitations of this local candidate

- Design review was run for 27 zero-context rounds; blocking/major findings in rounds
  1-27 were addressed in the document. Round 28 was not run per convergence direction.
  Remaining known gaps are tracked here rather than silently waived:
  - No CUDA/ROCm hardware has been run in this environment. 2-rank/4-rank NCCL modules,
    the supervised zero-shard probe, and the diagnostic-only CUDA QSA
    strict-reference check are hardware-gated and unrun locally. ROCm/`rccl` fails
    closed with no qualification claim.
  - CUDA/GPU arithmetic SP1 equality (GDN/QSA production kernels and reference-op
    head-count invariance) is not established by the CPU/Gloo harness; it is owned by
    WS1/QW4-14..24 or an explicit maintainer waiver.
  - The GDN harness is a pre-conv recurrence proxy; conv/SiLU/gated-RMSNorm/QK-norm/
    mRoPE/FP4/output-gate/sparse-indexer paths are unexercised dependencies. QSA model
    execution remains SP1-only; the SP2 attention-block path requires explicit
    `dense_proxy=True`.
  - The suite manifest `ws2_suite/v1` loader/runner is a new local format with no
    existing repo consumer; library/pytest entry points are the interface (no CLI
    wrapper, no CI registration). Maintainers should confirm the format/scope or waive.
  - QSA/GDN fallback scenarios not covered by CPU tests: actual NCCL zero-count
    behavior (release gate for CUDA zero-token support), CUDA device binding/peer
    device validation, mixed-rank backward deadlock (documented precondition), and
    nested output gradients passed to public `Tensor.backward` (PyTorch autograd
    rejects before custom backward; caller precondition).
  - Design document intentionally retains known minor ambiguities/schema details that
    will be pinned by implementation tests; any divergence discovered during
    implementation is recorded in the PR draft and evidence report.

### Implementation review record and remaining gaps

- Implementation committed at `f01c5298`; first zero-context code review round reviewed
  `ae642c06..HEAD`, fixed in `fc024f6b` (duplicate forward observe/preflight, missing
  forward CUDA device guard and tensor-index validation, malformed
  gathered-record/observation-metadata crashes, runtime failure wrapping, hardware
  zero-shard probe implementation/evidence schema, hardware NCCL diagnostic scope,
  ownership/bounds false-pass controls and unvalidated-consumer test strictness).
- Independent review (`codex-review-33.md`) found P1/P2 issues still present after
  `fc024f6b`; all were addressed in the follow-up branch commits:
  - P1.1 zero-shard probe now uses `num_heads=4` valid for world 2/4, has a CPU
    fixture-validity test, and checks nonzero per-rank-distinct gradient routing in
    addition to the zero-loss anchor.
  - P1.2 GDN ownership expected slices are computed by independent fixed-geometry
    arithmetic (`_independent_gdn_rank_geometry`) with no `GDNHeadSlicing` calls;
    fault-injection tests for Q/K channel swap, wrong rank, channel offset and
    ignored non-default channel order require failed ownership controls.
  - P1.3 GDN `a`/`b` layout is checked before `unsqueeze()`, and all backward
    output-gradient validation (layout/shape/dtype/device) folds into the synchronized
    backward preflight record; single-rank CSR `a` and sparse-COO grad tests over real
    2-rank Gloo with bounded worker timeout verify both ranks reject without hanging.
  - P1.4 CUDA tests expanded (both directions, FP32/BF16/FP16, all-role gradients,
    GDN SP2/SP4 and QSA SP2 wrappers/inverse, non-default subgroups, per-rank
    distinguishable diagnostic inputs with all-rank records) with CPU fixture checks;
    **no GPU was available, so all CUDA/NCCL runs remain unrun and unclaimed**.
  - P2.5 supervisor terminates the whole process group with bounded waits and escalates
    to SIGKILL even if the direct child exited; descendant regression test added; main
    NCCL modules now use `run_supervised_probe`.
  - P2.6 simulation wrappers now enforce the same fixed-shape/dtype/dense-CPU
    contract as real wrappers, with negative matrix tests.
  - P2.7 all fixture/oracle tensors specify CPU + dtype explicitly and run under a
    pinned FP32/autocast-off context; default-dtype regression and pinned SHA-256
    constants added.
  - P2.8 gathered record validation rejects `api_available=false`,
    `group_world_size != sp_size`, mismatched `observed_shape`, `None` shard lengths,
    and `validation_ok=true` contradictions without crashing.
  - Engineering follow-ups: design §5 fixture recipes aligned with implementation and
    §7 status matrix corrected; real-Gloo SP1-reference closed loop, stronger
    all-role gradient/subgroup/mixed-requires_grad tests and pinned fixture hashes
    added.
  - Second independent review (`review2-33.md`) found two remaining P1s; fixed in the
    next local commit: (1) GDN ownership oracle sizes fixtures from independent
    geometry, validates per-role global/local channel ranges/order/totals and
    canonical local channel restoration (`reorder_local_conv_*`) against independent
    geometry, records tested ownership-check helper exceptions as failed checks, and
    adds equal-width Q/K order-swap, broken local-restore and inflated-`channel_total`
    negative tests; (2) nested tensors are rejected via `is_nested` before any
    `.shape`/shape transform in Qwen4 GDN/QSA wrappers, algorithm observation/output
    validation, simulation helpers and transport, folding into synchronized preflight
    with bounded 2-rank Gloo regression scenarios (`gdn_nested_q`,
    `gdn_nested_q_rank1`, `qsa_nested_q`, `gdn_nested_out`, `qsa_nested_out`);
    nested output gradients passed to public `Tensor.backward` are rejected by
    PyTorch autograd before entering the custom backward and remain a documented
    caller precondition; CSR fixture `crow_indices` corrected to legal `[0,2,4]` with
    invariants enabled; status matrix wording narrowed to actual SP4 inverse coverage.
    Zero-context review round 1 findings (thread/fork-safe nested test fixtures,
    failed-check schema alignment, nested-role validation noise reduction, helper
    nested-rejection tests, and narrower exception-containment wording) were fixed in
    `c3ff24e0`; round 2 over the full diff returned **PASS** with no blocking
    findings (non-blocking nits recorded in PR draft/evidence).
- Remaining gaps/limitations (not claimed fixed):
  - **CUDA/NCCL hardware execution is still unrun** (2-rank/4-rank modules, zero-shard
    world 2/4 probe, CUDA QSA strict-reference diagnostic, CUDA device binding/peer
    device validation). The test code is implemented and CPU fixture-validated only.
  - GPU arithmetic SP1 equality (production GDN/QSA kernels; reference-op head-count
    invariance) is owned by WS1/QW4-14..24 or a maintainer waiver.
  - GDN harness is a pre-conv recurrence proxy; QSA is a dense causal stand-in with
    `dense_proxy=True` ceiling SP2; sparse/indexer/conv/gate/mRoPE/FP4/output-gate
    device paths remain unexercised.
  - The suite manifest `ws2_suite/v1` loader/runner is a new local format with no
    existing repo consumer; some malformed field/kwarg edge cases in the loader may
    still raise non-`UlyssesSPError`; no CLI wrapper or CI registration exists.
  - Mixed-rank all-detached backward graph deadlock remains a documented caller
    precondition; cross-SP state resharding is out of scope.
  - Earlier design-target test bullets not realized in repo tests remain deferred and
    are explicitly not claimed (see §7 status matrix).

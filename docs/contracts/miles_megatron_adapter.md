# Kimi-K3.1 Miles Megatron trainer adapter (RFC #924 item 39)

Binds RL-Kernel strict training-side kernels and an independently recomputed selected-token
logprob into the Miles Megatron trainer for Kimi-K3.1. Miles keeps the optimizer, dataflow,
reward, LoRA, weight sync and scheduling. No Miles file is edited: a `sitecustomize` on
`PYTHONPATH` rebinds a fixed set of Miles functions at import time. The native and strict arms
run the same recipe with the same arguments. Only `RL_KERNEL_KIMI_K31_*` differs.

Primary Miles revision: Miles #4667 `e48b55133a` (stacked on #4666 `164fafb77c`), as pinned by
item 02 (#981). In that revision, Kimi-K3.1 trains through Megatron:
`--spec miles_plugins.models.kimi_k31 get_kimi_k31_spec`, `KimiK3TransformerLayer` with
`KimiK31DSAAttention` on every MLA layer, `KimiDeltaAttention` on the KDA layers, latent MoE
through Megatron `TEGroupedMLP` (frozen MXFP4 experts in the W4A16 LoRA recipes), and the logprob
from `miles.backends.training_utils.loss.hub`.

## Seams

| Operator group | Miles function rebound (module) | RL-Kernel operator (`ARITH=v3`, the default) | Source |
| --- | --- | --- | --- |
| `situ_glu` | `situ_and_mul` (`kimi_k3.ops`, `kimi_k3.model`, `mbridge.kimi_k3`); `configure_kimi_k3` copies it into `config.gated_activation_func` | `rl_engine.ops.activation.situ_glu`, `situ-glu-cuda-v1` | #931 (item 23) |
| `attn_res` | `attn_res_aggregate` (`kimi_k3.ops`, `kimi_k3.layers`); the `output_norm` is still applied after the mix | `attn_res_mix`, `attn-res-cuda-v1` | #935 (item 24) |
| `kda` | `kda_recurrence` (`miles_plugins.models.linear_attn`) | `kda_recurrent`, `kda-recurrent-cuda-v1` (same gate `lower_bound * sigmoid(exp(A_log)(g + dt_bias))`, L2 norm and sigmoid beta, fused) | #930 (items 11-13) |
| `dsa_topk` | `get_dsa_topk_fn` (`kimi_k31.model`); the recipe's `--miles-dsa-topk-backend` is overridden | `dsa_topk_select` on the batch-invariant `stable_topk` (ties: larger index), mapped back to Miles' global column indices, `-1` padded | #932 (item 16) |
| `rmsnorm` | `KimiRMSNorm.forward` (q/kv latent norms), Transformer Engine `RMSNorm.forward` (`TENorm`: input / pre-MLP / final norms) | `_C.rmsnorm_forward` / `rmsnorm_backward_dx`, dW = fixed left fold `reduce_rows_fp32` | main |
| `logp` | `compute_log_probs` (`loss.hub.math_utils`, policy / SFT losses) and score centering's `selected_log_probs_and_entropy`; every other logprob path raises (see below) | WS2 `CudaVocabParallelLogprobOp`: fixed 64 vocab tiles, FP32 `(max, sumexp)` merge in global shard order, owner-rank target gather, deterministic backward | main (reuse for item 26) |
| `kda_conv` | `causal_short_conv` (`miles_plugins.models.linear_attn`; `ShardedShortConv.forward` calls it for the KDA q / k / v convs) | `rl_engine.ops.linear_attn.k31_short_conv.kda_short_conv`, `k31-kda-short-conv-v1`: depthwise causal conv (K=4, no bias) + SiLU, FP32 accumulation in tap order, IEEE-division SiLU, one BF16 rounding; dX row-local, dW summed per 256-token tile then an adjacent-pair tree, no atomics. Packed `cu_seqlens` or one sequence per batch row. Miles' fla `backend` argument is ignored | #983 commit `1447cd073` (item 27), cherry-picked |
| `kda_norm` | `rms_norm_gated` (`miles_plugins.models.linear_attn`; `LinearAttention.forward` calls it for the KDA output norm) | `rmsnorm_gated_cuda(..., activation="sigmoid", dweight_tile_rows=256)`, `rmsnorm-gated-sigmoid-cuda-v2`: `x * rstd * w * sigmoid(g)` in FP32, one cast to the input dtype; dX row-local, dgate elementwise; dW from the same FP32 row contributions, reduced by the fixed-shape tile tree `reduce_rows_fp32_tile_tree` (ascending `__fadd_rn` fold inside each 256-row tile anchored at row 0, then a pairwise tree over the tile partials: stride 1, 2, 4, ..., odd tail carried). The tree depends only on the row count. Under `ARITH=v2`: `rmsnorm-gated-sigmoid-cuda-v1`, dW the ascending-row left fold of #468 | #468 (Qwen3-Next gated RMSNorm, `test-qwennext`), ported; tile tree added here |

`kda_conv` and `kda_norm` are generic seams (Miles' GDN layers call the same two functions), so
they act only once a Kimi-K3/K3.1 model module is loaded. CP on the conv, a non-SiLU conv, a
packed `cu_seqlens` with batch > 1, and a gated norm with bias, residual, prenorm or a non-sigmoid
gate raise. `ARITH=v1` is the earliest contract: the same first six groups, with `kda_conv` and
`kda_norm` native (fla) and listed as unbound in the readback. `ARITH=v2` binds both with the
gated norm's dW reduced by #468's ascending-row left fold: one thread per column walks every row,
10.9 ms forward + backward at 4096 tokens x 12 heads on B200 against fla's 0.70 ms. `ARITH=v3`
(the default) keeps every forward and every other gradient bit of v2 and reduces that dW with the
tile tree instead (0.66 ms). v2 and v3 therefore differ only in the norm weight's gradient and
what follows from it after an optimizer step.

### Selected-logprob paths, per loss type

Miles computes the trainer's selected-token logprob in more than one function. Every one is
listed in `binding.LOGP_PATHS`, and in strict mode each one either runs the strict WS2 operator
or raises:

| Miles function (module) | Reached by | Strict arm | Readback entry |
| --- | --- | --- | --- |
| `compute_log_probs` (`math_utils`) | `--loss-type policy_loss` / `sft_loss`, forward-only log-probs with `--log-probs-backend torch` | WS2 selected logp | `compute_log_probs` |
| `selected_log_probs_and_entropy` (`score_centering.selected_log_probs`, re-exported by `score_centering`, imported by `score_centering_loss` and `logit_processors`) | `--loss-type score_centering` (the K3.1 W4A16 recipes): `score_candidates` scores the sampled token plus the rollout's top-128 candidates; forward-only log-probs under the same loss type | WS2 logsumexp over the true vocabulary + exact owner-rank gather of the `[T, 1 + K]` ids (`-1` gives 0) | `selected_log_probs_and_entropy` |
| `_calculate_log_probs_and_entropy_true_on_policy`, `true_on_policy_full_log_probs` | `--true-on-policy-mode` | raises | - |
| `fused_log_probs_and_entropy`, `fused_lm_head_log_probs_and_entropy` (`fused_log_probs`) | `--log-probs-backend fused` / `fused_lm_head` | raises | - |
| `RowLogProb` (`row_log_prob`, `response_layout`) | static-shape padded-row log-probs | raises | - |

A rejected path records `rejected <path>` in `fallbacks`, so its process is never
`fallback_free`. Sampling-support replay (`--rollout-top-p` below 1 or a positive
`--rollout-top-k`) is rejected on both bound paths. `rl_engine.validation.kimi_k31.miles_logp_paths_probe`
checks against the Miles source that every listed function exists, is hooked, and (if rejected)
raises.

The selected logprob is recomputed from the trainer's own logits on every forward through one
of the two bound paths. It is never copied from the rollout. (The recipes' `--use-rollout-logprobs` only replaces the *old* logprob
of the importance ratio, and Miles still computes the current-policy logprob in the trainer.)
#980's `k31_miles_independent_selected_logp` kernel reduces over one vocab shard only, so it
cannot serve the TP trainer seam. Its comparator stays available for trainer-vs-rollout audits.

Generic seams (TE `RMSNorm`, the logprob paths above) act only after a Kimi-K3/K3.1 model module has
been imported in the process. Any other model keeps Miles' native path even with the variables
set (#980's zero-regression rule).

### Not bound (native in both arms, listed in every readback)

- DSA indexer scores (`lighting_indexer`; item 15 #957 not bound) and sparse attention
  (`sparse_attention`; item 17 open, item 18 #971 is backward only).
- KDA short convolutions and the gated output norm under `ARITH=v1` only (fla). `v2` and `v3` bind them.
- MLA / KDA projections, dense MLP, LoRA and LM-head GEMMs (TE / Megatron linear; items 09, 25).
- MoE router and grouped experts (Megatron `TopKRouter`, `TEGroupedMLP`; items 20, 22). The
  W4A16 recipes replay rollout routing (`--use-rollout-routing-replay`): Miles R3 replaces the
  router's top-k with the rollout's indices and gathers the gate weights from the trainer's own
  router scores. Expert *selection* therefore follows the rollout, but the gate *weights* use
  Megatron's router arithmetic. The item-40 rollout binds a strict router, which is not covered
  by `ARITH` v1, v2 or v3 (`router` is not an operator group). A trainer router seam and a `router` group
  belong with item 20 and would be a new `ARITH` version.
- Entropy (metric only in the recipes).

A `fallback_free` readback means "every bound group ran the requested kernel". It does not mean
that every operator in the trainer is strict.

With `--use-rollout-indexer-replay` (a Miles debug flag that the K3.1 recipes do not set),
`KimiK31DSAAttention` returns the rollout's DSA indices without calling its top-k function. The
`dsa_topk` group then has no visits, and the strict readback reports `complete=false`.

## Environment contract

Defined in `rl_engine/integrations/common/kimi_k31_strict_env.py` and shared with the item-40
SGLang rollout binding:

| Variable | Values | Meaning |
| --- | --- | --- |
| `RL_KERNEL_KIMI_K31_STRICT` | `0` / `1` | Master switch, read by trainer and rollout |
| `RL_KERNEL_KIMI_K31_MODE` | `off` / `audit` / `strict` | Defaults from `STRICT`. A contradiction is an error |
| `RL_KERNEL_KIMI_K31_ARITH` | `v3` (default) / `v2` / `v1` | One backend per operator group, plus `logp_num_vocab_tiles=64` and `kda_norm_dw_tile_rows` (v3: 256, v1/v2: 0 = left fold). `v1` leaves `kda_conv` / `kda_norm` native; `v2` is v3 with the left-fold norm dW |
| `RL_KERNEL_KIMI_K31_MLP_ROW_SLICES` | `8` (default) / `16` / `32` | `ARITH=v5` only: canonical K slices of the dense-MLP and shared-expert `down_proj`. The rollout TP must divide it, so TP 32 needs `32`. Same value on both sides (it changes the bits); recorded in the `gemm` profile |
| `RL_KERNEL_KIMI_K31_<OP>_BACKEND` | see `ALLOWED_BACKENDS` | Diagnostic override (`native` unbinds). Never a gate run |
| `RL_KERNEL_KIMI_K31_READBACK_DIR` | path | Per-process provenance JSONL |
| `RL_KERNEL_KIMI_K31_TRAIN_MODE` | `passthrough` / `strict` | Trainer diagnostic: `passthrough` hooks everything but stays native |

Launch: prepend `rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/bootstrap` and the
RL-Kernel root to `PYTHONPATH` (Miles forwards `PYTHONPATH` to its Ray workers). The bootstrap also
copies every `RL_KERNEL_KIMI_K31_*` variable into the Ray job's `runtime_env`
(`miles.utils.external_utils.command_utils.common.train_env_vars`). `strict_launch_env()` returns
the exact additions for a strict arm.

## Modes

- `strict`: every group the contract binds runs its strict kernel. Unsupported inputs raise instead of falling
  back: context parallelism on KDA (state hand-off is item 34), non-FP32 DSA scores, a DSA call
  without row ranges, `--true-on-policy-mode`, sampling-mask / sampling-support replay on the
  logprob, the fused / fused-LM-head / static-shape logprob paths, an empty AttnRes bank,
  zero-centered-gamma TE norms.
- `audit`: native kernels. The logprob (both bound paths) is also recomputed by the strict WS2
  operator (no grad),
  and the token count, mismatches and max-abs drift go into the readback. Audit never blocks.
- `passthrough` (`TRAIN_MODE`): every hook is installed and records a `native` visit, which
  proves the seams are reached and inert (the outputs must be bitwise equal to a run without the
  variables).

## Readback

Each process writes `<side>-r<rank>-p<pid>.jsonl` (cumulative; the last line is current) with
the requested/actual backend, numeric profile and visit count per group (the logprob group also
counts visits per Miles entry point, `entries`, one per loss path), plus `unbound`,
`overrides`, `fallbacks`, `audit`, `complete` and `fallback_free`.
`readback.summarize(readback.load(dir, side="trainer"))` gives the gate over all ranks.

## Validation

- `tests/integrations/orchestrators/miles/test_k31_megatron_binding.py` (CPU): contract
  parsing, bootstrap inertness, Ray env forwarding, import-time hooking of a fake Miles
  package, strict/passthrough/override rebinding, the non-K3.1 guard, the readback gate; per
  loss type: the score-centering seam bound in all four modules that bind the name, and a
  negative control per rejected logprob path (raises in strict mode, stays native without a
  K3.1 model).
- `tests/integrations/orchestrators/miles/test_k31_megatron_strict_ops.py` (CUDA): each strict
  wrapper against a mirror of the Miles function it replaces, at K3.1 shapes (hidden 7168,
  SiTU 2x3072, latent norm 1536, vocab 163,840, DSA top-2048 on a 3072+1024 packed batch, KDA
  head 128; score centering: 1 + 128 ids per row with `-1` padding and a true vocabulary
  smaller than the padded one). Checks: same semantics within rounding, bitwise run-to-run
  determinism, row / sub-batch / chunk invariance, gradients, fail-closed rejections, readback
  visit counts.
- `rl_engine/validation/kimi_k31/miles_megatron_fixture.py`: Miles' own Megatron K3.1 decoder at
  real layer shapes on the item-07 schedules (4L: KDA x3 + DSA, dense first layer, then MoE;
  13L: DSA at 4/8/12, crossing the AttnRes block boundary), one packed batch with a
  3072-token sequence (so DSA evicts keys), forward, the loss, backward. `--loss policy` uses
  Miles' `calculate_log_probs_and_entropy`; `--loss score_centering` uses Miles'
  `score_candidates` and `score_centering_objective` with the K3.1 recipe settings (128
  candidates, chunk 512, `--score-centering-is none`). Arms differ only by environment.
  `... compare <a> <b>` reports bitwise equality and drift between two arms.
- `rl_engine/validation/kimi_k31/miles_logp_paths_probe.py`: run under `STRICT=1` against the
  Miles source; every `LOGP_PATHS` function exists, is hooked, and every rejected one raises.

### SM90 (H100 / H200)

None of the bound kernels has an SM90-only gate (`batch_invariant_logp`, which does, is not
used). They run on B200 (SM100). Strict bits are per architecture and toolchain, so B200 results
do not certify H100/H200. The RFC's controlled comparison (item 53) is on 32xH200. To repeat the
fixture gates on SM90, run the same stage script on one H100 in the Miles Kimi-K3.1 image:

```bash
# in the image, RL-Kernel snapshot at $SNAP, Miles #4667 checkout at $MILES_SRC
cd $SNAP && MAX_JOBS=32 python3 setup.py build_ext --inplace
export PYTHONPATH=$SNAP/rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/bootstrap:$MILES_SRC:$SNAP
F="python3 -m rl_engine.validation.kimi_k31.miles_megatron_fixture --layers 4"
$F --out out/native
RL_KERNEL_KIMI_K31_TRAIN_MODE=passthrough RL_KERNEL_KIMI_K31_READBACK_DIR=out/pass/rb $F --out out/pass
RL_KERNEL_KIMI_K31_STRICT=1 RL_KERNEL_KIMI_K31_READBACK_DIR=out/strict/rb $F --out out/strict
RL_KERNEL_KIMI_K31_STRICT=1 RL_KERNEL_KIMI_K31_READBACK_DIR=out/strict2/rb $F --out out/strict2
python3 -m rl_engine.validation.kimi_k31.miles_megatron_fixture compare out/native out/pass      # bitwise
python3 -m rl_engine.validation.kimi_k31.miles_megatron_fixture compare out/strict out/strict2   # bitwise
python3 -m pytest -q tests/integrations/orchestrators/miles/test_k31_megatron_strict_ops.py
```

### Pending gates

- Real checkpoint (1.56 TB, 93 layers, MXFP4 experts): waits on item 03 (native Miles
  baseline), which is unclaimed. The adapter needs no change for it, only the recipe run.
- Multi-GPU layouts (TP/EP/PP): the bound operators take Megatron's local shards (the logprob
  is vocab-parallel over the TP group, and KDA/SiTU/AttnRes/RMSNorm are per-rank). Qualifying
  each layout belongs to items 31-33. CP fails closed until item 34.
- Paired Miles run (native vs strict arm, rollout bound by item 40): items 40-42, then 53.

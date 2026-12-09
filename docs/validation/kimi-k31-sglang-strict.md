# Kimi-K3.1: strict SGLang rollout adapter (CUDA)

RFC #924 item 40 (`sglang_rollout_adapter`, integration P0). SGLang serves
Kimi-K3.1 with RL-Kernel's strict operators at the call sites where they exist
today (every operator group of the shared trainer / rollout contract, plus the
router), and every forward reports which code ran: per-seam dispatch counts, the
implementation IDs, the class SGLang instantiated, library versions and the SHA-256
of the `rl_engine._C` that was loaded. No SGLang or Miles source is changed; the
engine flags Miles passes stay as they are, plus the strict requirements below.

## Enable

```bash
export PYTHONPATH=<RL-Kernel checkout>:$PYTHONPATH
export SGLANG_EXTERNAL_MODEL_PACKAGE=rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict
export RL_KERNEL_KIMI_K31_STRICT=1   # unset or 0: the package serves the native model
```

SGLang imports every module of the package and registers each `EntryClass` by class
name, after its own models, so the package's `KimiK31ForConditionalGeneration`
replaces SGLang's. Under Miles, item 39's bootstrap (`sitecustomize`) forwards every
`RL_KERNEL_KIMI_K31_*` variable into the Ray job and, with `STRICT=1`, sets
`SGLANG_EXTERNAL_MODEL_PACKAGE` to this package; the two lines above are only needed
for a standalone server.

The shared variables are item 39's contract
(`rl_engine/integrations/common/kimi_k31_strict_env.py`), read by the trainer and the
rollout alike:

| Variable | Rollout effect |
| --- | --- |
| `RL_KERNEL_KIMI_K31_STRICT=0\|1` | `1`: strict seams; `0`/unset: native model |
| `RL_KERNEL_KIMI_K31_MODE=off\|audit\|strict` | defaults from `STRICT`; `off` / `audit` serve the native model |
| `RL_KERNEL_KIMI_K31_ARITH=v1\|v2\|v3` | one backend per operator group, shared with the trainer (default `v3`). `v1`: `kda`, `situ_glu`, `attn_res`, `dsa_topk`, `logp` on `cuda`, `rmsnorm` `canonical`, the KDA short conv and gated norm native; `v2` = `v1` + `kda_conv` / `kda_norm` on `cuda`; `v3` = `v2` with the trainer's tiled gated-norm dW (the rollout forward is the same as `v2`). Profiles come from the contract's `profile_id(group, backend, arith)`, the lookup the trainer records too |
| `RL_KERNEL_KIMI_K31_<OP>_BACKEND` | diagnostic override (`native` unbinds the group's seam; the rollout's `kda_conv` / `kda_norm` seams run `cuda` only); recorded as an override, never `fallback_free` |
| `RL_KERNEL_KIMI_K31_READBACK_DIR=<dir>` | one JSON line per eager forward in `rollout-r<rank>-p<pid>.jsonl`, item 39's schema (below) |

and the rollout adds SGLang-only diagnostics
(`kimi_k31_strict/rollout_env.py`):

| Variable | Effect |
| --- | --- |
| `RL_KERNEL_KIMI_K31_SGLANG_MODE=passthrough\|strict\|noop_control` | `passthrough`: package loaded, native model; `noop_control` (needs `STRICT=1`): the negative control (below) |
| `RL_KERNEL_KIMI_K31_SGLANG_CAPTURE_DIR=<dir>`, `..._CAPTURE_LIMIT=<n>` | save input and output of the first `n` calls per seam and forward kind for the offline recompute |

The router seam (`router_top16`) is not one of the contract's operator groups: the
trainer keeps Megatron's router under `ARITH=v1`. With Miles' routing replay
(`--use-rollout-routing-replay`) the trainer takes the expert ids this seam captured,
but recomputes the gate weights from Megatron's own router scores, so expert selection
matches the rollout and the gate-weight arithmetic does not. A shared router group
(named `router`) needs a trainer router seam and a new `ARITH` version. The rollout
seam has one CUDA implementation and no override.

Strict mode needs, in addition to Miles' flags:

* `--disable-shared-experts-fusion` (Miles' K3.1 recipes pass it): with the fusion,
  SGLang's top-k carries 18 slots and the strict 896 x top-16 router refuses the layer;
* `--disable-radix-cache` or `--mamba-radix-cache-strategy no_buffer`: the strict
  KDA step does not write the radix cache's per-chunk track snapshots
  (`extra_buffer`, the full-model recipe's setting, is refused with an error);
* no speculative decoding (refused).

The package fails closed: a missing `_C` symbol, a router geometry other than
896 experts / top-16 / sigmoid / `noaux_tc` / renormalised, a non-standard top-k
output format, MegaMoE, or no KDA backend to bind stops the server instead of
serving native kernels under a strict label. At runtime the strict seams refuse what
they have no contract for: a fused residual-add RMSNorm or an RMSNorm variant,
non-FP32 DSA scores, KDA conv weights other than FP32 or conv states other than BF16,
a conv bias or non-SiLU conv, a residual / prenorm gated norm, top-logprob and
token-id logprobs of prompt tokens, next-token top-logprob and token-id logprobs of
prefill-only requests (`Sampler.compute_logprobs_only`; their prompt logprobs are
served), support-mode sampling logprobs (`--rollout-sampling-logprobs-mode support`),
custom logit processors, watermarked logits, `SGLANG_RETURN_ORIGINAL_LOGPROB`, and a
vocabulary that does not split evenly over TP. Strict mode also sets
`RL_KERNEL_REQUIRE_EXT=1`, so the operators cannot JIT-build a fallback.

## What is bound

Each contract group runs the operator item 39's trainer binding (#1003) runs, with the
same arguments, casts and reduction order:

| Seam | SGLang call site | RL-Kernel operator (profile) | Per forward |
| --- | --- | --- | --- |
| `kda` | `KDAAttnBackend.kernel_dispatcher.decode` / `.extend` (FLA chunk / fused recurrent kernels) | `kda_decode_` (`kda-recurrent-cuda-v1`, items 11-13) on SGLang's FP32 state pool `[slots, HV, V, K]` | one per KDA layer |
| `kda_conv` | `KDAAttnBackend._convolve_prefill` (extend) and the backend's `causal_conv1d_update` (decode) | #983's `kda_short_conv` / `kda_short_conv_decode_` (`k31-kda-short-conv-v1`) with SGLang's FP32 conv weights | one per KDA layer |
| `kda_norm` | the KDA layers' `o_norm` (`FusedRMSNormGated`, sigmoid gate) | `rmsnorm_gated_cuda(activation="sigmoid")` (`rmsnorm-gated-sigmoid-cuda-v1`, `-v2` under `ARITH=v3`) | one per KDA layer |
| `situ_glu` | `KimiK3MLP.act_fn` (`SituAndMul`) of the dense MLP and the shared experts | `situ_glu` (`situ-glu-cuda-v1`, item 23) | one per dense / shared MLP |
| `attn_res` | `AttnResidual.forward`: every read of the attention-residual bank (layer input, FFN input, stack output) | `attn_res_mix` (`attn-res-cuda-v1`, item 24) on `(prefix, bank[:, :nvb])` with the score norm / projection weights, then the read's output norm through `rmsnorm` | two per layer (layer 0's attention read has an empty bank: its output norm alone) |
| `rmsnorm` | every language-model `RMSNorm` module: input / post-attention (the bank reads' output norms), final, MLA `q_a` / `kv_a`, latent-MoE `routed_expert_norm` | `_C.rmsnorm_forward` (`canonical-rms-norm`) | one per norm module |
| `dsa_topk` | `DSATopKBackend.topk_func` (the indexer's top-2048) | `dsa_topk_select` (`stable-topk-cuda-dsa-k31`, item 16): ties to the larger index, request-local indices, `-1` where the picked score is `-inf` | one per DSA layer, once a request passes 2,048 keys |
| `logp` | the logprobs SGLang returns: `Sampler.forward` (output tokens, on `logits / temperature`; greedy rows on the raw logits) and `InputLogprobProcessor.forward` (prompt tokens, per logits chunk) | `CudaVocabParallelLogprobOp` (`cuda-vocab-parallel-logp-ws2`): an even vocab split over the TP group, 64 global vocab tiles, tile statistics merged in global order; TP-invariant, so equal to the trainer's `compute_log_probs` at any TP. Top-logprobs (`top_logprobs_num`, the candidates of Miles' score-centering loss) and token-id logprobs of output tokens come from the same normaliser: ids by the stable top-k (`stable_topk_per_row_out`, item 16's kernel) over the FP32 `logits / temperature`, higher value first and equal bits to the larger id; each value `z[id] - lse`, the subtraction of the selected-token logprob, so the sampled token's candidate carries its returned logprob bit for bit. Every rank holds the same logits, so every rank returns the same bytes | one per sampler / prompt-logprob call |
| `router_top16` | `KimiK3MoE.gate` (`MoEGate`) and `.topk` (`select_experts`) | `k31_gate_logits` + `k31_route_topk_cuda` (`k31-gate-gemm-fp32-v1`, `k31-router-sigmoid-top16-v1`, item 20) | one per MoE layer |

The module seams replace `forward` on the instances and the call-site seams patch
SGLang's classes once per process (they act only while the strict model is loaded),
so parameter names, SGLang's loaders and online weight updates are unchanged; the
gate's FP32 weight is converted on every call (a cached copy would be frozen into CUDA
graphs and miss updates). SGLang keeps scheduling, paging, the KDA state and conv-state
pools, the state-slot allocator and token sampling. The KDA conv seam gathers each
request's conv state from SGLang's `[slots, K-1, C]` pool into the operator's
`[N, C, K-1]` BF16 state and scatters the result back; a CUDA-graph pad row carries
slot `-1`, which indexes the pool's spare last row, never a live slot.

Strict mode switches off the SGLang fast paths that would bypass a seam: the merged
MoE front GEMM (router + shared gate/up in one kernel), the fused KDA decode kernel
(conv, recurrence and gated norm in one) and the packed KDA decode, the latent MoE's
fused all-reduce + RMSNorm, the fused AttnRes bank kernels (the SM100 TMA read with
the output norm folded in, the SP all-gather / reduce-scatter reads: the strict read
declines them, SGLang's own fallback), and the fused DSA top-k + page-table transform
(`SGLANG_DSA_FUSE_TOPK=0`). A request's first extend starts the KDA recurrence and
conv from a zero state whatever its slot held; a chunked-prefill continuation reads
the state the previous chunk left.

Not bound yet, listed in every readback line as `pending_seams` with the row that owns
the strict operator:

| Seam | Owner |
| --- | --- |
| `dense_projections` (attention in / out, dense MLP, shared experts) | item 09 |
| `routed_experts_mxfp4` | items 10 / 22 |
| `gated_mla_projections` | item 14 (#956), not wired into SGLang's MLA layer |
| `dsa_indexer_scores` (the FP8 score GEMM ahead of the bound top-2048) | items 15 / 17 / 19 |
| `dsa_sparse_attention` | items 15 / 17 / 19 |
| `lm_head` (the logits the bound `logp` reads) | item 26 |

So end-to-end rollout logprobs are not yet bitwise equal to a trainer recompute: every
bound seam returns exactly what the trainer's operator returns for the same inputs,
but the inputs still pass through the unbound GEMMs and attention. The end-to-end gate
follows once those operators and the strict K3.1 model assembly (item 27) exist.

## Evidence per forward

A readback line (`RL_KERNEL_KIMI_K31_READBACK_DIR`) carries item 39's fields with
`side: rollout`: `mode`, `arith`, `ops` (per contract group: requested backend, the
backends that ran, profile, visits), `unbound`, `overrides`, `fallbacks`, `complete`,
`fallback_free`. Visits come from the dispatch ledger below; `complete` needs a visit
of every group the contract does not leave native (all eight under `v2` / `v3`). Next
to those, for the rank that wrote it:

* `plugin`: `SGLANG_EXTERNAL_MODEL_PACKAGE`, the class SGLang instantiated, the
  native class it overrides, the mode;
* `versions`: torch, CUDA, Triton, SGLang (version, path, git commit), sgl-kernel,
  Miles, RL-Kernel (path, commit, dirty);
* `extension`: real path and SHA-256 of the loaded `rl_engine._C`;
* `device`, `tp` (rank, size), `pid`;
* `ledger`: per seam the implementation ID, the number of modules carrying the
  wrapper, the expected calls per forward and the `strict` / `native` call counts.
  The counters are device tensors bumped atomically on the stream, so CUDA-graph
  replays count and two seams on concurrent streams (SGLang computes MLA's `q_a` /
  `kv_a` norms on two streams under graph capture) lose no update. They are
  registered on the model as non-persistent buffers, so they survive a weights
  release / resume without host copy: SGLang restores only parameters and
  `named_buffers()` (row 54's fix, ported in `57923ab32`; before it, every readback
  after the first weight update read "never dispatched"). `resets` counts snapshots
  that found the counters' memory replaced;
* `ledger_verdict`: strict mode requires zero native calls and at least
  `expected_per_forward x forwards` strict calls per seam (a fused path that skips a
  wrapper shows up as a short count), and fails on any `resets` as lost counters;
* `bound_seams`, `unbound_seams`, `pending_seams`.

The ledger is self-reported. The decisive check is independent: the capture files
hold each seam call's inputs and outputs, and `recompute` (a separate process,
the plain RL-Kernel operator) must reproduce the served outputs bit for bit.

**Negative control.** `RL_KERNEL_KIMI_K31_SGLANG_MODE=noop_control` installs the
same wrappers, but each wrapper calls SGLang's own op while reporting strict
dispatch and the strict implementation IDs: what a monkeypatch that never reaches
the kernel would look like. Its ledger passes the strict verdict and its shared
fields read `mode: strict` with strict visits (only `sglang_mode` / `plugin.mode` say
`noop_control`); the recompute must reject its captures.

## Check

`scripts/kimi_k31_sglang_strict_run.sh` runs everything on one node inside the Miles
Kimi-K3.1 image (`radixark/miles:kimi-k31`):

```bash
RUN=<output dir> TP=2 LAYERS=4 bash scripts/kimi_k31_sglang_strict_run.sh
```

1. builds `rl_engine._C` for the image's torch and runs the unit tests (including
   the CUDA checks that every seam returns exactly what its operator returns, that
   the KDA conv through a prefill chunk, a continuation chunk and decode steps equals
   the trainer's one-shot conv, and that the recompute rejects a one-ulp change);
2. `fixture`: a config-only checkpoint, the pinned release config truncated to
   `LAYERS` decoder layers (original widths, 896 experts, the KDA / DSA pattern:
   4 layers = dense KDA layer, two MoE KDA layers, one MoE DSA layer), BF16 experts;
   SGLang loads it with `--load-format dummy` (deterministic per-parameter values);
3. servers with the same flags: `native` (twice, for the native noise floor),
   `passthrough`, `strict` with decode CUDA graphs, `strict` eager with capture,
   `noop_control` eager with capture. Each server first receives a fixture-init weight
   update (weight version 1: every norm weight 1 and bias 0, plus the DSA indexer
   weights, which SGLang requires in the first update): with SGLang's dummy values
   (norm weights around 1e-3) every logprob collapses to `-log(vocab)` and nothing
   downstream is tested. It then scores 17 prompts (16 of 64-544 tokens and one of
   3,000 tokens, which passes the DSA top-2048 and is prefilled in 1,024-token chunks)
   one at a time and 16 concurrent with prompt logprobs, generates 8 greedy tokens
   each one at a time and 16 concurrent, 8 sampled tokens (temperature 0.8) for 4
   prompts, Miles' score-centering request (temperature 0.8, `top_logprobs_num` 128,
   flat base64 output) for 4 prompts and the same request greedy for 2, and token-id
   logprobs for 2. A batch-shrink probe follows: 16 requests decode 24 tokens in one
   batch, then twice more with one request stopping after 4 tokens. With
   `--max-running-requests 16` and `--max-mamba-cache-size 16` the full batch holds
   every KDA state slot, including the last one. The server then runs the Miles
   weight-update session (`pause_generation`,
   `flush_cache`, `begin_weight_update`, one mixed-dtype `flattened_bucket` rewriting
   layer 1's router gate, correction bias and shared-expert gate projection and
   layer 0's KDA `A_log` / `dt_bias`, `end_weight_update`, `continue_generation`;
   weight version 2) and repeats. Throughput (16 concurrent x 128 tokens, after one
   untimed round of the same batch) runs on the servers without capture, plus one
   strict and one native eager server: a capture server writes every seam input and
   output to disk, which would dominate the timing;
4. `recompute` per captured call (a separate process, the plain RL-Kernel operator;
   the selected logprob at TP 1 with the served tile count, which the WS2 identity
   makes equal to the served TP), deleting each capture once checked except two
   matching and two mismatching files per seam and group (`KEEP_CAPTURES=1` keeps all:
   a 4-layer TP2 run writes ~190 GB per capture server); `gate` aggregates
   `gates.json`.

Native SGLang is not bitwise reproducible for this model in two places, and the gates
are scoped accordingly:

* across concurrent batches: the same prompt scored alone and in a batch of 16
  differs (batch-variant GEMMs and attention outside the bound seams), so the
  comparisons between servers use the solo series; the concurrent series still feed
  G3 / G5 through the captures;
* past the DSA top-2048 window: two native servers with identical flags disagree on
  scored positions after the indexer starts selecting (position 2,047 and later of the
  3,000-token prompt; the indexer's FP8 scores and top-k are not run-to-run stable).
  G1 and G6 gate the first 2,047 scored positions of each solo series and the decode
  steps whose query sees no more keys than those (a prompt of length L keeps decode
  steps s with L + s <= 2,048: all eight for the short prompts, none for the 3,000-token
  one), and report the full-series counts next to the native-vs-native repeat count,
  the noise floor.

| Gate | Pass condition |
| --- | --- |
| G0 fixture is live | the test update changes the native and strict prefill logprobs (a fixture whose outputs ignore the weights cannot catch anything) |
| G1 passthrough == native | solo prefill and generation series bitwise equal (logprobs and tokens) within the DSA window, before and after the update |
| G2 ledger + provenance | every strict rank's last readback line, graph and eager: `ledger_verdict.ok`; shared fields `side: rollout`, `mode: strict`, no override or fallback, every bound group visited on its requested backend only, `complete` |
| G3 strict seams bitwise | 0 mismatched calls; calls present for every forward seam in prefill and decode, before and after the update, the KDA recurrence and conv in chunked-prefill continuation, DSA top-k in continuation and decode (where the indexer selects), and returned logprobs of sampled and prompt tokens before and after the update |
| G4 negative control | `noop_control` passes the ledger verdict and the shared-field check as if it were strict, and the recompute rejects its captures on every seam (`seams_not_rejected` empty) |
| G5 KDA state continuity | state entering each captured step == state the previous step of that layer and slot left |
| G6 strict graph == eager | solo series bitwise equal within the DSA window |
| G7 strict top logprobs served | strict graph and eager: every generated token has 128 distinct candidates, values non-increasing; wherever the token is a candidate (always in the greedy series) its candidate value equals the returned logprob bit for bit; token-id rows carry every requested id. The recompute (G3) checks the ids and values themselves |
| G8 strict decode batch shrink | strict graph: the 15 survivors of each shrink round equal the full-batch round bit for bit (logprobs and tokens), and the short request's tokens are a prefix of its full-batch tokens. Native, passthrough and strict eager are reported, not gated |

One trap the graph run caught: SGLang's merged MoE front keeps the router gate and the
shared gate/up weights as views into one buffer, and a weight update re-merges into
that same buffer so captured CUDA graphs keep valid pointers. Strict mode therefore
only switches the fused front off (its eligibility flags) and leaves the buffer in
place; dropping the buffer made the re-merge allocate a new one and the first decode
replay after an update read freed memory.

## Results

B200 (SM100), `radixark/miles:kimi-k31` (torch 2.14.1+cu130, Triton 3.8.0, SGLang
0.5.24.dev80 at `35708f76`, sgl-kernel 0.4.10, Miles 0.1.3), `rl_engine._C` built in
the image.

| Run | Source | Fixture | Unit tests in the image |
| --- | --- | --- | --- |
| TP2 | `c5f035b7a`, `ARITH=v3` | 4 layers: dense KDA, two MoE KDA, one MoE DSA | 94 passed |
| TP2 | `57923ab32` (ledger buffers, row 54's fix) | 4 layers | 105 passed; G0-G8 pass, G3 40,712 calls, 0 mismatched; every readback `resets: 0` |
| TP2 | `84b313ca8` (fewer seam kernels, below) | 4 layers | 99 passed; G0-G8 pass, G3 40,632 calls, 0 mismatched |
| TP2 | `cd1bbb5db` (`c5f035b7a` without the WS2 staging fix below) | 4 layers | 94 passed |
| TP4, H100 stand-in | `cd1bbb5db`; a ballast leaves 78.5 GiB free per GPU, `SGLANG_K3_AR_FUSION=0` | 4 layers | 94 passed |
| TP2, repro | `93802590e` with the KDA conv seam before `39c41ab7a` | 4 layers | 93 passed; the pad-row regression test fails |
| TP8 | `5f5173f1a`, `ARITH=v2` (before top-k, the pad-row fix and G7 / G8) | 13 layers: 10 KDA, 3 DSA | 81 passed, 1 failed: a test bug fixed in `3284fbea8` |

The TP4 stand-in uses `SGLANG_K3_AR_FUSION=0` because SGLang's K3 all-reduce fusion
needs NVLink multicast and turns itself on only on SM100 / SM103. An SM90 node takes
the regular all-reduce path, and so did this run. K3.1 needs no NVLink multicast
otherwise.

| Gate | TP2, `c5f035b7a` | TP4 stand-in | TP8, 13 layers |
| --- | --- | --- | --- |
| G0 fixture is live | the update changes 7,391 / 7,391 / 7,391 of 7,847 prefill logprobs (native / strict graph / strict eager) | pass | 7,494 / 7,459 / 7,459 |
| G1 passthrough == native | inside the DSA window: 0 / 6,895 solo prefill and 0 / 128 solo decode logprobs differ, before and after the update | pass | same |
| G2 ledger + provenance | both ranks, eager and graph: ledger verdict ok; `side: rollout`, `mode: strict`, `arith: v3`, no override or fallback, `complete: true`, `fallback_free: true`; all eight contract groups visited on their requested backend only | all 4 ranks: same | all 8 ranks, `arith: v2`: same |
| G3 strict seams bitwise | 40,556 captured calls over the nine seams, including 82 top-128 sampler calls: 0 mismatched, no required group missing | 81,268 calls: 0 mismatched | 410,304 calls: 0 mismatched |
| G4 negative control | passes the ledger verdict and the shared fields as strict; the recompute rejects calls on every seam (`seams_not_rejected` empty) | pass | same |
| G5 KDA state continuity | 0 of 5,139 (layer, slot) step pairs per rank | pass | 0 of 5,640 per rank |
| G6 strict graph == eager | 0 solo mismatches inside the window, and 0 over the full solo series | pass | same |
| G7 strict top logprobs served | 80 tokens per strict server, all width 128, distinct, sorted; 16 greedy tokens are candidates, each value equal to the returned logprob bit for bit; 16 token-id rows | pass | not run |
| G8 strict decode batch shrink | strict graph: 0 of 360 survivor values differ at either shrink position; native, passthrough, strict eager 0 | pass; strict eager (not gated) 4 of 360 one ulp apart | not run |

Captured calls per seam (TP2, `c5f035b7a`): `rmsnorm` 14,280, `attn_res` 8,160,
`situ_glu` 4,080, `kda` / `kda_conv` / `kda_norm` / `router_top16` 3,060 each, `logp`
1,018 (824 sampled, 82 top-128, 112 prompt), `dsa_topk` 778 (continuation chunks and
decode of the 3,000-token prompt). SGLang's RMSNorm and logprob round like the strict
ops on most rows, so the negative control is rejected on fewer of those calls (60 and
314); the gate needs every seam rejected.

On the fixture the next-token distribution is close to flat, so a token sampled at
temperature 0.8 is almost never among its top 128. The greedy top-128 series is what
lets G7 compare a served candidate with the returned logprob.

**The pad-row bug G8 catches.** A decode CUDA graph pads a smaller batch up to its
captured size. SGLang gives each pad row the slot `-1`, which its own KDA kernels skip.
* The strict conv decode seam gathered and scattered `pool[-1]`. Python indexing makes
  that the last row of the state pool, a live slot.
* Whenever the batch shrank below its bucket while a request held that slot, the pad
  row overwrote the request's conv state.
* `39c41ab7a` reads row 0 (SGLang's reserved dummy slot) for pad rows and writes
  nothing back. The recurrent kernel already skipped `slot < 0`.
* `84b313ca8` lets pad rows also write their new state to row 0. SGLang reserves that
  row as the dummy write target for padded tokens and hands out slots `1 .. size`, so
  this saves the copy of row 0's old bytes and still never touches a live slot. G8
  passes at that commit.
* Before the fix, strict graph diverges on one survivor by one ulp at each shrink
  position. Native, passthrough and strict eager stay equal, because they have no pad
  rows or skip them.

At TP4 with the regular all-reduce, strict eager shows four one-ulp survivor
differences. In eager mode the batch really shrinks from 16 to 15 rows, while graph mode
keeps the captured shapes. So a batch-size-dependent kernel outside the bound seams
differs there: the dense or expert GEMMs, or the all-reduce. Which one is not isolated.

Native noise floor, solo prefill over all 7,847 positions: two native servers differ
on 152 (TP2) and 628 (TP8), all past the DSA window on the 3,000-token prompt. Strict
graph vs eager is 0 even past the window. Strict vs native outputs differ (about 4,900
of 7,847 solo prefill logprobs at TP2, no token change): the strict operators round
differently from SGLang's kernels. That is expected and is not a gate; the gate is the
recompute (G3).

Item 39's `readback.summarize` over each server's readbacks: `complete: true`,
`fallback_free: true`, `unbound` = the six pending seams above.

### Rollout cost

Item 55 measured round 2 (`64f10a981`) end to end in Miles, policy loss, TP8 rollout
engine on B200.
* Strict rollout took about 2x native: 2.06x / 2.13x at 4 layers, 1.97x at 13 layers.
* SGLang's decode throughput at 16 running requests was about half native, with CUDA
  graphs on in both arms.
* With only `kda`, `situ_glu` and the router bound, it was 1.01x.

Per-seam attribution, B200 TP2, 4 layers, one server per arm, decode CUDA graphs,
16 x 128 tokens. Each seam is switched back to native with its diagnostic override
`RL_KERNEL_KIMI_K31_<OP>_BACKEND=native`. At `93802590e`:
* native: 2,803 tok/s;
* strict: 1,703;
* strict without `logp`: 2,411;
* strict with `logp` as the only round-2 seam: 1,780;
* without all six round-2 seams: 2,596;
* any other single seam switched back: 1,679-1,780.

So `logp` alone accounted for most of the slowdown. A torch-profiler trace of eager decode
shows two `cudaStreamSynchronize` per step, both from `torch.tensor(..., device=cuda)` in
the WS2 op: its per-call active mask and shard starts. A pageable host-to-device copy
waits for every kernel already queued. Once per sampling step, after the whole forward,
that serialises SGLang's overlap scheduler: the host can no longer prepare the next batch
while the GPU runs this one.

`c5f035b7a` stages those values through pinned memory. The values are the same and G3 is
bitwise as before. A/B at that commit, arms in the order native, strict, strict without
`logp`, native, strict:

| Arm | Decode tok/s | Rollout 16 x 128 at temperature 1 (s) |
| --- | ---: | ---: |
| native | 2,268 / 2,748 | 0.710 / 0.715 |
| strict | 2,368 / 2,363 | 0.851 / 0.847 |
| strict without `logp` | 2,410 | 0.822 |

* Strict rollout is now about 1.19x native here, down from 1.66x.
* The rest is GPU time of the other seams inside the graph. The KDA conv seam's state
  gather / copy and the AttnRes bank copy are the visible ones in the trace.
* The first native arm is low on both measures. Its node was shared, so read the
  second native row.

**Fewer seam kernels (`84b313ca8`).** A decode CUDA graph of the strict model had
about 396 kernels per step against native's 193. Most of the extra ones are a few
microseconds each, so they cost GPU time, and a larger graph also takes longer to
launch. Strict decode traces show GPU idle gaps of 10.1 ms per 12 steps (native:
3.8 ms), 4.3 ms of them while `cudaGraphLaunch` runs. Seam-side cuts in this commit,
all bitwise-neutral (the operators and their inputs are unchanged):
* the dispatch ledger tallies a forward's calls on the host and adds them with one
  `add_` at the end of the forward, instead of one `index_add_` per seam call (about
  40 per step at 4 layers);
* the KDA conv decode seam runs four kernels instead of about twelve: one gather, the
  op in place, one scatter, the pad mapping;
* the KDA decode seam makes its int64 slot copy only for a capture.

Kernels per 12 decode steps: 4,752 before, 4,008 after (native 2,316). Same A/B as above
at `84b313ca8`:

| Arm | Decode tok/s | Rollout 16 x 128 at temperature 1 (s) |
| --- | ---: | ---: |
| native | 2,731 | 1.063 / 0.729 / 0.722 |
| strict | 2,397 | 0.849 / 0.846 / 0.841 |
| strict without `logp` | 2,437 | 0.813 / 0.812 / 0.815 |

Strict rollout is about 1.17x native (1.19x before; the native arm's first round, 1.063 s,
is left out), decode 1.14x (1.16x). What remains
is not seam glue but operator-level work:
* the all-reduce + RMSNorm fusion that strict mode turns off (an unfused all-reduce,
  residual add and norm per read);
* the strict router top-k kernel, about 1.1 ms against SGLang's 0.14 ms per 12 steps;
* the per-call FP32 copies of the AttnRes score weights and the router gate weight.
  A cached copy would miss SGLang's weight updates that bypass `load_weights`
  (`direct` and custom loaders, peer writes);
* the KDA operator's contiguous copies of SGLang's strided q / k / v / g views.

The gate runs' own throughput rows, 16 x 128 after one untimed round, at
`cd1bbb5db` / `c5f035b7a`:
* native graph 2,777 / 2,325 tok/s;
* passthrough 2,769 / 2,900;
* strict graph 1,646 / 2,026;
* native eager 1,581 / 1,431;
* strict eager 1,141 / 1,150.

These single rounds come after a full probe on a shared node and are noisier than the
A/B above.

## H100 (SM90)

None of the bound operators has an SM100-only path: `kda_recurrent_fwd`,
`k31_kda_short_conv_fwd` / `_decode`, `rmsnorm_gated_forward`, `situ_glu_fwd`,
`attn_res_fwd`, `rmsnorm_forward`, `stable_topk_per_row_out`,
`deterministic_logp_tile_stats`, `k31_gate_gemm` (`gemm="fma"`) and `k31_router_topk`
are built for the visible architecture (the router's `gemm="rowwise"` det-GEMM is
SM90-only and not used). The H100 run repeats the same script; the 4-layer fixture's
BF16 experts (about 59 GB per MoE layer) need TP4 on 80 GB cards:

```bash
RUN=<output dir> TP=4 LAYERS=4 bash scripts/kimi_k31_sglang_strict_run.sh
```

Report `gates.json`, `env.json`, `pytest.log` and the throughput rows; the gates and
the expected `capability` `[9, 0]` in `env.json` are the pass criteria. The runbook is
on the branch `handoff/h100-k31-40-sglang-20261208` (code `cd1bbb5db`): one `stage.sh`
run on 1 x 4 H100 with node-local, per-run compile caches.

Result (1 x 4 H100 94 GB, `cd1bbb5db`, same image): `K31_40_ALL_PASS`, 94 unit tests
passed.
* G3: 81,256 captured calls, 0 mismatched.
* G5: 0 of 5,133 pairs per rank.
* G7: the 16 greedy candidates equal the returned logprobs bit for bit.
* G8: strict graph 0 of 360.
* The readback shows 4 ranks at capability 9.0, `complete: true`, `fallback_free: true`.
* Strict eager's G8 (not gated) shows 10 and 9 of 360 survivor values one ulp apart: the
  eager batch-size effect seen at TP4 on B200.
* Throughput (16 x 128, before the logp staging fix): native graph 1,935 tok/s, strict
  graph 1,248, native eager 1,069, strict eager 847.

## Real checkpoint

The same script runs against a real checkpoint directory instead of the fixture once
items 03 / 29 provide one (replace `--load-format dummy`, keep `--disable-radix-cache`
or use `--mamba-radix-cache-strategy no_buffer`); MXFP4 routed experts stay on
SGLang's MoE runner until items 10 / 22 land.

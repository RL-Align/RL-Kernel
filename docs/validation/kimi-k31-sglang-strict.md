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
token-id logprob requests (`--rollout-top-logprobs-num > 0`), custom logit processors,
watermarked logits, `SGLANG_RETURN_ORIGINAL_LOGPROB`, and a vocabulary that does not
split evenly over TP. Strict mode also sets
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
| `logp` | the logprobs SGLang returns: `Sampler.forward` (output tokens, on `logits / temperature`; greedy rows on the raw logits) and `InputLogprobProcessor.forward` (prompt tokens, per logits chunk) | `CudaVocabParallelLogprobOp` (`cuda-vocab-parallel-logp-ws2`): an even vocab split over the TP group, 64 global vocab tiles, tile statistics merged in global order; TP-invariant, so equal to the trainer's `compute_log_probs` at any TP | one per sampler / prompt-logprob call |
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
  `kv_a` norms on two streams under graph capture) lose no update;
* `ledger_verdict`: strict mode requires zero native calls and at least
  `expected_per_forward x forwards` strict calls per seam (a fused path that skips a
  wrapper shows up as a short count);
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
   each one at a time and 16 concurrent, and 8 sampled tokens (temperature 0.8) for 4
   prompts, runs the Miles weight-update session (`pause_generation`,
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

One trap the graph run caught: SGLang's merged MoE front keeps the router gate and the
shared gate/up weights as views into one buffer, and a weight update re-merges into
that same buffer so captured CUDA graphs keep valid pointers. Strict mode therefore
only switches the fused front off (its eligibility flags) and leaves the buffer in
place; dropping the buffer made the re-merge allocate a new one and the first decode
replay after an update read freed memory.

## Results

B200 (SM100), `radixark/miles:kimi-k31` (torch 2.14.1+cu130, Triton 3.8.0, SGLang
0.5.24.dev80 at `35708f76`, sgl-kernel 0.4.10, Miles 0.1.3), `rl_engine._C` built in
the image. Two runs:

| Run | Source | Fixture | Unit tests in the image |
| --- | --- | --- | --- |
| TP2 | `514a1f721`, `ARITH=v3` | 4 layers: dense KDA, two MoE KDA, one MoE DSA | 82 passed |
| TP8 | `5f5173f1a`, `ARITH=v2` (the rollout forward of `v3`; `kda_norm` reports `-cuda-v1`) | 13 layers: 10 KDA, 3 DSA | 81 passed, 1 failed: the CUDA conv test built its prefix flags on the host, a test bug fixed in `3284fbea8` |

Both `gates.json` were re-aggregated at `b5b9254c2` from the runs' own probes, recompute
reports and readbacks, after the gate learned to window decode steps (Check). The runs'
own outputs are kept next to them; the only verdict that changed is TP8's G1 (below).

| Gate | TP2, 4 layers | TP8, 13 layers |
| --- | --- | --- |
| G0 fixture is live | the update changes 7,389 / 7,391 / 7,391 of 7,847 prefill logprobs (native / strict graph / strict eager) | 7,494 / 7,459 / 7,459 |
| G1 passthrough == native | inside the DSA window: 0 / 6,895 solo prefill and 0 / 128 solo decode logprobs differ, before and after the update | same |
| G2 ledger + provenance | both ranks, eager (397 forwards) and graph (666): ledger verdict ok; `side: rollout`, `mode: strict`, `arith: v3`, no override or fallback, `complete: true`, `fallback_free: true`; all eight contract groups visited on their requested backend only | all 8 ranks, eager (397) and graph (661), `arith: v2`: same |
| G3 strict seams bitwise | 31,544 captured calls over the nine seams: 0 mismatched, no required group missing | 410,304 calls: 0 mismatched, none missing |
| G4 negative control | passes the ledger verdict and the shared fields as strict; the recompute rejects calls on every seam (`seams_not_rejected` empty) | same, 410,272 calls |
| G5 KDA state continuity | 0 of 1,695 (layer, slot) step pairs per rank | 0 of 5,640 per rank |
| G6 strict graph == eager | 0 solo mismatches inside the window, and 0 over the full solo series | same |

Captured calls per seam (TP2): `rmsnorm` 11,116, `attn_res` 6,352, `situ_glu` 3,176,
`kda` / `kda_conv` / `kda_norm` / `router_top16` 2,382 each, `logp` 792 (sampled and
prompt tokens), `dsa_topk` 580 (continuation chunks and decode of the 3,000-token
prompt). The negative control's rejections per seam: `kda`, `kda_norm`, `router_top16`
2,382, `attn_res`, `situ_glu` 2,236, `kda_conv` 1,702, `dsa_topk` 580, `logp` 186,
`rmsnorm` 52. SGLang's RMSNorm and logprob round like the strict ops on most rows, so
those two are rejected on fewer calls; the gate needs every seam rejected.

Native noise floor, solo prefill over all 7,847 positions: two native servers differ
on 141 (TP2) and 628 (TP8), all past the DSA window on the 3,000-token prompt;
passthrough vs native shows 140 and 620 there, strict graph vs eager 0 and 0. At TP8
one decode step of the 3,000-token prompt (step 5, which attends 3,005 keys) differs
by one ulp between passthrough and native. The run's own gate counted it and failed
G1; the windowed gate leaves it out with the prefill positions it follows. Solo vs
16-concurrent on one native server: 3,205 (TP2) and 5,323 (TP8) of 7,847, SGLang's
batch-variant kernels outside the seams.

Strict vs native outputs differ (4,914 of 7,847 solo prefill logprobs at TP2, 6,352 at
TP8, no token change): the strict operators round differently from SGLang's kernels.
That is expected and is not a gate; the gate is the recompute (G3).

Item 39's `readback.summarize` over each server's readbacks: `complete: true`,
`fallback_free: true`, `unbound` = the six pending seams above.

Generation throughput, 16 concurrent requests x 128 tokens, after one untimed round of
the same batch:

| Server | TP2, 4 layers (tok/s) | vs native | TP8, 13 layers (tok/s) | vs native |
| --- | ---: | ---: | ---: | ---: |
| native, decode CUDA graphs | 2,791 | 1.00 | 2,274 | 1.00 |
| passthrough, decode CUDA graphs | 2,778 | 1.00 | 2,304 | 1.01 |
| strict, decode CUDA graphs | 1,657 | 0.59 | 1,119 | 0.49 |
| native, eager | 1,506 | | not reported | |
| strict, eager | 1,157 | 0.77 of native eager | not reported | |

The TP8 run predates the full-batch warm-up (`514a1f721`): its eager numbers may
include first-shape compilation and are left out. With only `kda`, `situ_glu` and the
router bound, strict graph ran at 0.87 of native; the six seams added since cost the
rest. There is no per-seam breakdown yet.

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
the expected `capability` `[9, 0]` in `env.json` are the pass criteria.

## Real checkpoint

The same script runs against a real checkpoint directory instead of the fixture once
items 03 / 29 provide one (replace `--load-format dummy`, keep `--disable-radix-cache`
or use `--mamba-radix-cache-strategy no_buffer`); MXFP4 routed experts stay on
SGLang's MoE runner until items 10 / 22 land.

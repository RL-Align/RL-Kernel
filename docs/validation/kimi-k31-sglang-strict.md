# Kimi-K3.1: strict SGLang rollout adapter (CUDA)

RFC #924 item 40 (`sglang_rollout_adapter`, integration P0). SGLang serves
Kimi-K3.1 with RL-Kernel's strict operators at the call sites where they exist
today, and every forward reports which code ran: per-seam dispatch counts, the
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
| `RL_KERNEL_KIMI_K31_ARITH=v1` | one backend per operator group, shared with the trainer: `kda=cuda` (`kda-recurrent-cuda-v1`), `situ_glu=cuda` (`situ-glu-cuda-v1`), ... |
| `RL_KERNEL_KIMI_K31_<OP>_BACKEND` | diagnostic override (`KDA` / `SITU_GLU`: `cuda`, `triton`, `native` = unbind); recorded as an override, never `fallback_free` |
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
serving native kernels under a strict label. Strict mode also sets
`RL_KERNEL_REQUIRE_EXT=1`, so the operators cannot JIT-build a fallback.

## What is bound

| Seam | SGLang call site | RL-Kernel operator (profile) | Per forward |
| --- | --- | --- | --- |
| `kda` | `KDAAttnBackend.kernel_dispatcher.decode` / `.extend` (FLA chunk / fused recurrent kernels) | `kda_decode_` (`kda-recurrent-cuda-v1`, items 11-13) on SGLang's FP32 state pool `[slots, HV, V, K]` | one per KDA layer |
| `router_top16` | `KimiK3MoE.gate` (`MoEGate`) and `.topk` (`select_experts`) | `k31_gate_logits` + `k31_route_topk_cuda` (`k31-gate-gemm-fp32-v1`, `k31-router-sigmoid-top16-v1`, item 20) | one per MoE layer |
| `situ_glu` | `KimiK3MLP.act_fn` (`SituAndMul`) of the dense MLP and the shared experts | `situ_glu` (`situ-glu-cuda-v1`, item 23) | one per dense / shared MLP |

The wrappers replace `forward` on the module instances, so parameter names, SGLang's
loaders and online weight updates are unchanged; the gate's FP32 weight is converted
on every call (a cached copy would be frozen into CUDA graphs and miss updates).
SGLang keeps scheduling, paging, the KDA short convolution, the state-slot allocator
and sampling. Strict mode switches off the SGLang fast paths that would bypass a
wrapper: the merged MoE front GEMM (router + shared gate/up in one kernel), the fused
KDA decode kernel and the packed KDA decode. A request's first extend starts the KDA
recurrence from a zero state whatever its slot held; a chunked-prefill continuation
reads the state the previous chunk left.

Not bound yet, listed in every readback line as `pending_seams` with the reason:

| Seam | Waits on |
| --- | --- |
| `dsa_indexer_topk` | SGLang fuses the top-2048 with its page-table transform and scores with the FP8 deep_gemm indexer; needs item 15's indexer scores and item 19's slot mapping |
| `dsa_sparse_attention` | item 17 (no PR yet) |
| `gated_mla_projections` | item 14 (#956) ops are not wired into SGLang's MLA layer |
| `attn_res` | SGLang runs AttnRes inside its layer-boundary bank (fused score/softmax/mix/norm); item 24 (#935) mixes without the output norm, so it needs a bank adapter |
| `routed_experts_mxfp4` | items 10 / 22 (deterministic MXFP4 grouped GEMM, no PR yet) |
| `dense_projections` | item 09 (deterministic dense GEMMs) not qualified for K3.1 |
| `lm_head_selected_logp` | item 26 (no PR yet) |

So end-to-end rollout logprobs are not yet bitwise equal to a trainer recompute:
this item proves the binding and its evidence; the end-to-end gate follows once the
pending operators and the strict K3.1 model assembly (item 27) exist.

## Evidence per forward

A readback line (`RL_KERNEL_KIMI_K31_READBACK_DIR`) carries item 39's fields with
`side: rollout`: `mode`, `arith`, `ops` (per contract group: requested backend, the
backends that ran, profile, visits), `unbound`, `overrides`, `fallbacks`, `complete`,
`fallback_free`. Visits come from the dispatch ledger below. The groups without an
SGLang seam yet (`attn_res`, `dsa_topk`, `rmsnorm`, `logp`) stay requested with zero
visits, so rollout lines are not `complete` until they are bound. Next to those, for
the rank that wrote it:

* `plugin`: `SGLANG_EXTERNAL_MODEL_PACKAGE`, the class SGLang instantiated, the
  native class it overrides, the mode;
* `versions`: torch, CUDA, Triton, SGLang (version, path, git commit), sgl-kernel,
  Miles, RL-Kernel (path, commit, dirty);
* `extension`: real path and SHA-256 of the loaded `rl_engine._C`;
* `device`, `tp` (rank, size), `pid`;
* `ledger`: per seam the implementation ID, the number of modules carrying the
  wrapper, the expected calls per forward and the `strict` / `native` call counts.
  The counters are device tensors bumped on the stream, so CUDA-graph replays count;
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
   the CUDA checks that the SiTU and KDA seams return exactly what the operators
   return, through two prefill chunks and a decode step);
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
   one at a time and 16 concurrent, generates 8 greedy tokens each one at a time and
   16 concurrent, runs the Miles weight-update session (`pause_generation`,
   `flush_cache`, `begin_weight_update`, one mixed-dtype `flattened_bucket` rewriting
   layer 1's router gate, correction bias and shared-expert gate projection and
   layer 0's KDA `A_log` / `dt_bias`, `end_weight_update`, `continue_generation`;
   weight version 2) and repeats. Throughput (16 concurrent x 128 tokens) runs on the
   servers without capture, plus one strict and one native eager server: a capture
   server writes every seam input and output to disk, which would dominate the timing;
4. `recompute` per captured call; `gate` aggregates `gates.json`.

Native SGLang is not bitwise reproducible for this model in two places, and the gates
are scoped accordingly:

* across concurrent batches: the same prompt scored alone and in a batch of 16
  differs (batch-variant GEMMs and attention outside the bound seams), so the
  comparisons between servers use the solo series; the concurrent series still feed
  G3 / G5 through the captures;
* past the DSA top-2048 window: two native servers with identical flags disagree on
  scored positions after the indexer starts selecting (position 2,047 and later of the
  3,000-token prompt; the indexer's FP8 scores and top-k are not run-to-run stable).
  G1 and G6 gate the first 2,047 scored positions of each solo series and report the
  full-series counts next to the native-vs-native repeat count, the noise floor.

| Gate | Pass condition |
| --- | --- |
| G0 fixture is live | the test update changes the native and strict prefill logprobs (a fixture whose outputs ignore the weights cannot catch anything) |
| G1 passthrough == native | solo prefill and generation series bitwise equal (logprobs and tokens) within the DSA window, before and after the update |
| G2 ledger + provenance | every strict rank's last readback line, graph and eager: `ledger_verdict.ok`; shared fields `side: rollout`, `mode: strict`, no override or fallback, `kda` / `situ_glu` visited on their requested backend only |
| G3 strict seams bitwise | 0 mismatched calls; calls present for every seam in prefill and decode, before and after the update, and KDA chunked-prefill continuation |
| G4 negative control | `noop_control` passes the ledger verdict and the shared-field check as if it were strict, and its captures fail the recompute |
| G5 KDA state continuity | state entering each captured step == state the previous step of that layer and slot left |
| G6 strict graph == eager | solo series bitwise equal within the DSA window |

One trap the graph run caught: SGLang's merged MoE front keeps the router gate and the
shared gate/up weights as views into one buffer, and a weight update re-merges into
that same buffer so captured CUDA graphs keep valid pointers. Strict mode therefore
only switches the fused front off (its eligibility flags) and leaves the buffer in
place; dropping the buffer made the re-merge allocate a new one and the first decode
replay after an update read freed memory.

## Results

B200 (SM100), TP2, 4-layer fixture, `radixark/miles:kimi-k31` (torch 2.14.1+cu130,
Triton 3.8.0, SGLang 0.5.24.dev80 at `35708f76`, sgl-kernel 0.4.10, Miles 0.1.3),
`rl_engine._C` built in the image; source commit `58e43eeef`. Unit tests in the image:
38 passed. All gates pass:

| Gate | Result |
| --- | --- |
| G0 fixture is live | the test update changes 7,384 (native), 7,375 (strict graph), 7,373 (strict eager) of 7,847 prefill logprobs |
| G1 passthrough == native | solo series inside the DSA window: 0 / 6,895 prefill logprobs and 0 / 136 generated tokens differ, before and after the update |
| G2 ledger + provenance | both TP ranks, eager (379 forwards) and graph (645 forwards): ledger verdict ok, `side: rollout`, `mode: strict`, `arith: v1`, no override or fallback; `kda` and `situ_glu` visited on `cuda` only |
| G3 strict seams bitwise | 7,580 captured calls (KDA, router, SiTU; prefill, decode, chunked-prefill continuation; weight versions 1 and 2): 0 mismatched |
| G4 negative control | `noop_control` passes the ledger verdict and the shared-field check; the recompute rejects 2,274 KDA, 2,274 router and 1,982 SiTU calls of 7,580 |
| G5 KDA state continuity | 0 of 1,518 (layer, slot) step pairs per rank |
| G6 strict graph == eager | solo series inside the DSA window: 0 mismatches |

Native noise floor (two native servers, same flags): 128 of 7,847 solo prefill
logprobs differ, all on the 3,000-token prompt past the DSA window; passthrough vs
native shows 143 and strict graph vs eager 116 there. Concurrent series differ between
any two servers (1,592 of 7,847 native vs native), as does solo vs concurrent on one
server (3,087 native): SGLang's batch-variant kernels outside the bound seams.

The shared fields read `complete: false`, `fallback_free: false` on every rank: the
contract's `attn_res`, `dsa_topk`, `rmsnorm` and `logp` groups have no SGLang seam yet
(item 39's `readback.summarize` reads these files and reports the same).

Generation throughput, 16 concurrent requests x 128 tokens (tok/s):

| Server | tok/s | vs native |
| --- | ---: | ---: |
| native, decode CUDA graphs | 2,917 | 1.00 |
| passthrough, decode CUDA graphs | 2,919 | 1.00 |
| strict, decode CUDA graphs | 2,544 | 0.87 |
| native, eager | 1,582 | |
| strict, eager | 1,458 | 0.92 of native eager |

Strict vs native outputs differ (4,249 of 7,847 solo prefill logprobs, no token
change): the strict operators round differently from SGLang's FLA / fused kernels.
That is expected and is not a gate; the gate is the recompute (G3).

## H100 (SM90)

None of the bound seams has an SM90-only path: `kda_recurrent_fwd`, `situ_glu_fwd`,
`k31_gate_gemm` (`gemm="fma"`) and `k31_router_topk` are built for the visible
architecture (the router's `gemm="rowwise"` det-GEMM is SM90-only and not used).
The H100 run repeats the same script; the 4-layer fixture's BF16 experts
(about 59 GB per MoE layer) need TP4 on 80 GB cards:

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

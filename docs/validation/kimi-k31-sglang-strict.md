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
replaces SGLang's. All `RL_KERNEL_KIMI_K31_*` names are defined once in
`rl_engine/integrations/common/kimi_k31_strict_env.py` (shared with the trainer
binding, item 39):

| Variable | Effect |
| --- | --- |
| `RL_KERNEL_KIMI_K31_STRICT=0\|1` | `1`: strict seams (default mode `strict`); `0`/unset: native model |
| `RL_KERNEL_KIMI_K31_IMPL=cuda\|triton` | operator family for KDA and SiTU (default `cuda`; the router has one CUDA profile); must match the trainer |
| `RL_KERNEL_KIMI_K31_READBACK_DIR=<dir>` | one JSON line per eager forward and rank in `sglang-gpu<device>-<pid>.jsonl` (below) |
| `RL_KERNEL_KIMI_K31_SGLANG_MODE=passthrough\|strict\|noop_control` | `passthrough`: package loaded, native model; `noop_control`: the negative control (below) |
| `RL_KERNEL_KIMI_K31_SGLANG_SEAMS=kda,router_top16,situ_glu` | diagnostic subset; a restricted run is not a gate run |
| `RL_KERNEL_KIMI_K31_SGLANG_CAPTURE_DIR=<dir>`, `..._CAPTURE_LIMIT=<n>` | save input and output of the first `n` calls per seam and forward kind for the offline recompute |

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

A readback line (`RL_KERNEL_KIMI_K31_READBACK_DIR`) holds, for the rank that wrote it:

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
the kernel would look like. Its ledger passes the strict verdict (only
`plugin.mode` says `noop_control`); the recompute must reject its captures.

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
| G2 ledger + provenance | every strict rank's last readback line: `ledger_verdict.ok`, graph and eager |
| G3 strict seams bitwise | 0 mismatched calls; calls present for every seam in prefill and decode, before and after the update, and KDA chunked-prefill continuation |
| G4 negative control | `noop_control` passes the ledger verdict as if it were strict, and its captures fail the recompute |
| G5 KDA state continuity | state entering each captured step == state the previous step of that layer and slot left |
| G6 strict graph == eager | solo series bitwise equal within the DSA window |

One trap the graph run caught: SGLang's merged MoE front keeps the router gate and the
shared gate/up weights as views into one buffer, and a weight update re-merges into
that same buffer so captured CUDA graphs keep valid pointers. Strict mode therefore
only switches the fused front off (its eligibility flags) and leaves the buffer in
place; dropping the buffer made the re-merge allocate a new one and the first decode
replay after an update read freed memory.

## Results

Pending the B200 run (filled in below).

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

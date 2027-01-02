# Inkling 2 Mini: strict SGLang rollout (CUDA)

RFC #736 row INK-54 (rollout side of the INK-56 strict worker). SGLang serves
Inkling 2 Mini with the shared strict model (`rl_engine.models.inkling2.strict`), so
the selected-token logprob SGLang returns is bitwise the logprob the trainer
recomputes with `forward_full` on the whole sequence. No SGLang or Miles source is
changed; the engine flags Miles passes stay as they are.

## Enable

```bash
export PYTHONPATH=<RL-Kernel checkout>:$PYTHONPATH
export SGLANG_EXTERNAL_MODEL_PACKAGE=rl_engine.integrations.engines.rollout.sglang.inkling2_strict
export RL_KERNEL_INKLING2_STRICT=1   # unset or 0: the package serves the native model
```

The variables are the ones the trainer binding reads (`RL_KERNEL_INKLING2_*`); Miles
copies them into its Ray runtime_env, and SGLang's scheduler processes inherit them.
In a Miles run the trainer binding's bootstrap directory
(`rl_engine/integrations/orchestrators/miles/titan_bootstrap`) is on `PYTHONPATH` too;
its `sitecustomize` sets `SGLANG_EXTERNAL_MODEL_PACKAGE` to this package whenever
`RL_KERNEL_INKLING2_STRICT=1` (an explicit value wins), so the strict arm needs only
`RL_KERNEL_INKLING2_STRICT=1` and the same command line as the native arm.

| Variable | Effect |
| --- | --- |
| `RL_KERNEL_INKLING2_ARITH=v1\|v2\|v3` | strict arithmetic contract, shared with the trainer (default `v2`); written into the environment when unset so the strict model runs the reported version |
| `RL_KERNEL_INKLING2_READBACK_DIR=<dir>` | one JSON line per forward (or graph replay) in `sglang-gpu<device>-<pid>.jsonl`: `t`, `side`, `arith`, `backends`, `kernels` (the strict model's kernel ids for the forward), `logprob`, `ptxas`, `logical_visits`, `complete`, `fallback_free`, `fallbacks`, `rows`, `graph_replay`; next to the trainer's `trainer-*.jsonl` |
| `RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH=1` | keep SGLang's decode CUDA graphs (v2/v3 only); decode runs the strict model's graph-capturable `forward_cached(..., decode=True)` |
| `RL_KERNEL_INKLING2_GEMM_BACKEND`, `..._ATTENTION_BACKEND`, `..._MOE_BACKEND` | diagnostic per-op overrides; such a run is never a gate run (listed as fallbacks) |
| `RL_KERNEL_INKLING2_SGLANG_MODE=passthrough` | load the package, serve the native model; with `--enable-return-routed-experts` it also returns the native routes |
| `RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS=<checkpoint dir>` | after the first load, compare every weight view with the checkpoint bits; refuse to serve on a mismatch |
| `RL_KERNEL_INKLING2_SGLANG_ROUTES_DIR=<dir>` | one file per eager forward: per request `rid`, positions and the `[rows, 48, 8]` routes (selection order) |
| `RL_KERNEL_INKLING2_SGLANG_CHECK_SLOTS=1` | debug: check every KV slot the strict model writes against SGLang's (host syncs; not with decode graphs) |
| `RL_KERNEL_INKLING2_SGLANG_CAPTURE_DIR=<dir>` | debug: per-visit residual captures of eager forwards, weight-view layout and process flags |

**ptxas.** On B200 the strict kernels' bits depend on the ptxas that assembles them
(ARITH v3: Triton's bundled ptxas and CUDA 13.0's differ from the first message-gated
visit). Importing `flashinfer.triton`, which SGLang does, points
`TRITON_PTXAS_BLACKWELL_PATH` at the system ptxas; the binding applies the same rule
when it builds the strict model (`env.pin_ptxas`, an explicit value wins), and so must
every other process whose results are compared with the engine (the trainer binding
does; the probes' recompute does). Readback lines record the ptxas used.

## What the package does

* `model.py`: `Inkling2LoopForConditionalGeneration` subclass (SGLang registers model
  classes by name). SGLang still builds, loads and updates its own parameters, and
  owns scheduling, paging and sampling. In strict mode the forward calls
  `StrictInkling2Model.forward_cached` instead of the native layers. Prefill CUDA
  graphs are switched off; decode CUDA graphs stay on only with
  `RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH=1` under v2/v3 (the graph-capturable
  decode) and are off otherwise (the v1 reference kernels cannot be captured).
* `weights.py`: the strict model reads SGLang's parameters by checkpoint name, as
  views. The six attention projections SGLang packs into `qkvr` are contiguous row
  ranges; AttnRes queries stay raw (SGLang scales a separate copy). Online updates
  (`update_weights_from_tensor`, `flattened_bucket`) write the same storages in place.
* `cache.py`: the strict cache protocol over SGLang's per-visit KV layers (sliding
  window visits in the SWA sub-pool) and per-visit conv-state rows. Every slot the
  forward writes is checked against SGLang's own `req_to_token` slots.
* `logprob.py`: logits for sampling come from the strict head; prefill
  `input_token_logprobs` and the sampled token's `next_token_logprobs` are replaced
  by the strict selected-token logprob (temperature 1; other temperatures are refused).
* `recorder.py`: the 48-visit routes from the strict gate and a per-forward evidence
  check (`logical_visits == 48`, `fallback_free`).
* `route_capture.py`: `--enable-return-routed-experts`. SGLang sizes its routed-experts
  capturer for the 24 physical layers and never fills it for this model, so natively every
  returned ID is 0. The package sizes it for the 48 logical visits and fills it, from the
  strict routes or, in passthrough mode, from the IDs the native router computes. A
  response then carries `[tokens - 1, 48, 8]` IDs in execution and selection order.
  Native expert parallelism above 1 is refused when SGLang splits the MoE rows.

* `parallel.py`: the supported tensor-parallel shape and the weights every rank keeps whole
  (next section).

Text, and images with `RL_KERNEL_INKLING2_IMAGES=1` on one GPU per engine
([image-text](inkling2-image-text.md)). No speculative decoding, no mixed prefill/decode chunks.

## Tensor parallelism

`--tp-size 2` or `4` (in Miles `--rollout-num-gpus-per-engine 2` or `4`) needs no other
flag. SGLang splits this model's attention by heads and its experts by ID over the same
ranks (EP = TP) and sizes the KV pool for one rank's heads; the strict model uses that split
in place. A floating-point sum across ranks would add in another order than one GPU does, so
there is none. Two exchanges per visit carry finished BF16 values:

| Exchange | What | Why it keeps the bits |
| --- | --- | --- |
| all-gather of the attention output of every head, in head order | before the output projection | a head does not depend on the heads beside it; each rank then runs the projection on the whole row |
| int32 all-reduce of the expert output of every `(token, slot)` | before the fixed-order combine | one rank computed the row and the others hold zero bits, so the integer sum is that rank's row |

Every rank keeps the token table, the LM head and the output projections whole and computes
all logits, so there is no logits gather and each rank samples the same token by itself. The
copies are made as the tensors pass through `load_weights`, so an online update refreshes
them together with SGLang's shard.

Refused at start: attention, MoE and whole-model data parallelism, pipeline and context
parallelism, and any EP size other than the TP size. SGLang refuses some of these itself, and on
SM100 it sets the EP size to the TP size for this model whatever `--ep-size` says. An online
update sends one payload per rank; `load_format=direct` updates stay refused.

`RL_KERNEL_INKLING2_SGLANG_CHECK_RANKS=1` is a diagnostic: after every sampled step it
compares the token ids and the returned logprobs across the ranks (synchronizes the host).
Readback lines carry `tp` (rank and size) and `ranks_compared` (how many token ids and
logprobs this rank has compared so far; 0 means nothing was checked), and every rank writes
its own file.

## Check

`scripts/inkling2_sglang_strict_check.py` runs inside the Miles image, on one GPU or, with
`--extra --tp-size N` at the end of `probe`, on N:

```bash
python scripts/inkling2_sglang_strict_check.py probe --mode strict --model <bf16 dir> \
  --rollout <miles dump>/rollout_data/0.pt --out strict.pt --log server.log \
  --n 16 --max-new-tokens 64 --tput-requests 16 --tput-tokens 64
python scripts/inkling2_sglang_strict_check.py recompute --probe strict.pt \
  --model <bf16 dir> --rollout <miles dump>/rollout_data/0.pt --out recompute.json
```

`probe` scores the dumped sequences (prefill, one request at a time and 16
concurrent), samples continuations (temperature 1, fixed `sampling_seed`, one at a
time and 16 concurrent), measures throughput, applies one Miles-style weight update
(pause, flush, `begin_weight_update`, a `flattened_bucket` update of five tensors
including a packed `qkvr` shard and an AttnRes query, `end_weight_update`, continue)
and repeats. `recompute` runs `forward_full` on every probed sequence (packed several
per call) and counts FP32 bit mismatches against what SGLang returned.

## Results at TP 1, 2 and 4, B200

Same image and weights as below. Each v2 / v3 row: 16 prompts (49,285 scored positions), 64
sampled tokens per prompt solo and 16 concurrent, before and after a weight update, 152,975
logprobs in all. v1 is slow: 4 prompts (so at most 4 concurrent) and 8 tokens, 33,460 logprobs.

| Strict arithmetic | Engine | Mismatches vs `forward_full`, TP2 | TP4 |
| --- | --- | --- | --- |
| v1 | eager | 0 | 0 |
| v1, 512-token chunked prefill | eager | 0 | 0 |
| v2 | eager | 0 | 0 |
| v2 | decode CUDA graph | 0 | 0 |
| v3 | eager | 0 | 0 |
| v3 | decode CUDA graph | 0 | 0 |

With the same prompts and seeds TP1, TP2 and TP4 return the same tokens and logprobs (v1 eager,
v2 and v3 with graphs), and TP1 returns the bits it returned before tensor parallelism was added.
In every run all ranks compared every sampled ID and logprob (up to 5,120 per rank) and recorded
the same routes.

Decode step in ms, v3 with decode CUDA graphs, against native SGLang with the same flags (memory
fraction 0.55, at most 64 running requests), diagnostics off, 129 tokens per request. Median over
8 / 4 / 3 runs at 1 / 16 / 64 concurrent requests:

| | 1 request | 16 | 64 | Weights per GPU |
| --- | --- | --- | --- | --- |
| strict TP1 | 10.6 | 16.6 | 22.3 | 49.3 GB |
| strict TP2 | 11.9 | 15.7 | 19.3 | 26.9 GB |
| strict TP4 | 11.9 | 14.5 | 16.9 | 14.8 GB |
| native TP1 | 8.5 | 14.9 | 21.0 | 48.6 GB |
| native TP2 | 7.5 | 11.0 | 14.7 | 25.2 GB |
| native TP4 | 7.5 | 9.1 | 11.8 | 13.0 GB |

A 2-step Miles run on 8×B200 (strict trainer, v3, four engines of 2 GPUs, decode CUDA graphs)
gave 0 mismatches between the trainer's recompute and the rollout logprobs over 1,485,294 tokens.
The digests of both weight syncs, the initial one and the one after step 0, matched the trainer's
on every rank of the four engines (text weights; SGLang does not report the vision tensors).

Strict tensor parallelism saves memory first: a single request is slower than on one GPU, and 64
concurrent requests take 0.87x (TP2) and 0.76x (TP4) of the TP1 step. H100 not run.

## Results, 1×B200 and 1×H100

SGLang `99f0be56` with the Miles partial-load patch (image `radixark/miles:inkling-2-mini`),
torch 2.14.1+cu130, Triton 3.8.0, the Miles engine flags, TP1, real Inkling-2-Mini bf16
weights. Strict model: #1029's head `258306da1`; binding `a7f27a938`. On B200 ptxas is
pinned on both sides as above; H100 (SM90) does not use it.

Each row: 16 prompts (49,285 scored positions), sampled continuations of 64 tokens
solo, 16 concurrent and in a 16-request throughput batch, before and after a Miles-style
weight update; every set compared with the strict model's `forward_full` recompute.

| Strict arithmetic | Engine | FP32 bit mismatches vs `forward_full` | Gen tok/s 16 × 64, B200 | Gen tok/s 16 × 64, H100 |
| --- | --- | --- | --- | --- |
| v1 (det GEMM, reference attention / MoE) | eager | 0 | 8.2 | 6.0 |
| v1, 512-token chunked prefill (4 prompts) | eager | 0 | 3.4 | 2.9 |
| v2 (tensor-core GEMM, Triton attention / MoE) | eager | 0 | 104 | 65 |
| v2 | decode CUDA graph (2,205 replays) | 0 | 293 | 251 |
| v3 (v2 + fused tree norms, full-table LM-head logprob) | eager | 0 | 124 | 78 |
| v3 | decode CUDA graph (2,205 replays) | 0 | 398 | 317 |
| native SGLang (same flags, same workload) | decode CUDA graph | – | 909 | 521 |

Each run records one set of kernel ids, the same on both GPUs (only the ptxas field
differs): under v1 the reference attention / MoE and
`det_gemm_fp32[64x64x32,no-split-k,ieee]`; under v2/v3
`inkling2_attention[ebbf10913,…]`, `inkling2_moe[d6038218e,…]+…+bf16-experts=torch._grouped_mm[cutlass,no-split-k]`
and `inkling2_rowwise_tc_gemm[…]+bf16-fwd-dx=torch._grouped_mm[cutlass,no-split-k]`.
The graph runs record the same ids as the eager runs.

Also 0 bit mismatches on both GPUs: strict solo vs 16 concurrent (prefill and
sampling, all rows). Passthrough mode matches native SGLang bitwise on single requests.
Every strict forward recorded 48 visits, fallback-free, with the staged `arith`; 694
weight views equal the checkpoint after load. An earlier 1×B200 round (strict model
`22e79b61e`, v1) also gave 0 bit mismatches on 4K and 32K-token documents,
128/512-token chunks and unrelated-row replacement (INK-34/71).

Two engine-specific effects found on the way, both handled in the binding: SGLang's
weight loaders write `param.data.copy_`, a new tensor object, so caches keyed on a
weight's version counter would go stale (the binding bumps its views' versions after
each update); and the ptxas choice above.

## Long contexts, 1×B200

Real Inkling-2-Mini bf16 weights, same image as above. H100 not run. Training at these
lengths not run.

Strict model at 1,048,576 tokens, one sequence unless noted, 0 differing bits in every
comparison:

| Compared | v2 | v3 |
| --- | --- | --- |
| Chunked prefill 8192 == 4096 (last 32 tokens decoded) == 12288 | yes | yes |
| Two packed 524,288-token sequences == each alone | yes | yes |
| Prefill seconds, 8192-token chunks | 194 | 191 |
| Median decode step, ms | 159 | 151 |
| Peak allocated memory, 8192-token chunks, GiB | 84.0 | 83.6 |

`forward_full` (the training layout, no autograd) equals chunked prefill bit for bit up
to 524,288 packed rows (peak 151 GiB under v2, 149 GiB under v3; v2 needed
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). A 1,048,576-row `forward_full`
does not fit on the card, and rows above 524,288 are not verified.

Strict SGLang server (ARITH v3, decode CUDA graphs, context length 1,048,576, chunked
prefill 2048, `--swa-full-tokens-ratio 0.05`, `--mem-fraction-static 0.75`), every input
logprob and 8 sampled tokens recomputed by the strict model in 8192-token chunks:

| Prompt tokens | Differing bits | Prefill seconds per request | Recompute peak, GiB |
| --- | --- | --- | --- |
| 262,144 | 0 | 51 | 59.6 |
| 1,048,000 | 0 | 218 | 83.6 |

At 1,048,000 tokens the server held 49 GB of weights and 35 GB of KV cache.

# DSv4.1 ROCm model: serving interface for M4 (hand-off to the model operator line)

Status (2026-12-03): **open**, owned by the model operator line (roadmap M2 #4 "SWA window
cache, correct across pages" and #9 "attention state and run modes", M1 #3 Engram at chunked
prefill / packing). M4 (the MoE and integration line) waits on it. Companion to
[`dsv41-rocm-batch-invariance.md`](dsv41-rocm-batch-invariance.md).

## Why M4 is blocked

M4 follows the CUDA release (main's `docs/architecture/dsv41-design.md`, section 10): vLLM
keeps only its scheduler, KV allocation and attention metadata, and runs every computation as
the RL-Kernel model; verl trains through the RL-Kernel engine on packed micro-batches. The
CUDA model was built for that. The branch's ROCm model
(`rl_engine/models/deepseek_v41/model.py`, `DeepSeekV41TextModel`) is a lock-step dense model:

| What M4 needs | ROCm model today |
| :--- | :--- |
| Requests of different lengths in one step; chunked prefill; prefill and decode mixed (continuous batching) | `[B, S]` input, every request at the same position; prefill once, then decode one token per step for the whole batch (`ValueError` otherwise) |
| Packed training micro-batches (`[T]` tokens over `R` requests) | Padding masks rejected ("arbitrary padding masks are unsupported") |
| Caches owned by the engine, paged by block tables, one row per request | Dense per-batch tensors owned by each layer (`attn.window` ring of 128 rows, `compressed`, `index_keys`, compressor state), allocated at prefill for the batch, grown by concatenation at decode, cleared by `reset()` |
| Cross-layer state (KV source, index selection, candidates) per request | A per-forward `state` dict over the whole batch |
| A decode step capturable in a graph: no host reads, shapes fixed per bucket | `start_pos` is a Python int that changes every step and drives host branches |

Without these, T3 (engine cache layout), T4 (decode graphs), T6 (vLLM ROCm plugin) and T7
(verl engine) have nothing to bind to.

## What the CUDA release has (the interface to match)

On main, `rl_engine/models/deepseek_v41/{model,attention}.py` and
`rl_engine/models/deepseek_v4/attention.py`:

- **`Dsv41Batch`**: one step's token layout, built on the host, every size a host integer:
  `positions` int64 `[T]`, `token_req` int64 `[T]`, `seq_lens` int32 `[R]` (length after the
  step), `query_lens` int32 `[R]`, `gather_lens`, `decode`, `max_gather`, and per ratio the
  packed compressed entries. `Dsv41Batch.from_lens(seq_lens, query_lens, window)` builds it;
  `decode_static` rebuilds a decode layout on the device for graphs.
- **`LayerCaches`**: one layer's paged caches, block tables `[R, blocks]` int32: `swa`
  (uint8, one FP8 row per token), `kv` / `idx_k` (compressed KV and indexer K, owned by the KV
  source and aliased by the other layers of its group), `state` (FP32 ratio-2 compressor
  state), `extra` (block sizes). `Dsv41Model.new_caches(requests, max_len)` allocates them
  for tests and training.
- **`Dsv41Model.forward_batch(input_ids [T], batch, caches, *, engram_windows | engram_rows)`**
  returns the final hidden `[T, H]`; `forward_train` is the same under autograd, byte-equal
  to it on full-prefill batches.
- Every row's bytes depend only on its own request (the indexer logits of a prefill are
  gathered into request-local rows before the candidate mask and the top-k), so prefill,
  chunked prefill and decode run one selector.

The M4 code on main that consumes this, for reference: `rl_engine/integrations/dsv41/`
(`engine_caches.py` maps vLLM's paged caches onto `LayerCaches`; `decode_graphs.py` captures
`forward_batch` per padded request count; `vllm_model.py`, `vllm_worker.py`).

## Request to the model operator line

1. A varlen entry point on the ROCm model with the same shape as the CUDA one: tokens `[T]`
   grouped by request, a host-built batch layout (`seq_lens`, `query_lens`, `positions`),
   and per-layer paged caches passed in, not owned by the layers. Matching main's names
   (`Dsv41Batch`, `LayerCaches`, `forward_batch`, `forward_train`) lets the M4 code follow
   main's closely; the ROCm versions must live on ROCm paths (see
   [`dsv41-rocm-merge-notes.md`](dsv41-rocm-merge-notes.md)).
2. Chunked prefill and mixed prefill/decode steps, byte-equal to running each request alone
   (this and the batch-invariance fix are the same acceptance test).
3. The SWA window, compressed KV, indexer K and ratio-2 compressor state in paged caches,
   correct across block boundaries (roadmap #4, #6).
4. Cross-layer shared state per request (roadmap #9); Engram hashes at chunk boundaries from
   the request's lookback tokens (roadmap #3; main's `engine_caches.engram_windows`).
5. A decode step that reads nothing back to the host, so it can be captured in a HIP graph
   (roadmap #20).
6. A training forward on packed micro-batches, byte-equal to the varlen inference forward.

## What M4 does in the meantime

M3 validation on MI300X: the multi-GPU expert-parallel check
(`scripts/check_dsv41_moe_ep_rocm.py`) and EP8 coverage in the simulated test. T3, T4, T6
and T7 start when items 1 to 5 land; the layerwise gate and the end-to-end check also need
the batch-invariance fix.

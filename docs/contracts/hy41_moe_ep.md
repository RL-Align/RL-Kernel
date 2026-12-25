# Hy4.1-flash expert parallelism (RFC #1408 slice 30a)

512 routed experts, Top-16, latent width 1536, EP size 1, 2, 4, 8, 16 or 32.

| Part | Where |
| --- | --- |
| Ownership checks, layer, EP1 baseline | `rl_engine/models/hy41_flash/moe_ep.py` |
| Expert interface and REFERENCE experts | `rl_engine/models/hy41_flash/reference_experts.py` |
| Routing plan, all-to-all, handshakes (shared) | `rl_engine/distributed/ep/` |
| Top-16 plan and FP32 fan-in (slices 17b, 17c) | `rl_engine/kernels/ops/*/moe/hy41_route_plan.py` |
| CPU tests | `tests/distributed/ep/test_hy41_moe_ep.py`, `tests/models/hy41_flash/` |
| Multi-rank check | `scripts/check_hy41_moe_ep.py` |

Input is the latent after `pre_expert_proj` (BF16), the router's ids and FP32 weights. Output is
the FP32 sum before `post_expert_proj`. The router, both projections, the shared expert,
`combine_output_norm` and Engram ownership (30b) are outside this slice.

## What is fixed

- **Ownership.** `contiguous_placement(R)` puts expert `e` on rank `e // (512 / R)`. Another map is
  allowed if every expert has exactly one owner. The result does not depend on the map.
- **Row order on an owner.** `(expert, global token, slot)`. Global token ids are rank-major, so this
  is the EP1 order, and each expert gets one contiguous segment.
- **Transport.** Bytes only. Each slot comes back as its own row and nothing is summed on the way.
- **Fan-in.** On the token's home rank, in FP32, ascending slot. The caller casts afterwards.
- **Backward.** It uses the saved forward route and does not route again. `dout` goes to the owners as
  token rows. `dx` and `dp_s` come back one row per slot, and `dx` takes the same FP32 fan-in. A
  forward context can be used once.

With row-local experts, output, `dx`, `dweights` and expert ids are bitwise equal to EP1 for every
EP size and token split, including empty ranks and a 0-token batch.

## What an expert kernel must provide

`Hy41ExpertCompute`: rows arrive expert-major with `expert_offsets`; `p_s` is applied once, inside the
expert; each output row depends only on its own input row, `p_s` and expert.

The last rule matters because the EP size decides which experts share a kernel call. One expert's rows
are always together on its owner, so a kernel that runs experts one at a time stays equal to EP1 for a
fixed global batch even if it breaks the rule, but it still changes with the batch. The EP1 comparison
therefore does not prove that a kernel is row-local; test that separately. CPU `torch.matmul` breaks
the rule, and so does CPU `torch.sigmoid` in the scalar tail of its vectorized loop.

`Hy41ReferenceExperts` is a slow PyTorch REFERENCE with frozen BF16 weights, asymmetric Clamp-SwiGLU
and no weight gradient. Its timings say nothing about a real expert kernel.

## What is refused

Every rank raises, so none is left waiting in a collective.

| Problem | Detected by | Error |
| --- | --- | --- |
| Expert without an owner, or with two | construction | `missing_owner`, `duplicate_owner` |
| Ranks with different maps or EP sizes | construction | `ownership_mismatch`, `ep_size_mismatch` |
| A rank holds another rank's experts | construction | `holder_is_not_owner` |
| Duplicate, missing or non-Top-16 router ids | forward, before any row moves | 17b id checks |
| Duplicate, lost or reordered row on the wire | received metadata, `strict` echo | `EpExchangeError` |
| Rows not grouped by expert | before the expert kernel | `rows_not_expert_major` |
| Reused forward context | backward | `stale_context` |

After a failed exchange the layer refuses further work.

An expert kernel that returns correct rows in the wrong order cannot be seen from the metadata. Only
the comparison with EP1 finds it.

## Comparing results

Compare the FP32 sums, never the values after a BF16 cast. Summing in expert-id order instead of slot
order changes many FP32 gradient sums and almost none of the BF16 values. The BF16 forward rows sum
nearly exactly in FP32, so the forward output alone is a weak detector; the gradient is the sensitive one.

## Reuse

The shared `rl_engine/distributed/ep` plan and exchange are used unchanged. The Kimi-K3.1 EP layer has
its own dispatcher for the same job, so it was not ported. Three ideas come from it: every rank compares
ownership before any row moves, rows must be expert-major, and results are compared in FP32.
`Hy41AllToAll` adds CUDA NCCL and CPU gloo, because the shared transport accepts only ROCm RCCL.

Megatron-LM's `moe_ep_invariant_combine` also gives the same bytes at every power-of-two EP size. It
sums over a fixed tree of expert ids, while RFC #1408 fixes ascending slot order, so the two differ in
low FP32 bits. Its tree would allow one partial sum per owner on the wire instead of one row per slot.

## Status

Fixture-level only, with synthetic inputs and REFERENCE experts. The strict-chain rerun waits for RFC
row 46.

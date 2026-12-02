# P6 T03 Fixed-order Routed Combine

This page documents the T03 reference for the DSV4 routed-expert combine boundary:
six canonical slot rows per token are added in FP32 in fixed slot order 0→5.
It builds on the P6 start kit and T05 at
`080655e7b9baacce9871e1e2a17adc5b72f3e9bb` and follows the proposed profile
`p6.synthetic-bf16.v1` (schema `p6-start-kit.v1`).

T03 is a scalar CPU and PyTorch reference. T04, T05, T07 and T08 use it as a byte
oracle. It is not a production kernel, registers no provider, and makes no
performance claim. It covers the forward routed sum only: the shared/residual merge
is T04, the fused production path is T05, and backward is T06.

## Purpose and arithmetic

Each token has six canonical slot rows `r0..r5` (already weighted upstream, already
un-permuted by T02) and a six-entry valid mask. The routed row is

```text
routed = (((((r0 + r1) + r2) + r3) + r4) + r5)
```

with these rules:

- Every addition is one FP32 round-to-nearest-even add, element by element.
- The order is the slot index, never the packed or arrival order of the rows.
- An invalid slot is skipped. It does not take part in any addition.
- The first valid slot is copied, not added to zero, so a leading `-0.0` is preserved.
- A token with no valid slot produces `+0.0`.
- There is no intermediate rounding to BF16. The BF16 downcast belongs to T04/T05.

The order matters because FP32 addition is not associative. With slot values
`2**24, 1, 1, 1, 1, 0` the fixed order gives `16777216`, while adding the same values
in reverse gives `16777220`.

## Backends and dispatch

| Backend | Entry point | Status |
| --- | --- | --- |
| Scalar CPU | `rl_engine.p6.routed_combine.fixed_order_combine_cpu` | Reference |
| PyTorch, CPU device | `rl_engine.p6.routed_combine.fixed_order_combine_torch` | Reference, byte-equal to scalar CPU |
| PyTorch, CUDA device | Same function with `device=` | Not exercised in this change |
| Triton / production | None | Owned by T05 |

There is no fallback. Any failed check raises `ContractError` with a frozen status
code and nothing is returned. `fixed_order_combine_torch` imports PyTorch lazily and
raises `UNSUPPORTED_CAPABILITY` when it is not installed.

`rl_engine.p6.reference.fixed_order_combine_fwd` keeps its signature and now
delegates to `fixed_order_combine_cpu`. The frozen start-kit recordings for this
operator are unchanged.

## Inputs and outputs

```python
fixed_order_combine_cpu(plan, canonical_rows, context)
fixed_order_combine_torch(plan, canonical_rows, context, *, device="cpu")
global_order_oracle(plan, canonical_rows, context)
```

| Name | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `plan` | — | `CombinePlan` | Must validate against `context` |
| `canonical_rows` | `[T,6,H]` | FP32 | Nested lists, or for the torch entry an FP32 tensor with any strides |
| `routed` | `[T,H]` | FP32 | Nested lists (CPU) or a tensor on `device` (torch) |
| `routed_fp32` | `[T,H]` | hex string | Little-endian, row-major |
| `slot_partials_fp32` | 6 × `[T,H]` | hex strings | Running sum after each slot, same layout |

Every element of an invalid slot must be bitwise `+0.0`. Active values must be
finite, normal FP32 values. `T = 0` is accepted and returns empty results.

Both entry points return a dict with `routed`, `routed_fp32`, `slot_partials_fp32`,
`order_hash` and `boundaries`. Inputs are never modified.

`global_order_oracle` returns `{global_token_id: routed_fp32_hex}` computed by the
CPU reference. It is the per-token oracle for batch-composition and EP-layout checks.

## Usage

```python
from rl_engine.p6.contract import CombinePlan
from rl_engine.p6.routed_combine import fixed_order_combine_cpu, fixed_order_combine_torch
from rl_engine.p6.routed_combine_fixtures import load_t03_golden

case = load_t03_golden()["payload"]["cases"][0]
plan = CombinePlan.from_dict(case["plan"])
rows = case["canonical_rows"]

cpu = fixed_order_combine_cpu(plan, rows, plan.context)
ref = fixed_order_combine_torch(plan, rows, plan.context)

assert cpu["routed_fp32"] == ref["routed_fp32"] == case["expected"]["routed_fp32"]
assert cpu["slot_partials_fp32"] == ref["slot_partials_fp32"]
```

## Accuracy

Acceptance is exact byte equality, not a tolerance. The scalar CPU result, the
PyTorch result, the frozen start-kit recordings and the T03 golden file must agree
on every byte of `routed_fp32` and of all six slot partials. Signed zeros are
compared as bytes.

## Debug boundaries and order hash

Each call returns six boundary records, one per slot, under schema
`p6-t03-combine-boundary.v1`. A record describes the running sum after that slot.
It stores a digest of the bytes and never the bytes themselves.

| Field | Meaning |
| --- | --- |
| `schema` | `p6-t03-combine-boundary.v1` |
| `key` | `P6.combine.after_slot_{s}` for `s` in 0..5 |
| `legacy_boundary` | `M8.slot_sum`, the name used by the start-kit contract |
| `slot`, `event_index` | Slot index; the records are emitted in slot order |
| `phase` | `forward` |
| `run_id`, `microbatch_id`, `forward_id`, `checkpoint_id` | Copied from the plan context |
| `plan_fingerprint`, `order_hash` | Copied from the plan |
| `route_ref`, `exchange_ref` | Copied from the plan |
| `global_token_ids` | Token ids in plan order |
| `rank_coordinate` | `{"ep_rank": 0, "ep_size": 1}`; the reference is single-rank |
| `dtype`, `shape`, `layout`, `byte_order` | `fp32`, `[T,H]`, `row-major-contiguous`, `little-endian` |
| `provider` | `t03-scalar-cpu-reference` or `t03-torch-reference` |
| `profile` | `p6.synthetic-bf16.v1` |
| `payload_digest` | `digest(partial_hex)` for this slot |
| `digest_method` | `sha256(canonical_json(hex))` |
| `checksum` | Digest of the record without `checksum` |

For the same inputs the CPU and PyTorch records have the same `payload_digest`.
Their `checksum` differs because `provider` differs.

`order_hash` is `plan.order_hash`. It depends on the token ids, the valid masks and
the policy, and does not depend on the arrival order of packed rows. T03 does not
define a second hash.

This record layout is proposed by T03 and is subject to T01 final review.

### Note for EP partitioning (T08)

Summing a subset of slots on one rank and adding the subtotals later changes the
bytes. For slot values `2**24, 1, 1, 1, 1, 0`:

| Evaluation | Result |
| --- | --- |
| Global order, slot 0→5 | `16777216` |
| Pre-sum slots {0,1} and {2,3,4,5}, then add | `16777220` |
| Pre-sum slots {0,1,2} and {3,4,5}, then add | `16777218` |

Only the global slot order is conformant.

## Rejected inputs

| Condition | Status |
| --- | --- |
| Wrong `run_id` or `checkpoint_id` in the context | `STALE_RUN_METADATA` |
| `policy_hash` does not match the frozen policy | `SCHEMA_MISMATCH` |
| Duplicate, missing or out-of-range slot in `inverse_map` | `INVALID_DISCRETE_PLAN` |
| Wrong token row count, slot count or hidden width | `UNSUPPORTED_GEOMETRY` |
| A value that is not a number (string, bool) | `SCHEMA_MISMATCH` |
| NaN or infinity in an active slot, or a partial sum that overflows | `NON_FINITE` |
| Any nonzero bit pattern in an invalid slot, including `-0.0` and NaN | `INVALID_DISCRETE_PLAN` |
| Subnormal active input or subnormal partial sum | `UNSUPPORTED_CAPABILITY` |
| Torch tensor that is not FP32 (BF16, FP16, FP64) | `DTYPE_MISMATCH` |

Identity and geometry are checked before any arithmetic.

## Known unsupported capabilities

- Subnormal inputs and subnormal intermediate sums.
- Non-FP32 tensor inputs. BF16 rows must be widened by the caller.
- BF16 output and the shared/residual merge (T04, T05).
- Backward (T06).
- Production provider registration and autograd integration.
- CUDA execution of the PyTorch reference has not been run for this change.
- Performance is not measured and not certified.

## Fixtures and tests

The golden file is `tests/p6/data/t03-combine.v1.json`, generated by
`rl_engine.p6.routed_combine_fixtures.make_t03_golden`. It contains synthetic data
only. Its `payload_sha256` is
`21802c81fc2f81b4f62caa0bb01a5928f74dfa5e8d0d916dc7bdba513423606e`.

| Case id | What it distinguishes |
| --- | --- |
| `P6-F-ORDER-t03-non-assoc-order.v1` | Reversed or arrival-order summation |
| `P6-F-ORDER-t03-per-slot-bf16.v1` | Rounding to BF16 after each slot |
| `P6-F-ORDER-t03-half-ulp.v1` | Ties-to-even at half an ulp; reversed order |
| `P6-F-ORDER-t03-signed-zero.v1` | Zero-initialised accumulators and generic sums that lose `-0.0` |
| `P6-F-ORDER-t03-extreme.v1` | Alternating magnitudes near the FP32 limit; many other summation orders overflow or differ |
| `P6-F-SLOT-t03-all-masks.v1` | All 64 valid-mask combinations |

| Negative case id | Expected status |
| --- | --- |
| `P6-F-ORDER-t03-neg-active-nan.v1` | `NON_FINITE` |
| `P6-F-ORDER-t03-neg-active-inf.v1` | `NON_FINITE` |
| `P6-F-ORDER-t03-neg-overflow.v1` | `NON_FINITE` |
| `P6-F-ORDER-t03-neg-subnormal-input.v1` | `UNSUPPORTED_CAPABILITY` |
| `P6-F-ORDER-t03-neg-subnormal-intermediate.v1` | `UNSUPPORTED_CAPABILITY` |
| `P6-F-SLOT-t03-neg-leak-one.v1` | `INVALID_DISCRETE_PLAN` |
| `P6-F-SLOT-t03-neg-leak-negative-zero.v1` | `INVALID_DISCRETE_PLAN` |
| `P6-F-SLOT-t03-neg-leak-nan.v1` | `INVALID_DISCRETE_PLAN` |

Run the tests from the repository root:

```bash
python -m pytest tests/p6/test_routed_combine.py -q
python -m pytest tests/p6 -q
```

`tests/p6/test_routed_combine.py` checks:

- the CPU reference against the frozen start-kit recordings and the T03 golden file,
  and that the golden file regenerates byte-for-byte;
- CPU and PyTorch byte equality for list, contiguous and non-contiguous inputs;
- the boundary records, their digests and checksums;
- invariance under packed-row arrival order, padding rows and batch composition;
- that deliberately wrong implementations (reversed order, per-slot BF16 rounding,
  zero-initialised accumulator, arrival-order sum, `torch.sum`) produce different
  bytes on at least one fixture;
- the eight negative fixtures on both the CPU and the PyTorch entry point, the
  identity and geometry rejections on the CPU entry point, and the dtype rejection
  on the PyTorch entry point;
- that the reference source contains no generic reduction call.

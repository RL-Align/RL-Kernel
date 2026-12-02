# SPDX-License-Identifier: Apache-2.0
"""T03 fixed-order routed combine reference: slot 0->5, FP32, first-valid copy."""

from .contract import CombinePlan, Context, ContractError, digest, require, PROFILE
from .oracle import add, f32_bits, matrix, matrix_hex
from .torch_reference import tensor_hex

SLOT_ORDER = (0, 1, 2, 3, 4, 5)
BOUNDARY_SCHEMA = "p6-t03-combine-boundary.v1"
BOUNDARY_KEYS = tuple(f"P6.combine.after_slot_{s}" for s in SLOT_ORDER)
CPU_PROVIDER = "t03-scalar-cpu-reference"
TORCH_PROVIDER = "t03-torch-reference"
FORBIDDEN_TOKENS = (".sum(", "scatter", "index_add", "atomic", "reduce(")


def _is_positive_zero(x):
    return type(x) in (int, float) and x == 0 and f32_bits(x) == 0


def check_slot_gate(plan: CombinePlan, canonical_rows, context: Context):
    """Validate a combine call before any arithmetic.

    Order: identity and discrete plan (``plan.validate``), token row count, then per
    token the 6-slot / hidden-width geometry and that every invalid slot is bitwise
    +0.0, and finally FP32 numerics of the active slots.

    Returns ``(values[T][6][H], valid_slots[T][6])``.
    """

    # 1. identity / discrete plan
    plan.validate(context)

    # 2. token count
    require(
        type(canonical_rows) in (list, tuple) and len(canonical_rows) == len(plan.token_ids),
        "UNSUPPORTED_GEOMETRY",
        "token rows",
    )

    # 3. per row: geometry first, then invalid/overflow leak
    for token, slots, mask in zip(plan.token_ids, canonical_rows, plan.valid_slots, strict=True):
        require(
            type(slots) in (list, tuple) and len(slots) == 6,
            "UNSUPPORTED_GEOMETRY",
            f"tokens={token} slots",
        )
        for slot in SLOT_ORDER:
            row = slots[slot]
            require(
                type(row) in (list, tuple) and len(row) == plan.hidden_size,
                "UNSUPPORTED_GEOMETRY",
                f"tokens={token} slot={slot} hidden",
            )
            if mask[slot]:
                continue
            require(
                all(_is_positive_zero(x) for x in row),
                "INVALID_DISCRETE_PLAN",
                f"invalid/overflow leak token={token} slot={slot}",
            )

    # 4. numerics for active rows
    values = [
        matrix(slots, 6, plan.hidden_size, "fp32", "canonical", mask)
        for slots, mask in zip(canonical_rows, plan.valid_slots, strict=True)
    ]

    return values, plan.valid_slots


def _step(acc: list, seen: bool, row: list, valid: bool):
    """Apply one slot to the accumulator and return ``(acc, seen)``.

    An invalid slot leaves the accumulator unchanged. The first valid slot is copied
    (so -0.0 is preserved); later valid slots are added element-wise in FP32.
    """

    if not valid:
        return (acc, seen)
    elif not seen:
        return (list(row), True)
    return ([add(a, b) for a, b in zip(acc, row, strict=True)], True)


def fixed_order_combine_cpu(plan, canonical_rows, context, *, provider=CPU_PROVIDER):
    """Scalar CPU reference: combine six canonical slot rows per token in slot order 0..5.

    Each token runs six explicit ``_step`` calls; a token with no valid slot yields +0.0.
    Returns ``routed``, ``routed_fp32``, ``slot_partials_fp32`` (one hex string per slot),
    ``order_hash`` and ``boundaries``.
    """

    values, masks = check_slot_gate(plan, canonical_rows, context)

    h = plan.hidden_size
    routed = []
    token_partials = []
    for v, m in zip(values, masks, strict=True):
        acc = [0.0] * h
        seen = False
        snaps = []
        acc, seen = _step(acc, seen, v[0], m[0])
        snaps.append(acc)
        acc, seen = _step(acc, seen, v[1], m[1])
        snaps.append(acc)
        acc, seen = _step(acc, seen, v[2], m[2])
        snaps.append(acc)
        acc, seen = _step(acc, seen, v[3], m[3])
        snaps.append(acc)
        acc, seen = _step(acc, seen, v[4], m[4])
        snaps.append(acc)
        acc, seen = _step(acc, seen, v[5], m[5])
        snaps.append(acc)
        routed.append(acc)
        token_partials.append(snaps)

    partials_hex = [
        matrix_hex([token_partials[t][s] for t in range(len(routed))]) for s in SLOT_ORDER
    ]

    return {
        "routed": routed,
        "routed_fp32": matrix_hex(routed),
        "slot_partials_fp32": partials_hex,
        "order_hash": plan.order_hash,
        "boundaries": boundary_records(plan, partials_hex, provider=provider),
    }


def fixed_order_combine_torch(plan, canonical_rows, context, *, device="cpu"):
    """Torch reference with the same bytes as ``fixed_order_combine_cpu``.

    Accepts nested lists or an FP32 tensor of shape ``[T, 6, H]`` (any strides). Inputs
    are validated on the host with ``check_slot_gate``; the combine is six explicit
    ``torch.where`` steps in slot order 0..5 with no generic reduction. Every partial
    must be finite and free of subnormals. Boundaries use ``TORCH_PROVIDER``.
    """

    try:
        import torch
    except ImportError as exc:
        raise ContractError("UNSUPPORTED_CAPABILITY", "torch not installed") from exc

    n, h = len(plan.token_ids), plan.hidden_size
    device = torch.device(device)

    if isinstance(canonical_rows, torch.Tensor):
        require(
            canonical_rows.dtype == torch.float32,
            "DTYPE_MISMATCH",
            f"canonical rows dtype={canonical_rows.dtype}",
        )
        host_rows = canonical_rows.detach().cpu().tolist()
        rows = canonical_rows.detach().to(device)
    else:
        host_rows = canonical_rows
        rows = None

    values, masks = check_slot_gate(plan, host_rows, context)
    if rows is None:
        rows = torch.tensor(values, dtype=torch.float32, device=device).reshape(n, 6, h)

    valid = torch.tensor(masks, dtype=torch.bool, device=device).reshape(n, 6, 1)

    def step(acc, seen, s):
        x = rows[:, s, :]
        v = valid[:, s]
        nxt = torch.where(seen, acc + x, x)
        return torch.where(v, nxt, acc), seen | v

    acc = torch.zeros(n, h, dtype=torch.float32, device=device)
    seen = torch.zeros(n, 1, dtype=torch.bool, device=device)
    partials = []

    acc, seen = step(acc, seen, 0)
    partials.append(acc.clone())
    acc, seen = step(acc, seen, 1)
    partials.append(acc.clone())
    acc, seen = step(acc, seen, 2)
    partials.append(acc.clone())
    acc, seen = step(acc, seen, 3)
    partials.append(acc.clone())
    acc, seen = step(acc, seen, 4)
    partials.append(acc.clone())
    acc, seen = step(acc, seen, 5)
    partials.append(acc.clone())

    for s, p in zip(SLOT_ORDER, partials, strict=True):
        require(
            bool(torch.isfinite(p).all()),
            "NON_FINITE",
            f"slot={s} partial",
        )
        subnormal = (p != 0) & (p.abs() < 2.0**-126)
        require(
            not bool(subnormal.any()),
            "UNSUPPORTED_CAPABILITY",
            f"slot={s} subnormal partial",
        )

    partials_hex = [tensor_hex(p) for p in partials]
    return {
        "routed": acc,
        "routed_fp32": tensor_hex(acc),
        "slot_partials_fp32": partials_hex,
        "order_hash": plan.order_hash,
        "boundaries": boundary_records(plan, partials_hex, provider=TORCH_PROVIDER),
    }


def boundary_records(plan, partials_hex, *, provider):
    """Build the six ``P6.combine.after_slot_{s}`` boundary records (legacy ``M8.slot_sum``).

    Each record stores only ``payload_digest = digest(partial_hex)``, never the raw bytes,
    and ends with a ``checksum`` over the rest of the record.
    """

    n, h = len(plan.token_ids), plan.hidden_size

    require(
        type(partials_hex) in (list, tuple) and len(partials_hex) == 6,
        "INCOMPLETE_ARTIFACT",
        "six partials",
    )
    for s in SLOT_ORDER:
        require(
            type(partials_hex[s]) is str and len(partials_hex[s]) == n * h * 8,
            "UNSUPPORTED_GEOMETRY",
            f"slot={s} partial bytes",
        )
    common = {
        "schema": BOUNDARY_SCHEMA,
        "legacy_boundary": "M8.slot_sum",
        "phase": "forward",
        "run_id": plan.context.run_id,
        "microbatch_id": plan.context.microbatch_id,
        "forward_id": plan.context.forward_id,
        "checkpoint_id": plan.context.checkpoint_id,
        "plan_fingerprint": plan.fingerprint,
        "order_hash": plan.order_hash,
        "route_ref": list(plan.route_ref),
        "exchange_ref": list(plan.exchange_ref),
        "global_token_ids": list(plan.token_ids),
        "rank_coordinate": {"ep_rank": 0, "ep_size": 1},
        "dtype": "fp32",
        "shape": [n, h],
        "layout": "row-major-contiguous",
        "byte_order": "little-endian",
        "provider": provider,
        "profile": PROFILE,
    }

    records = []
    for s in SLOT_ORDER:
        record = {
            **common,
            "key": BOUNDARY_KEYS[s],
            "slot": s,
            "event_index": s,
            "payload_digest": digest(partials_hex[s]),
            "digest_method": "sha256(canonical_json(hex))",
        }
        record["checksum"] = digest(record)
        records.append(record)
    return records


def global_order_oracle(plan, canonical_rows, context):
    """Map each global token id to its routed FP32 hex, computed by the CPU reference.

    Used to check that results do not depend on batch composition or EP layout.
    """

    out = fixed_order_combine_cpu(plan, canonical_rows, context)
    width = plan.hidden_size * 8
    routed_hex = out["routed_fp32"]
    return {
        token: routed_hex[i * width : (i + 1) * width] for i, token in enumerate(plan.token_ids)
    }

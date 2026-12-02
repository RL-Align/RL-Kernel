# SPDX-License-Identifier: Apache-2.0
"""Synthetic T03 fixtures: hand-derived expectations, cross-checked by the T01 oracle."""

import copy
from pathlib import Path

from .contract import POLICY, SCHEMA, CombinePlan, Context, digest, require
from .fixtures import load_golden
from .oracle import f32_bits, forward
from .routed_combine import fixed_order_combine_cpu

T03_GOLDEN = Path(__file__).resolve().parents[2] / "tests/p6/data/t03-combine.v1.json"
ALL = (True,) * 6


def _plan(name, masks, h):
    """Identity-ordered plan (no shuffle, no padding) for arbitrary masks."""
    tokens = tuple(2**40 + i for i in range(len(masks)))
    masks = tuple(tuple(bool(v) for v in m) for m in masks)
    keys = tuple((t, s, True) for t, m in zip(tokens, masks, strict=True) for s in range(6) if m[s])
    context = Context("synthetic-run", "microbatch-0", name + "-forward", "synthetic-checkpoint")
    plan = CombinePlan(
        SCHEMA,
        context,
        ("synthetic-route.draft.v1", digest([tokens, masks])),
        ("synthetic-exchange.draft.v1", digest(keys)),
        tokens,
        masks,
        keys,
        h,
        "synthetic.expert_input",
        digest(POLICY),
    )
    plan.validate(context)
    return plan


def _rows(masks, values):
    """canonical_rows[T][6][H]; invalid slots forced to +0.0."""
    return [
        [list(values[t][s]) if masks[t][s] else [0.0] * len(values[t][s]) for s in range(6)]
        for t in range(len(masks))
    ]


def _oracle_stages(plan, rows):
    """Pack canonical rows in identity order and run the independent T01 oracle."""
    index = {t: i for i, t in enumerate(plan.token_ids)}
    packed = [rows[index[t]][s] for t, s, _ in plan.inverse_map]
    zeros = [[0.0] * plan.hidden_size for _ in plan.token_ids]
    stages = forward(plan, packed, zeros, zeros, plan.context)["stages"]
    return stages["slot_partials_fp32"], stages["routed_fp32"]


# (name, group, masks, values[T][6][H], hand-derived routed per token, what it catches)
POSITIVE = (
    (
        "non-assoc-order",
        "ORDER",
        [ALL],
        [[[2.0**24], [1.0], [1.0], [1.0], [1.0], [0.0]]],
        [[2.0**24]],
        "reversed or arrival order gives 2**24+4",
    ),
    (
        "per-slot-bf16",
        "ORDER",
        [ALL],
        [[[1.0], [2.0**-9], [2.0**-9], [0.0], [0.0], [0.0]]],
        [[1.0 + 2.0**-8]],
        "per-slot BF16 rounding gives 1.0",
    ),
    (
        "half-ulp",
        "ORDER",
        [ALL],
        [[[1.0], [2.0**-24], [2.0**-24], [0.0], [0.0], [0.0]]],
        [[1.0]],
        "half-ulp gives 1.0",
    ),
    (
        "signed-zero",
        "ORDER",
        [ALL, (0, 0, 1, 0, 0, 0), (0,) * 6],
        [
            [[-0.0]] * 6,
            [[0.0], [0.0], [-0.0], [0.0], [0.0], [0.0]],
            [[0.0]] * 6,
        ],
        [[-0.0], [-0.0], [0.0]],
        "0.0 + x initialization loses -0.0",
    ),
    (
        "extreme",
        "ORDER",
        [ALL],
        [[[2.0**127], [-(2.0**127)], [2.0**127], [-(2.0**127)], [2.0**127], [2.0**126]]],
        [[1.5 * 2.0**127]],
        "extreme gives 1.5 * 2.0 ** 127",
    ),
    (
        "all-masks",
        "SLOT",
        [tuple(bool(i >> s & 1) for s in range(6)) for i in range(64)],
        [[[2.0**s] for s in range(6)] for _ in range(64)],
        [[float(i)] for i in range(64)],
        "invalid slot entering the sum",
    ),
)

# (name, base positive case, [(token, slot, index, float.hex value)], expected status)
NEGATIVE = (
    ("active-nan", "non-assoc-order", [(0, 1, 0, "nan")], "NON_FINITE"),
    (
        "overflow",
        "non-assoc-order",
        [(0, 0, 0, (2.0**127).hex()), (0, 1, 0, (2.0**127).hex())],
        "NON_FINITE",
    ),
    ("active-inf", "non-assoc-order", [(0, 1, 0, "-inf")], "NON_FINITE"),
    ("leak-one", "signed-zero", [(1, 0, 0, (1.0).hex())], "INVALID_DISCRETE_PLAN"),
    ("leak-negative-zero", "signed-zero", [(1, 0, 0, (-0.0).hex())], "INVALID_DISCRETE_PLAN"),
    ("leak-nan", "signed-zero", [(2, 5, 0, "nan")], "INVALID_DISCRETE_PLAN"),
    (
        "subnormal-input",
        "non-assoc-order",
        [(0, 1, 0, (2.0**-130).hex())],
        "UNSUPPORTED_CAPABILITY",
    ),
    (
        "subnormal-intermediate",
        "non-assoc-order",
        [(0, 0, 0, (1.5 * 2**-126).hex()), (0, 1, 0, (-(2.0**-126)).hex())],
        "UNSUPPORTED_CAPABILITY",
    ),
)


def make_t03_golden():
    payload = {"schema": SCHEMA, "policy": POLICY, "cases": [], "negative": []}
    for name, group, masks, values, expected, catches in POSITIVE:
        plan = _plan("t03-" + name, masks, 1)
        rows = _rows(masks, values)
        out = fixed_order_combine_cpu(plan, rows, plan.context)
        require(
            [[f32_bits(v) for v in r] for r in out["routed"]]
            == [[f32_bits(v) for v in r] for r in expected],
            "CORRUPT_ARTIFACT",
            f"{name}: hand-derived routed",
        )
        oracle_parts, oracle_routed = _oracle_stages(plan, rows)
        require(
            oracle_parts == out["slot_partials_fp32"],
            "CORRUPT_ARTIFACT",
            f"{name}: oracle partials",
        )
        require(oracle_routed == out["routed_fp32"], "CORRUPT_ARTIFACT", f"{name}: oracle routed")

        payload["cases"].append(
            {
                "case_id": f"P6-F-{group}-t03-{name}.v1",
                "name": name,
                "catches": catches,
                "plan": plan.to_dict(),
                "canonical_rows": rows,
                "expected": {
                    "routed_fp32": out["routed_fp32"],
                    "slot_partials_fp32": out["slot_partials_fp32"],
                    "order_hash": out["order_hash"],
                },
            }
        )
    for name, base, inject, status in NEGATIVE:
        group = "SLOT" if name.startswith("leak-") else "ORDER"
        payload["negative"].append(
            {
                "case_id": f"P6-F-{group}-t03-neg-{name}.v1",
                "name": name,
                "base": base,
                "inject": [list(item) for item in inject],
                "expected_rejection": status,
            }
        )
    return {"payload": payload, "payload_sha256": digest(payload)}


def load_t03_golden(path=T03_GOLDEN):
    return load_golden(path)  # verifies checksum, schema and policy


def build_negative(golden, recipe):
    """Apply an injection recipe to its base case; returns (plan, rows, expected_status)."""
    base = next(c for c in golden["payload"]["cases"] if c["name"] == recipe["base"])
    rows = copy.deepcopy(base["canonical_rows"])
    for t, s, i, value in recipe["inject"]:
        rows[t][s][i] = float.fromhex(value)
    return CombinePlan.from_dict(base["plan"]), rows, recipe["expected_rejection"]

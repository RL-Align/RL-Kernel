# SPDX-License-Identifier: Apache-2.0
"""T03 fixed-order routed combine: frozen bytes, CPU/torch parity, invariance, rejection."""

import copy
import inspect
from dataclasses import replace

import pytest
import torch

from rl_engine.p6 import routed_combine as rc
from rl_engine.p6.contract import CombinePlan, Context, ContractError, digest
from rl_engine.p6.fixtures import Generator, make_case
from rl_engine.p6.oracle import add, bf16_value, matrix_hex
from rl_engine.p6.recordings import boundary_recordings
from rl_engine.p6.reference import canonical_unpermute_fwd
from rl_engine.p6.routed_combine_fixtures import build_negative, load_t03_golden, make_t03_golden
from rl_engine.p6.torch_reference import tensor_hex

GOLDEN = load_t03_golden()
CASES = GOLDEN["payload"]["cases"]
NEGATIVES = GOLDEN["payload"]["negative"]
BY_NAME = {c["name"]: c for c in CASES}
T03_RECORDINGS = [r for r in boundary_recordings() if r["operator"] == "fixed_order_combine_fwd"]


def _load(case):
    """golden case -> (plan, rows)"""
    return CombinePlan.from_dict(case["plan"]), case["canonical_rows"]


def _as_tensor(plan, rows):
    n, h = len(plan.token_ids), plan.hidden_size
    return torch.tensor(rows, dtype=torch.float32).reshape(n, 6, h)


def _stages(out):
    return out["routed_fp32"], out["slot_partials_fp32"], out["order_hash"]


# ---------------- A. frozen bytes ----------------


def test_t03_golden_regenerates():
    assert make_t03_golden() == GOLDEN


@pytest.mark.parametrize("record", T03_RECORDINGS, ids=[r["case_id"] for r in T03_RECORDINGS])
def test_cpu_matches_start_kit_recordings(record):
    inputs = record["inputs"]
    plan = CombinePlan.from_dict(inputs["plan"])
    context = Context(**inputs["context"])
    out = rc.fixed_order_combine_cpu(plan, inputs["canonical_rows"], context)
    assert out["routed_fp32"] == record["expected"]["routed_fp32"]
    assert out["slot_partials_fp32"] == record["expected"]["slot_partials_fp32"]
    assert out["order_hash"] == record["order_hash"]


@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_cpu_matches_golden(case):
    plan, rows = _load(case)
    before = copy.deepcopy(rows)
    out = rc.fixed_order_combine_cpu(plan, rows, plan.context)
    e = case["expected"]
    assert _stages(out) == (e["routed_fp32"], e["slot_partials_fp32"], e["order_hash"])
    assert rows == before


def test_signed_zero_matches_t05_lock():
    plan, rows = _load(BY_NAME["signed-zero"])
    out = rc.fixed_order_combine_cpu(plan, rows, plan.context)
    w = plan.hidden_size * 8
    token = 1
    assert out["routed_fp32"][token * w : (token + 1) * w] == "00000080"
    got = [p[token * w : (token + 1) * w] for p in out["slot_partials_fp32"]]
    assert got == ["00000000"] * 2 + ["00000080"] * 4


# ---------------- B. CPU / torch parity ----------------


@pytest.mark.parametrize("layout", ["list", "contiguous", "non-contiguous"])
@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_torch_matches_cpu(case, layout):
    plan, rows = _load(case)
    if layout == "list":
        inp = rows
    else:
        inp = _as_tensor(plan, rows)
        if layout == "non-contiguous":
            inp = inp.permute(2, 1, 0).contiguous().permute(2, 1, 0)
    cpu = rc.fixed_order_combine_cpu(plan, rows, plan.context)
    tor = rc.fixed_order_combine_torch(plan, inp, plan.context)
    assert _stages(tor) == _stages(cpu)
    assert [r["payload_digest"] for r in tor["boundaries"]] == [
        r["payload_digest"] for r in cpu["boundaries"]
    ]
    assert {r["provider"] for r in cpu["boundaries"]} == {rc.CPU_PROVIDER}
    assert {r["provider"] for r in tor["boundaries"]} == {rc.TORCH_PROVIDER}


def test_boundary_records():
    plan, rows = _load(BY_NAME["all-masks"])
    out = rc.fixed_order_combine_cpu(plan, rows, plan.context)
    records = out["boundaries"]
    assert [r["key"] for r in records] == list(rc.BOUNDARY_KEYS)
    for r, partial in zip(records, out["slot_partials_fp32"], strict=True):
        assert r["payload_digest"] == digest(partial)
        body = {k: v for k, v in r.items() if k != "checksum"}
        assert r["checksum"] == digest(body)
        assert partial not in str(r)


# ---------------- C. invariance ----------------


def _t02_then_t03(plan, rows):
    can = canonical_unpermute_fwd(plan, rows, plan.context)["canonical_rows"]
    return rc.fixed_order_combine_cpu(plan, can, plan.context)


def _repack(plan, rows, order, extra_padding=0):
    """Physically reorder packed rows (and optionally add NaN padding) under a new exchange plan."""
    inverse_map = tuple(plan.inverse_map[i] for i in order) + ((-1, -1, False),) * extra_padding
    new_rows = [rows[i] for i in order] + [[float("nan")] * plan.hidden_size] * extra_padding
    new_plan = replace(
        plan, inverse_map=inverse_map, exchange_ref=(plan.exchange_ref[0], digest(inverse_map))
    )
    return new_plan, new_rows


@pytest.mark.parametrize("seed", range(5))
def test_arrival_invariance(seed):
    case = make_case("t03-arrival", n=5, h=3, mode="mixed")
    plan = CombinePlan.from_dict(case["plan"])
    base = _t02_then_t03(plan, case["rows"])
    order = Generator(seed).shuffle(range(len(case["rows"])))
    new_plan, new_rows = _repack(plan, case["rows"], order)
    assert new_plan.fingerprint != plan.fingerprint
    assert _stages(_t02_then_t03(new_plan, new_rows)) == _stages(base)


def test_padding_invariance():
    case = make_case("t03-padding", n=5, h=3, mode="mixed")
    plan = CombinePlan.from_dict(case["plan"])
    base = _t02_then_t03(plan, case["rows"])
    new_plan, new_rows = _repack(plan, case["rows"], range(len(case["rows"])), extra_padding=3)
    assert _stages(_t02_then_t03(new_plan, new_rows)) == _stages(base)


def test_batch_invariance():
    plan, rows = _load(BY_NAME["all-masks"])
    batch = rc.global_order_oracle(plan, rows, plan.context)
    for i, t in enumerate(plan.token_ids):
        entries = tuple(e for e in plan.inverse_map if e[0] == t) or ((-1, -1, False),)
        sub = replace(plan, token_ids=(t,), valid_slots=(plan.valid_slots[i],), inverse_map=entries)
        assert rc.global_order_oracle(sub, [rows[i]], plan.context)[t] == batch[t]


# ---------------- D. wrong implementations are caught ----------------


def _wrong(case, *, order=range(6), cast=lambda x: x):
    """A deliberately wrong scalar combine (H=1) for negative-control tests."""
    plan, rows = _load(case)
    out = []
    for slots, mask in zip(rows, plan.valid_slots, strict=True):
        acc = None
        for s in order:
            if mask[s]:
                acc = cast(slots[s][0] if acc is None else add(acc, slots[s][0]))
        out.append([0.0 if acc is None else acc])
    return matrix_hex(out)


@pytest.mark.parametrize("name", ["non-assoc-order", "half-ulp"])
def test_reversed_slot_detected(name):
    case = BY_NAME[name]
    assert _wrong(case, order=range(5, -1, -1)) != case["expected"]["routed_fp32"]


def test_per_slot_bf16_detected():
    case = BY_NAME["per-slot-bf16"]
    assert _wrong(case, cast=bf16_value) != case["expected"]["routed_fp32"]


def test_zero_initialized_accumulator_detected():
    case = BY_NAME["signed-zero"]
    plan, rows = _load(case)
    out = []
    for slots, mask in zip(rows, plan.valid_slots, strict=True):
        acc = 0.0
        for s in range(6):
            if mask[s]:
                acc = add(acc, slots[s][0])
        out.append([acc])
    assert matrix_hex(out) != case["expected"]["routed_fp32"]


def test_physical_arrival_sum_detected():
    case = BY_NAME["non-assoc-order"]
    plan, rows = _load(case)
    index = {t: i for i, t in enumerate(plan.token_ids)}
    packed = [rows[index[t]][s] for t, s, _ in plan.inverse_map]
    new_plan, new_rows = _repack(plan, packed, range(len(packed) - 1, -1, -1))
    out = []
    for t in new_plan.token_ids:
        acc = None
        for (tok, _, valid), row in zip(new_plan.inverse_map, new_rows, strict=True):
            if tok == t and valid:
                acc = row[0] if acc is None else add(acc, row[0])
        out.append([acc])
    assert matrix_hex(out) != case["expected"]["routed_fp32"]


def test_torch_sum_detected():
    differs = [
        c["name"]
        for c in CASES
        if tensor_hex(_as_tensor(*_load(c)).sum(dim=1)) != c["expected"]["routed_fp32"]
    ]
    assert differs


# ---------------- E. rejection ----------------


@pytest.mark.parametrize("recipe", NEGATIVES, ids=[r["case_id"] for r in NEGATIVES])
@pytest.mark.parametrize("impl", ["cpu", "torch"])
def test_negative_recipes_rejected(recipe, impl):
    plan, rows, status = build_negative(GOLDEN, recipe)
    fn = rc.fixed_order_combine_cpu if impl == "cpu" else rc.fixed_order_combine_torch
    with pytest.raises(ContractError, match=status):
        fn(plan, rows, plan.context)


def _base():
    plan, rows = _load(BY_NAME["non-assoc-order"])
    return plan, rows, plan.context


def _with_map(extra):
    plan, rows, ctx = _base()
    return replace(plan, inverse_map=plan.inverse_map[:5] + extra), rows, ctx


def _with_row(row0):
    plan, rows, ctx = _base()
    return plan, [row0], ctx


_P, _R, _C = _base()
_T = _P.token_ids[0]
IDENTITY = [
    ("wrong-run", lambda: (_P, _R, replace(_C, run_id="other")), "STALE_RUN_METADATA"),
    (
        "wrong-checkpoint",
        lambda: (_P, _R, replace(_C, checkpoint_id="other")),
        "STALE_RUN_METADATA",
    ),
    ("policy-drift", lambda: (replace(_P, policy_hash="0" * 64), _R, _C), "SCHEMA_MISMATCH"),
    ("duplicate-slot", lambda: _with_map(((_T, 4, True),)), "INVALID_DISCRETE_PLAN"),
    ("missing-slot", lambda: _with_map(()), "INVALID_DISCRETE_PLAN"),
    ("slot-out-of-range", lambda: _with_map(((_T, 6, True),)), "INVALID_DISCRETE_PLAN"),
    ("token-count", lambda: (_P, _R + _R, _C), "UNSUPPORTED_GEOMETRY"),
    ("five-slots", lambda: _with_row(_R[0][:5]), "UNSUPPORTED_GEOMETRY"),
    ("hidden-width", lambda: _with_row([r + r for r in _R[0]]), "UNSUPPORTED_GEOMETRY"),
    ("string-value", lambda: _with_row([["x"]] + _R[0][1:]), "SCHEMA_MISMATCH"),
    ("bool-value", lambda: _with_row([[True]] + _R[0][1:]), "SCHEMA_MISMATCH"),
]


@pytest.mark.parametrize("label,build,status", IDENTITY, ids=[x[0] for x in IDENTITY])
def test_identity_and_geometry_rejected(label, build, status):
    plan, rows, context = build()
    with pytest.raises(ContractError, match=status):
        rc.fixed_order_combine_cpu(plan, rows, context)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_torch_dtype_mismatch(dtype):
    plan, rows = _load(BY_NAME["non-assoc-order"])
    with pytest.raises(ContractError, match="DTYPE_MISMATCH"):
        rc.fixed_order_combine_torch(plan, _as_tensor(plan, rows).to(dtype), plan.context)


def test_no_generic_reduction_in_source():
    for fn in (
        rc._step,
        rc.fixed_order_combine_cpu,
        rc.fixed_order_combine_torch,
        rc.global_order_oracle,
    ):
        src = inspect.getsource(fn)
        hits = [tok for tok in rc.FORBIDDEN_TOKENS if tok in src]
        assert not hits, f"{fn.__name__}: {hits}"

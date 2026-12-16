# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU control-flow tests of #1121's pinned hook, not vLLM/kernel qualification.

Extract the unmodified function AST from a versioned source fixture. Inject only
torch and the two vLLM context/layout accessors; avoid importing or pretending to
install vLLM. Arithmetic is an intentionally simple deterministic test double.
"""

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def load_core(context, layout):
    folder = Path(__file__).parent / "fixtures"
    manifest = json.loads((folder / "gdn_1121.json").read_text())
    path = folder / "gdn_1121.py.txt"
    source = path.read_bytes()
    assert hashlib.sha256(source).hexdigest() == manifest["sha256"]
    tree = ast.parse(source.decode("utf-8-sig"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_core"]
    assert len(functions) == 1
    namespace = {
        "torch": torch,
        "get_forward_context": lambda: context,
        "is_conv_state_dim_first": lambda: layout == "DS",
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_core"]


def arithmetic(x, weight, history, a, b, al, bias, state, slots, boundaries, *, contract):
    """Exact small integers expose lost/shifted history without testing GDN math."""
    assert history.dtype == state.dtype == torch.float32
    assert slots.tolist() == [0] and boundaries.tolist() == [0, len(x)]
    h, s, outputs = history.clone(), state.clone(), []
    for row in x:
        s = s + row[0] + h.sum()
        h = torch.cat((h[..., 1:], row.float()[None, :, None]), dim=-1)
        outputs.append(s.sum(-1)[0])
    return torch.stack(outputs), h, s


def make_case(layout):
    logical = torch.full((5, 10, 3), -19, dtype=torch.bfloat16)
    conv = logical if layout == "DS" else logical.transpose(-1, -2).contiguous()
    layer = SimpleNamespace(
        prefix="gdn",
        kv_cache=(conv, torch.full((5, 2, 2, 3), -17.0)),
        conv1d=SimpleNamespace(weight=torch.empty(10, 1, 4)),
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
    )
    context = SimpleNamespace(attn_metadata={})
    return layer, context, load_core(context, layout)


def invoke(case, x, *, slot=2, initial=False, decode=False, checkpoint=None, run=arithmetic, pad=0):
    layer, context, core = case
    indices = torch.tensor([slot, 0])  # extra metadata padding must not become a live slot
    meta = SimpleNamespace(
        num_spec_decodes=0,
        num_prefills=int(not decode),
        num_decodes=int(decode),
        prefill_state_indices=indices,
        non_spec_state_indices_tensor=indices,
        prefill_has_initial_state=torch.tensor([initial, False]),
        num_actual_tokens=len(x),
        checkpoint=checkpoint,
    )
    context.attn_metadata = {"gdn": meta}
    out = torch.full((len(x) + pad, 2, 2), -123.0)
    padded = torch.cat((x, torch.full((pad, 10), 99.0)))
    gates = torch.zeros(len(padded), 2)
    core(layer, None, run, None, padded, gates, gates, out)
    return out


def tokens(n):
    return torch.arange(1, n + 1).float()[:, None].expand(-1, 10)


def expected(x):
    return arithmetic(
        x,
        None,
        torch.zeros(1, 10, 3),
        None,
        None,
        None,
        None,
        torch.zeros(1, 2, 2, 3),
        torch.tensor([0]),
        torch.tensor([0, len(x)]),
        contract=None,
    )


def assert_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("layout", ["SD", "DS"])
def test_restore_interior_prefix_to_other_slot_then_decode(layout):
    case = make_case(layout)
    conv, state = case[0].kv_cache
    original_conv, original_state = conv.clone(), state.clone()
    x = tokens(7)
    checkpoint = SimpleNamespace(offsets=[3], state_indices=torch.tensor([1]))
    invoke(case, x[:6], checkpoint=checkpoint)
    _, h, s = expected(x[:3])
    logical = conv if layout == "DS" else conv.transpose(-1, -2)
    assert_bits(logical[1:2], h.bfloat16())
    assert_bits(state[1:2], s)
    conv[3].copy_(conv[1])
    state[3].copy_(state[1])
    suffix = invoke(case, x[3:6], slot=3, initial=True)
    decode = invoke(case, x[6:], slot=3, decode=True)
    gold, h, s = expected(x)
    assert_bits(torch.cat((suffix, decode)), gold[3:])
    assert_bits(logical[3:4], h.bfloat16())
    assert_bits(state[3:4], s)
    assert_bits(conv[[0, 4]], original_conv[[0, 4]])
    assert_bits(state[[0, 4]], original_state[[0, 4]])
    # Restore only recurrence: missing history must be detectable by this fixture.
    conv[4].zero_()
    state[4].copy_(state[1])
    broken = invoke(case, x[3:], slot=4, initial=True)
    assert not torch.equal(broken, gold[3:])


@pytest.mark.parametrize("layout", ["SD", "DS"])
def test_interleaved_requests_and_poisoned_slot_reuse(layout):
    case = make_case(layout)
    x = tokens(5)
    first = invoke(case, x[:3], slot=1)
    invoke(case, tokens(2) + 5, slot=2)
    suffix = invoke(case, x[3:], slot=1, initial=True)
    assert_bits(torch.cat((first, suffix)), expected(x)[0])
    conv, state = case[0].kv_cache
    untouched = conv[1].clone(), state[1].clone()
    conv[2].fill_(float("nan"))
    state[2].fill_(float("nan"))
    assert_bits(invoke(case, x, slot=2, initial=False), expected(x)[0])
    assert_bits(conv[1], untouched[0])
    assert_bits(state[1], untouched[1])


@pytest.mark.parametrize("layout", ["SD", "DS"])
def test_padded_input_and_metadata_rows_are_not_processed(layout):
    case = make_case(layout)
    out = invoke(case, tokens(3), pad=2)
    assert_bits(out[:3], expected(tokens(3))[0])
    assert bool((out[3:] == -123).all())
    assert bool((case[0].kv_cache[0][0] == -19).all())
    assert bool((case[0].kv_cache[1][0] == -17).all())


@pytest.mark.parametrize("layout", ["SD", "DS"])
def test_second_segment_failure_does_not_commit_either_cache(layout):
    case = make_case(layout)
    before = tuple(x.clone() for x in case[0].kv_cache)
    calls = 0

    def failing(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic segment failure")
        return arithmetic(*args, **kwargs)

    with pytest.raises(RuntimeError, match="synthetic"):
        invoke(
            case,
            tokens(5),
            checkpoint=SimpleNamespace(offsets=[2], state_indices=torch.tensor([1])),
            run=failing,
        )
    assert calls == 2
    for actual, old in zip(case[0].kv_cache, before, strict=True):
        assert_bits(actual, old)


@pytest.mark.parametrize("offset", [-1, 5, 6])
def test_invalid_checkpoint_rejected_before_cache_mutation(offset):
    case = make_case("SD")
    before = tuple(x.clone() for x in case[0].kv_cache)
    with pytest.raises(NotImplementedError, match="interior"):
        invoke(
            case,
            tokens(5),
            checkpoint=SimpleNamespace(offsets=[offset], state_indices=torch.tensor([1])),
        )
    for actual, old in zip(case[0].kv_cache, before, strict=True):
        assert_bits(actual, old)


def test_no_request_profiling_delegates_to_native():
    layer, context, core = make_case("SD")
    context.attn_metadata = None
    calls = []

    def native(*args):
        calls.append(args)
        return "native-profile"

    assert core(layer, native, None, None, 1, 2, 3, 4) == "native-profile"
    assert calls == [(1, 2, 3, 4)]

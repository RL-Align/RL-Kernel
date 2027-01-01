# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row order of the canonical backward session: the order proof, the stable sort, the direct row
copy, and one sorted copy shared by a weight and its bias."""

import pytest
import torch

from rl_engine.ops.autograd.canonical_backward import (
    CanonicalBackwardSession,
    CanonicalRowOrder,
    canonical_backward_session,
)
from rl_engine.ops.gemm.canonical_linear import canonical_linear_fp32

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA"
)


def _keys(rows, device):
    return torch.stack(
        (torch.zeros(rows, dtype=torch.int64, device=device), torch.arange(rows, device=device)),
        dim=1,
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=needs_cuda),
    ],
)
@pytest.mark.parametrize(
    "key_rows",
    [
        [],
        [[0, 0]],
        [[0, 0], [0, 1], [1, 0]],
        [[0, 1], [0, 0], [1, 0]],
        [[0, 0], [-1, 0], [1, 0]],
        [[0, 0], [0, 0]],
        [[0, 2**63 - 1], [1, -(2**63)]],
        [[0, 0, 1], [0, 1, -1], [1, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, 1], [0, 0, 1]],
    ],
)
def test_canonical_order_proof_preserves_stable_normalization(key_rows, device, monkeypatch):
    from rl_engine.ops.autograd.canonical_backward import (
        CanonicalBackwardSession,
        _keys_are_canonical,
    )

    monkeypatch.setattr(
        "rl_engine.ops.autograd.canonical_backward._CANONICAL_ORDER_REUSE_MIN_ROWS", 0
    )
    columns = len(key_rows[0]) if key_rows else 2
    keys = torch.tensor(key_rows, dtype=torch.int64, device=device).reshape(-1, columns)
    values = torch.arange(4 * len(key_rows), device=device).reshape(4, len(key_rows)).t()
    expected_order = sorted(
        (i for i, key in enumerate(key_rows) if key[0] >= 0), key=lambda i: key_rows[i]
    )
    ordered = expected_order == list(range(len(key_rows)))
    # Equal keys still require the stable fallback, even in physical order.
    strict = ordered and len({tuple(key) for key in key_rows}) == len(key_rows)
    assert _keys_are_canonical(keys) == strict
    if not strict:
        assert not _keys_are_canonical(keys)
    elif device == "cuda":

        def unexpected_sort(*args, **kwargs):
            raise AssertionError("canonical keys must reuse their physical order")

        monkeypatch.setattr(torch, "argsort", unexpected_sort)
    session = CanonicalBackwardSession()
    session.register("weight", keys)
    order, actual = session._normalize("weight", [values])
    expected = values.index_select(
        0, torch.tensor(expected_order, dtype=torch.int64, device=device)
    )
    assert order.tolist() == expected_order
    assert torch.equal(actual, expected)
    assert actual.is_contiguous()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=needs_cuda),
    ],
)
def test_canonical_normalization_reads_changed_keys(device, monkeypatch):
    from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession

    monkeypatch.setattr(
        "rl_engine.ops.autograd.canonical_backward._CANONICAL_ORDER_REUSE_MIN_ROWS", 0
    )
    keys = torch.tensor([[0, 0], [0, 1]], dtype=torch.int64, device=device)
    values = torch.tensor([[1.0], [2.0]], device=device)
    session = CanonicalBackwardSession()
    session.register("weight", keys)
    _, first = session._normalize("weight", [values])
    keys.copy_(keys.flip(0))
    _, second = session._normalize("weight", [values])
    assert torch.equal(first, values)
    assert torch.equal(second, values.flip(0))


def test_cpu_callers_retain_stable_normalization(monkeypatch):
    from rl_engine.ops.autograd import canonical_backward as canonical

    def unexpected_proof(keys):
        raise AssertionError("existing callers must retain stable normalization")

    monkeypatch.setattr(canonical, "_keys_are_canonical", unexpected_proof)
    monkeypatch.setattr(canonical, "_CANONICAL_ORDER_REUSE_MIN_ROWS", 0)
    session = canonical.CanonicalBackwardSession()
    keys = torch.tensor([[0, 0], [0, 1]], dtype=torch.int64)
    values = torch.tensor([[1.0], [2.0]])
    session.register("weight", keys)
    order, actual = session._normalize("weight", [values])
    assert order.tolist() == [0, 1]
    assert torch.equal(actual, values)


@needs_cuda
def test_small_canonical_uses_retain_stable_normalization(monkeypatch):
    from rl_engine.ops.autograd import canonical_backward as canonical

    def unexpected_proof(keys):
        raise AssertionError("small inputs must avoid the order proof overhead")

    monkeypatch.setattr(canonical, "_keys_are_canonical", unexpected_proof)
    session = canonical.CanonicalBackwardSession()
    keys = torch.tensor([[0, 0], [0, 1]], dtype=torch.int64, device="cuda")
    values = torch.tensor([[1.0], [2.0]], device="cuda")
    session.register("weight", keys)
    order, actual = session._normalize("weight", [values])
    assert order.tolist() == [0, 1]
    assert torch.equal(actual, values)


@pytest.mark.parametrize("bias_uses", ["all", "partial", "distinct"])
def test_canonical_bias_sharing_requires_matching_contributions(bias_uses, monkeypatch):
    from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession

    torch.manual_seed(421)
    x = torch.randn(7, 3, requires_grad=True)
    weight = torch.randn(5, 3, requires_grad=True)
    biases = [torch.randn(5, requires_grad=True) for _ in range(2)]
    grad = torch.randn(7, 5)
    indices = [torch.tensor([4, 1, 6]), torch.tensor([0, 5, 2, 3])]
    keys = _keys(7, "cpu")
    keys[2, 0] = -1
    normalized = []
    original = CanonicalBackwardSession._normalize

    def observe(self, parameter_id, values):
        result = original(self, parameter_id, values)
        normalized.append((parameter_id, result[1]))
        return result

    monkeypatch.setattr(CanonicalBackwardSession, "_normalize", observe)
    with canonical_backward_session() as session:
        outputs = []
        for use, ix in enumerate(indices):
            bias = (
                None
                if bias_uses == "partial" and use == 1
                else biases[use if bias_uses == "distinct" else 0]
            )
            outputs.append(
                canonical_linear_fp32(
                    x[ix],
                    weight,
                    keys[ix],
                    parameter_id="weight",
                    family="pytorch",
                    bias=bias,
                    bias_parameter_id=f"bias.{use if bias_uses == 'distinct' else 0}",
                )
            )
        torch.autograd.backward(outputs, [grad[ix] for ix in indices])
        session.validate_complete()
        assert not session._normalized
    active = keys[:, 0] >= 0
    torch.testing.assert_close(weight.grad, grad[active].t() @ x.detach()[active])
    torch.testing.assert_close(x.grad, grad @ weight.detach())
    for use, bias in enumerate(biases):
        if use == 1 and bias_uses != "distinct":
            assert bias.grad is None
            continue
        ix = torch.arange(7) if bias_uses == "all" else indices[use]
        ix = ix[active[ix]]
        torch.testing.assert_close(bias.grad, grad[ix].sum(0))
    if bias_uses == "all":
        assert len(normalized) == 2
        assert normalized[0][1] is normalized[1][1]
    else:
        assert all(a[1] is not b[1] for i, a in enumerate(normalized) for b in normalized[i + 1 :])


def test_a_batch_of_padding_reduces_only_with_allow_empty():
    keys = _keys(4, "cpu")
    keys[:, 0] = -1
    shapes = []

    def reducer(rows, grads):
        shapes.append((tuple(rows.shape), tuple(grads.shape)))
        return grads.t() @ rows

    session = CanonicalBackwardSession()
    for name in ("strict", "empty"):
        session.register(name, keys)
    rows, grads = torch.ones(4, 3), torch.ones(4, 5)
    with pytest.raises(RuntimeError, match="no active logical rows"):
        session.submit_linear("strict", 0, rows, grads, reducer)
    result = session.submit_linear("empty", 0, rows, grads, reducer, allow_empty=True)
    assert shapes == [((0, 3), (0, 5))]
    assert torch.equal(result, torch.zeros(5, 3))


def test_a_declared_schedule_does_not_share_sorted_rows():
    """With ``expect_uses`` a later forward may still add uses after the first backward, so a
    contribution seen so far must not be taken for the complete one."""

    session = CanonicalBackwardSession()
    session.expect_uses(2)
    reduced = {}
    for step, key in enumerate((1, 0)):
        token = object()
        keys = torch.tensor([[key, 0], [key, 1]])
        rows = torch.full((2, 3), float(key + 1))
        grads = torch.full((2, 4), float(key + 5))
        weight = session.register("weight", keys, contribution=token)
        bias = session.register("bias", keys, contribution=token)
        reduced["bias"] = session.submit_rows("bias", bias, grads, lambda g: g.clone())
        reduced["weight"] = session.submit_linear(
            "weight", weight, rows, grads, lambda r, g: (r.clone(), g.clone())
        )
        if step == 0:
            assert reduced == {"bias": None, "weight": None}
    session.validate_complete()
    assert not session._normalized
    expected = torch.tensor([5.0, 5.0, 6.0, 6.0])
    assert torch.equal(reduced["bias"][:, 0], expected)
    assert torch.equal(reduced["weight"][1][:, 0], expected)
    assert torch.equal(reduced["weight"][0][:, 0], expected - 4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("padding", [False, True])
def test_direct_row_copy_matches_the_gathered_order(device, padding):
    generator = torch.Generator().manual_seed(7)
    values = [torch.randn(n, 6, generator=generator).to(device) for n in (5, 1, 9)]
    order = torch.randperm(15, generator=generator).to(device)
    order = order[:11] if padding else order
    actual = CanonicalBackwardSession._ordered_rows(values, order)
    assert torch.equal(actual, torch.cat(values).index_select(0, order))


def _shuffled_batch(dtype, device):
    """Three uses with shuffled keys, padding rows, and non-finite values in the padding."""
    generator = torch.Generator().manual_seed(3)
    keys = torch.stack((torch.arange(24) // 7, torch.arange(24) % 7), dim=1)
    keys = keys[torch.randperm(24, generator=generator)].to(dtype)
    keys[[2, 11, 12, 23], 0] = -1
    rows = torch.randn(24, 5, generator=generator)
    grads = torch.randn(24, 3, generator=generator)
    rows[2], rows[11], grads[12], grads[23] = float("nan"), float("inf"), float("nan"), 1.0
    return [value.to(device).split((9, 0, 15)) for value in (keys, rows, grads)]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_fixed_size_reduction_matches_the_compacted_one(dtype, device):
    """The active rows come first and in the same order; the padding rows are zero."""
    seen = {}

    def keep(name):
        def reducer(*operands):
            seen[name] = operands
            return operands[0]

        return reducer

    keys, rows, grads = _shuffled_batch(dtype, device)
    for fixed_size in (False, True):
        session = CanonicalBackwardSession()
        for name in ("weight", "bias"):
            for use in keys:
                session.register(name, use)
        for slot in range(3):
            session.submit_linear(
                "weight", slot, rows[slot], grads[slot], keep("weight"), fixed_size=fixed_size
            )
            session.submit_rows("bias", slot, grads[slot], keep("bias"), fixed_size=fixed_size)
        session.validate_complete()
        assert all(use.rows is None and use.grads is None for use in session.uses["weight"])
        seen[fixed_size] = (*seen.pop("weight"), *seen.pop("bias"))
    for compact, fixed in zip(seen[False], seen[True], strict=True):
        assert compact.shape[0] == 20 and fixed.shape[0] == 24
        assert torch.equal(fixed[:20], compact)
        assert not fixed[20:].any()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_fixed_size_order_sorts_padding_after_the_largest_key(dtype):
    largest = torch.iinfo(dtype).max
    keys = torch.tensor([[-1, 0], [0, 1], [largest, 0], [0, -2], [-1, 0]], dtype=dtype)
    order, duplicate = CanonicalRowOrder.fixed_order(keys)
    assert order.indices.tolist() == [3, 1, 2, 0, 4]
    assert order.padding.tolist() == [False, False, False, True, True]
    # Equal padding keys are not duplicates; equal active keys are.
    assert not duplicate
    assert CanonicalRowOrder.fixed_order(keys[[0, 1, 1]])[1]


def test_fixed_size_reduction_rejects_duplicate_keys_across_uses():
    # On the CPU: the same device-side assertion would end a CUDA process.
    keys = torch.tensor([[1, 2], [-1, -1]])
    rows = torch.ones(2, 1)
    session = CanonicalBackwardSession()
    slots = [session.register("weight", keys) for _ in range(2)]
    assert session.submit_linear("weight", slots[0], rows, rows, torch.mul, fixed_size=True) is None
    with pytest.raises(RuntimeError, match="duplicate active logical keys"):
        session.submit_linear("weight", slots[1], rows, rows, torch.mul, fixed_size=True)

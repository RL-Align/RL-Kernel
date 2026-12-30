# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Data, training run and checks shared by the H3 FP32 video projection tests.

``kind`` selects the operator: "input" (96 -> 5376) or "output" (5376 -> 96).
"""

from importlib import import_module

import pytest
import torch

from rl_engine.contracts.numerical import load_contract
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.reference.gemm.video_input_projection_fp32 import NativeVideoInputProjectionFP32Op
from rl_engine.reference.gemm.video_output_projection_fp32 import NativeVideoOutputProjectionFP32Op

WIDTHS = {"input": (96, 5376), "output": (5376, 96)}
REFERENCE_OPS = {
    "input": NativeVideoInputProjectionFP32Op,
    "output": NativeVideoOutputProjectionFP32Op,
}
HAS_SM90 = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() == (9, 0)
)
requires_sm90 = pytest.mark.skipif(not HAS_SM90, reason="requires CUDA SM90")


def backend_op(kind):
    module = import_module(f"rl_engine.backends.shared.triton.gemm.video_{kind}_projection_fp32")
    return getattr(module, f"TritonVideo{kind.title()}ProjectionFP32Op")()


def logical_keys(rows, device):
    return torch.stack(
        (torch.zeros(rows, dtype=torch.int64, device=device), torch.arange(rows, device=device)),
        dim=1,
    )


def projection_data(kind, rows, device="cuda", *, seed=420, scaled=True):
    generator = torch.Generator(device=device).manual_seed(seed)
    k, n = WIDTHS[kind]
    values = [
        torch.randn(shape, generator=generator, device=device)
        for shape in ((rows, k), (n, k), (n,), (rows, n))
    ]
    if scaled:
        # In-place scaling avoids a second full hidden-state allocation in large cases.
        for value, scale in zip(values, (0.125, 0.0625, 0.125, 0.0625), strict=True):
            value.mul_(scale)
    return values


def run(op, data, keys, chunks=None, *, train_weight=True, train_bias=True):
    x, weight, bias, grad = [None if t is None else t.detach().clone() for t in data]
    x.requires_grad_(True)
    weight.requires_grad_(train_weight)
    if bias is not None:
        bias.requires_grad_(train_bias)
    cuts = chunks if chunks is not None else [torch.arange(x.shape[0], device=x.device)]
    with canonical_backward_session() as session:
        outputs = [
            op(
                x.index_select(0, ix),
                weight,
                bias,
                logical_keys=keys.index_select(0, ix),
                parameter_id="projection",
            )
            for ix in cuts
        ]
        torch.autograd.backward(outputs, [grad.index_select(0, ix) for ix in cuts])
        session.validate_complete()
    # Scatter the per-call outputs back to physical row order.
    y = torch.empty(grad.shape, dtype=torch.float32, device=x.device)
    for ix, out in zip(cuts, outputs, strict=True):
        y.index_copy_(0, ix, out.detach())
    return y, x.grad, weight.grad, None if bias is None else bias.grad


def reference(kind, data):
    x, weight, bias, grad = data
    x, weight = [t.detach().cpu().requires_grad_() for t in (x, weight)]
    bias = None if bias is None else bias.detach().cpu().requires_grad_()
    output = REFERENCE_OPS[kind]()(x, weight, bias)
    output.backward(grad.cpu())
    return output, x.grad, weight.grad, None if bias is None else bias.grad


def assert_accuracy(actual, expected, judgment):
    threshold = load_contract()["judgments"][judgment]["by_op_class"]["reduction"]["float32"]
    assert actual.shape == expected.shape
    # Bound comparison temporaries for full Ref2VA outputs; compare every element.
    for a, b in zip(actual.split(4096), expected.split(4096), strict=True):
        torch.testing.assert_close(a.cpu(), b.cpu(), atol=threshold["atol"], rtol=threshold["rtol"])


def assert_result_accuracy(actual, expected):
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if a is None or b is None:
            assert a is b
        else:
            assert_accuracy(a, b, "forward_accuracy" if i == 0 else "gradient_accuracy")


def assert_bytes(actual, expected):
    if actual is None or expected is None:
        assert actual is expected
        return
    assert torch.equal(
        actual.detach().contiguous().view(torch.int32),
        expected.detach().contiguous().view(torch.int32),
    )


def check_parameter_bi(kind, data):
    """Permutation, chunks, padding rows and a repeat must reproduce every byte."""
    rows = data[0].shape[0]
    op, keys = backend_op(kind), logical_keys(rows, "cuda")
    baseline = run(op, data, keys)
    generator = torch.Generator(device="cuda").manual_seed(421)
    order = torch.randperm(rows, generator=generator, device="cuda")
    permuted = run(
        op,
        [t.index_select(0, order) if i in (0, 3) else t for i, t in enumerate(data)],
        keys.index_select(0, order),
    )
    inverse = order.argsort()
    for i, (actual, expected) in enumerate(zip(permuted, baseline, strict=True)):
        assert_bytes(actual.index_select(0, inverse) if i < 2 else actual, expected)
    del permuted
    chunked = run(op, data, keys, list(torch.tensor_split(order, 3)))
    for actual, expected in zip(chunked, baseline, strict=True):
        assert_bytes(actual, expected)
    del chunked
    padded = [
        t if i in (1, 2) else torch.cat((t, torch.randn(7, t.shape[1], device="cuda")))
        for i, t in enumerate(data)
    ]
    padded_keys = torch.cat((keys, torch.full((7, 2), -1, device="cuda", dtype=torch.int64)))
    result = run(op, padded, padded_keys)
    for i, (actual, expected) in enumerate(zip(result, baseline, strict=True)):
        assert_bytes(actual[:rows] if i < 2 else actual, expected)
    del result, padded
    for actual, expected in zip(run(op, data, keys), baseline, strict=True):
        assert_bytes(actual, expected)


def check_accuracy_and_bi(kind, data):
    # The accuracy outputs are released before the permutation/chunk/padding checks.
    keys = logical_keys(data[0].shape[0], "cuda")
    assert_result_accuracy(run(backend_op(kind), data, keys), reference(kind, data))
    check_parameter_bi(kind, data)

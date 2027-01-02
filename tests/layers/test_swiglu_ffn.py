# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated FFN for FLUX.3 Image Klein (#1477, row 09)."""

import math
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.activation import SwiGLUPackedOrder

pytest.importorskip("triton")
from rl_engine.backends.cuda.gemm.token_linear import token_linear  # noqa: E402
from rl_engine.backends.shared.triton.activation import swiglu  # noqa: E402
from rl_engine.backends.shared.triton.activation.swiglu import TritonSwiGLUOp  # noqa: E402
from rl_engine.ops.ffn.swiglu_ffn import swiglu_ffn  # noqa: E402

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None,
        reason="requires NVIDIA CUDA",
    ),
]
CONTRACT = load_contract()
ORDER = SwiGLUPackedOrder.GATE_UP


def _inputs(rows, width=3072, hidden=9216):
    gen = torch.Generator(device="cuda").manual_seed(rows)

    def draw(*shape, scale=1.0):
        value = torch.randn(*shape, device="cuda", generator=gen) * scale
        return value.bfloat16().requires_grad_()

    x = draw(rows, width)
    w_in = draw(2 * hidden, width, scale=width**-0.5)
    w_out = draw(width, hidden, scale=1.7 * hidden**-0.5)
    return x, w_in, w_out, draw(rows, width).detach()


def _report(name, actual, reference, limit):
    error = actual.double() - reference
    # A power of two brings the reference RMS near one without rounding either side.
    scale = 2.0 ** -round(math.log2(reference.square().mean().sqrt().item()))
    ratio = (error.abs() * scale / (limit.atol + limit.rtol * reference.abs() * scale)).max()
    rel_l2 = error.norm() / reference.norm()
    print(
        f"{name}: {actual.dtype} {limit.op_class} x{ratio.item():.3g} "
        f"max_abs {error.abs().max().item():.3g} rel_l2 {rel_l2.item():.3g}"
    )
    return scale


def _within(name, actual, reference, op_class="reduction", judgment="forward_accuracy"):
    limit = resolve_tolerance(CONTRACT, judgment=judgment, op_class=op_class, dtype=actual.dtype)
    scale = _report(name, actual, reference, limit)
    torch.testing.assert_close(
        actual.double() * scale,
        reference * scale,
        atol=limit.atol,
        rtol=limit.rtol,
        msg=lambda detail: f"{name}: {detail}",
    )


def _same(name, actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, f"{name}: layout"
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    ), f"{name}: bytes differ"


def _record(x, w_in, w_out, dy):
    """Run the public function and keep the intermediate tensors, the output and the gradients."""
    seen = {}

    def project_in(t):
        seen["h"] = token_linear(t, w_in)
        return seen["h"]

    def project_out(t):
        seen["a"] = t
        return token_linear(t, w_out)

    y = swiglu_ffn(x, project_in, project_out)
    grads = torch.autograd.grad(y, (x, w_in, w_out, seen["h"], seen["a"]), dy)
    names = ("y", "h", "a", "dx", "dw_in", "dw_out", "dh", "da")
    return {n: t.detach() for n, t in zip(names, (y, seen["h"], seen["a"], *grads), strict=True)}


def _check_ffn(inputs, got):
    x, w_in, w_out, dy = (t.detach().double() for t in inputs)
    gate, value = F.linear(x, w_in).bfloat16().double().chunk(2, dim=-1)
    _within("y", got["y"], F.linear((F.silu(gate) * value).bfloat16().double(), w_out))
    _within("h", got["h"], F.linear(x, w_in))

    # Looked up at call time, so that a patched activation is the one graded.
    op = swiglu.TritonSwiGLUOp()
    leaf = got["h"].float().requires_grad_()
    pre = op.forward_fp32(packed_input=leaf, packed_order=ORDER)
    (grad,) = torch.autograd.grad(pre, leaf, got["da"].float())
    ref_leaf = got["h"].double().requires_grad_()
    gate, value = ref_leaf.chunk(2, dim=-1)
    ref = F.silu(gate) * value
    (ref_grad,) = torch.autograd.grad(ref, ref_leaf, got["da"].double())
    _within("a FP32", pre.detach(), ref.detach(), "elementwise")
    _same("a bytes", got["a"], pre.detach().bfloat16())

    a = got["a"].double()
    _within("da", got["da"], dy @ w_out, judgment="gradient_accuracy")
    _within("dw_out", got["dw_out"], dy.T @ a, judgment="gradient_accuracy")
    _within("dh FP32", grad, ref_grad, "elementwise", "gradient_accuracy")
    _same("dh bytes", got["dh"], grad.bfloat16())
    dh = got["dh"].double()
    _within("dx", got["dx"], dh @ w_in, judgment="gradient_accuracy")
    _within("dw_in", got["dw_in"], dh.T @ x, judgment="gradient_accuracy")

    leaves = [t.detach().requires_grad_() for t in inputs[:3]]
    hidden = TritonSwiGLUOp()(packed_input=token_linear(leaves[0], leaves[1]), packed_order=ORDER)
    y = token_linear(hidden, leaves[2])
    grads = torch.autograd.grad(y, leaves, inputs[3])
    for name, chained in zip(("y", "dx", "dw_in", "dw_out"), (y.detach(), *grads), strict=True):
        _same(f"chain {name}", got[name], chained)


def _print_whole_gradients(inputs, got):
    """Print the whole-chain gradient errors; cancelling gradients leave them without a limit."""
    leaves = [t.detach().double().requires_grad_() for t in inputs[:3]]
    gate, value = F.linear(leaves[0], leaves[1]).chunk(2, dim=-1)
    ref = F.linear(F.silu(gate) * value, leaves[2])
    grads = torch.autograd.grad(ref, leaves, inputs[3].double())
    for name, grad in zip(("dx", "dw_in", "dw_out"), grads, strict=True):
        limit = resolve_tolerance(
            CONTRACT, judgment="gradient_accuracy", op_class="reduction", dtype=got[name].dtype
        )
        _report(f"whole {name}", got[name], grad, limit)


def _silu(gate):
    return gate * torch.sigmoid(gate)


def _rounded_silu(gate):
    return _silu(gate).bfloat16().float()


class _RoundedSiluGradient(torch.autograd.Function):
    """Correct forward; the value gradient takes SiLU after a BF16 rounding."""

    @staticmethod
    def forward(ctx, gate, value):
        ctx.save_for_backward(gate, value)
        return _silu(gate) * value

    @staticmethod
    def backward(ctx, dy):
        gate, value = ctx.saved_tensors
        s = torch.sigmoid(gate)
        return dy * value * s * (1 + gate * (1 - s)), dy * _rounded_silu(gate)


class _WrongSwiGLU:
    def __init__(self, forward, forward_fp32):
        self.wrong, self.wrong_fp32 = forward, forward_fp32

    def __call__(self, *, packed_input, packed_order):
        return self.wrong(*packed_input.float().chunk(2, dim=-1)).to(packed_input.dtype)

    def forward_fp32(self, *, packed_input, packed_order):
        return self.wrong_fp32(*packed_input.float().chunk(2, dim=-1))


def _exact(gate, value):
    return _silu(gate) * value


def _swapped(gate, value):
    return _silu(value) * gate


def _early(gate, value):
    return _rounded_silu(gate) * value


# Forward and forward_fp32 of a wrong activation, and the check that has to reject it.
WRONG_ACTIVATIONS = [
    (_swapped, _swapped, "y:"),
    (_early, _early, "a FP32:"),
    (_early, _exact, "a bytes:"),
    (_RoundedSiluGradient.apply, _RoundedSiluGradient.apply, "dh FP32:"),
]


def test_forward_and_gradients():
    inputs = _inputs(576)
    got = _record(*inputs)
    _check_ffn(inputs, got)
    _print_whole_gradients(inputs, got)

    for name, value in got.items():
        for factor in (0.0, 0.5, 1.1):
            scaled = (value.float() * factor).to(value.dtype)
            with pytest.raises(AssertionError, match=rf"^{name}\b"):
                _check_ffn(inputs, {**got, name: scaled})
    last_bit = got["dx"].clone()
    last_bit.view(torch.int16)[0, 0] ^= 1
    with pytest.raises(AssertionError, match="^chain dx:"):
        _check_ffn(inputs, {**got, "dx": last_bit})

    for forward, forward_fp32, rejected_by in WRONG_ACTIVATIONS:
        wrong = _WrongSwiGLU(forward, forward_fp32)
        with patch.object(swiglu, "TritonSwiGLUOp", lambda wrong=wrong: wrong):
            with pytest.raises(AssertionError, match=f"^{rejected_by}"):
                _check_ffn(inputs, _record(*inputs))


def _check_rows(project_in, project_out, x, dy):
    def run(count):
        rows = x[-count:].detach().requires_grad_()
        y = swiglu_ffn(rows, project_in, project_out)
        return y, torch.autograd.grad(y, rows, dy[-count:])[0]

    full = run(len(x))
    for count in (1, 8, 127, 576):
        for name, part, whole in zip(("y", "dx"), run(count), full, strict=True):
            _same(f"{name} at {count} rows", part, whole[-count:])

    batched = x.detach().view(2, -1, x.shape[-1]).requires_grad_()
    y = swiglu_ffn(batched, project_in, project_out)
    (dx,) = torch.autograd.grad(y, batched, dy.view_as(batched))
    for name, part, whole in zip(("y", "dx"), (y, dx), full, strict=True):
        _same(f"batched {name}", part, whole.view_as(batched))


def _one_row_adds_two_sums(t, weight):
    if len(t) > 1:
        return token_linear(t, weight)
    first, second = map(token_linear, t.chunk(2, dim=-1), weight.chunk(2, dim=-1))
    return first + second


def _one_row_splits_the_outputs(t, weight):
    """Same output bytes for one row, but its input gradient is a sum of two rounded parts."""
    if len(t) > 1:
        return token_linear(t, weight)
    return torch.cat([token_linear(t, half) for half in weight.chunk(2)], dim=-1)


def test_row_count_does_not_change_a_row():
    x, w_in, w_out, dy = _inputs(4096)
    w_in, w_out = w_in.detach(), w_out.detach()
    project_out = partial(token_linear, weight=w_out)
    _check_rows(partial(token_linear, weight=w_in), project_out, x, dy)
    for wrong, rejected_by in ((_one_row_adds_two_sums, "y"), (_one_row_splits_the_outputs, "dx")):
        with pytest.raises(AssertionError, match=f"^{rejected_by} at 1 rows"):
            _check_rows(partial(wrong, weight=w_in), project_out, x, dy)


def test_projections_are_replaceable():
    x, w_in, w_out, dy = _inputs(8, 64, 192)
    base_in = partial(token_linear, weight=w_in)
    base_out = partial(token_linear, weight=w_out)
    base = swiglu_ffn(x, base_in, base_out)

    for side, weight in enumerate((w_in, w_out)):
        n, k = weight.shape
        down = torch.randn(4, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        up = torch.randn(n, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        def adapted(t, weight=weight, down=down, up=up):
            return token_linear(t, weight) + token_linear(token_linear(t, down), up)

        projections = [base_in, base_out]
        projections[side] = adapted
        y = swiglu_ffn(x, *projections)
        assert not torch.equal(y, base)
        for grad in torch.autograd.grad(y, (down, up), dy):
            assert grad.isfinite().all() and grad.any()

    partial_sum = swiglu_ffn(x, base_in, partial(base_out, out_dtype=torch.float32))
    assert partial_sum.dtype == torch.float32
    assert not torch.equal(partial_sum, partial_sum.bfloat16().float())
    _same("rounded partial sum", partial_sum.bfloat16(), base)


@pytest.mark.parametrize(
    ("wrong", "error", "match"),
    [
        ("fp32_packed", TypeError, "^swiglu_ffn: project_in must return bfloat16"),
        ("fp16_packed", TypeError, "^swiglu_ffn: project_in must return bfloat16"),
        ("odd_packed_width", ValueError, "^swiglu_ffn: .*even last dimension"),
        ("scalar_packed", ValueError, "^swiglu_ffn: .*at least one dimension"),
        ("cpu_packed", RuntimeError, "^swiglu_ffn: .*device"),
        ("project_out_width", ValueError, "^expected x"),
        ("fp32_x", TypeError, "bfloat16"),
        ("cpu_x", ValueError, "CUDA"),
    ],
)
def test_rejects_wrong_inputs(wrong, error, match):
    x, w_in, w_out, _ = _inputs(8, 64, 192)
    project_in = partial(token_linear, weight=w_in)
    project_out = partial(token_linear, weight=w_out)
    if wrong == "fp32_packed":
        project_in = partial(project_in, out_dtype=torch.float32)
    elif wrong == "fp16_packed":
        project_in = lambda t: token_linear(t, w_in).half()  # noqa: E731
    elif wrong == "odd_packed_width":
        project_in = partial(token_linear, weight=w_in[:-1])
    elif wrong == "scalar_packed":
        project_in = lambda t: token_linear(t, w_in).sum()  # noqa: E731
    elif wrong == "cpu_packed":
        project_in = lambda t: token_linear(t, w_in).cpu()  # noqa: E731
    elif wrong == "project_out_width":
        project_out = partial(token_linear, weight=w_out[:, :-1])
    elif wrong == "fp32_x":
        x = x.float()
    elif wrong == "cpu_x":
        x, project_in = x.cpu(), partial(token_linear, weight=w_in.cpu())
    with pytest.raises(error, match=match):
        swiglu_ffn(x, project_in, project_out)


@pytest.mark.parametrize(
    ("projections", "trained"),
    [
        ("token_linear", "x"),
        ("token_linear", "w_in"),
        ("token_linear", "w_out"),
        ("f_linear", "x"),
        ("identity", "x"),
        ("batched", "x"),
        ("fp32_result", "x"),
    ],
)
def test_only_second_order_is_refused(projections, trained):
    x, w_in, w_out, _ = _inputs(8, 384 if projections == "identity" else 64, 192)
    if projections == "batched":  # token_linear returns a view for [batch, rows, width]
        x = x.detach().view(2, 4, -1)
    leaves = {"x": x, "w_in": w_in, "w_out": w_out}
    for name, value in leaves.items():
        value.requires_grad_(name == trained)
    leaf = leaves[trained]

    def fp32_linear(t):
        return token_linear(t, w_out).float()

    if projections == "identity":
        project_in = project_out = lambda t: t
    else:
        linear = F.linear if projections == "f_linear" else token_linear
        project_in, project_out = partial(linear, weight=w_in), partial(linear, weight=w_out)
    if projections == "fp32_result":
        project_out = fp32_linear

    def kernel_alone(x):
        packed = project_in(x)
        return project_out(TritonSwiGLUOp()(packed_input=packed, packed_order=ORDER))

    def first_order(forward):
        leaf.grad = None
        y = forward(x)
        y.float().square().sum().backward()
        return y, leaf.grad

    ffn = partial(swiglu_ffn, project_in=project_in, project_out=project_out)
    forwards = [ffn]
    if trained == "x":  # a reentrant checkpoint needs a tensor input with a gradient
        forwards += [partial(checkpoint, ffn, use_reentrant=mode) for mode in (False, True)]
    y, gradient = first_order(kernel_alone)
    for forward in forwards:
        actual_y, actual_gradient = first_order(forward)
        _same("y", actual_y, y)
        _same("gradient", actual_gradient, gradient)

    # A reentrant checkpoint runs its own first-order backward, which hides create_graph.
    for forward in forwards[:2]:
        message = "^swiglu_ffn: create_graph=True is not supported"
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(forward(x).float().square().sum(), leaf, create_graph=True)
        with pytest.raises(RuntimeError, match=message):
            forward(x).float().square().sum().backward(create_graph=True)
        # An in-place edit of a view would drop the refusal without an error.
        for edit in (torch.Tensor.add_, torch.Tensor.mul_, lambda y, v: y[..., 0].fill_(v)):
            with pytest.raises(RuntimeError, match="is being modified inplace"):
                edit(forward(x), 2)

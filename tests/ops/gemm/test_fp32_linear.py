# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``fp32_linear``: its order of sums, its error against FP64, and equal bits for every number of
rows, memory layout, TF32 setting and autocast state."""

import hashlib
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch
import torch.autograd.forward_ad as forward_ad
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.validation.common.batch_invariance import (
    RowwiseCase,
    bits_equal,
    differing_after_chunk_reorder_pad,
    differing_after_restride,
    differing_in_batch,
    differing_with_special_values,
)

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8
    or find_spec("triton") is None,
    reason="fp32_linear needs Triton and a CUDA GPU from SM80",
)
pytestmark = needs_gpu

# Leading shape at 128 samples (one for the patch layer), inputs, outputs.
LAYERS = {
    "action_in_proj": ((128, 10), 32, 1024),
    "action_out_proj": ((128, 10), 1024, 32),
    "time_mlp": ((128,), 1024, 1024),
    "modulation": ((128,), 1024, 3072),
    "patch": ((3, 256), 588, 1152),
    "value_head_out": ((64,), 256, 1),
}
# Inputs, outputs and row counts. Row 07 has 768 rows for each sample, row 16 has one.
ROWS = [
    (32, 1024, (2, 10, 15, 16, 17, 640, 1280)),
    (1024, 32, (2, 10, 15, 16, 17, 640, 1280)),
    (1024, 1024, (2, 16, 17, 64, 65, 128)),
    (1024, 3072, (2, 16, 17, 64, 65, 128)),
    pytest.param(588, 1152, (256, 768, 6144), id="row 07"),
    pytest.param(2048, 1024, (2, 17, 64, 128), id="row 16, layer 1"),
    pytest.param(1024, 512, (2, 17, 64, 128), id="row 16, layer 2"),
    pytest.param(512, 256, (2, 17, 64, 128), id="row 16, layer 3"),
    pytest.param(256, 1, (2, 17, 64, 128), id="row 16, layer 4"),
]


def make_inputs(leading, k, n, seed=0):
    """Input, weight, bias and output gradient. The scales give the product and the gradients of
    input and weight an RMS of 1."""
    generator = torch.Generator().manual_seed(seed)
    rows = torch.Size(leading).numel()
    scale = (rows / (k * n)) ** 0.25
    shapes = ((*leading, k), (n, k), (n,), (*leading, n))
    scales = (1 / (scale * k**0.5), scale, 1, 1 / (scale * n**0.5))
    return [(torch.randn(s, generator=generator) * c).cuda() for s, c in zip(shapes, scales)]


def run(function, inputs):
    """The output and the gradient of every argument; the last input is the output gradient."""
    *leaves, g = inputs
    leaves = [t.detach().requires_grad_() for t in leaves]
    y = function(*leaves)
    return [y.detach(), *torch.autograd.grad(y, leaves, g)]


def all_bits_equal(actual, expected):
    return all(bits_equal(a, e) for a, e in zip(actual, expected, strict=True))


def errors(actual, expected):
    """The largest error of the output and of each gradient, divided by the WS1 FP32 limit of its
    element. NaN on either side counts as infinite."""
    result = []
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        assert a.dtype == torch.float32 and a.shape == e.shape
        limit = resolve_tolerance(
            load_contract(),
            judgment="gradient_accuracy" if i else "forward_accuracy",
            op_class="reduction",
            dtype=torch.float32,
        )
        ratio = (a.double() - e).abs() / (limit.atol + limit.rtol * e.abs())
        result.append(ratio.nan_to_num(torch.inf, torch.inf).max().item())
    return result


def reject_all(wrong, expected):
    """Every tensor misses its limit. A single number can be right by chance, so it is left out."""
    return all(r > 1 for r, e in zip(errors(wrong, expected), expected) if e.numel() > 1)


def assert_wrong_results_fail(actual, expected):
    for factor in (0, 0.5, 1.1):
        assert reject_all([factor * t for t in actual], expected)
    assert reject_all([t.bfloat16().float() for t in actual], expected)
    for i in range(len(actual)):
        for side in (0, 1):
            pair = [list(actual), list(expected)]
            pair[side][i] = pair[side][i].clone()
            pair[side][i].view(-1)[-1] = torch.nan
            assert errors(*pair)[i] == torch.inf


def bf16_linear(x, weight, bias):
    return F.linear(x.bfloat16(), weight.bfloat16(), bias.bfloat16()).float()


def reference(x, weight, bias, g):
    x, weight, bias, g = (t.double() for t in (x, weight, bias, g))
    rows, g_rows = x.flatten(0, -2), g.flatten(0, -2)
    return [x @ weight.t() + bias, g @ weight, g_rows.t() @ rows, g_rows.sum(0)]


@pytest.mark.parametrize("layer", LAYERS)
def test_reference_and_gradients(layer):
    inputs = make_inputs(*LAYERS[layer])
    expected = reference(*inputs)
    actual = run(fp32_linear, inputs)
    largest = errors(actual, expected)
    print(layer, *(f"{e:.4f}" for e in largest))
    assert all(e <= 1 for e in largest)
    assert_wrong_results_fail(actual, expected)
    assert reject_all(run(bf16_linear, inputs), expected)
    without_bias = fp32_linear(*inputs[:2])
    assert errors([without_bias], expected[:1])[0] > 1


def fma(a, b, c):
    """``a * b + c`` with one rounding to FP32. The product is exact in FP64; the sum is rounded to
    an odd last bit, so that the cast does not round twice."""
    product, c = a.double() * b.double(), c.double()
    total = product + c
    part = total - product
    lost = (product - (total - part)) + (c - part)
    even = total.view(torch.int64) % 2 == 0
    odd = torch.nextafter(total, torch.where(lost > 0, torch.inf, -torch.inf).to(total))
    return torch.where((lost != 0) & even, odd, total).float()


def ascending_sum(a, b):
    """``a @ b`` as one FMA chain from +0 over the ascending inner index."""
    total = torch.zeros(a.shape[0], b.shape[1], device=a.device)
    for k in range(a.shape[1]):
        total = fma(a[:, k, None], b[k], total)
    return total


def two_partial_sums(x, weight, bias):
    """A wrong order: ``fp32_linear`` on both halves of the inputs and of the outputs."""
    n, k = (size // 2 for size in weight.shape)
    halves = [
        fp32_linear(x[..., :k], w[:, :k]) + fp32_linear(x[..., k:], w[:, k:])
        for w in (weight[:n], weight[n:])
    ]
    return torch.cat(halves, -1) + bias


@pytest.mark.parametrize(
    "rows, k, n",
    [(1, 256, 1), (1, 300, 130), (16, 32, 1024), (65, 1024, 32), (257, 300, 130)]
    + [(17, 588, 1152), (17, 1024, 3072)],
)
def test_order(rows, k, n):
    inputs = make_inputs((rows,), k, n)
    x, weight, bias, g = inputs
    expected = [
        ascending_sum(x, weight.t()) + bias,
        ascending_sum(g, weight),
        ascending_sum(g.t(), x),
        ascending_sum(g.t(), torch.ones_like(x[:, :1]))[:, 0],
    ]
    assert all_bits_equal(run(fp32_linear, inputs), expected)
    if rows == 1:
        return
    # The comparison sees the order of each of the four sums, and where the bias is added.
    descending = run(fp32_linear, [t.flip(*range(t.ndim)) for t in inputs])
    for wrong, right in zip(descending, expected):
        assert not bits_equal(wrong.flip(*range(wrong.ndim)), right)
    for wrong, right in list(zip(run(two_partial_sums, inputs), expected))[:2]:
        assert not bits_equal(wrong, right)
    bias_first = ascending_sum(
        torch.cat([torch.ones_like(x[:, :1]), x], 1), torch.cat([bias[None], weight.t()])
    )
    assert not bits_equal(bias_first, expected[0])


def rowwise_case(function, k, n):
    _, weight, bias, _ = make_inputs((1,), k, n)

    def make_rows(rows, seed):
        x, _, _, g = make_inputs((rows,), k, n, seed)
        return [x, g]

    def one_call(rows):
        return run(lambda x: function(x, weight, bias), rows)

    return RowwiseCase("linear", ("output", "input gradient"), one_call, make_rows)


@pytest.mark.parametrize("k, n, row_counts", ROWS)
def test_one_row_alone_and_among_many(k, n, row_counts):
    case = rowwise_case(fp32_linear, k, n)
    for rows in row_counts:
        assert differing_in_batch(case, rows) == [], rows
    assert differing_after_chunk_reorder_pad(case, 17) == []
    assert differing_after_restride(case, 17) == []
    assert differing_with_special_values(case, 17, inputs=(0, 1)) == []


@pytest.mark.parametrize("k", [16, 32, 64])
def test_sign_of_zero(k):
    """The last product is negative and underflows, so padding with zeros would change the sign."""
    weight = torch.zeros(k, k, device="cuda")
    weight[-1] = weight[:, -1] = 1e-30
    x = torch.zeros(2, k, device="cuda")
    x[:, -1] = -1e-30
    y, dx, _ = run(fp32_linear, [x, weight, x])
    y_alone, dx_alone, _ = run(fp32_linear, [x[:1], weight, x[:1]])
    assert not y.any() and not dx.any()
    # The kernel fills ``k`` up to a multiple of 32.
    assert (y.signbit() == (k % 32 == 0)).all() and (dx.signbit() == (k % 32 == 0)).all()
    assert all_bits_equal([y[:1], dx[:1]], [y_alone, dx_alone])


def test_an_order_chosen_by_the_number_of_rows_is_found():
    def wrong(x, weight, bias):
        return (fp32_linear if x.shape[0] == 1 else two_partial_sums)(x, weight, bias)

    case = rowwise_case(wrong, 588, 1152)
    assert differing_in_batch(case, 256) == ["output", "input gradient"]


def reversed_strides(t):
    order = tuple(reversed(range(t.ndim)))
    return t.permute(order).clone(memory_format=torch.contiguous_format).permute(order)


@pytest.mark.parametrize(
    "layout",
    [
        reversed_strides,
        lambda t: t.repeat_interleave(2, -1)[..., ::2],
        lambda t: torch.cat([t.new_zeros(1), t.flatten()])[1:].view(t.shape),
    ],
    ids=["reversed strides", "every second element", "storage offset"],
)
def test_memory_layout(layout):
    inputs = make_inputs((3, 5), 588, 1152)
    assert all_bits_equal(run(fp32_linear, [layout(t) for t in inputs]), run(fp32_linear, inputs))


@pytest.mark.parametrize("wanted", [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
def test_only_the_requested_gradients(wanted):
    *arguments, g = inputs = make_inputs((3, 5), 588, 1152)
    output, *gradients = run(fp32_linear, inputs)
    leaves = [t.clone().requires_grad_(i in wanted) for i, t in enumerate(arguments)]
    y = fp32_linear(*leaves)
    assert bits_equal(y, output) and y.requires_grad == bool(wanted)
    if wanted:
        y.backward(g)
    for i, leaf in enumerate(leaves):
        assert bits_equal(leaf.grad, gradients[i]) if i in wanted else leaf.grad is None


def test_without_bias():
    x, weight, bias, g = inputs = make_inputs((3, 5), 588, 1152)
    output, *gradients = run(fp32_linear, inputs)
    product, *without_bias = run(fp32_linear, [x, weight, g])
    assert all_bits_equal([product + bias, *without_bias], [output, *gradients[:2]])


@pytest.mark.parametrize("negated", ["x", "weight", "output gradient"])
def test_lazy_negation(negated):
    """``.conj().imag`` is an FP32 view whose memory holds the opposite sign."""
    x, weight, g = make_inputs((3, 5), 32, 33)[:2] + make_inputs((3, 5), 32, 33)[3:]
    expected = run(fp32_linear, [x, weight, g])

    def lazy(t, name):
        view = torch.complex(torch.zeros_like(t), -t).conj().imag if name == negated else t
        assert view.is_neg() == (name == negated)
        return view

    x, weight = (lazy(t, n).detach().requires_grad_() for t, n in ((x, "x"), (weight, "weight")))
    y = fp32_linear(x, weight)
    gradients = torch.autograd.grad(y, (x, weight), lazy(g, "output gradient"))
    assert all_bits_equal([y.detach(), *gradients], expected)


def test_autograd_modes():
    """A backward is recorded; ``create_graph=True`` and forward mode raise."""
    x, weight, bias, _ = make_inputs((3,), 32, 33)
    leaves = [t.requires_grad_() for t in (x, weight, bias)]
    reset_backward_runtime()
    torch.autograd.grad(fp32_linear(*leaves).sum(), leaves)
    assert snapshot_backward_runtime()["fp32_linear"]["kernel_id"].endswith("_det_gemm_fp32_kernel")
    # The output gradient of the first loss is a constant, that of the second one is not.
    for loss in (torch.sum, lambda y: y.square().sum()):
        for i in range(3):
            only = [t.detach().requires_grad_(i == j) for j, t in enumerate(leaves)]
            with pytest.raises(RuntimeError, match="create_graph=True is not supported"):
                torch.autograd.grad(loss(fp32_linear(*only)), only[i], create_graph=True)
    with forward_ad.dual_level(), pytest.raises(RuntimeError, match="jvp"):
        fp32_linear(forward_ad.make_dual(x.detach(), torch.ones_like(x)), weight, bias)


@pytest.fixture
def set_precision():
    before = torch.get_float32_matmul_precision()
    yield torch.set_float32_matmul_precision
    torch.set_float32_matmul_precision(before)


# With one output, ``F.linear`` does not use TF32, so the value head has no control here.
@pytest.mark.parametrize("layer", [name for name in LAYERS if name != "value_head_out"])
def test_tf32_setting(layer, set_precision):
    inputs = make_inputs(*LAYERS[layer])
    set_precision("highest")
    expected = run(fp32_linear, inputs)
    set_precision("high")
    assert all_bits_equal(run(fp32_linear, inputs), expected)
    # Whether cuBLAS takes TF32 here depends on the card, so this is no assertion.
    native = errors(run(F.linear, inputs), reference(*inputs))
    print(layer, "F.linear with TF32 allowed:", *(f"{e:.3g}" for e in native))


def print_digests():
    """Digests of ``fp32_linear`` under both settings and of ``F.linear`` without TF32."""
    inputs = make_inputs(*LAYERS["action_in_proj"])

    def digest(tensors):
        return hashlib.sha256(b"".join(t.cpu().numpy().tobytes() for t in tensors)).hexdigest()

    torch.set_float32_matmul_precision("high")
    high = digest(run(fp32_linear, inputs))
    torch.set_float32_matmul_precision("highest")
    print(high, digest(run(fp32_linear, inputs)), digest([F.linear(*inputs[:3])]))


def test_tf32_variables():
    """``NVIDIA_TF32_OVERRIDE`` changes cuBLAS below PyTorch's setting, and ``TRITON_F32_DEFAULT``
    is the precision of a Triton product that names none. Both are read once."""
    names = ("NVIDIA_TF32_OVERRIDE", "TRITON_F32_DEFAULT")
    strict = set()
    for name, value in ((None, None), (names[0], "0"), (names[0], "1"), (names[1], "tf32")):
        env = {k: v for k, v in os.environ.items() if k not in names}
        if name is not None:
            env[name] = value
        child = subprocess.run(
            [sys.executable, "-c", f"from {__name__} import print_digests; print_digests()"],
            cwd=Path(__file__).parents[3],
            env=env,
            capture_output=True,
            text=True,
        )
        assert child.returncode == 0, child.stderr
        *digests, native = child.stdout.split()[-3:]
        strict.update(digests)
        # Whether cuBLAS changes depends on the card.
        print(name, value, "F.linear:", native[:8])
    assert len(strict) == 1


def test_autocast():
    inputs = make_inputs(*LAYERS["action_in_proj"])
    expected = run(fp32_linear, inputs)
    with torch.autocast("cuda", torch.bfloat16):
        assert F.linear(*inputs[:3]).dtype == torch.bfloat16
        assert all_bits_equal(run(fp32_linear, inputs), expected)


def replaced(index, change):
    return lambda *inputs: [change(t) if i == index else t for i, t in enumerate(inputs)]


REJECTED = {
    f"{name} {change}": replaced(index, lambda t, change=change: t.to(change))
    for index, name in enumerate(("x", "weight", "bias"))
    for change in (torch.bfloat16, torch.float64, "cpu")
} | {
    "all on the CPU": lambda *inputs: [t.cpu() for t in inputs],
    "no rows": replaced(0, lambda x: x[:0]),
    "transposed weight": replaced(1, lambda weight: weight.t()),
    "transposed weight without bias": lambda x, weight, bias: [x, weight.t()],
    "weight of rank 1": replaced(1, lambda weight: weight[0]),
    "weight of rank 3": replaced(1, lambda weight: weight[None]),
    "bias of one number": replaced(2, lambda bias: bias[:1]),
    "bias of the input width": replaced(2, lambda bias: bias.new_zeros(32)),
    "bias of rank 2": replaced(2, lambda bias: bias[None]),
}


@pytest.mark.parametrize("change", REJECTED)
def test_rejects(change):
    inputs = make_inputs((4,), 32, 48)[:3]
    with pytest.raises((TypeError, ValueError, RuntimeError), match="fp32_linear"):
        fp32_linear(*REJECTED[change](*inputs))


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("torch.version.hip", "6.2", "ROCm"),
        ("rl_engine.backends.shared.triton.gemm.det_gemm._TRITON_AVAILABLE", False, "Triton"),
    ],
)
def test_rejects_other_platforms(name, value, message, monkeypatch):
    inputs = make_inputs((4,), 32, 48)[:3]
    monkeypatch.setattr(name, value)
    with pytest.raises(RuntimeError, match=f"fp32_linear.*{message}"):
        fp32_linear(*inputs)

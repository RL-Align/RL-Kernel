# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Apply the shared bitwise acceptance checks to compiled, single-program reductions."""

import pytest
import torch

from rl_engine.reference.reduction import ordered as torch_ordered

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    from rl_engine.backends.shared.triton.reduction import ordered
    from rl_engine.validation.common.ordered_reduction import torch_rows, triton_rows

    @triton.jit
    def _fused_sum(x, out, SHAPE: tl.constexpr, AXIS: tl.constexpr, ORDER: tl.constexpr):
        """Sum squared values of a computed 3-D tile along one axis or all axes."""
        size: tl.constexpr = SHAPE[0] * SHAPE[1] * SHAPE[2]
        tile = tl.reshape(tl.load(x + tl.arange(0, size)), SHAPE)
        result = ordered.sum(tile * tile, axis=AXIS, reduction_ordering=ORDER)
        if AXIS is None:
            tl.store(out, result)
        else:
            tl.store(out + tl.arange(0, result.numel), tl.reshape(result, (result.numel,)))

    @triton.jit
    def _custom_add(a, b):
        """Exercise a user-supplied addition."""
        return a + b

    @triton.jit
    def _column_sum(x, out):
        row = tl.load(x + tl.arange(0, 512))
        order: tl.constexpr = ordered.ReductionOrdering.COLUMN_FOLD_256
        total = ordered.sum(row, reduction_ordering=order)
        tl.store(out, total)

    @triton.jit
    def _all_orders(x, out):
        """Use every enum member and the default in the same compiled kernel."""
        row = tl.load(x + tl.arange(0, 4))
        column: tl.constexpr = ordered.ReductionOrdering.COLUMN_FOLD_256
        left: tl.constexpr = ordered.ReductionOrdering.LEFT_FOLD
        inner: tl.constexpr = ordered.ReductionOrdering.INNER_TREE
        tl.store(out, ordered.sum(row))
        tl.store(out + 1, ordered.sum(row, reduction_ordering=column))
        tl.store(out + 2, ordered.sum(row, reduction_ordering=left))
        tl.store(out + 3, ordered.sum(row, reduction_ordering=inner))

    @triton.jit
    def _default_order(x, out, ORDER: tl.constexpr):
        """Compare omitted, None and explicit orderings in the same compiled caller."""
        row = tl.load(x + tl.arange(0, 4))
        tl.store(out, ordered.sum(row))
        tl.store(out + 1, ordered.sum(row, reduction_ordering=None))
        tl.store(out + 2, ordered.sum(row, reduction_ordering=ORDER))
        tl.store(out + 3, ordered.reduce(row, 0, _custom_add))
        tl.store(out + 4, ordered.reduce(row, 0, _custom_add, None))
        tl.store(out + 5, ordered.reduce(row, 0, _custom_add, ORDER))

    @triton.jit
    def _single_leaf(x, out, ORDER: tl.constexpr):
        """Compare three combiners on the same scalar."""
        leaf = tl.load(x)
        tl.store(out, ordered.reduce(leaf, 0, _custom_add, ORDER))
        tl.store(out + 1, ordered.sum(leaf, reduction_ordering=ORDER))
        tl.store(out + 2, ordered.reduce(leaf, -1, ordered.mul, ORDER))

    @triton.jit
    def _masked_rows(x, lengths, out, ORDER: tl.constexpr):
        """Let the fused caller select padding and its logical-empty-row result."""
        row = tl.program_id(0)
        length = tl.load(lengths + row)
        cols = tl.arange(0, 4)
        valid = cols < length
        values = tl.load(x + row * 4 + cols, mask=valid, other=0)
        total = ordered.sum(values, reduction_ordering=ORDER)
        product = ordered.reduce(tl.where(valid, values, 1.0), 0, ordered.mul, ORDER)
        tl.store(out + 3 * row, total)
        tl.store(out + 3 * row + 1, product)
        tl.store(out + 3 * row + 2, tl.where(length == 0, 7.0, total))


pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"),
]


@pytest.mark.parametrize("operation", ["sum", "add", "mul", "sub"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("length", [1, 5, 255, 256, 257, 513])
def test_row_conformance(order, check_row_results, operation, dtype, length):
    """Compare a strided training row with the same compact inference row."""
    width = 1 << (length - 1).bit_length()
    stride_two = torch.full((3, 2 * width), torch.nan, device="cuda", dtype=dtype)[:, 1::2]
    stride_two.fill_(1 if operation == "mul" else 0)
    samples = torch.randn((3, length), generator=torch.Generator().manual_seed(41))
    values = 1 + samples.clamp(-1, 1) / 128 if operation == "mul" else samples
    stride_two[:, :length] = values.to(dtype)
    if length == 513 and operation in ("sum", "add"):
        stride_two[1].zero_()
        stride_two[1, :513:256] = stride_two.new_tensor([1e8, -1e8, 1])
    # Train on the middle row of a strided batch, infer on the compact row alone.
    check_row_results(
        stride_two,
        reference=lambda x, **kw: torch_rows(x[1:2], operation, **kw),
        training=lambda x, **kw: triton_rows(x, operation, split_load=True, **kw)[1:2],
        inference=lambda x, **kw: triton_rows(x[1:2].contiguous(), operation, **kw),
        reduction_ordering=order,
    )


@pytest.mark.parametrize("num_warps", [1, 2, 4, 8])
def test_warp_count_preserves_order(order, num_warps):
    """Vary only the warp count for the same FP32 rows and reduction tree."""
    x = torch.randn((3, 512), generator=torch.Generator().manual_seed(41)).to("cuda")
    x[0].zero_()
    x[0, :4] = x.new_tensor([1e8, 1, -1e8, 1])
    expected = torch_rows(x, reduction_ordering=order)
    actual = triton_rows(x, reduction_ordering=order, num_warps=num_warps)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_nonfinite_rows(order):
    """Compare NaN positions and preserve every bit of the other outputs."""
    x = torch.tensor(
        [
            [torch.inf, -torch.inf, 1, 1],
            [1, torch.nan, 2, 3],
            [torch.inf, 1, 2, 3],
            [-torch.inf, 1, 2, 3],
            [-0.0, -0.0, -0.0, -0.0],
            [1e8, 1, -1e8, 1],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    expected = torch_rows(x, reduction_ordering=order)
    actual = triton_rows(x, reduction_ordering=order)
    nan = torch.isnan(expected)
    assert torch.equal(torch.isnan(actual), nan)
    assert torch.equal(actual[~nan].view(torch.int32), expected[~nan].view(torch.int32))


@pytest.mark.parametrize(
    ("shape", "axis"),
    [((2, 4, 4), axis) for axis in (None, 0, 1, -1)] + [((2, 512, 4), 1), ((1, 1, 4096), -1)],
)
def test_computed_tile_axes(order, shape, axis):
    """Remove the selected axis and preserve the remaining dimension order."""
    x = torch.randn(shape, generator=torch.Generator().manual_seed(9)).to("cuda")
    expected = torch_ordered.sum(x * x, axis, order)
    actual = torch.empty_like(expected)
    _fused_sum[(1,)](x, actual, shape, axis, order, enable_fp_fusion=False)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_fused_caller_handles_masked_lanes(order):
    """Distinguish a logical empty row from a row that contains real zeros."""
    x = torch.tensor([[9, 9, 9, 9], [0, 0, 0, 0], [2, 3, 9, 9]], device="cuda", dtype=torch.float32)
    lengths = torch.tensor([0, 4, 2], device=x.device)
    actual = x.new_empty((3, 3))
    _masked_rows[(3,)](x, lengths, actual, order, enable_fp_fusion=False)
    # The same sum is zero for the empty and all-zero rows. The caller selects 7 only for the first.
    expected = x.new_tensor([[0, 1, 7], [0, 0, 0], [5, 6, 5]])
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("bits", [-0x80000000, 0x7F800001], ids=["negative_zero", "signaling_nan"])
def test_single_leaf(order, bits):
    """Loading a single leaf preserves its bits for all three combiners."""
    x = torch.tensor(bits, dtype=torch.int32, device="cuda").view(torch.float32)
    actual = x.new_empty(3)
    _single_leaf[(1,)](x, actual, order, enable_fp_fusion=False)
    expected = torch.stack(
        (
            torch_ordered.reduce(x, 0, lambda a, b: a + b, order),
            torch_ordered.sum(x, reduction_ordering=order),
            torch_ordered.reduce(x, -1, torch.mul, order),
        )
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert actual.view(torch.int32).tolist() == [bits] * 3


def test_column_fold_negative_zero_across_blocks():
    x = torch.full((1, 512), -0.0, dtype=torch.float32, device="cuda")
    result = x.new_empty(1)
    _column_sum[(1,)](x, result, enable_fp_fusion=False)
    assert torch.equal(result.view(torch.int32), x[:, 0].view(torch.int32))


def test_inner_tree_caller_padding_signed_zero():
    order = torch_ordered.ReductionOrdering.INNER_TREE
    tile = torch.tensor([[-0.0] * 5 + [0.0] * 3], dtype=torch.float32, device="cuda")
    expected = torch_ordered.sum(tile, axis=-1, reduction_ordering=order)
    actual = triton_rows(tile, reduction_ordering=order)
    assert expected.view(torch.int32).item() == 0
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [4096, 32768])
def test_long_strided_row(order, dtype, width):
    """Exercise long stride-two rows up to the largest benchmark width."""
    x = torch.randn((1, 2 * width), generator=torch.Generator().manual_seed(41)).to("cuda", dtype)
    row = x[:, ::2]
    actual = triton_rows(row, reduction_ordering=order)
    expected = torch_ordered.sum(row, -1, order)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("stride", [1, 2])
def test_left_fold_carries_across_chunks(stride):
    """Independent reductions of the two halves would return zero instead of one."""
    order = torch_ordered.ReductionOrdering.LEFT_FOLD
    x = torch.zeros((1, 32768 * stride), device="cuda", dtype=torch.float32)[:, ::stride]
    x[0, 0] = 1e8
    x[0, 16384] = -1e8
    x[0, 16385] = 1
    actual = triton_rows(x, reduction_ordering=order)
    assert actual.item() == 1.0


@pytest.mark.parametrize(("dtype", "magnitude"), [(torch.float32, 1e8), (torch.bfloat16, 1024)])
def test_default_ordering(dtype, magnitude):
    """Check a tree-sensitive sum and the sign of a zero result against PyTorch."""
    order = torch_ordered.ReductionOrdering.INNER_TREE
    for values in ([magnitude, 1, -magnitude, 1], [-0.0] * 4):
        x = torch.tensor(values, device="cuda", dtype=dtype)
        actual = x.new_empty(6)
        _default_order[(1,)](x, actual, order, enable_fp_fusion=False)
        expected = torch_ordered.sum(x, reduction_ordering=order).repeat(6)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_orderings_share_one_kernel():
    """The default matches the adjacent-pair tree alongside both alternative strategies."""
    x = torch.tensor([1e8, 1, -1e8, 1], device="cuda")
    actual = x.new_empty(4)
    _all_orders[(1,)](x, actual, enable_fp_fusion=False)
    order = torch_ordered.ReductionOrdering
    expected = torch.stack(
        (
            torch_ordered.sum(x),
            torch_ordered.sum(x, reduction_ordering=order.COLUMN_FOLD_256),
            torch_ordered.sum(x, reduction_ordering=order.LEFT_FOLD),
            torch_ordered.sum(x, reduction_ordering=order.INNER_TREE),
        )
    )
    assert expected.tolist() == [0.0, 2.0, 1.0, 0.0]
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_left_fold_keeps_one_accumulator_across_groups():
    """Adding group subtotals would lose the final one on these FP32 rows."""
    x = torch.zeros((2, 512), device="cuda", dtype=torch.float32)
    x[:, 0] = 1e8
    x[:, 1] = 1
    for row, boundary in enumerate((32, 256)):
        x[row, boundary] = -1e8
        x[row, boundary + 1] = 1
    order = torch_ordered.ReductionOrdering.LEFT_FOLD
    expected = x.new_ones(2)
    assert torch.equal(torch_ordered.sum(x, 1, order), expected)
    assert torch.equal(triton_rows(x, reduction_ordering=order), expected)


def test_benchmark_row_shape(order):
    """Return zero output rows directly and reject an unprepared zero-width input."""
    empty = torch.empty(3, 0, device="cuda")
    with pytest.raises(ValueError, match="positive power-of-two width"):
        triton_rows(empty, reduction_ordering=order)
    assert triton_rows(empty.T, reduction_ordering=order).shape == (0,)


@pytest.mark.parametrize(
    ("source_dtype", "operand_dtype", "value"),
    [
        (torch.bool, torch.int32, True),
        (torch.int8, torch.int8, 127),
        (torch.uint8, torch.uint8, 255),
        (torch.uint16, torch.int32, 32768),
        (torch.uint32, torch.int64, 2**31),
        (torch.uint64, torch.int64, 2**31 - 1),
    ],
)
def test_integer_columns(order, source_dtype, operand_dtype, value):
    """Compare native add and mul on the same caller-prepared integer operands."""
    source = torch.tensor([[value, value], [1, 0]], dtype=source_dtype, device="cuda")
    x = source.to(operand_dtype)
    for operation in ("sum", "mul"):
        actual = triton_rows(x, operation, order)
        expected = torch_rows(x, operation, order)
        assert actual.dtype == expected.dtype == operand_dtype and torch.equal(actual, expected)


def test_backward_and_rollout(order, check_row_results):
    """Compare a weight gradient with an inference sum over the same contributions."""

    class ScaleRows(torch.autograd.Function):
        """Reduce along the row on the autograd backward path."""

        @staticmethod
        def forward(ctx, x, weight):
            """Scale each row by its shared weight."""
            ctx.save_for_backward(x)
            return x * weight[:, None]

        @staticmethod
        def backward(ctx, grad_y):
            """Reduce the contributions to each weight using the selected ordering."""
            (x,) = ctx.saved_tensors
            return None, triton_rows(x * grad_y, reduction_ordering=order, split_load=True)

    def weight_gradient(x, *, reduction_ordering):
        """Use a unit upstream gradient to compare with the inference sum."""
        weight = x.new_ones(x.shape[0], requires_grad=True)
        return torch.autograd.grad(ScaleRows.apply(x, weight).sum(), weight)[0]

    x = torch.tensor([[1e8, 1, -1e8, 1]], device="cuda")
    check_row_results(
        x,
        reference=torch_rows,
        training=weight_gradient,
        inference=triton_rows,
        reduction_ordering=order,
    )
    if order is torch_ordered.ReductionOrdering.COLUMN_FOLD_256:
        expected = torch_rows(x, reduction_ordering=order)
        error = (expected.double() - x.double().sum(-1)).abs()
        assert expected.item() == 2 and error.item() == 0

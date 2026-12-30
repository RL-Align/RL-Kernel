# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""FP32 paths of the shared Triton GEMM on a CUDA device: the full-K product with an optional
bias, the 128-term chunks, and the canonical tree with FP32 nodes."""

import math
import os

import pytest
import torch

from rl_engine.backends.shared.triton.gemm import det_gemm

DTYPES = pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
    ids=["bf16", "fp32", "bf16-fp32", "fp32-bf16"],
)


@pytest.fixture(scope="module", autouse=True)
def require_fp32_gpu():
    reason = None
    if torch.version.hip is not None or not torch.cuda.is_available():
        reason = "Shared FP32 regression requires an NVIDIA CUDA device"
    elif torch.cuda.get_device_capability()[0] < 9:
        reason = "Shared FP32 regression requires CUDA SM90+"
    elif not det_gemm._TRITON_AVAILABLE:
        reason = "Shared FP32 regression requires Triton"
    if reason:
        if os.environ.get("RL_KERNEL_REQUIRE_FP32_GPU") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)


def _randn(shape, seed, dtype=torch.float32):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, generator=generator, device="cuda").to(dtype)


def _assert_bytes(actual, expected):
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _assert_within_fp32_bound(actual, a, b, bias=None, roundings=None):
    """|error| <= gamma_n (|a| |b| + |bias|), with n the most FP32 roundings one term goes through.

    By default n is K + 1: one running sum over K, then the bias."""

    a, b = a.double(), b.double()
    exact, scale = a @ b, a.abs() @ b.abs()
    if bias is not None:
        exact, scale = exact + bias.double(), scale + bias.double().abs()
    nu = (roundings or a.shape[1] + 1) * 2.0**-24
    assert torch.isfinite(actual).all()
    assert bool(((actual.double() - exact).abs() <= nu / (1 - nu) * scale).all())


@pytest.mark.parametrize("shape", [(1, 65, 73), (33, 129, 67), (129, 5376, 73)])
@DTYPES
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_full_k_accuracy_and_row_invariance(shape, a_dtype, b_dtype, strided):
    m, k, n = shape
    a, b = _randn((m, k), 420, a_dtype), _randn((k, n), 421, b_dtype)
    if strided:
        a, b = a.t().contiguous().t(), b.t().contiguous().t()

    def gemm(lhs, rhs):
        return det_gemm._triton_gemm(lhs, rhs, output_dtype=torch.float32)

    actual = gemm(a, b)
    _assert_within_fp32_bound(actual, a, b)
    _assert_bytes(actual, gemm(a, b))
    _assert_bytes(actual, gemm(a.flip(0), b).flip(0))
    _assert_bytes(actual, torch.cat([gemm(part, b) for part in a.split(31)]))
    _assert_bytes(actual, det_gemm.TritonDetGemmOp().forward_fp32(a, b))


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_full_k_bias_and_aligned_loads(aligned, strided):
    m, k, n = (33, 128, 64) if aligned else (33, 129, 67)
    a, b, bias = _randn((m, k), 422), _randn((k, n), 423), _randn((n,), 424)
    if strided:
        a, b = a.t().contiguous().t(), b.t().contiguous().t()
        bias = bias.repeat_interleave(2)[::2]
    actual = det_gemm._triton_gemm_fp32(a, b, bias=bias, aligned_tiles=aligned)
    _assert_within_fp32_bound(actual, a, b, bias)
    # The bias is one FP32 add after the product; dropping the load masks changes no bit.
    _assert_bytes(actual, det_gemm._triton_gemm_fp32(a, b) + bias)
    _assert_bytes(actual, det_gemm._triton_gemm_fp32(a, b, bias=bias))


@pytest.mark.parametrize("entry", ["full_k", "chunked"])
@pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
    ids=["bf16-fp32", "fp32-bf16"],
)
def test_mixed_operands_give_the_fp32_operand_bytes(entry, a_dtype, b_dtype):
    """A mixed BF16/FP32 pair gives the bytes of the same values passed as two FP32 tensors.

    Triton 3.7.1 on sm_100 ran a mixed pair on the TF32 MMA, rounding the FP32 operand, so
    the two calls differed.
    """

    gemm = {
        "full_k": lambda lhs, rhs: det_gemm._triton_gemm_fp32(lhs, rhs),
        "chunked": det_gemm._triton_chunked_gemm_fp32,
    }[entry]
    a, b = _randn((33, 5377), 738, a_dtype), _randn((5377, 67), 739, b_dtype)
    _assert_bytes(gemm(a, b), gemm(a.float(), b.float()))


# K=32769 adds the 257th partial; K=102816 is the longest H3 landscape layout.
@pytest.mark.parametrize("k", [127, 128, 129, 257, 5376, 32768, 32769, 102816])
def test_chunked_strides_rows_and_workspace(k, monkeypatch):
    a, b = _randn((k, 7), 420).t(), _randn((k, 96), 421)
    expected = det_gemm._triton_chunked_gemm_fp32(a.contiguous(), b)
    # The product, 32 adds in a tile, 2 tiles to a half, 2 halves, then the tree over the chunks
    # (balanced with Triton 3.8.0; the longer chains of 3.7.1 stay inside this bound here, too).
    levels = math.ceil(math.log2(math.ceil(k / 128)))
    _assert_within_fp32_bound(expected, a, b, roundings=1 + 32 + 2 + 1 + levels)
    _assert_bytes(det_gemm._triton_chunked_gemm_fp32(a, b), expected)
    _assert_bytes(det_gemm._triton_chunked_gemm_fp32(a, b, tile=(128, 32, 4)), expected)
    _assert_bytes(det_gemm._triton_chunked_gemm_fp32(a[2:5], b), expected[2:5])
    monkeypatch.setattr(det_gemm, "_MAX_TREE_WORKSPACE_ELEMENTS", ((k + 127) // 128) * 96 * 2)
    _assert_bytes(det_gemm._triton_chunked_gemm_fp32(a, b), expected)


@pytest.mark.parametrize("n", [1, 5, 73, 96])
def test_chunked_rows_do_not_depend_on_the_row_count(n):
    """The sum over the chunks has one order, whatever the number of output elements."""

    a, b = _randn((48, 5376), 426), _randn((5376, n), 427)
    expected = det_gemm._triton_chunked_gemm_fp32(a, b)
    for rows in (1, 7, 16, 33):
        _assert_bytes(det_gemm._triton_chunked_gemm_fp32(a[:rows], b), expected[:rows])


def test_order_of_the_additions():
    """Next to 1, a running sum loses every term of 2**-24; the sum of a 32-term tile is kept."""

    a, b = torch.ones(1, 128, device="cuda"), torch.zeros(128, 1, device="cuda")
    b[0] = b[64] = 1
    b[32:64] = b[96:] = 2.0**-24
    # The full-K product is one running sum; a chunk adds the sums of its four tiles.
    assert det_gemm._triton_gemm_fp32(a, b).item() == 2
    assert det_gemm._triton_chunked_gemm_fp32(a, b).item() == 2 + 2.0**-18
    # The last two tiles are added to each other before they meet the 1.
    b.zero_()
    b[0], b[64], b[96] = 1, 2.0**-24, 2.0**-24
    assert det_gemm._triton_chunked_gemm_fp32(a, b).item() == 1 + 2.0**-23


@pytest.mark.parametrize(
    "m,k,n,chunked,transposed",
    [
        pytest.param(65537, 32769, 1, False, False, id="a"),
        pytest.param(1, 32769, 65537, False, False, id="b"),
        pytest.param(65537, 1, 32769, False, False, id="output"),
        pytest.param(65537, 32769, 1, True, False, id="a-chunked"),
        pytest.param(65537, 32769, 1, True, True, id="a-chunked-transposed"),
        pytest.param(1, 32769, 65537, True, False, id="b-chunked"),
        pytest.param(1, 32769, 65537, True, True, id="b-chunked-transposed"),
    ],
)
def test_offsets_above_int32(m, k, n, chunked, transposed):
    """The last element of an operand or of the output is over 2**31 elements from the first."""

    free, _ = torch.cuda.mem_get_info()
    if free < 10 * 2**30:
        pytest.skip("needs 10 GiB of free GPU memory for a tensor with more than 2**31 elements")
    generator = torch.Generator(device="cuda").manual_seed(425)

    def operand(rows, columns):
        shape = (columns, rows) if transposed else (rows, columns)
        value = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        return value.t() if transposed else value

    gemm = det_gemm._triton_chunked_gemm_fp32 if chunked else det_gemm._triton_gemm_fp32
    a, b = operand(m, k), operand(k, n)
    _assert_bytes(gemm(a, b)[-1:, -1:], gemm(a[-1:].contiguous(), b[:, -1:].contiguous()))


def _bf16_with_row_stride(rows, columns, stride):
    """A [rows, columns] view of a tensor whose rows are ``stride`` elements long."""

    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 2**30:
        pytest.skip("needs 12 GiB of free GPU memory for a tensor with more than 2**31 elements")
    generator = torch.Generator(device="cuda").manual_seed(426)
    full = torch.empty((rows, stride), device="cuda", dtype=torch.bfloat16)
    return full.normal_(generator=generator)[:, :columns]


def test_offsets_above_int32_inside_one_tile_full_k():
    """Row 63 of the first tile starts over 2**31 elements into the operand."""

    k = 34_100_000
    a, b = _bf16_with_row_stride(64, k, k), torch.zeros((k, 1), device="cuda", dtype=torch.bfloat16)
    b[-4096:] = 1  # the last columns, which only the wide offsets reach
    c = det_gemm._triton_gemm_fp32(a, b)
    _assert_bytes(c[-1:], det_gemm._triton_gemm_fp32(a[-1:], b))
    assert c.abs().min() > 0


@pytest.mark.parametrize("operand", ["a", "b", "a-transposed"])
def test_offsets_above_int32_inside_one_tile_chunked(operand):
    """The chunks read strided operands: rows (or K terms) many million elements apart."""

    tile = (128, 64, 4)
    if operand == "a":
        a, b = _bf16_with_row_stride(128, 257, 17_000_000), _randn((257, 3), 427, torch.bfloat16)
    elif operand == "b":
        a, b = (
            _randn((3, 257), 427, torch.bfloat16),
            _bf16_with_row_stride(128, 257, 17_000_000).t(),
        )
        tile = (64, 128, 4)
    else:  # K terms 31 and 32, i.e. the last of the first K tile and the first of the second
        a, b = _bf16_with_row_stride(33, 5, 70_000_000).t(), _randn((33, 3), 427, torch.bfloat16)
    c = det_gemm._triton_chunked_gemm_fp32(a, b, tile=tile)
    _assert_bytes(c, det_gemm._triton_chunked_gemm_fp32(a.contiguous(), b.contiguous(), tile=tile))


def test_only_large_strides_use_wide_offsets():
    def exceed(row_stride, block_m=64, transposed=False):
        a = torch.empty((32, row_stride), device="meta")
        return det_gemm._tile_offsets_exceed_int32(a.t() if transposed else a, b, block_m, 64)

    b = torch.empty((32, 8), device="meta")
    assert not exceed(151_936)
    assert not exceed(34_087_041)  # 63 rows and one K tile: 2**31 - 33
    assert exceed(34_087_042)
    assert not exceed(16_000_000, block_m=128)
    assert exceed(17_000_000, block_m=128)
    assert not exceed(2**26 - 2, transposed=True)
    assert exceed(2**26, transposed=True)  # the step to the next K tile


def test_fp32_tree_with_more_reduction_blocks_than_the_cuda_grid_limit():
    """4096 x 4096 outputs are 65,536 blocks of 256; CUDA takes at most 65,535 on the Y axis."""

    a, b = _randn((4096, 96), 428), _randn((96, 4096), 429)
    plan = det_gemm._build_tree_plan(96)
    assert plan.node_count * 4096 * 4096 <= det_gemm._MAX_TREE_WORKSPACE_ELEMENTS  # no row split

    def gemm(lhs):
        return det_gemm._triton_tree_gemm(lhs, b, output_dtype=torch.float32)

    _assert_bytes(gemm(a), torch.cat([gemm(part) for part in a.split(1000)]))


def test_key_order_with_rows_far_apart():
    """Row 3580 of a view starts 2,148,000,000 elements into the tensor, past 2**31."""

    rows, stride = 4096, 600_000
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("needs 12 GiB of free GPU memory for a tensor with more than 2**31 elements")
    full = torch.empty((rows, stride), device="cuda", dtype=torch.int32)
    keys = full[:, :2]
    keys[:, 0], keys[:, 1] = 0, torch.arange(rows, device="cuda")
    assert keys.stride() == (stride, 1)
    assert det_gemm._triton_keys_are_canonical(keys)
    keys[4000, 1] = 3999  # equal to the row before
    assert not det_gemm._triton_keys_are_canonical(keys)


FP32_GEMMS = pytest.mark.parametrize(
    "gemm",
    [det_gemm._triton_gemm_fp32, det_gemm._triton_chunked_gemm_fp32],
    ids=["full_k", "chunked"],
)


@FP32_GEMMS
def test_rejects_operands_that_do_not_fit(gemm):
    a, b = torch.ones((64, 128), device="cuda"), torch.ones((32, 64), device="cuda")
    with pytest.raises(ValueError, match="K mismatch"):
        gemm(a, b)
    with pytest.raises(ValueError, match="2-D"):
        gemm(a[0], b)
    with pytest.raises(RuntimeError, match="one accelerator device"):
        gemm(a[:, :32], b.cpu())


@FP32_GEMMS
@pytest.mark.parametrize("shape", [(3, 0, 5), (0, 4, 5), (3, 4, 0)], ids=["k", "m", "n"])
def test_empty_operands_match_torch(gemm, shape):
    m, k, n = shape
    a, b = torch.ones((m, k), device="cuda"), torch.ones((k, n), device="cuda")
    _assert_bytes(gemm(a, b), a @ b)


def test_bias_must_have_one_value_per_column():
    a, b = _randn((64, 32), 430), _randn((32, 64), 431)
    for shape in [(1,), (63,), (1, 64), ()]:
        with pytest.raises(ValueError, match="bias must have shape"):
            det_gemm._triton_gemm_fp32(a, b, bias=torch.ones(shape, device="cuda"))
    with pytest.raises(RuntimeError, match="bias must be on"):
        det_gemm._triton_gemm_fp32(a, b, bias=torch.ones(64))
    bias = _randn((64,), 432)
    _assert_bytes(
        det_gemm._triton_gemm_fp32(a[:, :0], b[:0], bias=bias), bias.expand(64, 64).contiguous()
    )


def _fp32_tree_reference(a, b):
    # Evaluate the existing plan with independent CPU FP32 scalar arithmetic.
    a, b = a.cpu(), b.cpu()
    plan = det_gemm._build_tree_plan(a.shape[1])
    nodes = {}
    for start, length, node in zip(
        plan.leaf_starts, plan.leaf_lengths, plan.leaf_nodes, strict=True
    ):
        value = torch.zeros(a.shape[0], b.shape[1])
        for k in range(start, start + length):
            value = value + a[:, k, None] * b[k, None, :]
        nodes[node] = value
    for level in plan.reduction_levels:
        for lower, upper, output in level:
            nodes[output] = nodes[lower] + nodes[upper]
    return nodes[plan.root]


@pytest.mark.parametrize("k", [31, 33, 129, 5376])
def test_fp32_tree_preserves_fp32_nodes(k):
    torch.manual_seed(420)
    a, b = torch.randn(3, k, device="cuda"), torch.randn(k, 5, device="cuda")
    output = det_gemm._triton_tree_gemm(a, b, output_dtype=torch.float32)
    assert output.dtype == torch.float32
    _assert_bytes(output.cpu(), _fp32_tree_reference(a, b))
    with torch.inference_mode():
        inference = det_gemm._triton_tree_gemm(a, b, output_dtype=torch.float32)
    _assert_bytes(inference, output)


@pytest.mark.parametrize("k", [64, 65, 128, 1024, 13104])
def test_fp32_tree_default_schedule_and_bias_match_scalar_reference(k):
    torch.manual_seed(422)
    # Multirow FP32 calls use the original schedule; bias retains one-row fusion.
    a = torch.randn(k, 3, device="cuda").t()
    b = torch.randn(k, 5, device="cuda")

    def gemm(a, b):
        return det_gemm._triton_tree_gemm(
            a,
            b,
            output_dtype=torch.float32,
            preserve_a_strides=True,
        )

    result = gemm(a, b)
    _assert_bytes(result.cpu(), _fp32_tree_reference(a, b))
    _assert_bytes(gemm(a[:1], b), result[:1])


@pytest.mark.parametrize(
    "k,fused",
    [
        (1, False),
        (32, False),
        (64, True),
        (65, False),
        (128, True),
        (129, False),
        (256, True),
        (1024, True),
        (13104, True),
    ],
)
def test_bias_tree_workspace_preserves_chunked_outputs(k, fused, monkeypatch):
    a, b = torch.ones(1, k, device="cuda"), torch.randn(k, 5, device="cuda")
    plan = det_gemm._device_tree_plan(k, a.device)
    assert (plan.rocm_leaf_reduction is not None) == fused
    assert plan.leaf_nodes.tolist() == list(plan.host.leaf_nodes)
    node_arrays = [plan.leaf_nodes]
    node_arrays.extend(nodes for level in plan.reduction_levels for nodes in level)
    if fused:
        node_arrays.append(plan.rocm_leaf_reduction[-1])
        node_arrays.extend(
            nodes for pair in plan.rocm_fused_reduction_pairs_after_leaf for nodes in pair
        )
    for nodes in node_arrays:
        assert bool(torch.all((nodes >= 0) & (nodes < plan.host.node_count)))
    expected = det_gemm._triton_tree_gemm(a, b, output_dtype=torch.float32)
    _assert_bytes(expected.cpu(), _fp32_tree_reference(a, b))
    monkeypatch.setattr(det_gemm, "_MAX_TREE_WORKSPACE_ELEMENTS", plan.host.node_count * 2)
    _assert_bytes(det_gemm._triton_tree_gemm(a, b, output_dtype=torch.float32), expected)


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("k", [129, 5376, 13104])
def test_shortened_fp32_leaves_preserve_padded_arithmetic(rows, k, monkeypatch):
    class PaddedLeaves:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                kwargs["LEAF_LOOP_BOUND"] = det_gemm._BLOCK_K
                return self.kernel[grid](*args, **kwargs)

            return launch

    torch.manual_seed(423)
    a = torch.randn(k, rows, device="cuda").t()
    b = torch.randn(k, 5, device="cuda")
    inputs = [(a, b)]
    # Include signed zero, gradual underflow, and non-finite propagation.
    for value in (-0.0, torch.finfo(torch.float32).tiny / 8, float("inf"), float("nan")):
        inputs.append((torch.full_like(a, value), b))
    actual = [
        det_gemm._triton_tree_gemm(a, b, output_dtype=torch.float32, preserve_a_strides=True)
        for a, b in inputs
    ]
    for name in ("_det_gemm_kernel", "_det_gemm_tree_leaf_reduce_rocm_kernel"):
        monkeypatch.setattr(det_gemm, name, PaddedLeaves(getattr(det_gemm, name)))
    for (a, b), output in zip(inputs, actual, strict=True):
        padded = det_gemm._triton_tree_gemm(
            a, b, output_dtype=torch.float32, preserve_a_strides=True
        )
        _assert_bytes(output, padded)

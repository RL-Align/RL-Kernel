# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise the shared FP32 GEMM default index path on a real CUDA device."""

import inspect
import os

import pytest
import torch

from rl_engine.backends.shared.triton.gemm import det_gemm
from rl_engine.contracts.numerical import load_contract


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
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.fixture
def default_index_launches(monkeypatch):
    """Observe real launches without substituting another implementation."""
    kernel = det_gemm._det_gemm_fp32_kernel
    default_index = inspect.signature(kernel.fn).parameters["INDEX_64"].default
    assert default_index is False
    launches = []

    class ObservedKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                # The general caller must exercise the default specialization.
                assert "INDEX_64" not in kwargs
                assert kwargs["PROMOTE_INPUTS"] is True
                assert kwargs["COMPENSATED"] is True
                result = kernel[grid](*args, **kwargs)
                launches.append(default_index)
                return result

            return launch

    monkeypatch.setattr(det_gemm, "_det_gemm_fp32_kernel", ObservedKernel())
    return launches


def assert_same_bytes(actual, expected):
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("shape", [(1, 65, 73), (33, 129, 67), (129, 5376, 73)])
@pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
    ids=["bf16", "fp32", "bf16-fp32", "fp32-bf16"],
)
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_shared_fp32_default_index_accuracy_and_invariance(
    shape, a_dtype, b_dtype, strided, default_index_launches
):
    m, k, n = shape
    generator = torch.Generator(device="cuda").manual_seed(420)
    a = torch.randn((m, k), generator=generator, device="cuda").to(a_dtype)
    b = torch.randn((k, n), generator=generator, device="cuda").to(b_dtype)
    if strided:
        a = a.t().contiguous().t()
        b = b.t().contiguous().t()

    def gemm(lhs, rhs):
        return det_gemm._triton_gemm(lhs, rhs, output_dtype=torch.float32)

    actual = gemm(a, b)
    reference = a.float() @ b.float()
    tolerance = load_contract()["accuracy"]["default"]["reduction"]["float32"]
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, **tolerance)
    assert_same_bytes(actual, gemm(a, b))
    assert_same_bytes(actual, gemm(a.flip(0), b).flip(0))
    chunks = torch.cat([gemm(part, b) for part in a.split(31)])
    assert_same_bytes(actual, chunks)
    # Cover the public FP32-output operator entry point as well as its helper.
    assert_same_bytes(actual, det_gemm.TritonDetGemmOp().forward_fp32(a, b))
    assert len(default_index_launches) == 4 + len(a.split(31))
    assert all(index_64 is False for index_64 in default_index_launches)


@pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
    ids=["bf16", "fp32", "bf16-fp32", "fp32-bf16"],
)
def test_shared_fp32_retains_small_terms_between_large_tiles(
    a_dtype, b_dtype, default_index_launches
):
    # Each tile contributes one exactly representable value. An ordinary FP32
    # left fold loses both unit terms; compensated accumulation retains them.
    a = torch.ones((1, 128), device="cuda", dtype=a_dtype)
    b = torch.zeros((128, 1), device="cuda", dtype=b_dtype)
    b[0, 0], b[32, 0], b[64, 0], b[96, 0] = 2**24, 1, 1, -(2**24)
    expected = (a.double() @ b.double()).float()
    assert expected.item() == 2.0
    actual = det_gemm.TritonDetGemmOp().forward_fp32(a, b)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert default_index_launches == [False]


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_shared_fp32_bias_and_aligned_loads(aligned, strided, default_index_launches):
    m, k, n = (33, 128, 64) if aligned else (33, 129, 67)
    generator = torch.Generator(device="cuda").manual_seed(421)
    a = torch.randn((m, k), generator=generator, device="cuda")
    b = torch.randn((k, n), generator=generator, device="cuda")
    bias = torch.randn((n,), generator=generator, device="cuda")
    if strided:
        a = a.t().contiguous().t()
        b = b.t().contiguous().t()
        bias = bias.repeat_interleave(2)[::2]

    def gemm():
        return det_gemm._triton_gemm_fp32(
            a, b, bias=bias, aligned_tiles=aligned, cuda_fp32_compensation=True
        )

    actual = gemm()
    tolerance = load_contract()["accuracy"]["default"]["reduction"]["float32"]
    torch.testing.assert_close(actual, a @ b + bias, **tolerance)
    assert_same_bytes(actual, gemm())
    assert default_index_launches == [False, False]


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
    generator = torch.Generator(device="cuda").manual_seed(738)
    a = torch.randn((33, 5377), generator=generator, device="cuda").to(a_dtype)
    b = torch.randn((5377, 67), generator=generator, device="cuda").to(b_dtype)
    assert_same_bytes(gemm(a, b), gemm(a.float(), b.float()))


@pytest.mark.parametrize("k", [129, 257])
def test_upstream_chunked_fp32_reduction_keeps_tail_and_repeat(k):
    generator = torch.Generator(device="cuda").manual_seed(422)
    a = torch.randn((33, k), generator=generator, device="cuda")
    b = torch.randn((k, 67), generator=generator, device="cuda")
    actual = det_gemm._triton_chunked_gemm_fp32(a, b)
    tolerance = load_contract()["accuracy"]["default"]["reduction"]["float32"]
    torch.testing.assert_close(actual, (a.double() @ b.double()).float(), **tolerance)
    assert_same_bytes(actual, det_gemm._triton_chunked_gemm_fp32(a, b))


def _in_order_compensated_sum(partial: torch.Tensor) -> torch.Tensor:
    """The merge's declared arithmetic, in torch: chunk 0, 1, ... with Kahan compensation."""
    total = partial[0].clone()
    correction = torch.zeros_like(total)
    for value in partial[1:]:
        adjusted = value - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    return total


@pytest.mark.parametrize("chunks", [1, 2, 42, 43])
def test_chunk_merge_is_the_in_order_compensated_sum(chunks):
    generator = torch.Generator(device="cuda").manual_seed(738)
    # Mixed magnitudes so the compensation changes the result.
    scale = torch.logspace(-4, 4, chunks, device="cuda")[:, None, None]
    partial = torch.randn((chunks, 37, 96), generator=generator, device="cuda") * scale
    actual = det_gemm._merge_fp32_chunks(partial)
    assert_same_bytes(actual, _in_order_compensated_sum(partial))
    if chunks > 2:
        plain = partial[0].clone()
        for value in partial[1:]:
            plain = plain + value
        assert not torch.equal(actual, plain)  # the compensation was not folded away


@pytest.mark.parametrize(("block_c", "num_warps"), [(64, 4), (256, 8), (512, 4), (1024, 2)])
def test_chunk_merge_does_not_depend_on_launch(block_c, num_warps):
    generator = torch.Generator(device="cuda").manual_seed(739)
    partial = torch.randn((42, 129, 96), generator=generator, device="cuda")
    reference = det_gemm._merge_fp32_chunks(partial)
    assert_same_bytes(
        det_gemm._merge_fp32_chunks(partial, block_c=block_c, num_warps=num_warps), reference
    )


def test_chunked_gemm_merges_its_partials_in_order(monkeypatch):
    generator = torch.Generator(device="cuda").manual_seed(740)
    a = torch.randn((65, 5376), generator=generator, device="cuda")
    b = torch.randn((5376, 96), generator=generator, device="cuda")
    partials = []
    original = det_gemm._merge_fp32_chunks

    def observe(partial, **kwargs):
        partials.append(partial.clone())
        return original(partial, **kwargs)

    monkeypatch.setattr(det_gemm, "_merge_fp32_chunks", observe)
    actual = det_gemm._triton_chunked_gemm_fp32(a, b)
    (partial,) = partials
    assert partial.shape == (42, 65, 96)
    assert_same_bytes(actual, _in_order_compensated_sum(partial))

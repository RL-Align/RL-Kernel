# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Precision, empty reductions and device ownership for native CUDA GEMM."""

import pytest
import torch

from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp
from rl_engine.backends.extension import _C

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
        reason="native Hopper GEMM",
    ),
]


@pytest.fixture(scope="module", autouse=True)
def require_hopper_build():
    if not hasattr(_C, "lm_head_sm90_forward_fp32") or not _C.det_gemm_sm90_compiled():
        pytest.skip("build with KERNEL_ALIGN_FORCE_SM90=1 and KERNEL_ALIGN_DET_GEMM_SM90=1")


@pytest.mark.parametrize("k,n", [(64, 64), (96, 64), (96, 65), (65, 33), (2048, 512)])
def test_native_fp32_is_tree_output_cast(k, n):
    # M=129 crosses a tile boundary. N=65 forces the scalar reduction.
    op = DetGemmOp()
    gen = torch.Generator(device="cuda").manual_seed(645)
    a = torch.randn(129, k, generator=gen, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, generator=gen, device="cuda", dtype=torch.bfloat16)
    expected = op(a, b).float()
    for chunk in (129, 64, 1):
        actual = torch.cat([op.forward_fp32(part, b) for part in a.split(chunk)])
        assert actual.dtype == torch.float32
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_fp32_output_preserves_bf16_rounding_but_rowwise_accumulates_in_fp32():
    op = DetGemmOp()
    a = torch.ones(3, 64, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(64, 64, device="cuda", dtype=torch.bfloat16)
    # The first leaf rounds 257 to 256, the second leaf keeps -255.
    b[0], b[1], b[32], b[33] = 256, 1, -256, 1
    ones = torch.ones(3, 64, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(op.forward_fp32(a, b), ones, rtol=0, atol=0)
    torch.testing.assert_close(op.forward_accum_fp32(a, b), 2 * ones, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m,k,n", [(5, 0, 128), (0, 32, 64), (5, 32, 0), (0, 0, 0)])
def test_rowwise_empty_reductions_and_gradients(dtype, m, k, n):
    a = torch.ones(m, k, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.ones(k, n, device="cuda", dtype=dtype, requires_grad=True)
    out = DetGemmOp().forward_accum_fp32(a, b)
    da, db = torch.autograd.grad(out, (a, b), torch.ones_like(out))
    torch.cuda.synchronize()
    # K=0 zeros the output, M=0 zeros dB, and N=0 zeros dA.
    expected = torch.zeros(m, n, device=a.device, dtype=torch.float32)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(da, torch.zeros_like(a), rtol=0, atol=0)
    torch.testing.assert_close(db, torch.zeros_like(b), rtol=0, atol=0)


def test_empty_reduction_preserves_input_and_lm_head_checks():
    a = torch.empty(5, 0, device="cuda", dtype=torch.bfloat16)
    b = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros(5, 128, device=a.device, dtype=torch.float32)
    torch.testing.assert_close(_C.det_gemm_fwd_fp32(a, b), expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="K mismatch"):
        _C.det_gemm_rowwise_fwd_fp32(a, b.new_empty((1, 128)))
    with pytest.raises(RuntimeError, match="CUDA tensors"):
        _C.det_gemm_rowwise_fwd_fp32(a, b.cpu())
    with pytest.raises(RuntimeError, match="supports fp32"):
        _C.det_gemm_rowwise_fwd_fp32(a.int(), b)
    with pytest.raises(RuntimeError, match="hidden dimension must be non-zero"):
        _C.lm_head_sm90_forward_fp32(a, b.t(), None)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or torch.cuda.get_device_capability(1)[0] != 9,
    reason="requires two Hopper GPUs",
)
@pytest.mark.parametrize(
    "name,left,right,shape,value,dtype",
    [
        ("det_gemm_fwd", (5, 33), (33, 7), (5, 7), 33, torch.bfloat16),
        ("det_gemm_fwd_fp32", (128, 64), (64, 64), (128, 64), 64, torch.float32),
        ("det_gemm_fwd_fp32", (5, 33), (33, 7), (5, 7), 33, torch.float32),
        ("det_gemm_fwd_fp32", (5, 0), (0, 7), (5, 7), 0, torch.float32),
        ("det_gemm_rowwise_fwd_fp32", (5, 64), (64, 7), (5, 7), 64, torch.float32),
        ("det_gemm_rowwise_fwd_fp32", (5, 0), (0, 7), (5, 7), 0, torch.float32),
        # Small token counts take a separate launch outside gemm_dispatch.
        ("det_gemm_db_transposed", (3, 5), (3, 7), (7, 5), 3, torch.bfloat16),
    ],
)
def test_two_gpus_reject_mixed_inputs_and_guard_device(name, left, right, shape, value, dtype):
    op = getattr(_C, name)
    stream = torch.cuda.Stream(device=1)
    with torch.cuda.device(1), torch.cuda.stream(stream):
        a = torch.zeros(left, device="cuda:1", dtype=torch.bfloat16)
        b = torch.ones(right, device="cuda:1", dtype=torch.bfloat16)
        with torch.cuda.device(0):
            other = torch.empty(left, device="cuda:0", dtype=a.dtype)
            with pytest.raises(RuntimeError, match="same CUDA device"):
                op(other, b)
            assert torch.cuda.current_device() == 0
        # A launch on another stream could read the initial zeros.
        stream.synchronize()
        torch.cuda._sleep(20_000_000)
        a.fill_(1)
        with torch.cuda.device(0):
            out = op(a, b)
            assert torch.cuda.current_device() == 0
            assert torch.cuda.current_stream(1) == stream
        expected = torch.full(shape, value, device=a.device, dtype=dtype)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

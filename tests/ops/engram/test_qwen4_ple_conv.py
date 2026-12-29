# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Packed history, independent VJP oracle, and prefill/decode consistency."""

import pytest
import torch

from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _validate_conv_grid, ple_conv_cuda
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import dilated_conv
from tests.ops.engram.qwen4_ple_vjp_oracle import assert_same_bits, conv_oracle

GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA CUDA required"
)


@pytest.mark.parametrize("lengths,reach", [((65526,), 9), ((0,) * 65535, 9), ((65535,), 0)])
def test_conv_grid_accepts_boundary(lengths, reach):
    _validate_conv_grid(lengths, reach)


@pytest.mark.parametrize("lengths,reach", [((65527,), 9), ((0,) * 65536, 9), ((65536,), 0)])
def test_conv_grid_rejects_oversized_launch(lengths, reach):
    with pytest.raises(ValueError, match="split long sequences"):
        _validate_conv_grid(lengths, reach)


def inputs(lengths=(0, 2, 11), width=7, taps=4, dilation=3, dtype=torch.float32, device="cpu"):
    g = torch.Generator().manual_seed(92312)

    def rand(shape):
        return (
            (torch.randn(shape, generator=g) * 0.2).to(device=device, dtype=dtype).requires_grad_()
        )

    return (
        rand((sum(lengths), 4, width)),
        rand((4, width, taps)),
        rand((len(lengths), (taps - 1) * dilation, 4, width)),
    )


def test_conv_oracle_gradcheck_including_state():
    args = inputs(lengths=(0, 2), width=2, taps=2, dilation=2, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x, w, s: conv_oracle(x, w, (0, 2), dilation=2, state=s), args, fast_mode=True
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_conv_oracle_matches_semantic_forward(dtype):
    x, w, s = inputs(dtype=dtype)
    for got, expected in zip(
        conv_oracle(x, w, (0, 2, 11), state=s), dilated_conv(x, w, (0, 2, 11), state=s), strict=True
    ):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


@GPU
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "lengths,width,taps,dilation",
    [
        ((0, 0), 13, 4, 3),
        ((0, 2, 11), 13, 4, 3),
        ((1, 17), 2048, 4, 3),
        ((3, 1), 7, 1, 1),
        ((7,), 13, 3, 2),
    ],
)
def test_cuda_conv_forward_backward(dtype, lengths, width, taps, dilation):
    x, w, s = inputs(lengths, width, taps, dilation, dtype, "cuda")
    before = s.detach().clone()
    actual = ple_conv_cuda(x, w, lengths, dilation=dilation, state=s)
    expected = conv_oracle(x, w, lengths, dilation=dilation, state=s)
    tol = 0.01 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual[0], expected[0], rtol=tol, atol=tol)
    assert_same_bits(actual[1], expected[1])
    assert torch.equal(s, before)
    assert actual[1].data_ptr() != s.data_ptr() or s.numel() == 0
    dy = tuple(torch.randn_like(out) for out in actual)
    da = torch.autograd.grad(actual, (x, w, s), dy)
    de = torch.autograd.grad(expected, (x, w, s), dy)
    for got, want in zip(da, de, strict=True):
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)


@GPU
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_conv_prefill_decode_and_packed_isolation(dtype):
    x, w, s = inputs((13, 7), width=13, dtype=dtype, device="cuda")
    whole, final = ple_conv_cuda(x, w, (13, 7), state=s)
    pieces = []
    history = s[:1]
    for start, stop in ((0, 2), (2, 3), (3, 13)):
        out, history = ple_conv_cuda(x[start:stop], w, (stop - start,), state=history)
        pieces.append(out)
    assert_same_bits(torch.cat(pieces), whole[:13])
    assert_same_bits(history[0], final[0])
    alone, state = ple_conv_cuda(x[13:], w, (7,), state=s[1:])
    assert_same_bits(alone, whole[13:])
    assert_same_bits(state[0], final[1])


@GPU
@pytest.mark.parametrize("use", ["output", "state", "both"])
def test_cuda_conv_repeatability_and_unused_gradients(use):
    x, w, s = inputs(device="cuda")
    grads = []
    for _ in range(2):
        out = ple_conv_cuda(x, w, (0, 2, 11), state=s)
        chosen = out if use == "both" else (out[use == "state"],)
        grads.append(
            torch.autograd.grad(
                chosen, (x, w, s), tuple(torch.ones_like(t) for t in chosen), allow_unused=True
            )
        )
    for a, b in zip(*grads, strict=True):
        if a is None:
            assert b is None
        else:
            assert_same_bits(a, b)
    assert (grads[0][1] is None) == (use == "state")


@GPU
def test_cuda_conv_strides_and_rejected_contracts():
    x, w, s = inputs((8,), width=13, device="cuda")
    actual = ple_conv_cuda(x[::2], w, (4,), state=s)
    expected = ple_conv_cuda(x[::2].contiguous(), w, (4,), state=s)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    for lengths, dilation in (((7,), 3), ((8,), 0), ((8,), 1.5), ((True, 7), 3)):
        with pytest.raises(ValueError):
            ple_conv_cuda(x, w, lengths, dilation=dilation, state=s)
    with pytest.raises(ValueError, match="state"):
        ple_conv_cuda(x, w, (8,), state=s[:, :-1])


@GPU
def test_cuda_conv_history_preserves_raw_bf16_bits():
    # State movement is a copy, even for signed zeros and noncanonical NaN payloads.
    raw = torch.tensor([0, -32768, 32705, 32641], dtype=torch.int16, device="cuda")
    state = raw.view(torch.bfloat16).reshape(1, 1, 1, 4).expand(1, 9, 1, 4).clone()
    x = torch.empty((0, 1, 4), device="cuda", dtype=torch.bfloat16)
    w = torch.zeros((1, 4, 4), device="cuda", dtype=torch.bfloat16)
    _, new = ple_conv_cuda(x, w, (0,), state=state)
    assert torch.equal(new.view(torch.int16), state.view(torch.int16))


@pytest.mark.parametrize("dilation", [1.5, True, False, 0, -1])
def test_reference_rejects_invalid_dilation(dilation):
    x, w, _ = inputs()
    with pytest.raises(ValueError, match="dilation"):
        dilated_conv(x, w, (0, 2, 11), dilation=dilation)


@GPU
def test_state_only_skips_weight_kernel(monkeypatch):
    from rl_engine.backends.shared.triton.embedding import qwen4_ple_conv as backend

    monkeypatch.setattr(backend, "_weight_backward", None)
    x, w, s = inputs(device="cuda")
    _, hist = ple_conv_cuda(x, w, (0, 2, 11), state=s)
    _, ref = dilated_conv(x, w, (0, 2, 11), state=s)
    dy = torch.randn_like(hist)
    got = torch.autograd.grad(hist, (x, w, s), dy, allow_unused=True)
    want = torch.autograd.grad(ref, (x, s), dy)
    assert got[1] is None
    assert torch.equal(got[0], want[0]) and torch.equal(got[2], want[1])


@GPU
def test_state_storage_beyond_signed_int32():
    # One row beyond 2**31 with the released history geometry. Zero tokens
    # make both state copies independently checkable, including the last row.
    n = 2**31 // (9 * 4 * 2048) + 1
    if torch.cuda.mem_get_info()[0] < 24 * 1024**3:
        pytest.skip("large state boundary requires 24 GiB free")
    x = torch.empty((0, 4, 2048), device="cuda", dtype=torch.bfloat16)
    w = x.new_zeros((4, 2048, 4))
    s = x.new_zeros((n, 9, 4, 2048))
    s[-1].fill_(3)
    s.requires_grad_()
    _, out = ple_conv_cuda(x, w, (0,) * n, state=s)
    assert torch.equal(out, s)
    (ds,) = torch.autograd.grad(out, s, s.detach())
    assert torch.equal(ds, s)

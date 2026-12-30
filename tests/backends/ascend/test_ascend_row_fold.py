# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PR1: compare pre-cast FP32 bits, including order-sensitive chunk boundaries."""

import pytest
import torch

from rl_engine.ops.autograd import vjp_fp32 as vjp


def _oracle(rows):
    total = torch.zeros(rows.shape[1:], device=rows.device, dtype=torch.float32)
    for row in rows.unbind(0):
        total = total + row.float()
    return total


def _bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    dtype = torch.int32 if a.dtype == torch.float32 else torch.int16
    lhs = a.detach().cpu().contiguous().reshape(-1).view(dtype)
    rhs = b.detach().cpu().contiguous().reshape(-1).view(dtype)
    torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)


def _sensitive(rows, cols):
    # The first chunk ends in +2**24. Adding 1 before subtracting that
    # value loses the 1. Folding the second chunk separately gives a different result.
    values = torch.zeros(rows, cols)
    values[127] = 2**24
    values[128] = 1
    values[129] = -(2**24)
    values[130] = 7
    return values


def test_oracle_distinguishes_chunk_partial_sums():
    x = _sensitive(257, 33)
    assert (_oracle(x) == 7).all()
    assert (_oracle(x[:128]) + _oracle(x[128:]) == 8).all()


@pytest.mark.parametrize("shape", [(0, 7), (3, 0), (7,), (5, 2, 3)])
def test_portable_fold(shape):
    x = torch.randn(shape, dtype=torch.bfloat16)
    _bits(vjp.reduce_rows_fp32(x), _oracle(x))


def test_one_bit_hidden_by_bf16():
    x = torch.ones(128)
    y = x.clone()
    y.view(torch.int32)[7] += 1
    _bits(x.bfloat16(), y.bfloat16())
    with pytest.raises(AssertionError):
        _bits(x, y)


@pytest.fixture
def npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU is unavailable")
    from rl_engine import _C_npu

    assert hasattr(_C_npu, "reduce_rows_fp32_left_fold"), "rebuild _C_npu with PR1"
    return _C_npu


@pytest.mark.parametrize(
    "rows,cols",
    [
        (0, 128),
        (7, 0),
        (1, 1),
        (3, 7),
        (127, 31),
        (128, 32),
        (129, 33),
        (255, 65),
        (256, 127),
        (257, 129),
        (13, 4097),
        (560, 4096),
        (560 * 8, 128),
        (560 * 32, 128),
    ],
)
def test_npu_raw_and_dispatch(npu, rows, cols):
    host = torch.randn(rows, cols, generator=torch.Generator().manual_seed(17))
    x = host.to("npu")
    ref = _oracle(host)
    for _ in range(2):
        _bits(npu.reduce_rows_fp32_left_fold(x), ref)
    _bits(vjp.reduce_rows_fp32(x), ref)


def test_npu_sensitive_strided_and_current_stream(npu):
    with torch.npu.stream(torch.npu.Stream()):
        x = _sensitive(257, 33).to("npu")
        _bits(vjp.reduce_rows_fp32(x), torch.full((33,), 7.0))
        y = torch.randn(257, 3, 7, generator=torch.Generator().manual_seed(91))
        z = y.bfloat16().to("npu").transpose(1, 2)
        _bits(vjp.reduce_rows_fp32(z), _oracle(y.bfloat16().transpose(1, 2)))
        _bits(vjp.reduce_rows_fp32(x[:, 0]), torch.tensor(7.0))
        _bits(vjp.reduce_rows_fp32(x[:, ::2]), torch.full((17,), 7.0))


def test_npu_autograd_and_launch_error(npu, monkeypatch):
    def fail(_):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(npu, "reduce_rows_fp32_left_fold", fail)
    x = torch.randn(3, 128, device="npu", requires_grad=True)
    vjp.reduce_rows_fp32(x).sum().backward()
    _bits(x.grad, torch.ones_like(x))
    with pytest.raises(RuntimeError, match="launch failed"):
        vjp.reduce_rows_fp32(x.detach())


def test_npu_older_extension(npu, monkeypatch):
    monkeypatch.delattr(npu, "reduce_rows_fp32_left_fold")
    x = torch.randn(7, 128, device="npu")
    _bits(vjp.reduce_rows_fp32(x), _oracle(x))


def test_npu_raw_contract(npu):
    fn = npu.reduce_rows_fp32_left_fold
    with pytest.raises(RuntimeError, match="NPU tensor"):
        fn(torch.ones(2, 3))
    x = torch.ones(2, 3, device="npu")
    with pytest.raises(RuntimeError, match="columns"):
        fn(x.flatten())
    with pytest.raises(RuntimeError, match="FP32"):
        fn(x.bfloat16())
    with pytest.raises(RuntimeError, match="contiguous"):
        fn(x.t())


@pytest.mark.parametrize("heads,hidden", [(32, 128), (8, 128), (1, 4096)])
def test_npu_norm_training_and_decode_after_update(npu, monkeypatch, heads, hidden):
    from rl_engine.backends.ascend.norm import rmsnorm

    monkeypatch.setattr(rmsnorm, "_C_npu", npu)
    monkeypatch.setattr(rmsnorm, "_NPU_EXT_AVAILABLE", True)
    op = rmsnorm.RMSNormAscendOp()
    gen = torch.Generator().manual_seed(361)
    shape = (17, heads, hidden)
    x0, dy = [torch.randn(shape, generator=gen).bfloat16().to("npu") for _ in range(2)]
    w0 = torch.ones(hidden, dtype=torch.bfloat16, device="npu")
    # Small synthetic LM head for the block norm case. Q/K norm is checked
    # at the attention input boundary, where its output is consumed.
    if heads == 1:
        head = torch.randn(256, hidden, generator=gen).mul_(hidden**-0.5).bfloat16().to("npu")

    def selected_logp(states):
        logits = npu.det_gemm_ascend_fwd_rhs_transposed(states[:, 0, :].contiguous(), head)
        labels = torch.full((states.shape[0],), 13, dtype=torch.long, device="npu")
        return npu.fused_logp_ascend(logits.float(), labels)

    called = []
    native = npu.reduce_rows_fp32_left_fold

    def traced(rows):
        called.append(tuple(rows.shape))
        result = native(rows)
        # Compare raw FP32 bits before the RMSNorm wrapper casts dWeight.
        _bits(result, _oracle(rows))
        return result

    def run():
        x = x0.detach().clone().requires_grad_()
        w = w0.detach().clone().requires_grad_()
        y = op(x, w)
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        # Use a real nonzero update. Compare both layouts after the update.
        updated = (w.detach().float() - dw.float() / 128).bfloat16()
        assert torch.isfinite(dw.float()).all().item()
        assert not torch.equal(updated.cpu(), w0.cpu())
        with torch.no_grad():
            full = op(x0, updated)
            decode = op(x0[8:9], updated)
        _bits(full[8:9], decode)
        outputs = (y, dx, dw, updated, full, decode)
        if heads == 1:
            batch_logp = selected_logp(full)
            decode_logp = selected_logp(decode)
            assert torch.isfinite(batch_logp).all().item()
            _bits(batch_logp[8:9], decode_logp)
            outputs += (batch_logp, decode_logp)
        return outputs

    with monkeypatch.context() as ref:
        ref.setattr(vjp, "reduce_rows_fp32", _oracle)
        reference = run()
    monkeypatch.setattr(npu, "reduce_rows_fp32_left_fold", traced)
    actual = run()
    for old, new in zip(reference, actual, strict=True):
        _bits(old, new)
    assert called == [(17 * heads, hidden)]

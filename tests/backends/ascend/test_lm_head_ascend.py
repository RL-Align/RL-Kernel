# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU batch-invariant LM-head projection.

Validates the same two orthogonal properties as the CUDA deterministic op:

1. **Correctness** - output matches the ``NativeLMHeadOp.forward_fp32`` ground
   truth within the reduction contract tolerance. The Ascend C kernel mirrors
   the SM90 CUDA kernel's structure (one output element per block, full
   hidden-dimension fp32 reduction over a fixed tile order); the hardware
   reduction trees differ from CUDA's (and from torch.mv's), so the
   comparison is tolerance-based.
2. **Batch-invariance** - a row's logits are bitwise identical regardless of
   batch size, batch position, or how many AI-core blocks were launched
   (each element is reduced end-to-end by one block; no Split-K merge).
"""

import pytest
import torch

from rl_engine.reference.embedding.lm_head import NativeLMHeadOp

# Accuracy tolerances from the gtest contract, "reduction" op class.
_ATOL = {
    torch.float32: 1.0e-4,
    torch.bfloat16: 5.0e-2,
    torch.float16: 1.0e-3,
}
_RTOL = {
    torch.float32: 1.0e-4,
    torch.bfloat16: 2.0e-2,
    torch.float16: 1.0e-3,
}
# Gradient tolerances from the gtest contract, "gradient_accuracy" reduction row.
_GRAD_ATOL = {
    torch.float32: 1.0e-4,
    torch.bfloat16: 1.0e-1,
    torch.float16: 1.0e-3,
}
_GRAD_RTOL = {
    torch.float32: 1.0e-4,
    torch.bfloat16: 2.0e-2,
    torch.float16: 1.0e-3,
}


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine.backends.ascend.embedding.lm_head import _NPU_EXT_AVAILABLE, _C_npu
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "lm_head_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="lm_head_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    from rl_engine.backends.ascend.embedding.lm_head import AscendLMHeadOp

    return AscendLMHeadOp()


def _make_inputs(shape, vocab, hidden, dtype, seed=0, with_bias=False):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    hidden_t = torch.randn(*shape, hidden, dtype=dtype, generator=generator).to("npu")
    weight = torch.randn(vocab, hidden, dtype=dtype, generator=generator).to("npu")
    bias = torch.randn(vocab, dtype=dtype, generator=generator).to("npu") if with_bias else None
    return hidden_t, weight, bias


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@requires_ascend
class TestAscendLMHeadCorrectness:
    def test_forward_matches_pytorch_reference(self, dtype):
        op = _get_op()
        hidden, weight, _ = _make_inputs((3, 5), 129, 1000, dtype)
        out = op(hidden, weight)
        ref = NativeLMHeadOp().forward_fp32(hidden, weight)
        assert out.dtype == dtype
        assert out.shape == (3, 5, 129)
        assert torch.allclose(out.float(), ref.float(), atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_forward_fp32_matches_reference(self, dtype):
        op = _get_op()
        hidden, weight, _ = _make_inputs((3, 5), 129, 1000, dtype)
        out = op.forward_fp32(hidden, weight)
        ref = NativeLMHeadOp().forward_fp32(hidden, weight)
        assert out.dtype == torch.float32
        assert torch.allclose(out, ref, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_forward_with_bias(self, dtype):
        op = _get_op()
        hidden, weight, bias = _make_inputs((3, 5), 129, 1000, dtype, with_bias=True)
        out = op(hidden, weight, bias=bias)
        ref = NativeLMHeadOp().forward_fp32(hidden, weight, bias=bias)
        assert torch.allclose(out.float(), ref.float(), atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_output_shape_leading_dims(self, dtype):
        op = _get_op()
        hidden, weight, _ = _make_inputs((2, 4, 3), 17, 64, dtype)
        out = op(hidden, weight)
        assert out.shape == (2, 4, 3, 17)

    def test_backward_matches_native_reference(self, dtype):
        # The native reference runs the fp32 path: torch.mv on NPU rejects
        # bf16, and the fp32 path keeps both VJPs in the same accumulation
        # dtype so the comparison isolates the matmul-tree drift.
        op = _get_op()
        hidden, weight, _ = _make_inputs((3, 5), 129, 1000, dtype)
        grad_out = torch.randn(3, 5, 129, device="npu", dtype=dtype)

        h_a = hidden.clone().requires_grad_()
        w_a = weight.clone().requires_grad_()
        op(h_a, w_a).backward(grad_out)

        h_n = hidden.clone().requires_grad_()
        w_n = weight.clone().requires_grad_()
        NativeLMHeadOp().forward_fp32(h_n, w_n).backward(grad_out)

        assert torch.allclose(
            h_a.grad.float(), h_n.grad.float(), atol=_GRAD_ATOL[dtype], rtol=_GRAD_RTOL[dtype]
        )
        assert torch.allclose(
            w_a.grad.float(), w_n.grad.float(), atol=_GRAD_ATOL[dtype], rtol=_GRAD_RTOL[dtype]
        )

    def test_backward_with_bias(self, dtype):
        op = _get_op()
        hidden, weight, bias = _make_inputs((3, 5), 129, 1000, dtype, with_bias=True)
        grad_out = torch.randn(3, 5, 129, device="npu", dtype=dtype)

        h_a = hidden.clone().requires_grad_()
        w_a = weight.clone().requires_grad_()
        b_a = bias.clone().requires_grad_()
        op(h_a, w_a, bias=b_a).backward(grad_out)
        assert b_a.grad is not None
        assert b_a.grad.shape == (129,)
        assert torch.isfinite(b_a.grad).all()

        b_n = bias.clone().requires_grad_()
        NativeLMHeadOp().forward_fp32(hidden, weight, bias=b_n).backward(grad_out)
        assert torch.allclose(
            b_a.grad.float(), b_n.grad.float(), atol=_GRAD_ATOL[dtype], rtol=_GRAD_RTOL[dtype]
        )


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendLMHeadBatchInvariance:
    def test_batch_size_1_vs_n(self):
        # One fixed hidden row embedded in batches of growing size: its logits
        # must be bitwise identical regardless of batch size.
        dtype = torch.bfloat16
        op = _get_op()
        alone_hidden, weight, _ = _make_inputs((1,), 129, 1000, dtype, seed=7)
        alone = op(alone_hidden, weight)[0]
        for batch in (2, 4, 16, 300):  # 300 rows -> > MAX_BLOCKS strided blocks
            hidden, _, _ = _make_inputs((batch,), 129, 1000, dtype, seed=7)
            hidden[0].copy_(alone_hidden[0])
            in_batch = op(hidden, weight)[0]  # same weight table throughout
            assert torch.equal(alone, in_batch), f"drift at batch_size={batch}"

    def test_different_positions_in_batch(self):
        # The same row content copied to every position projects bitwise
        # identically regardless of where it lands.
        dtype = torch.float16
        op = _get_op()
        hidden, weight, _ = _make_inputs((8,), 129, 1000, dtype, seed=11)
        base = hidden[0].clone()
        for pos in range(1, 8):
            hidden[pos].copy_(base)
        out = op(hidden, weight)
        for pos in range(1, 8):
            assert torch.equal(out[pos], out[0]), f"drift at position={pos}"

    def test_multi_tile_rows(self):
        # hidden > TILE_LENGTH (4096): the reduction spans multiple tiles.
        dtype = torch.float32
        op = _get_op()
        hidden, weight, _ = _make_inputs((4,), 129, 10000, dtype, seed=5)
        out = op(hidden, weight)
        assert torch.equal(out, op(hidden, weight))

    def test_repeated_runs_deterministic(self):
        dtype = torch.bfloat16
        hidden, weight, _ = _make_inputs((3, 5), 129, 1000, dtype, seed=5)
        op = _get_op()
        first = op(hidden, weight)
        for _ in range(3):
            again = op(hidden, weight)
            assert torch.equal(first, again)


# ---------------------------------------------------------------------------
# Registry dispatch
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendRegistryDispatch:
    def test_get_op_lm_head(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("lm_head", device="npu")
        assert type(op).__name__ == "AscendLMHeadOp"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("needs", [(True, True, True), (True, False, False), (False, False, True)])
def test_projection_vjp_slabs_and_requested_gradients(monkeypatch, dtype, needs):
    import rl_engine.backends.ascend.embedding.lm_head as lm

    calls = []

    def rowwise(a, b):
        calls.append((a.shape, b.shape))
        # A fixed logical K fold isolates the slab scheduler from CPU BLAS heuristics.
        result = torch.zeros(a.size(0), b.size(1))
        for k in range(a.size(1)):
            result.add_(a[:, k, None].float() * b[k].float())
        return result

    monkeypatch.setattr(lm, "_rowwise_fp32", rowwise)
    torch.manual_seed(7)
    x = torch.randn(2, 3, 14, dtype=dtype)[..., ::2]
    w = torch.randn(11, 14, dtype=dtype)[:, ::2]
    b = torch.randn(11, dtype=dtype)
    g = torch.randn(2, 3, 22)[..., ::2] / 8
    oracle = [t.double().requires_grad_() for t in (x, w, b)]
    refs = torch.autograd.grad(torch.nn.functional.linear(*oracle), oracle, g.double())
    full = lm._projection_vjp(x, w, b, g, needs)
    calls.clear()
    monkeypatch.setattr(lm, "_WORKSPACE_ELEMENTS", 22)
    split = lm._projection_vjp(x, w, b, g, needs)
    assert len(calls) == 4 * needs[0] + 4 * needs[1]
    for requested, ref, first, second in zip(needs, refs, full[:3], split[:3], strict=True):
        if not requested:
            assert first is second is None
            continue
        assert first.dtype == dtype
        torch.testing.assert_close(
            first.double(), ref, atol=_GRAD_ATOL[dtype], rtol=_GRAD_RTOL[dtype]
        )
        assert torch.equal(
            first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8)
        )


def test_megatron_projection_autograd_and_empty_rows(monkeypatch):
    import rl_engine.backends.ascend.embedding.lm_head as lm
    from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime

    class Gemm:
        linear = staticmethod(torch.nn.functional.linear)

    monkeypatch.setattr(lm, "_rowwise_fp32", torch.mm)
    w = torch.nn.Parameter(torch.randn(11, 7))
    optimizer = torch.optim.SGD([w], lr=0.1)
    before = w.detach().clone()
    first = None
    for count in (0, 3, 3):
        x = torch.ones(count, 7, requires_grad=True)
        logits = lm.megatron_lm_head(x, w, Gemm())
        (-logits.log_softmax(-1)[:, 0].sum()).backward()
        assert x.grad.shape == x.shape
        if not count:
            assert not w.grad.count_nonzero()
        elif first is None:
            first = w.grad.clone()
        else:
            assert torch.equal(w.grad, first * 2)
    assert snapshot_backward_runtime()["lm_head"]["impl"] == lm.AscendLMHeadOp.backward_impl
    optimizer.step()
    assert not torch.equal(before, w)


@requires_ascend
@pytest.mark.parametrize("vocab,width", [(32769, 13), (151936, 4096)])
def test_vocab_reduction_bitwise(monkeypatch, vocab, width):
    import rl_engine.backends.ascend.embedding.lm_head as lm

    op = _get_op()
    x = torch.ones(1, width, dtype=torch.bfloat16, device="npu", requires_grad=True)
    w = torch.ones(vocab, width, dtype=x.dtype, device=x.device, requires_grad=True)
    b = torch.zeros(vocab, device=x.device, requires_grad=True)
    g = torch.ones(1, vocab, device=x.device) / 1024
    for limit in (1 << 23, 1 << 24):
        monkeypatch.setattr(lm, "_WORKSPACE_ELEMENTS", limit)
        grads = torch.autograd.grad(op.forward_fp32(x, w, bias=b), (x, w, b), g)
        for grad, expected in zip(grads, (vocab / 1024, 1 / 1024, 1 / 1024), strict=True):
            assert torch.equal(grad, torch.full_like(grad, expected))
        if limit == 1 << 23:
            baseline = grads
        else:
            for a, c in zip(baseline, grads, strict=True):
                assert torch.equal(a.view(torch.uint8), c.view(torch.uint8))


@requires_ascend
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_backward_layout_and_slab_bits(monkeypatch, dtype):
    import rl_engine.backends.ascend.embedding.lm_head as lm

    op = _get_op()
    x, w, b = _make_inputs((2, 3), 257, 66, dtype, with_bias=True)
    inputs = [t.requires_grad_() for t in (x[..., ::2], w[:, ::2], b)]
    g = torch.randn(2, 3, 257, device=x.device)

    def run(x, w, b):
        return torch.autograd.grad(op.forward_fp32(x, w, bias=b), (x, w, b), g)

    baseline = run(*inputs)
    monkeypatch.setattr(lm, "_WORKSPACE_ELEMENTS", 1024)
    for other in (run(*inputs), run(*(t.contiguous() for t in inputs))):
        for a, c in zip(baseline, other, strict=True):
            assert torch.equal(a.contiguous().view(torch.uint8), c.contiguous().view(torch.uint8))


@requires_ascend
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("width", [1, 7, 8, 32, 63, 64, 65, 128, 192, 256])
def test_projection_panel_bits(dtype, width):
    # A zero bias forces the original one-dot path with identical arithmetic.
    op = _get_op()
    x, w, _ = _make_inputs((35,), 131, width, dtype)
    bias = torch.zeros(len(w), dtype=torch.float32, device=x.device)
    actual = op(x, w)
    reference = op(x, w, bias=bias)
    assert torch.equal(actual.cpu().view(torch.uint8), reference.cpu().view(torch.uint8))


@requires_ascend
@pytest.mark.parametrize("rows", [8, 24, 32, 64, 128])
def test_bf16_weight_grad_matches_fp32_tree(monkeypatch, rows):
    import rl_engine.backends.ascend.embedding.lm_head as lm

    torch.manual_seed(19)
    x, w, _ = _make_inputs((rows,), 259, 129, torch.bfloat16)
    grad = torch.randn(rows, 259, device=x.device, dtype=x.dtype)
    expected = lm._rowwise_fp32(grad.t(), x).to(x.dtype)
    for workspace in (1 << 23, 8192):
        monkeypatch.setattr(lm, "_WORKSPACE_ELEMENTS", workspace)
        actual = lm._projection_vjp(x, w, None, grad, (False, True, False))[1]
        assert torch.equal(actual.cpu().view(torch.uint8), expected.cpu().view(torch.uint8))


@requires_ascend
@pytest.mark.parametrize("vocab", [63, 64, 65, 127, 128, 129])
def test_packed_block_and_tail_gradient_bits(vocab):
    import rl_engine.backends.ascend.embedding.lm_head as lm

    x, w, _ = _make_inputs((8,), 33, vocab, torch.bfloat16)
    grad = torch.linspace(-1, 1, 8 * 33).reshape(8, 33).to(x.device, x.dtype)
    actual = lm._projection_vjp(x, w, None, grad, (False, True, False))[1]
    # Bias forces the independent scalar projection, including at full blocks.
    zeros = torch.zeros(vocab, device=x.device)
    ref = _get_op().forward_fp32(grad.t(), x.t(), bias=zeros).to(x.dtype)
    assert torch.equal(actual.cpu().view(torch.uint8), ref.cpu().view(torch.uint8))


@requires_ascend
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_projection_native_vjp_and_first_order_only(monkeypatch, dtype):
    import rl_engine.backends.ascend.embedding.lm_head as lm

    x, w, b = _make_inputs((13,), 259, 33, dtype, with_bias=True)
    args = [v.requires_grad_() for v in (x, w, b)]
    g = torch.randn(13, 259, device=x.device, dtype=dtype, requires_grad=True)
    calls = []
    original = lm._rowwise_fp32

    def capture(a, rhs, **kwargs):
        calls.append((a.dtype, rhs.dtype, kwargs.get("rhs_transposed", False)))
        return original(a, rhs, **kwargs)

    monkeypatch.setattr(lm, "_rowwise_fp32", capture)
    grads = torch.autograd.grad(_get_op()(x, w, bias=b), args, g, create_graph=True)
    assert calls == [(dtype, dtype, False), (dtype, dtype, True)]
    with pytest.raises(RuntimeError, match="once_differentiable"):
        sum(t.float().sum() for t in grads).backward()
    monkeypatch.setattr(lm, "_WORKSPACE_ELEMENTS", 1024)
    split = torch.autograd.grad(_get_op()(x, w, bias=b), args, g)
    for a, c in zip(grads, split, strict=True):
        assert torch.equal(a.detach().cpu().view(torch.uint8), c.cpu().view(torch.uint8))


@requires_ascend
def test_projection_empty_hidden_dimension():
    import rl_engine.backends.ascend.embedding.lm_head as lm

    x = torch.empty(2, 3, 0, device="npu")
    w = torch.empty(5, 0, device="npu")
    g = torch.ones(2, 3, 5, device="npu")
    dh, dw, db, _ = lm._projection_vjp(x, w, g[0, 0], g, (True, True, True))
    assert dh.shape == x.shape and dw.shape == w.shape
    assert torch.equal(db, torch.full_like(db, 6))

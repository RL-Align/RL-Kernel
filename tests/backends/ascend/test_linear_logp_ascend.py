# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU batch-invariant fused linear log-prob.

Validates the same two orthogonal properties as the CUDA deterministic op:

1. **Correctness** - output matches a hand-computed fp32 reference
   (``hidden.float() @ weight.float().T`` + ``log_softmax`` + gather +
   clamp) within an honest reduction tolerance (~2e-4 at D=4096, pure
   fp32-tree drift). The gtest's own forward comparison is stricter than
   any independent kernel can meet (see Notes in the PR description): the
   fp32 logprob tolerance is 1e-5 while two different fp32 reduction trees
   over D=4096 drift ~1e-4, and the gold's dtype path accumulates the
   matmul in bf16/fp16 while this kernel (like the CUDA SM90 kernel)
   accumulates in fp32.
2. **Batch-invariance** - a row's logp is bitwise identical regardless of
   batch size, batch position, or how many AI-core blocks were launched
   (each row is reduced end-to-end by one block over a fixed vocab scan).
"""

import pytest
import torch

_VOCAB = 129
_HIDDEN = 1000

# Honest forward tolerance vs the fp32 reference: pure fp32 reduction-tree
# drift (measured 2.1e-4 at D=4096, V=257).
_FWD_ATOL = 5.0e-4
_FWD_RTOL = 1.0e-5
# Gradient tolerance: the chunked backward casts to the input dtype, so
# low-precision grads compare at their own quantization level.
_GRAD_ATOL = {torch.float32: 5.0e-4, torch.bfloat16: 2.0e-2, torch.float16: 1.0e-2}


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
        from rl_engine.backends.ascend.logprob.linear_logp import _NPU_EXT_AVAILABLE, _C_npu
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "fused_linear_logp_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="fused_linear_logp_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    from rl_engine.backends.ascend.logprob.linear_logp import FusedLinearLogpAscendOp

    return FusedLinearLogpAscendOp()


def _make_inputs(shape, vocab=_VOCAB, hidden=_HIDDEN, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    hidden_t = torch.randn(*shape, hidden, dtype=dtype, generator=generator).to("npu")
    weight = torch.randn(vocab, hidden, dtype=dtype, generator=generator).to("npu")
    target_ids = torch.randint(0, vocab, shape, generator=generator).long().to("npu")
    return hidden_t, weight, target_ids


def _ref_fp32(hidden, weight, target_ids, bias=None):
    """Hand-written fp32 reference matching the WS1 fp32-reference policy."""
    logits = hidden.float().reshape(-1, hidden.size(-1)) @ weight.float().t()
    if bias is not None:
        logits = logits + bias.float()
    flat = target_ids.reshape(-1)
    logp = torch.log_softmax(logits, dim=-1)
    selected = logp.gather(1, flat.unsqueeze(1)).squeeze(1)
    return selected.clamp(max=0).reshape(hidden.shape[:-1])


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@requires_ascend
class TestAscendFusedLinearLogpCorrectness:
    def test_forward_matches_fp32_reference(self, dtype):
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((3, 5), dtype=dtype)
        out = op(hidden, weight, target_ids)
        ref = _ref_fp32(hidden, weight, target_ids)
        assert out.dtype == torch.float32
        assert out.shape == (3, 5)
        assert torch.allclose(out, ref, atol=_FWD_ATOL, rtol=_FWD_RTOL)

    def test_forward_large_shape(self, dtype):
        # gtest shape: D=4096 (single cached hidden tile), V=257.
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((2, 16), vocab=257, hidden=4096, dtype=dtype)
        out = op(hidden, weight, target_ids)
        ref = _ref_fp32(hidden, weight, target_ids)
        assert torch.allclose(out, ref, atol=_FWD_ATOL, rtol=_FWD_RTOL)

    def test_out_of_range_target_is_zero(self, dtype):
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((2, 4), vocab=32, dtype=dtype)
        target_ids = target_ids.reshape(-1)
        target_ids[1] = 32 + 5  # out of [0, V)
        out = op(hidden, weight, target_ids.reshape(2, 4))
        assert out.reshape(-1)[1].item() == 0.0

    def test_bias_uses_ascend(self, dtype):
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((2, 3), dtype=dtype)
        bias = torch.randn(_VOCAB, device="npu", dtype=dtype)
        out = op(hidden, weight, target_ids, bias)
        assert op.last_run["fallback"] is False
        assert op.last_run["actual_kernel"] == "rl_engine._C_npu.fused_linear_logp_ascend_tiles"
        logits = torch.nn.functional.linear(
            hidden.cpu().double(), weight.cpu().double(), bias.cpu().double()
        )
        ref = logits.log_softmax(-1).gather(-1, target_ids.cpu().unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(out.cpu().double(), ref, atol=1e-5, rtol=1e-5)

    def test_backward_matches_fp32_reference(self, dtype):
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((3, 5), dtype=dtype)
        grad_out = torch.randn(3, 5, device="npu", dtype=dtype)

        h_a = hidden.clone().requires_grad_()
        w_a = weight.clone().requires_grad_()
        op(h_a, w_a, target_ids).backward(grad_out)

        h_f = hidden.float().clone().requires_grad_()
        w_f = weight.float().clone().requires_grad_()
        _ref_fp32(h_f, w_f, target_ids).backward(grad_out.float())

        # Compare at the quantized level for low-precision inputs: both
        # backends compute the VJP in fp32 and cast to the input dtype, so
        # the fp32 tree drift collapses into (usually identical) quantized
        # bits; the tolerance only absorbs the rare 1-ULP straddle.
        assert torch.allclose(
            h_a.grad.float(), h_f.grad.to(dtype).float(), atol=_GRAD_ATOL[dtype], rtol=1.0e-4
        )
        assert torch.allclose(
            w_a.grad.float(), w_f.grad.to(dtype).float(), atol=_GRAD_ATOL[dtype], rtol=1.0e-4
        )

    def test_backward_has_no_cross_row_leak(self, dtype):
        """Row-local VJP: the same row's grad is bitwise identical wherever the
        row sits in the batch."""
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((4, 8), dtype=dtype)
        hidden[1].copy_(hidden[0])
        target_ids[1] = target_ids[0]

        h_g = hidden.clone().requires_grad_()
        grad_out = torch.randn(4, 8, device="npu", dtype=dtype)
        grad_out[1] = grad_out[0]
        op(h_g, weight, target_ids).backward(grad_out)
        grad = h_g.grad
        assert torch.equal(grad[0], grad[1])
        for row in range(2, 4):
            assert not torch.equal(grad[0], grad[row])


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendFusedLinearLogpBatchInvariance:
    def test_batch_size_1_vs_n(self):
        # One fixed row embedded in batches of growing size: its logp must be
        # bitwise identical regardless of batch size.
        dtype = torch.bfloat16
        op = _get_op()
        alone_hidden, weight, alone_ids = _make_inputs((1,), dtype=dtype, seed=7)
        alone = op(alone_hidden, weight, alone_ids)[0]
        for batch in (2, 4, 16, 300):  # 300 rows -> > MAX_BLOCKS strided blocks
            hidden, _, target_ids = _make_inputs((batch,), dtype=dtype, seed=7)
            hidden[0].copy_(alone_hidden[0])
            target_ids[0] = alone_ids[0]
            in_batch = op(hidden, weight, target_ids)[0]
            assert torch.equal(alone, in_batch), f"drift at batch_size={batch}"

    def test_different_positions_in_batch(self):
        # The same row content copied to every position reduces bitwise
        # identically regardless of where it lands.
        dtype = torch.float16
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((8,), dtype=dtype, seed=11)
        base, base_id = hidden[0].clone(), int(target_ids[0])
        for pos in range(1, 8):
            hidden[pos].copy_(base)
            target_ids[pos] = base_id
        out = op(hidden, weight, target_ids)
        for pos in range(1, 8):
            assert torch.equal(out[pos], out[0]), f"drift at position={pos}"

    def test_multi_tile_rows(self):
        # hidden > TILE_LENGTH (4096): the per-row dots span multiple tiles.
        dtype = torch.float32
        op = _get_op()
        hidden, weight, target_ids = _make_inputs((4,), hidden=10000, dtype=dtype, seed=5)
        out = op(hidden, weight, target_ids)
        assert torch.equal(out, op(hidden, weight, target_ids))

    def test_repeated_runs_deterministic(self):
        dtype = torch.bfloat16
        hidden, weight, target_ids = _make_inputs((3, 5), dtype=dtype, seed=5)
        op = _get_op()
        first = op(hidden, weight, target_ids)
        for _ in range(3):
            again = op(hidden, weight, target_ids)
            assert torch.equal(first, again)


# ---------------------------------------------------------------------------
# Registry dispatch
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendRegistryDispatch:
    def test_get_op_linear_logp(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("linear_logp", device="npu")
        assert type(op).__name__ == "FusedLinearLogpAscendOp"


@requires_ascend
def test_structural_megatron_training_step():
    from types import SimpleNamespace

    from rl_engine.integrations.common.linear_logp import LinearLogpWrapper
    from rl_engine.integrations.engines.train.megatron.operators import MegatronLogpOperator
    from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import (
        _provider_impl,
    )

    x, w, ids = _make_inputs((7,), vocab=257, hidden=33, dtype=torch.bfloat16)
    params = [x.requires_grad_(), w.requires_grad_(), torch.nn.Parameter(w.new_zeros(257))]
    request = SimpleNamespace(
        context=SimpleNamespace(
            hidden=x,
            projection=SimpleNamespace(weight=w, bias=params[2]),
            vocab_partition=SimpleNamespace(local_start=0, padded_size=257, real_size=257),
        ),
        token_layout=SimpleNamespace(world_size=1, rank=0),
        target_ids=ids,
        temperature=1.0,
    )
    op = MegatronLogpOperator(_provider_impl, linear_logp=LinearLogpWrapper())
    before = w.detach().clone()
    optimizer = torch.optim.SGD(params, lr=0.1)
    result = op(request)
    assert op.provenance["actual_backend"] == "ascend"
    assert not op.provenance["fallback"]
    (-result.logp.mean()).backward()
    optimizer.step()
    assert not torch.equal(before, w)


@requires_ascend
def test_ragged_grid_matches_individual_tile_statistics():
    from rl_engine import _C_npu

    x, w, ids = _make_inputs((7,), vocab=263, hidden=67)
    bias = torch.randn(263, device=x.device)
    scale = torch.linspace(0.5, 1.25, len(x), device=x.device)
    tiles = [(0, 1), (1, 43), (43, 128), (128, 257)]
    w[257:] = float("nan")
    actual = _C_npu.fused_linear_logp_ascend_tiles(
        x, w, bias, ids, scale, torch.tensor(tiles, device=x.device)
    )
    expected = torch.stack(
        [
            _C_npu.fused_linear_logp_ascend_stats(x, w[a:b], bias[a:b], ids - a, scale)
            for a, b in tiles
        ]
    )
    assert torch.equal(actual.cpu().view(torch.int32), expected.cpu().view(torch.int32))


@requires_ascend
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_ignored_nonfinite_hidden_and_upstream(monkeypatch, bad):
    monkeypatch.setenv("RL_KERNEL_MODE", "auto")
    x, w, ids = _make_inputs((3,), vocab=257, hidden=17)
    ids[1] = -100
    x[1] = bad
    bias = torch.zeros(257, device=x.device)
    args = [t.requires_grad_() for t in (x, w, bias)]
    op = _get_op()
    g = torch.tensor([1.0, bad, -0.5], device=x.device)
    out = op(x, w, ids, bias)
    grads = torch.autograd.grad(out, args, g)
    assert out[1] == 0 and not grads[0][1].count_nonzero()
    assert all(torch.isfinite(t).all() for t in grads)
    clean = x.detach().clone()
    clean[1] = 0
    clean.requires_grad_()
    expected = torch.autograd.grad(op(clean, w, ids, bias), (clean, w, bias), g.nan_to_num())
    for a, b in zip(grads, expected, strict=True):
        assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))


@requires_ascend
def test_first_order_and_boolean_chunk_rows():
    x, w, ids = _make_inputs((3,), vocab=257, hidden=17)
    op = _get_op()
    with pytest.raises(ValueError, match="chunk size"):
        op(x, w, ids, chunk_rows=True)
    x.requires_grad_()
    out = op(x, w, ids)
    g = torch.ones_like(out, requires_grad=True)
    dx, = torch.autograd.grad(out, x, g, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        dx.sum().backward()


@requires_ascend
def test_projection_uses_input_device():
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPUs")
    from rl_engine import _C_npu

    current = torch.npu.current_device()
    other = (current + 1) % torch.npu.device_count()
    with torch.npu.device(other):
        x, w, _ = _make_inputs((3,), vocab=129, hidden=17)
        expected = _C_npu.lm_head_ascend(x, w, None, True)
    actual = _C_npu.lm_head_ascend(x, w, None, True)
    assert torch.npu.current_device() == current
    assert actual.device == x.device
    assert torch.equal(expected.cpu().view(torch.uint8), actual.cpu().view(torch.uint8))

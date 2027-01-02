# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for NativeLogpOp, the PyTorch selected-logprob reference."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.platforms.device import device_ctx
from rl_engine.reference.logprob.logp import NativeLogpOp


def _make_inputs(
    batch: int,
    seq: int,
    vocab: int,
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(batch, seq, vocab, generator=gen, dtype=dtype)
    token_ids = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.long)
    return logits, token_ids


def _reference_selected_logp(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=token_ids.long().unsqueeze(-1)).squeeze(-1)


class TestNativeLogpOpCorrectness:
    def test_output_shape_matches_token_ids(self):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 257)
        out = op.forward_fp32(logits, token_ids)
        assert out.shape == token_ids.shape

    def test_forward_fp32_returns_fp32(self):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 257, dtype=torch.bfloat16)
        out = op.forward_fp32(logits, token_ids)
        assert out.dtype == torch.float32

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_forward_returns_input_dtype(self, dtype):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 257, dtype=dtype)
        out = op.forward(logits, token_ids)
        assert out.dtype == dtype

    def test_call_and_apply_alias_forward(self):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 257)
        forward = op.forward(logits, token_ids)
        assert torch.equal(op(logits, token_ids), forward)
        assert torch.equal(op.apply(logits, token_ids), forward)

    def test_apply_fp32_alias_forward_fp32(self):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 257)
        assert torch.equal(op.apply_fp32(logits, token_ids), op.forward_fp32(logits, token_ids))

    def test_matches_fp32_reference_bitwise(self):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 257)
        out = op.forward_fp32(logits, token_ids)
        ref = _reference_selected_logp(logits, token_ids)
        assert torch.equal(out, ref)

    def test_pure_function_no_inplace(self):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 257)
        logits_orig = logits.clone()
        token_ids_orig = token_ids.clone()
        _ = op.forward_fp32(logits, token_ids)
        assert torch.equal(logits, logits_orig)
        assert torch.equal(token_ids, token_ids_orig)

    def test_forward_fp32_gradient_matches_reference(self):
        gen = torch.Generator().manual_seed(654)
        logits = torch.randn(2, 4, 17, generator=gen, requires_grad=True)
        ref_logits = logits.detach().clone().requires_grad_(True)
        token_ids = torch.randint(0, logits.size(-1), (2, 4), generator=gen)
        upstream = torch.randn(2, 4, generator=gen)

        (NativeLogpOp().forward_fp32(logits, token_ids) * upstream).sum().backward()
        (_reference_selected_logp(ref_logits, token_ids) * upstream).sum().backward()

        assert logits.grad is not None
        assert ref_logits.grad is not None
        assert torch.allclose(logits.grad, ref_logits.grad, atol=1e-6, rtol=1e-6)

    def test_op_class_is_logprob(self):
        assert NativeLogpOp.op_class == "logprob"

    @pytest.mark.parametrize("method", ["indexed_fp32", "online_indexed_fp32"])
    @pytest.mark.parametrize("rows", [[2, 0], [2, 0, 2], []])
    def test_indexed_gradients_ignore_nonfinite_padding(self, method, rows):
        logits = torch.tensor(
            [[[0.0, 0.0], [-torch.inf, -torch.inf]], [[1.0, 1.0], [torch.nan, 0.0]]],
            requires_grad=True,
        )
        token_ids = torch.tensor([[0, 1], [1, 0]])
        indices = torch.tensor(rows, dtype=torch.long)
        result = getattr(NativeLogpOp(), method)(logits, token_ids, indices)

        expected = torch.zeros_like(result)
        expected_grad = torch.zeros_like(logits)
        if rows:
            # Writing the same output row twice still contributes just one gradient.
            expected[:, 0] = -math.log(2)
            expected_grad[:, 0] = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        torch.testing.assert_close(result, expected)
        result.sum().backward()
        torch.testing.assert_close(logits.grad, expected_grad)

    @pytest.mark.parametrize("method", ["indexed_out", "online_indexed_out"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_all_rows_permuted_with_duplicates(self, method, dtype):
        logits, ids = _make_inputs(2, 3, 17)
        logits = logits.transpose(0, 1).requires_grad_()
        ids = ids.t()
        rows = torch.tensor([5, 0, 2, 3, 2, 1, 4])
        backing = torch.full((2, 6), 99.0, dtype=dtype)
        output = backing[:, ::2].t()
        result = getattr(NativeLogpOp(), method)(logits, ids, rows, output)
        expected = _reference_selected_logp(logits, ids).to(dtype)

        assert result is output
        assert (backing[:, 1::2] == 99).all()
        torch.testing.assert_close(result, expected)
        weights = torch.arange(6, dtype=dtype).reshape_as(output)
        torch.testing.assert_close(
            torch.autograd.grad(result, logits, weights)[0],
            torch.autograd.grad(expected, logits, weights)[0],
        )

    def test_row_count_alone_does_not_imply_full_coverage(self):
        logits = torch.tensor([[0.0, 0.0], [-torch.inf, -torch.inf]], requires_grad=True)
        ids = torch.tensor([0, -100])
        result = NativeLogpOp().indexed_fp32(logits, ids, torch.tensor([0, 0]))
        torch.testing.assert_close(result, torch.tensor([-math.log(2), 0.0]))
        result.sum().backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[0.5, -0.5], [0.0, 0.0]]))

    def test_indexed_checks_token_shape_before_selecting_rows(self):
        logits = torch.randn(2, 3, 5)
        with pytest.raises(ValueError, match="must match"):
            NativeLogpOp().indexed_fp32(logits, torch.zeros(6, dtype=torch.long), torch.tensor([0]))

    def test_indexed_gathers_only_selected_token_ids(self):
        logits = torch.zeros(2, 3)
        token_ids = torch.tensor([0, -100])
        result = NativeLogpOp().indexed_fp32(logits, token_ids, torch.tensor([0]))
        torch.testing.assert_close(result, torch.tensor([-math.log(3), 0.0]))
        with pytest.raises(RuntimeError, match="out of bounds"):
            NativeLogpOp().indexed_fp32(logits, token_ids, torch.tensor([1]))

    def test_rejects_mismatched_shapes(self):
        op = NativeLogpOp()
        logits = torch.randn(2, 3, 5)
        token_ids = torch.randint(0, 5, (2, 4))
        with pytest.raises(ValueError, match="must match"):
            op.forward_fp32(logits, token_ids)


class TestNativeLogpOpBatchInvariance:
    def test_batch1_vs_batchN_bitwise(self):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(4, 16, 257, seed=321)
        full_out = op.forward_fp32(logits, token_ids)
        for row in range(logits.shape[0]):
            single_out = op.forward_fp32(logits[row : row + 1], token_ids[row : row + 1])
            assert torch.equal(
                full_out[row], single_out[0]
            ), f"Batch invariance broken at row {row}"

    def test_batch_invariance_with_padding(self):
        op = NativeLogpOp()
        logits_valid, token_ids_valid = _make_inputs(2, 16, 257, seed=456)
        gen = torch.Generator().manual_seed(789)
        logits_padding = torch.randn(3, 16, 257, generator=gen)
        token_padding = torch.randint(0, 257, (3, 16), generator=gen)
        logits_padded = torch.cat([logits_valid, logits_padding], dim=0)
        token_ids_padded = torch.cat([token_ids_valid, token_padding], dim=0)

        out_valid = op.forward_fp32(logits_valid, token_ids_valid)
        out_padded = op.forward_fp32(logits_padded, token_ids_padded)
        assert torch.equal(out_valid[0], out_padded[0])
        assert torch.equal(out_valid[1], out_padded[1])


class TestNativeLogpOpAccuracy:
    @pytest.mark.parametrize(
        "dtype, atol",
        [
            (torch.float32, 1e-5),
            (torch.bfloat16, 2e-2),
            (torch.float16, 5e-3),
        ],
    )
    def test_forward_vs_fp32_within_tolerance(self, dtype, atol):
        op = NativeLogpOp()
        logits, token_ids = _make_inputs(2, 16, 17, dtype=dtype)
        out_typed = op.forward(logits, token_ids).float()
        out_fp32 = op.forward_fp32(logits, token_ids)
        diff = (out_typed - out_fp32).abs().max().item()
        assert torch.allclose(
            out_typed, out_fp32, atol=atol, rtol=0.0
        ), f"dtype={dtype}, max_abs_error={diff:.3e} exceeds atol={atol}"


class TestNativeLogpOpRegistry:
    @pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA dispatch may select fused logp")
    def test_registry_returns_logp_op(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("logp")
        if device_ctx.is_musa:
            from rl_engine.backends.musa.logprob.logp import MusaFusedLogpOp

            assert isinstance(op, MusaFusedLogpOp)
        else:
            assert isinstance(op, NativeLogpOp)

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict unmasked self-attention contract for pi0.5 SigLIP (RFC #1538 row 09).

Covers shape ``[B, 16, 256, 72]`` BF16 on CUDA, the shared ``D=64`` width
(LingBot-VLA #1539 row 09), the single eval/grad path, forward-only refusal,
batch-invariance bits, FP32 reference accuracy and the executed FA4 kernel.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.backends.cuda.attention.unmasked_self_attention import UnmaskedSelfAttentionOp
from tests.helpers.contract_tolerance import assert_matches_fp32_reference

HEADS = 16
SEQ = 256
PI05_HEAD_DIM = 72
LINGBOT_HEAD_DIM = 64


def _requires_cuda():
    if not torch.cuda.is_available():
        pytest.skip("unmasked self-attention requires CUDA")
    try:
        UnmaskedSelfAttentionOp()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"strict FA4 core unavailable: {exc}")


def _make_qkv(batch: int, head_dim: int, *, seed: int = 1538) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, HEADS, SEQ, head_dim)
    q = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
    return q, k, v


def _fp32_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.float())


class TestUnmaskedSelfAttentionContract:
    @pytest.fixture(autouse=True)
    def _cuda(self):
        _requires_cuda()

    def test_pi05_d72_matches_fp32_reference_and_rlinf_sdpa_path(self):
        q, k, v = _make_qkv(2, PI05_HEAD_DIM)
        expected = _fp32_reference(q, k, v)
        op = UnmaskedSelfAttentionOp()
        actual = op(q, k, v)
        assert actual.shape == q.shape and actual.dtype == torch.bfloat16
        assert_matches_fp32_reference(
            actual,
            expected,
            judgment="forward_accuracy",
            op_class="attention",
            name="pi05 siglip attention",
        )

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            native = F.scaled_dot_product_attention(q, k, v)
        assert_matches_fp32_reference(
            native,
            expected,
            judgment="forward_accuracy",
            op_class="attention",
            name="SDPA-efficient vs FP32 reference",
        )
        assert_matches_fp32_reference(
            actual,
            native.float(),
            judgment="forward_accuracy",
            op_class="attention",
            name="FA4 vs SDPA-efficient",
        )
        assert native.shape == actual.shape

    @pytest.mark.parametrize("head_dim", [PI05_HEAD_DIM, LINGBOT_HEAD_DIM], ids=["d72", "d64"])
    @pytest.mark.parametrize("batch", [2, 3, 4, 8])
    def test_one_image_and_many_images_are_bitwise_equal(self, head_dim, batch):
        q, k, v = _make_qkv(batch, head_dim, seed=1539 + batch + head_dim)
        op = UnmaskedSelfAttentionOp()
        full = op(q, k, v)
        for row in range(batch):
            single = op(q[row : row + 1], k[row : row + 1], v[row : row + 1])
            assert torch.equal(
                full[row], single[0]
            ), f"head_dim={head_dim}, batch={batch}, row={row}"

    def test_eval_no_grad_and_grad_modes_use_one_path(self):
        q, k, v = _make_qkv(1, PI05_HEAD_DIM, seed=1540)
        op = UnmaskedSelfAttentionOp()
        with torch.no_grad():
            no_grad_result = op.forward_with_provenance(q, k, v)
        with torch.enable_grad():
            grad_result = op.forward_with_provenance(q, k, v)
        assert torch.equal(no_grad_result.out, grad_result.out)
        assert no_grad_result.provenance == grad_result.provenance
        assert no_grad_result.provenance["forward_only"] is True

    def test_inputs_requiring_grad_are_rejected(self):
        q, k, v = _make_qkv(1, PI05_HEAD_DIM, seed=1541)
        op = UnmaskedSelfAttentionOp()
        with pytest.raises(RuntimeError, match="forward-only"):
            op(q.clone().requires_grad_(True), k, v)
        with pytest.raises(RuntimeError, match="forward-only"):
            op(q, k.clone().requires_grad_(True), v)
        with pytest.raises(RuntimeError, match="forward-only"):
            op(q, k, v.clone().requires_grad_(True))

    def test_shared_d64_width_matches_reference_and_batches(self):
        q, k, v = _make_qkv(3, LINGBOT_HEAD_DIM, seed=1542)
        op = UnmaskedSelfAttentionOp()
        actual = op(q, k, v)
        expected = _fp32_reference(q, k, v)
        assert_matches_fp32_reference(
            actual,
            expected,
            judgment="forward_accuracy",
            op_class="attention",
            name="shared d64 attention",
        )
        single = op(q[0:1], k[0:1], v[0:1])
        assert torch.equal(actual[0], single[0])

    def test_kernel_function_and_provenance_are_named(self):
        q, k, v = _make_qkv(1, PI05_HEAD_DIM, seed=1543)
        op = UnmaskedSelfAttentionOp()
        result = op.forward_with_provenance(q, k, v)
        prov = result.provenance
        assert op.kernel_function == prov["kernel_function"]
        assert "flash_attn" in prov["kernel_function"]
        assert prov["fa_package_version"] != "unknown"
        assert prov["attention_backend"] == op.backend_id
        assert prov["strict_core_id"] == op.core_id
        assert prov["causal"] is False and prov["mask"] is None
        assert prov["dropout_p"] == 0.0
        assert prov["head_dim"] == PI05_HEAD_DIM
        assert prov["seq_len"] == SEQ
        assert prov["num_heads"] == HEADS
        assert prov["forward_only"] is True

    def test_actual_fa4_kernel_name_is_flash_attention_forward(self):
        q, k, v = _make_qkv(1, PI05_HEAD_DIM, seed=1544)
        op = UnmaskedSelfAttentionOp()
        op(q, k, v)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            op(q, k, v)
            torch.cuda.synchronize()
        kernel_names = [
            event.name
            for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and "FlashAttentionForward" in event.name
        ]
        assert kernel_names, "no FlashAttentionForward kernel executed"
        if torch.cuda.get_device_capability(0)[0] == 9:
            assert "FlashAttentionForwardSm90" in kernel_names[0]

    def test_invalid_inputs_raise(self):
        q, k, v = _make_qkv(1, PI05_HEAD_DIM, seed=1545)
        op = UnmaskedSelfAttentionOp()
        with pytest.raises(ValueError, match="4-D"):
            op(q.reshape(HEADS, SEQ, PI05_HEAD_DIM), k, v)
        with pytest.raises(ValueError, match="equal q/k/v shapes"):
            op(q, k[:, :1], v)
        with pytest.raises(ValueError, match="CUDA"):
            op(q.cpu(), k.cpu(), v.cpu())
        with pytest.raises(ValueError, match="BF16/FP16"):
            op(q.float(), k.float(), v.float())
        with pytest.raises(ValueError, match="share one dtype"):
            op(q, k.float(), v)

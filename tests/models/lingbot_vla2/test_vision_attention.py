# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #1539 row 09. Only the live tests constitute FA4 evidence."""

import pytest
import torch

from rl_engine.backends.cuda.attention import (
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
    UnmaskedSelfAttentionOp,
)
from rl_engine.models.lingbot_vla2.vision_attention import vision_attention
from rl_engine.ops.rope.grid_rotary import (
    bf16_inverse_frequencies,
    grid_rotary_table,
    rotate_split_half,
)
from rl_engine.reference.attention.standard_attn import NativeAttentionOp
from rl_engine.validation.common.batch_invariance import bits_equal
from tests.helpers.contract_tolerance import assert_matches_fp32_reference


def _rotated_inputs(device):
    generator = torch.Generator().manual_seed(1539)
    q, k, v = torch.randn(3, 3, 256, 16, 64, generator=generator).to(device, torch.bfloat16)
    cos, sin = grid_rotary_table(bf16_inverse_frequencies(32).to(device), (16, 16))
    # Scale the values to put the reference output RMS near one.
    return rotate_split_half(q, cos, sin), rotate_split_half(k, cos, sin), v * 10


def _reference(q, k, v):
    heads_first = (x.transpose(1, 2) for x in (q, k, v))
    return NativeAttentionOp().forward_fp32(*heads_first, causal=False).transpose(1, 2)


def _fake_fa4(q, k, v, *, softmax_scale, causal, num_splits, pack_gqa, deterministic, return_lse):
    """Exercise the real CUDA layout and strict controls without a CuTe installation."""
    assert q.shape[1:] == (256, 16, 64)
    assert softmax_scale is None and not causal and not pack_gqa
    assert num_splits == 1 and deterministic and return_lse
    lse = torch.zeros(q.size(0), 16, 256, device=q.device, dtype=torch.float32)
    return _reference(q, k, v).to(q.dtype), lse


@pytest.fixture
def stub():
    return UnmaskedSelfAttentionOp(core=StrictFlashAttention4Core(_op=_fake_fa4))


def test_joining_two_images_leaks_values_and_is_rejected(stub):
    # Uniform attention makes the leak exact: each image should see only its own constant.
    q = torch.zeros(2, 256, 16, 64, dtype=torch.bfloat16)
    v = torch.ones_like(q)
    v[1].neg_()
    assert torch.equal(_reference(q, q, v), v)
    joined_q, joined_v = (x.reshape(1, 512, 16, 64) for x in (q, v))
    assert _reference(joined_q, joined_q, joined_v).count_nonzero() == 0
    with pytest.raises(ValueError, match="256"):
        vision_attention(joined_q, joined_q, joined_v, op=stub)


def test_lingbot_rejects_other_shapes_dtypes_and_backends(stub):
    q = torch.zeros(1, 256, 16, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="256"):
        vision_attention(q, q, q.repeat(2, 1, 1, 1), op=stub)
    with pytest.raises(TypeError, match="bfloat16"):
        vision_attention(q, q.half(), q, op=stub)
    with pytest.raises(TypeError, match="UnmaskedSelfAttentionOp"):
        vision_attention(q, q, q, op=NativeAttentionOp())
    with pytest.raises(ValueError, match="CUDA"):
        vision_attention(q, q, q, op=stub)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="needs CUDA")
def test_cuda_layout_with_stub(stub):
    q, k, v = _rotated_inputs("cuda")
    out = vision_attention(q, k, v, op=stub)
    assert bits_equal(out, _reference(q, k, v).bfloat16())


@pytest.fixture
def live():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("needs CUDA")
    try:
        return UnmaskedSelfAttentionOp()
    except StrictFlashAttentionUnavailable as exc:
        pytest.skip(str(exc))


def test_live_accuracy_batch_bits_and_image_isolation(live):
    q, k, v = _rotated_inputs("cuda")
    with torch.no_grad():
        full = vision_attention(q, k, v, op=live)
    assert full.shape == q.shape and full.dtype == torch.bfloat16
    assert_matches_fp32_reference(
        full, _reference(q, k, v), judgment="forward_accuracy", op_class="attention"
    )
    with torch.enable_grad():
        for i in range(len(q)):
            one = (x[i : i + 1] for x in (q, k, v))
            assert bits_equal(full[i : i + 1], vision_attention(*one, op=live))
    changed = v.clone()
    changed[1].neg_()
    other = vision_attention(q, k, changed, op=live)
    assert bits_equal(full[[0, 2]], other[[0, 2]])
    assert not bits_equal(full[1], other[1])


def test_live_rollout_and_training_kernel(live):
    inputs = _rotated_inputs("cuda")
    vision_attention(*inputs, op=live)
    torch.cuda.synchronize()
    runs = []
    for grad in (False, True):
        with (
            torch.set_grad_enabled(grad),
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof,
        ):
            out = vision_attention(*inputs, op=live)
            torch.cuda.synchronize()
        names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        assert names, "No CUDA events recorded. Check CUPTI availability."
        kernels = [name for name in names if "FlashAttentionForward" in name]
        assert len(kernels) == 1, kernels
        if torch.cuda.get_device_capability()[0] == 9:
            assert "FlashAttentionForwardSm90" in kernels[0]
        print(f"grad={grad}, function={live.kernel_function}, CUDA kernel={kernels[0]}")
        runs.append((out, kernels[0]))
    assert runs[0][1] == runs[1][1]
    assert bits_equal(runs[0][0], runs[1][0])

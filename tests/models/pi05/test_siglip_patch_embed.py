# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.pi05.siglip_patch_embed import _patch_sum, siglip_patch_embed
from rl_engine.validation.common.batch_invariance import bits_equal
from tests.ops.gemm.test_fp32_linear import needs_gpu

pytestmark = needs_gpu


@pytest.fixture
def inputs():
    rng = torch.Generator(device="cuda").manual_seed(153807)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device="cuda")

    return (
        rand(3, 3, 224, 224),
        rand(1152, 3, 14, 14) / 588**0.5,
        rand(1152) / 8,
        rand(256, 1152) / 4,
    )


def test_projection_and_rounding(inputs):
    x, w, b, pos = inputs
    # Independent convolution with no TF32 or autocast rounding.
    conv = F.conv2d(x.double(), w.double(), b.double(), stride=14).flatten(2).transpose(1, 2)
    ref = conv.float() + pos
    before = _patch_sum(*inputs)
    out = siglip_patch_embed(*inputs)
    assert out.dtype == torch.bfloat16 and out.shape == (3, 256, 1152)
    assert bits_equal(out, before.bfloat16())
    for actual, expected in ((before, ref), (out, ref.bfloat16())):
        tier = resolve_tolerance(
            load_contract(), judgment="forward_accuracy", op_class="reduction", dtype=actual.dtype
        )
        torch.testing.assert_close(actual.float(), expected.float(), atol=tier.atol, rtol=tier.rtol)
    # Choose exactly representable inputs that isolate the two rounding points.
    w.zero_()
    b.fill_(1 + 2**-9)
    pos.fill_(2**-8)
    correct = siglip_patch_embed(x, w, b, pos)
    assert bits_equal(correct, (b + pos).bfloat16().expand_as(correct).contiguous())
    assert (correct != (b.bfloat16().float() + pos).bfloat16()).all()


def test_image_independence(inputs):
    x, w, b, pos = inputs
    expected = siglip_patch_embed(*inputs)
    for images in (
        x,
        x.contiguous(memory_format=torch.channels_last),
        torch.stack([x, x], dim=-1)[..., 0],
    ):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert bits_equal(expected, siglip_patch_embed(images, w, b, pos))
    single = torch.cat([siglip_patch_embed(im[None], w, b, pos) for im in x])
    assert bits_equal(expected, single)
    assert bits_equal(expected[[2, 0]], siglip_patch_embed(x[[2, 0]], w, b, pos))


@pytest.mark.parametrize("index", range(4))
def test_reject_invalid_inputs(inputs, index):
    args = list(inputs)
    args[index] = inputs[index].bfloat16()
    with pytest.raises(TypeError, match="FP32"):
        siglip_patch_embed(*args)
    args[index] = inputs[index][:-1] if index else inputs[0][:, :, :-1]
    with pytest.raises(ValueError, match="expected"):
        siglip_patch_embed(*args)

# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from rl_engine.models.inkling2.strict.ops import PackedWeights


def _groups(device="cpu"):
    g = torch.Generator().manual_seed(7)
    return [
        [torch.randn(n, 16, generator=g).bfloat16().to(device) for n in (8, 8, 16, 8)]
        for _ in range(2)
    ]


def test_refresh_after_an_in_place_update():
    groups = _groups()
    packed = PackedWeights(groups)
    before = [b.clone() for b in packed.buffers]
    pointers = [b.data_ptr() for b in packed.buffers]
    groups[1][3].data.copy_(groups[1][3] * 2)  # as an engine's loader writes
    assert torch.equal(packed.buffers[1], before[1])  # a copy: stale until refreshed
    packed.refresh()
    for buffer, group in zip(packed.buffers, groups, strict=True):
        assert torch.equal(buffer.view(torch.uint8), torch.cat(group).view(torch.uint8))
    assert [b.data_ptr() for b in packed.buffers] == pointers


def test_built_in_inference_mode_and_refreshed_outside():
    groups = _groups()
    with torch.inference_mode():
        packed = PackedWeights(groups)
    groups[0][0].copy_(groups[0][0] + 1)
    packed.refresh()
    assert torch.equal(packed.buffers[0], torch.cat(groups[0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("rows", [1, 64, 257])
def test_packed_projections_give_the_same_bits(rows):
    from rl_engine.models.inkling2.strict.ops import det_linear_multi

    group = _groups("cuda")[0]
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, 16, device="cuda", generator=g).bfloat16()
    packed = PackedWeights([group])
    with torch.no_grad():
        ref = det_linear_multi(x, group)
        got = det_linear_multi(x, group, cat=packed.buffers[0])
    for a, b in zip(got, ref, strict=True):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

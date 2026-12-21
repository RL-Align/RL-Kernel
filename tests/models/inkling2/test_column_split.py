# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _bits(t):
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("rows", [0, 1, 5, 64, 257])
@pytest.mark.parametrize("widths", [[8192, 2048, 512, 512], [1, 1023, 1025, 7]])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_parts_equal_the_contiguous_slices(rows, widths, dtype):
    from rl_engine.backends.shared.triton.inkling2_ws1.column_split import column_split

    g = torch.Generator(device="cuda").manual_seed(rows + 1)
    wide = torch.randn(rows, sum(widths) + 8, device="cuda", generator=g).to(dtype)
    src = wide[:, : sum(widths)]  # a row stride wider than the row
    parts = column_split(src, widths)
    assert parts is not None
    for part, ref in zip(parts, src.split(widths, dim=1), strict=True):
        assert part.is_contiguous()
        assert torch.equal(_bits(part), _bits(ref))


def test_gradients_keep_the_slices():
    from rl_engine.backends.shared.triton.inkling2_ws1.column_split import column_split

    src = torch.zeros(4, 8, device="cuda", requires_grad=True)
    assert column_split(src, [2, 2, 2, 2]) is None


@pytest.mark.parametrize("rows", [1, 64, 1000])
def test_group_offsets_from_the_table(rows):
    from rl_engine.models.inkling2.dense_linear import _one_group

    device = torch.device("cuda", torch.cuda.current_device())
    offs = _one_group(rows, device)
    assert offs.dtype == torch.int32 and offs.tolist() == [rows]
    g = torch.Generator(device="cuda").manual_seed(rows)
    a = torch.randn(rows, 256, device="cuda", generator=g).bfloat16()
    w = torch.randn(1, 256, 64, device="cuda", generator=g).bfloat16()
    full = torch.full((1,), rows, dtype=torch.int32, device=device)
    got = torch._grouped_mm(a, w, offs=offs)
    assert torch.equal(_bits(got), _bits(torch._grouped_mm(a, w, offs=full)))

# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.mark.parametrize("experts,k", [(128, 8), (96, 8), (128, 1), (7, 7), (1024, 8)])
@pytest.mark.parametrize("rows", [1, 3, 64, 1000])
@pytest.mark.parametrize("quantize", [False, True])
def test_topk_is_the_stable_argsort_prefix(experts, k, rows, quantize):
    from rl_engine.backends.shared.triton.inkling2_ws1.router_topk import stable_topk_descending

    g = torch.Generator(device="cuda").manual_seed(experts * 7 + rows)
    x = torch.randn(rows, experts, device="cuda", generator=g)
    if quantize:  # many exact ties, including -0.0 against 0.0
        x = (x * 2).round() / 2
        x[:, 0] = -0.0
        x[:, 1] = 0.0
    got = stable_topk_descending(x, k)
    want = torch.argsort(x, dim=-1, descending=True, stable=True)[:, :k]
    assert torch.equal(got, want)


def test_a_row_does_not_depend_on_its_batch():
    from rl_engine.backends.shared.triton.inkling2_ws1.router_topk import stable_topk_descending

    x = torch.randn(64, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    full = stable_topk_descending(x, 8)
    for i in (0, 17, 63):
        assert torch.equal(stable_topk_descending(x[i : i + 1], 8), full[i : i + 1])


def test_route_uses_the_same_ids_as_the_reference_sort():
    from rl_engine.models.inkling2.strict.ops import route

    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(64, 256, device="cuda", generator=g).bfloat16()
    w = torch.randn(128, 256, device="cuda", generator=g).bfloat16()
    bias = torch.randn(128, device="cuda", generator=g)
    ids, weights = route(x, w, bias, top_k=8, route_scale=2.5)
    from rl_engine.models.inkling2.strict import ops

    scores = torch.sigmoid(ops.det_linear(x, w, out_dtype=torch.float32))
    want = torch.argsort(scores + bias.float(), dim=-1, descending=True, stable=True)[:, :8]
    assert torch.equal(ids, want)

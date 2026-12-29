# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _bufs(slots_total, heads, dim, dtype):
    g = torch.Generator(device="cuda").manual_seed(3)
    k = torch.randn(slots_total, heads, dim, device="cuda", generator=g).to(dtype)
    v = torch.randn(slots_total, heads, dim, device="cuda", generator=g).to(dtype)
    return k, v


@pytest.mark.parametrize("tokens", [0, 1, 5, 64, 257, 4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_store_equals_the_indexed_assignment(tokens, dtype):
    from rl_engine.backends.shared.triton.inkling2_ws1.kv_store import kv_store

    heads, dim, total = 8, 128, 8192
    k_ref, v_ref = _bufs(total, heads, dim, dtype)
    k_buf, v_buf = k_ref.clone(), v_ref.clone()
    g = torch.Generator(device="cuda").manual_seed(tokens + 1)
    slots = torch.randperm(total, device="cuda", generator=g)[:tokens]
    k = torch.randn(tokens, heads, dim, device="cuda", generator=g).to(dtype)
    v = torch.randn(tokens, heads, dim, device="cuda", generator=g).to(dtype)
    k_ref[slots] = k
    v_ref[slots] = v
    assert kv_store(k_buf, v_buf, slots, k, v)
    assert torch.equal(k_buf.view(torch.uint8), k_ref.view(torch.uint8))
    assert torch.equal(v_buf.view(torch.uint8), v_ref.view(torch.uint8))


def test_rows_sliced_out_of_a_fused_projection_are_stored():
    from rl_engine.backends.shared.triton.inkling2_ws1.kv_store import kv_store

    heads, dim, total, tokens = 8, 128, 4096, 64
    k_ref, v_ref = _bufs(total, heads, dim, torch.bfloat16)
    k_buf, v_buf = k_ref.clone(), v_ref.clone()
    fused = torch.randn(tokens, 3 * heads * dim, device="cuda").bfloat16()
    k = fused[:, : heads * dim].view(tokens, heads, dim)
    v = fused[:, heads * dim : 2 * heads * dim].view(tokens, heads, dim)
    slots = torch.arange(tokens, device="cuda").flip(0) * 3
    k_ref[slots] = k
    v_ref[slots] = v
    assert kv_store(k_buf, v_buf, slots, k, v)
    assert torch.equal(k_buf, k_ref) and torch.equal(v_buf, v_ref)


def test_a_layout_it_does_not_cover_is_left_to_the_caller():
    from rl_engine.backends.shared.triton.inkling2_ws1.kv_store import kv_store

    k_buf, v_buf = _bufs(64, 8, 128, torch.bfloat16)
    k = torch.randn(4, 8, 128, device="cuda")  # fp32 rows into a bf16 cache
    slots = torch.arange(4, device="cuda")
    before = k_buf.clone()
    assert not kv_store(k_buf, v_buf, slots, k, k)
    assert torch.equal(k_buf, before)

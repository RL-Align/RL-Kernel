# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GPU acceptance for the Kimi-K3.1 AttnRes block-history commit (RFC #924 item 28).

The kernel is a byte move: every claim is ``torch.equal`` / bit-pattern equality with the torch
golden ``torch.cat`` of ``rl_engine.reference.norm.k31_attn_res_history`` and with the pre-kernel
glue (``torch.stack`` of a list of block summaries) that the chain used before.
"""

import pytest
import torch

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available() or torch.version.hip is not None:
    pytest.skip("the K3.1 AttnRes history kernel needs a CUDA device", allow_module_level=True)

from rl_engine.ops.norm import k31_attn_res_history as op  # noqa: E402
from rl_engine.ops.norm.attn_res import attn_res_mix  # noqa: E402
from rl_engine.reference.norm.k31_attn_res_history import (  # noqa: E402
    attn_res_history_commit_reference,
    attn_res_history_gather_reference,
)

DEV = "cuda"


def _bits(t):
    return t.contiguous().view(torch.uint8)


def _rand(T, H, dtype, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(T, H, generator=g, device=DEV) * 3).to(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("k", [0, 1, 2, 5])
@pytest.mark.parametrize("T", [1, 7, 130])
def test_commit_matches_torch_cat(T, k, dtype):
    H = 7168
    prefix = _rand(T, H, dtype, 1)
    hist = None if k == 0 else torch.stack([_rand(T, H, dtype, 10 + j) for j in range(k)], 1)
    got = op.attn_res_history_commit(hist, prefix)
    ref = attn_res_history_commit_reference(hist, prefix)
    assert got.shape == (T, k + 1, H) and got.dtype == dtype and got.is_contiguous()
    assert torch.equal(_bits(got), _bits(ref))


def test_commit_is_the_pre_kernel_stack():
    """Appending slot by slot gives the very block the old per-layer ``torch.stack`` built."""
    T, H = 33, 7168
    blocks = [_rand(T, H, torch.bfloat16, 20 + j) for j in range(3)]
    hist = None
    for b in blocks:
        hist = op.attn_res_history_commit(hist, b)
    assert torch.equal(_bits(hist), _bits(attn_res_history_gather_reference(blocks)))


def test_mix_reads_the_committed_history_bitwise():
    T, H = 40, 7168
    gen = torch.Generator(device=DEV).manual_seed(5)
    blocks = [_rand(T, H, torch.bfloat16, 30 + j) for j in range(2)]
    prefix = _rand(T, H, torch.bfloat16, 40)
    nw = torch.rand(H, generator=gen, device=DEV).to(torch.bfloat16) + 0.5
    pw = torch.randn(H, generator=gen, device=DEV).to(torch.bfloat16)
    from rl_engine.contracts.operators.attn_res import kimi_k31_attn_res_contract

    contract = kimi_k31_attn_res_contract(
        {
            "hidden_size": H,
            "rms_norm_eps": 1e-5,
            "attn_res_block_size": 12,
        }
    )
    hist = None
    for b in blocks:
        hist = op.attn_res_history_commit(hist, b)
    a = attn_res_mix(prefix, hist, nw, pw, contract=contract)
    b = attn_res_mix(prefix, attn_res_history_gather_reference(blocks), nw, pw, contract=contract)
    assert torch.equal(_bits(a), _bits(b))


def test_row_independence_batch_invariance():
    """A token's committed row never depends on the other tokens of the batch."""
    T, H, k = 64, 7168, 2
    prefix = _rand(T, H, torch.bfloat16, 50)
    hist = torch.stack([_rand(T, H, torch.bfloat16, 60 + j) for j in range(k)], 1)
    full = op.attn_res_history_commit(hist, prefix)
    idx = torch.tensor([5, 63, 0, 17], device=DEV)
    part = op.attn_res_history_commit(hist[idx].contiguous(), prefix[idx].contiguous())
    assert torch.equal(_bits(full[idx]), _bits(part))


def test_run_to_run_deterministic():
    prefix = _rand(300, 7168, torch.bfloat16, 70)
    hist = torch.stack([_rand(300, 7168, torch.bfloat16, 71 + j) for j in range(2)], 1)
    a = op.attn_res_history_commit(hist, prefix)
    for _ in range(3):
        assert torch.equal(_bits(a), _bits(op.attn_res_history_commit(hist, prefix)))


def test_backward_splits_exactly():
    T, H = 12, 7168
    prefix = _rand(T, H, torch.bfloat16, 80).requires_grad_(True)
    hist = torch.stack([_rand(T, H, torch.bfloat16, 81 + j) for j in range(2)], 1)
    hist = hist.detach().requires_grad_(True)
    out = op.attn_res_history_commit(hist, prefix)
    g = _rand(T * 3, H, torch.bfloat16, 90).view(T, 3, H)
    out.backward(g)
    assert torch.equal(_bits(hist.grad), _bits(g[:, :2]))
    assert torch.equal(_bits(prefix.grad), _bits(g[:, 2]))
    p2 = _rand(T, H, torch.bfloat16, 80).requires_grad_(True)
    op.attn_res_history_commit(None, p2).backward(g[:, :1])
    assert torch.equal(_bits(p2.grad), _bits(g[:, 0]))


def test_input_validation():
    prefix = _rand(4, 7168, torch.bfloat16, 1)
    with pytest.raises(ValueError, match="hist must be"):
        op.attn_res_history_commit(
            torch.zeros(4, 2, 7000, device=DEV, dtype=torch.bfloat16), prefix
        )
    with pytest.raises(ValueError, match="match prefix dtype"):
        op.attn_res_history_commit(torch.zeros(4, 2, 7168, device=DEV), prefix)
    with pytest.raises(ValueError, match="contiguous"):
        op.attn_res_history_commit(None, prefix[::2])
    with pytest.raises(ValueError, match="multiple of 16"):
        op.attn_res_history_commit(None, torch.zeros(4, 7165, device=DEV, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="CUDA"):
        op.attn_res_history_commit(None, prefix.cpu())


def test_fails_closed_when_the_symbol_is_missing(monkeypatch):
    class _NoSymbol:
        pass

    monkeypatch.setattr(op, "_C", _NoSymbol())
    with pytest.raises(RuntimeError, match="no silent fallback"):
        op.attn_res_history_commit(None, _rand(4, 7168, torch.bfloat16, 1))


@pytest.mark.parametrize("tokens,width", [(65536, 8), (5, 0)])
def test_history_grid_edges(tokens, width):
    prefix = _rand(tokens, width, torch.bfloat16, 3)
    hist = prefix.unsqueeze(1)
    actual = op.attn_res_history_commit(hist, prefix)
    assert torch.equal(actual, torch.stack((prefix, prefix), dim=1))

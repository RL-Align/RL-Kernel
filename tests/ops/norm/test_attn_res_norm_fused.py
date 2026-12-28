# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The fused AttnRes mix + RMSNorm kernel is bit-identical to the unfused strict pair (item 51)."""

import pytest
import torch

from rl_engine.contracts.operators.attn_res import AttnResContract
from rl_engine.ops.norm.attn_res_logp_chain import attn_res_norm_fused, attn_res_norm_unfused

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)

EPS = 1e-5


def _make(T, k, H, dtype, seed=0, wdtype=torch.float32):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=gen) * scale

    return (
        rnd(T, H).to(dtype),
        rnd(T, k, H).to(dtype),
        (1.0 + rnd(H, scale=0.2)).to(wdtype),
        rnd(H).to(wdtype),
        (1.0 + rnd(H, scale=0.3)).to(dtype if wdtype != torch.float32 else dtype),
    )


def _both(args, H):
    c = AttnResContract(hidden=H, eps=EPS)
    return (
        attn_res_norm_fused(*args, contract=c, eps_norm=EPS),
        attn_res_norm_unfused(*args, contract=c, eps_norm=EPS),
    )


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("T", [1, 7, 1000, 4096])
def test_k31_hidden_bf16_bitwise(T, k):
    fused, ref = _both(_make(T, k, 7168, torch.bfloat16, seed=T + k), 7168)
    assert torch.equal(_bits(fused), _bits(ref))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("H", [96, 37, 200, 256, 257, 1024, 4096, 7168, 12000, 12288])
@pytest.mark.parametrize("k", [1, 5, 8, 12, 16])
def test_dtypes_and_hidden_sizes_bitwise(dtype, H, k):
    fused, ref = _both(_make(9, k, H, dtype, seed=H + k), H)
    assert torch.equal(_bits(fused), _bits(ref))


@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float16])
def test_low_precision_weights_bitwise(wdtype):
    dtype = torch.bfloat16 if wdtype == torch.bfloat16 else torch.float16
    args = list(_make(33, 4, 7168, dtype, seed=5, wdtype=wdtype))
    fused, ref = _both(args, 7168)
    assert torch.equal(_bits(fused), _bits(ref))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_misaligned_storage_bitwise(dtype):
    H, T, k = 7168, 21, 4
    prefix, block, nw, pw, norm_w = _make(T, k, H, dtype, seed=3)
    shift = 1  # one element: no 16-byte alignment for any tensor

    def shifted(t):
        flat = torch.empty(t.numel() + shift, dtype=t.dtype, device=t.device)
        flat[shift:] = t.reshape(-1)
        return flat[shift:].view(t.shape)

    args = [shifted(prefix), shifted(block), shifted(nw), shifted(pw), shifted(norm_w)]
    assert args[0].data_ptr() % 16 != 0
    fused, ref = _both(args, H)
    aligned, _ = _both([prefix, block, nw, pw, norm_w], H)
    assert torch.equal(_bits(fused), _bits(ref))
    assert torch.equal(_bits(fused), _bits(aligned))  # alignment never changes a bit


def test_batch_and_token_independence():
    T, k, H = 300, 8, 7168
    args = _make(T, k, H, torch.bfloat16, seed=8)
    c = AttnResContract(hidden=H, eps=EPS)
    full = attn_res_norm_fused(*args, contract=c, eps_norm=EPS)
    for lo, hi in ((0, 1), (5, 12), (100, 164), (299, 300)):
        sub = attn_res_norm_fused(
            args[0][lo:hi].contiguous(),
            args[1][lo:hi].contiguous(),
            *args[2:],
            contract=c,
            eps_norm=EPS,
        )
        assert torch.equal(_bits(sub), _bits(full[lo:hi]))
    again = attn_res_norm_fused(*args, contract=c, eps_norm=EPS)
    assert torch.equal(_bits(again), _bits(full))


def test_backward_bitwise_equal_to_unfused():
    T, k, H = 257, 5, 7168
    base = _make(T, k, H, torch.bfloat16, seed=21)
    dout = torch.randn(T, H, device="cuda", generator=torch.Generator("cuda").manual_seed(1)).to(
        torch.bfloat16
    )
    c = AttnResContract(hidden=H, eps=EPS)
    grads = []
    for fn in (attn_res_norm_fused, attn_res_norm_unfused):
        leaves = [t.detach().clone().requires_grad_(True) for t in base]
        fn(*leaves, contract=c, eps_norm=EPS).backward(dout)
        grads.append([t.grad for t in leaves])
    for a, b in zip(*grads, strict=True):
        assert a is not None and torch.equal(_bits(a), _bits(b))


def test_fails_closed():
    H = 7168
    prefix, block, nw, pw, norm_w = _make(4, 2, H, torch.bfloat16)
    c = AttnResContract(hidden=H, eps=EPS)

    def call(*a, contract=c, eps_norm=EPS):
        return attn_res_norm_fused(*a, contract=contract, eps_norm=eps_norm)

    with pytest.raises(ValueError):
        call(prefix, block[:, :0].contiguous(), nw, pw, norm_w)  # k = 0
    with pytest.raises(ValueError):
        call(prefix, block.float(), nw, pw, norm_w)  # dtype mismatch
    with pytest.raises(ValueError):
        call(prefix, block, nw, pw, norm_w[:-1].contiguous())  # weight shape
    with pytest.raises(ValueError):
        call(prefix, block.transpose(1, 2).contiguous().transpose(1, 2), nw, pw, norm_w)  # stride
    with pytest.raises(ValueError):
        call(prefix, block, nw, pw, norm_w.cpu())  # device
    with pytest.raises(ValueError):
        call(prefix, block, nw, pw, norm_w, eps_norm=-1.0)
    with pytest.raises(ValueError):
        call(prefix, block, nw, pw, norm_w, eps_norm=float("inf"))
    with pytest.raises(ValueError):
        call(prefix, block, nw, pw, norm_w, contract="strict")
    with pytest.raises(ValueError):
        call(prefix, block, nw, pw, norm_w, contract=AttnResContract(hidden=96, eps=EPS))
    with pytest.raises(ValueError):
        call(prefix.cpu(), block.cpu(), nw.cpu(), pw.cpu(), norm_w.cpu())
    with pytest.raises(ValueError):
        call(prefix, torch.empty(4, 17, H, dtype=torch.bfloat16, device="cuda"), nw, pw, norm_w)


def test_kernel_rejects_bad_raw_arguments():
    from rl_engine.backends.cuda.norm.attn_res_norm import backend

    H = 128
    prefix, block, nw, pw, norm_w = _make(2, 2, H, torch.bfloat16)
    sw = nw.float() * pw.float()
    y = torch.empty_like(prefix)
    b = backend()
    with pytest.raises(RuntimeError):
        b.attn_res_norm_fwd(prefix, block, sw.half(), norm_w.float(), EPS, EPS, y)
    with pytest.raises(RuntimeError):
        b.attn_res_norm_fwd(prefix, block, sw, norm_w.float(), float("nan"), EPS, y)
    with pytest.raises(RuntimeError):
        b.attn_res_norm_fwd(prefix, block, sw, norm_w.float(), EPS, EPS, y.float())
    with pytest.raises(RuntimeError):
        b.attn_res_norm_fwd(prefix, block, sw[:-1], norm_w.float(), EPS, EPS, y)

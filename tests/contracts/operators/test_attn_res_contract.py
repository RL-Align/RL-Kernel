# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests: AttnRes contract, layer schedule, NeMo agreement, FP64 reference, chain bookkeeping.

RFC #924 item 24 (``attnres_residual``). Pinned checkpoint
``moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16``.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.operators.attn_res import (
    ATTN_RES_PROFILE,
    KERNEL_MAX_BLOCK_ENTRIES,
    AttnResContract,
    attn_res_layer_schedule,
    attn_res_max_entries,
    kimi_k31_attn_res_contract,
    partition_attn_residual_blocks,
)
from rl_engine.ops.norm.attn_res import attn_res_mix, attn_res_mix_reference
from rl_engine.ops.norm.attn_res_chain import attn_res_chain, make_chain_params

pytestmark = pytest.mark.unit

K31_TEXT_CONFIG = {
    "hidden_size": 7168,
    "rms_norm_eps": 1e-05,
    "attn_res_block_size": 12,
    "num_hidden_layers": 93,
}


def test_contract_from_pinned_config():
    for cfg in (
        K31_TEXT_CONFIG,
        {"text_config": K31_TEXT_CONFIG},
        SimpleNamespace(**K31_TEXT_CONFIG),
    ):
        c = kimi_k31_attn_res_contract(cfg)
        assert (c.hidden, c.eps, c.block_size, c.profile) == (7168, 1e-5, 12, ATTN_RES_PROFILE)
        assert c.provenance()["profile"] == "attn-res-cuda-v1"
    with pytest.raises(ValueError, match="attn_res_block_size"):
        kimi_k31_attn_res_contract({"hidden_size": 8, "rms_norm_eps": 1e-5})


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(hidden=0, eps=1e-5),
        dict(hidden=-3, eps=1e-5),
        dict(hidden=True, eps=1e-5),
        dict(hidden=8.0, eps=1e-5),
        dict(hidden=(1 << 24) + 1, eps=1e-5),
        dict(hidden=8, eps=float("nan")),
        dict(hidden=8, eps=float("inf")),
        dict(hidden=8, eps=-1e-5),
        dict(hidden=8, eps="1e-5"),
        dict(hidden=8, eps=1e-5, block_size=0),
        dict(hidden=8, eps=1e-5, profile="attn-res-triton-v1"),
    ],
)
def test_contract_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        AttnResContract(**kwargs)


def _inputs(T=3, k=2, H=8, dtype=torch.float32):
    return (
        torch.zeros(T, H, dtype=dtype),
        torch.zeros(T, k, H, dtype=dtype),
        torch.ones(H),
        torch.ones(H),
    )


def test_validate_accepts_and_returns_k():
    c = AttnResContract(hidden=8, eps=1e-5)
    assert c.validate(*_inputs(k=3)) == 3
    assert c.validate(*_inputs(k=KERNEL_MAX_BLOCK_ENTRIES, dtype=torch.bfloat16)) == 16


def test_validate_rejects():
    c = AttnResContract(hidden=8, eps=1e-5)
    p, b, n, w = _inputs()
    bad = [
        (p[:, :4], b, n, w),
        (p.double(), b.double(), n, w),
        (p, b[:2], n, w),
        (p, b[:, :, :4], n, w),
        (p, b[:, :0], n, w),
        (p, torch.zeros(3, KERNEL_MAX_BLOCK_ENTRIES + 1, 8), n, w),
        (p, b.bfloat16(), n, w),
        (p, b, n[:4], w),
        (p, b, n, w.view(1, 8)),
        (p, b, n.double(), w),
        (p, b[0], n, w),
        (p[0], b, n, w),
    ]
    for args in bad:
        with pytest.raises(ValueError):
            c.validate(*args)


def test_op_fails_closed_before_touching_a_device():
    c = AttnResContract(hidden=8, eps=1e-5)
    p, b, n, w = _inputs()
    with pytest.raises(ValueError, match="unknown attn_res impl"):
        attn_res_mix(p, b, n, w, contract=c, impl="triton")
    with pytest.raises(ValueError, match="contract"):
        attn_res_mix(p, b, n, w, contract=None)
    with pytest.raises(ValueError, match="requires CUDA"):
        attn_res_mix(p, b, n, w, contract=c)


# ----------------------------------------------------------------------------------- schedule


def test_schedule_93_layers():
    sched = attn_res_layer_schedule(93, 12)
    assert len(sched) == 93
    pushes = [s.layer_idx for s in sched if s.pushes_block]
    assert pushes == [0, 12, 24, 36, 48, 60, 72, 84]
    assert sched[0].entries_in == 0 and not sched[0].attn_mix
    assert sched[0].entries_out == 1 and sched[0].mlp_mix_entries == 1
    for s in sched[1:12]:
        assert (s.entries_in, s.entries_out, s.attn_mix) == (1, 1, True)
    # boundary layer: attention mix still sees the old blocks, the MLP mix sees the pushed one
    assert (sched[12].entries_in, sched[12].entries_out) == (1, 2)
    assert (sched[84].entries_in, sched[84].entries_out) == (7, 8)
    assert (sched[92].entries_in, sched[92].entries_out) == (8, 8)
    assert attn_res_max_entries(93, 12) == 8 <= KERNEL_MAX_BLOCK_ENTRIES
    assert [s.layer_idx for s in sched] == list(range(93))


def test_schedule_matches_nemo_forward_attn_residual_bookkeeping():
    """Shape-only transcription of ``KimiK3DecoderLayer._forward_attn_residual`` control flow."""
    for num_layers, block_size in [(93, 12), (14, 12), (13, 12), (1, 12), (30, 5), (7, 1)]:
        T, H = 2, 4
        block_residual = torch.zeros(T, 0, H)
        got = []
        for layer_idx in range(num_layers):
            prefix_sum = torch.zeros(T, H)
            entries_in = block_residual.shape[1]
            mixed_attn = block_residual.shape[1] > 0
            pushes = layer_idx % block_size == 0
            if pushes:
                block_residual = torch.cat((block_residual, prefix_sum.unsqueeze(1)), dim=1)
            got.append((layer_idx, entries_in, mixed_attn, pushes, block_residual.shape[1]))
        want = [
            (s.layer_idx, s.entries_in, s.attn_mix, s.pushes_block, s.mlp_mix_entries)
            for s in attn_res_layer_schedule(num_layers, block_size)
        ]
        assert got == want
        assert attn_res_max_entries(num_layers, block_size) == block_residual.shape[1]
        assert block_residual.shape[1] == math.ceil(num_layers / block_size)


def test_schedule_rejects_invalid():
    for args in [(0, 12), (-1, 12), (93, 0), (True, 12), (93.0, 12)]:
        with pytest.raises(ValueError):
            attn_res_layer_schedule(*args)


def _nemo_partition(num_layers, block_size, num_stages, *, allow_output_only_stage=False):
    # Verbatim from NeMo AutoModel ``_partition_attn_residual_blocks``.
    if num_layers < 1:
        raise ValueError("K3 pipeline parallelism requires at least one decoder layer.")
    if block_size < 1:
        raise ValueError("K3 attention-residual block size must be positive.")
    if num_stages < 1:
        raise ValueError("K3 pipeline parallelism requires at least one stage.")
    num_blocks = math.ceil(num_layers / block_size)
    if num_stages > num_blocks:
        if allow_output_only_stage and num_stages == num_blocks + 1:
            block_ranges = _nemo_partition(num_layers, block_size, num_blocks)
            return [*block_ranges, range(num_layers, num_layers)]
        raise ValueError("cannot split")
    blocks_per_stage, extra_blocks = divmod(num_blocks, num_stages)
    ranges = []
    first_block = 0
    for stage_idx in range(num_stages):
        stage_blocks = blocks_per_stage + (stage_idx < extra_blocks)
        first_layer = first_block * block_size
        last_layer = min((first_block + stage_blocks) * block_size, num_layers)
        ranges.append(range(first_layer, last_layer))
        first_block += stage_blocks
    return ranges


def test_partition_agrees_with_nemo_and_never_splits_a_block():
    sched = attn_res_layer_schedule(93, 12)
    for stages in range(1, 10):
        got = partition_attn_residual_blocks(93, 12, stages, allow_output_only_stage=True)
        assert got == _nemo_partition(93, 12, stages, allow_output_only_stage=True)
        assert [i for r in got for i in r] == list(range(93))
        for r in got:
            if len(r):
                assert r.start % 12 == 0  # every stage starts at a pushing layer
                assert sched[r.start].pushes_block
    assert [len(r) for r in partition_attn_residual_blocks(93, 12, 8)] == [12] * 7 + [9]
    with pytest.raises(ValueError):
        partition_attn_residual_blocks(93, 12, 9)
    for args in [(0, 12, 1), (93, 0, 1), (93, 12, 0)]:
        with pytest.raises(ValueError):
            partition_attn_residual_blocks(*args)


# --------------------------------------------------------------------------------- reference


def _nemo_attn_res_core(values, norm_weight, proj_weight, variance_epsilon, out_dtype):
    # Verbatim from NeMo AutoModel ``_attn_res_core`` (nemo_automodel/.../kimi_k3/situ.py).
    values_fp32 = values.float()
    variance = values_fp32.pow(2).mean(-1, keepdim=True)
    keys = values_fp32 * torch.rsqrt(variance + variance_epsilon)
    score_weight = norm_weight.float() * proj_weight.float()
    probabilities = (keys * score_weight).sum(-1).softmax(-1)
    mixed = (probabilities.unsqueeze(-1) * values_fp32).sum(dim=1)
    return mixed.to(out_dtype)


@pytest.mark.parametrize("k", [1, 3, 8])
def test_reference_mirrors_nemo_core(k):
    g = torch.Generator().manual_seed(k)
    T, H = 5, 24
    prefix = torch.randn(T, H, generator=g)
    block = torch.randn(T, k, H, generator=g)
    nw, pw = torch.rand(H, generator=g) + 0.5, torch.randn(H, generator=g)
    values = torch.cat((block, prefix.unsqueeze(1)), dim=1)
    nemo = _nemo_attn_res_core(values, nw, pw, 1e-5, torch.float32)
    ref32 = attn_res_mix_reference(prefix, block, nw, pw, 1e-5, dtype=torch.float32)
    assert torch.equal(nemo, ref32)
    ref64 = attn_res_mix_reference(prefix, block, nw, pw, 1e-5)
    assert ref64.dtype == torch.float64
    assert ((ref64 - nemo.double()).norm() / ref64.norm()).item() < 1e-5


def test_reference_closed_forms():
    T, k, H = 2, 3, 16
    g = torch.Generator().manual_seed(0)
    prefix, block = torch.randn(T, H, generator=g), torch.randn(T, k, H, generator=g)
    zero = torch.zeros(H)
    out = attn_res_mix_reference(prefix, block, torch.ones(H), zero, 1e-5)
    values = torch.cat((block, prefix.unsqueeze(1)), dim=1).double()
    assert torch.allclose(out, values.mean(1))  # zero scores -> uniform weights


# ------------------------------------------------------------------------------------ chain


def _identity_mix(contract_eps):
    def mix(p, b, n, w):
        return attn_res_mix_reference(p, b, n, w, contract_eps)

    return mix


def test_chain_entry_counts_cross_the_block_boundary_cpu():
    L, H, T = 14, 16, 3
    params = make_chain_params(L, H, device="cpu", dtype=torch.float64, seed=1)
    x = torch.randn(T, H, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    out, trace = attn_res_chain(x, params, _identity_mix(1e-5), block_size=12)
    assert out.shape == (T, H) and torch.isfinite(out).all()
    sched = attn_res_layer_schedule(L, 12)
    assert [t["attn_entries"] for t in trace[:-1]] == [s.entries_in for s in sched]
    assert [t["mlp_entries"] for t in trace[:-1]] == [s.mlp_mix_entries for s in sched]
    assert [t["pushed"] for t in trace[:-1]] == [s.pushes_block for s in sched]
    assert [t["attn_entries"] for t in trace[:-1]] == [0] + [1] * 12 + [2]
    assert [t["mlp_entries"] for t in trace[:-1]] == [1] * 12 + [2, 2]
    assert trace[-1]["mlp_entries"] == 2  # output mix over [b0, b1, final prefix]
    out.sum().backward()
    # layer 0 has no block entries before attention, so its attention-side mix is never run
    unused = {id(params.attn_norm[0]), id(params.attn_proj[0])}
    for w in params.leaves():
        if id(w) in unused:
            assert w.grad is None
        else:
            assert w.grad is not None and torch.isfinite(w.grad).all()

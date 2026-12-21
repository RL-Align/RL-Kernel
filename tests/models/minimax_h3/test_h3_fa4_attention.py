# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The grid's ``attention="fa4"`` (RFC #420 ``cuda_perf_closeout``): FlashAttention 4 with its
deterministic backward in the H3 grid.

CPU: the option's refusals (ring, head splits, inputs) and the rollout side. GPU (FA4 importable):
the attention repeats bitwise, does not depend on the batch or on the heads sharing the launch, and
a block on TP / Ulysses CP / SP grids equals the single-GPU block bitwise.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention as fa4
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.validation.distributed.h3_ws2 import run_world
from rl_engine.validation.models import h3_tp

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def gpus(n):
    return pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")


def _fa4_or_skip():
    from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttentionUnavailable

    try:
        fa4.core()
    except StrictFlashAttentionUnavailable as exc:
        pytest.skip(str(exc))


# --- CPU -------------------------------------------------------------------------------------


def test_fa4_is_a_grid_attention_and_refuses_the_ring():
    assert "fa4" in h3_tp.ATTENTIONS
    with pytest.raises(ValueError, match="attention='fa4' runs with cp_mode='ulysses'"):
        h3_tp.make_grid(4, 2, attention="fa4", cp_mode="ring")


def test_fa4_takes_the_ulysses_head_splits_of_the_h3_kernels():
    for tp, cp in ((1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (4, 2), (8, 1)):
        h3_tp.check_ulysses_heads(tp, cp, attention="fa4", cp_mode="ulysses")
    with pytest.raises(ValueError, match="splits 56 heads over cp=7"):
        h3_tp.check_ulysses_heads(1, 7, attention="fa4", cp_mode="ulysses")


def test_resolving_fa4_leaves_the_sdpa_backends_as_they_were(monkeypatch):
    from rl_engine.backends.cuda.attention import flash_attn

    class Core:
        def __init__(self):  # what the first import of vLLM does to the process
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_flash_sdp(False)

    before = fa4.sdpa_backends()
    monkeypatch.setattr(fa4, "_CORE", None)
    monkeypatch.setattr(flash_attn, "StrictFlashAttention4Core", Core)
    try:
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_flash_sdp(True)
        enabled = fa4.sdpa_backends()
        assert isinstance(fa4.core(), Core)
        assert fa4.sdpa_backends() == enabled

        class Missing:
            def __init__(self):
                torch.backends.cuda.enable_cudnn_sdp(False)
                raise flash_attn.StrictFlashAttentionUnavailable("no FA4")

        monkeypatch.setattr(fa4, "_CORE", None)
        monkeypatch.setattr(flash_attn, "StrictFlashAttention4Core", Missing)
        with pytest.raises(flash_attn.StrictFlashAttentionUnavailable):
            fa4.core()
        assert fa4.sdpa_backends() == enabled
    finally:
        fa4._set_sdpa_backends(before)


def test_fa4_attention_validates_its_inputs():
    q = torch.zeros(1, 4, 7, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="BF16 CUDA"):
        fa4.attention(q, q, q)  # CPU tensors
    with pytest.raises(ValueError, match="equal"):
        fa4.attention(q, q[:, :3], q)
    with pytest.raises(ValueError, match="BF16 CUDA"):
        fa4.attention(q.float(), q.float(), q.float())


def test_the_rollout_grid_takes_the_actor_attention():
    from rl_engine.integrations.engines.rollout.vllm import h3_omni_model as om

    assert om.ROLLOUT_ATTENTIONS == ("h3_full", "fa4")
    grid = om.tp_grid_from_group(None, 0, 1, attention="fa4")
    assert (grid.attention, grid.cp, grid.cp_mode) == ("fa4", 1, "ulysses")
    assert om.tp_grid_from_group(None, 0, 1).attention == "h3_full"  # the default is unchanged
    with pytest.raises(ValueError, match="rollout attention"):
        om.tp_grid_from_group(None, 0, 1, attention="interim")


def test_the_grid_report_names_the_fa4_build_only_for_fa4(monkeypatch):
    from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
    from rl_engine.validation.models import h3_parallel_model as pm

    assert pm._attention_readback("h3_full") is None
    assert pm._attention_readback("interim") is None

    def fake_fa4(
        q,
        k,
        v,
        *,
        softmax_scale=None,
        causal=False,
        num_splits=0,
        pack_gqa=None,
        deterministic=False,
        return_lse=False,
    ):
        raise AssertionError("the readback must not run attention")

    core = StrictFlashAttention4Core(_op=fake_fa4, _package_version="4.test")
    monkeypatch.setattr(fa4, "_CORE", core)
    assert pm._attention_readback("fa4") == {
        "contract": "h3-fa4-deterministic-v1",
        "backend": core.backend_id,
        "api_source": "flash_attn.cute.interface",
        "package_version": "4.test",
        "num_splits": 1,
        "deterministic_backward": True,
    }


# --- GPU -------------------------------------------------------------------------------------


def _qkvg(batch, length, heads, seed):
    gen = torch.Generator().manual_seed(seed)

    def draw():
        return torch.randn(batch, length, heads, 128, generator=gen).bfloat16().cuda()

    return draw(), draw(), draw(), draw()


def _run(q, k, v, grad):
    leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    out = fa4.attention(*leaves)
    out.backward(grad)
    return [out.detach()] + [t.grad for t in leaves]


def _equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@needs_gpu
@pytest.mark.parametrize("length", [1, 7, 261, 1000])
def test_fa4_repeats_and_is_batch_and_head_shard_invariant(length):
    """Forward and dQ / dK / dV: bitwise repeat; a head's bytes are the same with 56, 14 or 7
    heads in the launch; a sample's bytes are the same alone and in a batch of two."""

    _fa4_or_skip()
    q, k, v, g = _qkvg(1, length, 56, 3)
    full = _run(q, k, v, g)
    assert _equal(full, _run(q, k, v, g)), "not repeatable"
    for heads in (28, 14, 7):
        part = _run(*(t[:, :, :heads].contiguous() for t in (q, k, v, g)))
        assert _equal(part, [t[:, :, :heads] for t in full]), f"{heads} heads differ"
    other = _qkvg(1, length, 7, 5)
    alone = _run(*(t[:, :, :7].contiguous() for t in (q, k, v, g)))
    pair = _run(*(torch.cat([t[:, :, :7], o]) for t, o in zip((q, k, v, g), other, strict=True)))
    assert _equal([t[:1] for t in pair], alone), "batch changes the bytes"


@needs_gpu
def test_fa4_refuses_head_counts_outside_the_grid():
    _fa4_or_skip()
    q = torch.zeros(1, 4, 8, 128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="H in"):
        fa4.attention(q, q, q)


def _ulysses_target(collective, dummy, *, length, heads):
    import torch.distributed as dist

    del collective, dummy
    cp, rank = dist.get_world_size(), dist.get_rank()
    shard = par.SeqShard(length, cp, rank)
    q, k, v, grad = _qkvg(1, length, heads, 7)
    ref = _run(q, k, v, grad)
    mine = [par.scatter_packed(t, shard, dim=1).clone().requires_grad_(True) for t in (q, k, v)]
    out = par.ulysses_attention(*mine, fa4.attention, shard, dist.group.WORLD)
    out.backward(par.scatter_packed(grad, shard, dim=1))
    got = [out.detach()] + [t.grad for t in mine]
    result = {"rank": torch.tensor(rank)}
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, ref, strict=True):
        result[f"equal_{name}"] = torch.tensor(
            int(torch.equal(a, par.scatter_packed(b, shard, dim=1)))
        )
    return result


@needs_gpu
@gpus(2)
@pytest.mark.parametrize(("cp", "heads"), [(2, 14), pytest.param(4, 28, marks=gpus(4))])
def test_ulysses_fa4_equals_the_unsharded_attention(cp, heads):
    _fa4_or_skip()
    ranks = run_world(
        cp,
        _ulysses_target,
        {"dummy": torch.zeros(1)},
        deterministic_collective=False,
        length=261,
        heads=heads,
    )
    for r in ranks:
        for name in ("out", "dq", "dk", "dv"):
            assert int(r[f"equal_{name}"]) == 1, f"rank {int(r['rank'])}: {name} differs"


def _assemble(ranks, key="out"):
    """Join the ranks' row spans into the full tensor; ranks holding a span must agree."""
    pieces: dict[tuple[int, int], torch.Tensor] = {}
    for r in ranks:
        span = tuple(int(v) for v in r["rows"])
        if span in pieces:
            assert torch.equal(pieces[span], r[key]), f"ranks disagree on rows {span}"
        pieces[span] = r[key]
    return torch.cat([pieces[s] for s in sorted(pieces)], dim=1)


BLOCK_GRIDS = [
    pytest.param(1, 2, False, 261, id="cp2_ulysses", marks=gpus(2)),
    pytest.param(2, 1, False, 261, id="tp2", marks=gpus(2)),
    pytest.param(2, 2, False, 261, id="tp2_cp2_ulysses", marks=gpus(4)),
    pytest.param(2, 2, True, 0, id="tp2_cp2_sp_ulysses", marks=gpus(4)),
    pytest.param(4, 2, False, 0, id="tp4_cp2_ulysses", marks=gpus(8)),
    pytest.param(4, 2, True, 0, id="tp4_cp2_sp_ulysses", marks=gpus(8)),
    pytest.param(8, 1, False, 261, id="tp8", marks=gpus(8)),
]


@needs_gpu
@pytest.mark.parametrize(("tp", "cp", "sp", "length"), BLOCK_GRIDS)
def test_block_with_fa4_attention_equals_single_gpu_bitwise(tp, cp, sp, length):
    """A block on TP / Ulysses CP / SP with FA4 equals the single-GPU block with FA4 bitwise."""

    pytest.importorskip("triton")
    _fa4_or_skip()
    from rl_engine.validation.models.h3_weights import load_h3_block_weights

    ranks = run_world(
        tp * cp,
        h3_tp.block_target,
        {"dummy": torch.zeros(1)},
        deterministic_collective=False,
        tp=tp,
        cp=cp,
        sp=sp,
        seq_len=length,
        backward=True,
        attention="fa4",
        cp_mode="ulysses",
    )
    ref = h3_tp.block_case(
        load_h3_block_weights("cuda"),
        h3_tp.Grid(1, 1, 0, 0, attention="fa4"),
        seq_len=length,
        backward=True,
    )
    assert torch.equal(_assemble(ranks).cpu(), ref["out"].cpu()), "forward differs"
    assert torch.equal(_assemble(ranks, "dx").cpu(), ref["dx"].cpu()), "input gradient differs"

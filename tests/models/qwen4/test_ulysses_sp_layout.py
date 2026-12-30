# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 GDN/QSA Ulysses layout, slicing and simulation tests."""

from __future__ import annotations

import pytest
import torch

from rl_engine.distributed.algorithms.ulysses_sp import (
    UlyssesSPError,
    UlyssesSPPreflightError,
    UlyssesSPTopology,
)
from rl_engine.models.qwen4.ulysses_sp import (
    GDNHeadSlicing,
    Qwen4GDNSPLayout,
    Qwen4QSASPLayout,
    gdn_head_slicing,
    require_qwen4_qsa_indexer_sp,
    slice_gdn_conv_channels,
    slice_gdn_state_v_heads,
    slice_v_axis,
)

pytestmark = pytest.mark.unit


class _FoldTransport:
    """Minimal fake transport for wrapper error-folding tests."""

    def __init__(self, *, world_size: int = 2) -> None:
        self.rank = 0
        self.world_size = world_size
        self.preflight_calls = []

    def observe(self):
        return {
            "backend": "gloo",
            "backend_supported": True,
            "backend_device_type": "cpu",
            "api_available": True,
            "group_rank": self.rank,
            "group_world_size": self.world_size,
            "configured_device": None,
            "current_cuda_device": None,
            "observe_error": None,
        }

    def preflight(self, record):
        self.preflight_calls.append(record)
        return tuple(record for _ in range(self.world_size))

    def all_to_all_single(self, input, *, input_split_sizes, output_split_sizes):
        raise AssertionError("not reached")


def test_gdn_slicing_geometry_and_channel_order_example():
    s = gdn_head_slicing(16, 32, 128, 128, 2, 0)
    assert s.group_ratio == 2
    assert s.local_k_heads == 8 and s.local_v_heads == 16
    assert s.k_head_range == (0, 8) and s.qk_head_range == (0, 8)
    assert s.v_head_range == (0, 16)
    assert s.q_channel_range == (0, 1024)
    assert s.k_channel_range == (2048, 1024)
    assert s.v_channel_range == (4096, 2048)
    assert s.local_channel_ranges() == {"q": (0, 1024), "k": (1024, 1024), "v": (2048, 2048)}
    assert isinstance(s, GDNHeadSlicing)
    # Worked non-default example from the design.
    s0 = gdn_head_slicing(16, 32, 128, 128, 2, 0, channel_order=("v", "q", "k"))
    s1 = gdn_head_slicing(16, 32, 128, 128, 2, 1, channel_order=("v", "q", "k"))
    assert s0.v_channel_range == (0, 2048)
    assert s0.q_channel_range == (4096, 1024)
    assert s0.k_channel_range == (6144, 1024)
    assert s0.local_channel_ranges() == {"v": (0, 2048), "q": (2048, 1024), "k": (3072, 1024)}
    assert s1.v_channel_range == (2048, 2048)
    assert s1.q_channel_range == (5120, 1024)
    assert s1.k_channel_range == (7168, 1024)
    for bad in (
        (0, 32, 128, 128, 1, 0),
        (16, 32, 128, 128, 3, 0),
        (16, 32, 128, 128, 2, 2),
        (16, 30, 128, 128, 2, 0),
        (16, 32, 128, 128, True, 0),
        (16, 32, 128, 128, 2, True),
    ):
        with pytest.raises(UlyssesSPError):
            gdn_head_slicing(*bad)
    for bad_order in ("qkv", b"qkv", ("q", "q", "k"), ("q", "k")):
        with pytest.raises(UlyssesSPError):
            gdn_head_slicing(16, 32, 128, 128, 2, 0, channel_order=bad_order)


def test_state_and_conv_slicing_helpers():
    s = gdn_head_slicing(2, 4, 3, 5, 2, 1)  # K != V
    state = torch.arange(2 * 4 * 5 * 3, dtype=torch.float32).reshape(2, 4, 5, 3)
    local = slice_gdn_state_v_heads(state, s)
    assert local.shape == (2, 2, 5, 3)
    assert torch.equal(local, state[:, 2:4])
    with pytest.raises(UlyssesSPError):
        slice_gdn_state_v_heads(state.to(torch.float16), s)
    with pytest.raises(UlyssesSPError):
        slice_gdn_state_v_heads(state.transpose(2, 3), s)  # swapped V/K dims
    with pytest.raises(UlyssesSPError):
        slice_gdn_state_v_heads(state[0], s)
    with pytest.raises(UlyssesSPError):
        slice_gdn_state_v_heads(state, "not-slicing")  # type: ignore[arg-type]
    weight = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
    bias = torch.arange(32, dtype=torch.float32)
    conv_state = torch.arange(2 * 32 * 3, dtype=torch.float32).reshape(2, 32, 3)
    lw, lb, ls = slice_gdn_conv_channels(weight, bias, conv_state, s, conv_width=4)
    assert lw.shape == (16, 4) and lb.shape == (16,) and ls.shape == (2, 16, 3)
    s2 = gdn_head_slicing(2, 4, 2, 2, 2, 0)
    w2 = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    b2 = torch.arange(16, dtype=torch.float32)
    st2 = torch.arange(2 * 16 * 3, dtype=torch.float32).reshape(2, 16, 3)
    lw2, lb2, ls2 = slice_gdn_conv_channels(w2, b2, st2, s2, conv_width=4)
    assert lw2.shape == (8, 4) and lb2.shape == (8,) and ls2.shape == (2, 8, 3)
    lw_none, lb_none, ls_none = slice_gdn_conv_channels(w2, None, st2, s2, conv_width=4)
    assert lb_none is None and torch.equal(ls_none, ls2)
    lw_sd, lb_sd, ls_sd = slice_gdn_conv_channels(
        w2, b2, st2.transpose(-1, -2).contiguous(), s2, conv_width=4, state_layout="sd"
    )
    assert torch.equal(ls_sd, ls2)
    with pytest.raises(UlyssesSPError):
        slice_gdn_conv_channels(w2, b2, st2.to(torch.float16), s2, conv_width=4)
    for bad_state in (None, 1.0, [0.0] * 96, "state"):
        with pytest.raises(UlyssesSPError):
            slice_gdn_conv_channels(w2, b2, bad_state, s2, conv_width=4)  # type: ignore[arg-type]
    nested_state = torch.nested.nested_tensor(
        [torch.zeros(1, 16, 3), torch.zeros(1, 16, 3)], layout=torch.strided
    )
    with pytest.raises(UlyssesSPError):
        slice_gdn_conv_channels(w2, b2, nested_state, s2, conv_width=4)
    with pytest.raises(UlyssesSPError):
        slice_gdn_conv_channels(w2, b2, st2.to(device="meta"), s2, conv_width=4)
    # Mixed allowed dtypes are accepted and preserved.
    lw_bf, lb_bf, ls_bf = slice_gdn_conv_channels(
        w2.to(torch.bfloat16), b2.to(torch.float16), st2.to(torch.bfloat16), s2, conv_width=4
    )
    assert (
        lw_bf.dtype == torch.bfloat16
        and lb_bf.dtype == torch.float16
        and ls_bf.dtype == torch.bfloat16
    )
    with pytest.raises(UlyssesSPError):
        slice_gdn_conv_channels(w2, b2.to(device="meta"), st2, s2, conv_width=4)
    with pytest.raises(UlyssesSPError):
        slice_gdn_conv_channels(w2, b2, st2, s2, conv_width=0)
    with pytest.raises(UlyssesSPError):
        slice_gdn_conv_channels(w2, b2, st2, s2, conv_width=4, state_layout="bad")
    assert slice_v_axis(torch.zeros(4), 0, s2).shape == (2,)
    with pytest.raises(UlyssesSPError):
        slice_v_axis(torch.zeros(4, dtype=torch.bfloat16), True, s2)  # type: ignore[arg-type]
    with pytest.raises(UlyssesSPError):
        slice_v_axis(torch.zeros(4, 4), 2, s2)
    assert slice_v_axis(torch.arange(4, dtype=torch.float32), 0, s2).tolist() == [0.0, 1.0]


def test_layout_slicing_norm_reorder_and_contract(tmp_path):
    topo = UlyssesSPTopology(2, 0, (2, 2))
    layout = Qwen4GDNSPLayout(topo)
    state = torch.randn(1, 32, 128, 128)
    assert layout.slice_initial_state(state).shape == (1, 16, 128, 128)
    assert layout.slice_state(state).shape == (1, 16, 128, 128)
    assert layout.slice_a_log(torch.randn(32)).shape == (16,)
    assert layout.slice_dt_bias(torch.randn(32)).shape == (16,)
    with pytest.raises(UlyssesSPError):
        layout.slice_a_log(torch.randn(32, dtype=torch.bfloat16))
    weight = torch.randn(8192, 4)
    bias = torch.randn(8192)
    cs = torch.randn(2, 8192, 3)
    lw, lb, ls = layout.slice_conv_parameters(weight, bias, cs)
    assert lw.shape == (4096, 4) and lb.shape == (4096,) and ls.shape == (2, 4096, 3)
    assert torch.equal(layout.slice_conv_state(cs), ls)
    _, _, ls_sd = layout.slice_conv_parameters(
        weight, bias, cs.transpose(-1, -2).contiguous(), state_layout="sd"
    )
    assert torch.equal(ls_sd, ls)
    # Norm weights: replicated, per-head, and flat.
    shared = torch.randn(128)
    out, policy = layout.slice_norm_weight(shared)
    assert policy == "replicated" and torch.equal(out, shared)
    per_head = torch.randn(32, 128)
    out, policy = layout.slice_norm_weight(per_head)
    assert policy == "per_head" and out.shape == (16, 128) and torch.equal(out, per_head[:16])
    flat = per_head.reshape(-1)
    out_flat, policy = layout.slice_norm_weight(flat)
    assert policy == "per_head" and torch.equal(out_flat, per_head[:16])
    with pytest.raises(UlyssesSPError):
        layout.slice_norm_weight(torch.randn(7))
    # Reorder helper with channel_order=("v","q","k").
    layout_vqk = Qwen4GDNSPLayout(topo, channel_order=("v", "q", "k"))
    ranges = layout_vqk.local_channel_ranges()
    assert ranges == {"v": (0, 2048), "q": (2048, 1024), "k": (3072, 1024)}
    t = torch.zeros(2, 4096)
    t[:, 0:2048] = 1.0  # v
    t[:, 2048:3072] = 2.0  # q
    t[:, 3072:4096] = 3.0  # k
    reordered = layout_vqk.reorder_local_conv_channels(t)
    assert reordered.shape == t.shape
    assert torch.all(reordered[:, :1024] == 2.0)
    assert torch.all(reordered[:, 1024:2048] == 3.0)
    assert torch.all(reordered[:, 2048:4096] == 1.0)
    t3 = t.unsqueeze(-1).expand(2, 4096, 4).contiguous()
    assert torch.equal(
        layout_vqk.reorder_local_conv_channels(t3), reordered.unsqueeze(-1).expand_as(t3)
    )
    for kwargs in (
        {"channel_axis": 0},
        {"channel_axis": True},
    ):
        with pytest.raises(UlyssesSPError):
            layout_vqk.reorder_local_conv_channels(t, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(UlyssesSPError):
        layout_vqk.reorder_local_conv_channels(t.reshape(-1))
    with pytest.raises(UlyssesSPError):
        layout_vqk.reorder_local_conv_channels(t[:, :10])
    # local_contract positive scale rule.
    contract = layout.local_contract()
    assert contract.scale == pytest.approx(128**-0.5)
    assert contract.num_v_heads == 16
    assert layout.local_contract(scale=1).scale == 1.0
    for bad in (0.0, -1.0, float("nan"), True, "x"):
        with pytest.raises(UlyssesSPError):
            layout.local_contract(scale=bad)  # type: ignore[arg-type]


def test_unsupported_geometry_guard_and_single_output_loopholes():
    # GDN SP3/SP32 construct but every P-dependent entry raises locally.
    for sp in (3, 32):
        topo = UlyssesSPTopology.equal(sp, max(sp, 2))
        layout = Qwen4GDNSPLayout(topo)
        assert layout.num_k_heads == 16 and layout.num_v_heads == 32
        with pytest.raises(UlyssesSPError):
            layout.require_supported()
        with pytest.raises(UlyssesSPError):
            layout.local_v_heads
        with pytest.raises(UlyssesSPError):
            layout.slice_v_axis(torch.zeros(32), 0)
        with pytest.raises(UlyssesSPError):
            layout.simulate_to_sequence_sharded([torch.zeros(topo.total_tokens, 1, 128)] * sp)
    # QSA: default layout P>1 is guarded; dense_proxy allows only SP1/SP2.
    topo2 = UlyssesSPTopology.equal(2, 4)
    default_qsa = Qwen4QSASPLayout(topo2)
    with pytest.raises(UlyssesSPError):
        default_qsa.local_q_heads
    with pytest.raises(UlyssesSPError):
        require_qwen4_qsa_indexer_sp(2)
    dense = Qwen4QSASPLayout(topo2, dense_proxy=True)
    assert dense.require_supported() is None
    assert dense.local_q_heads == 8 and dense.local_kv_heads == 1
    assert dense.block_topk == 512 and dense.selection_width == 2051
    for sp in (4, 8, 16):
        topo = UlyssesSPTopology.equal(sp, sp)
        qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
        with pytest.raises(UlyssesSPError):
            qsa.require_supported()
        with pytest.raises(UlyssesSPError):
            qsa.simulate_to_sequence_sharded([torch.zeros(sp, 16 // sp, 256)] * sp)
    with pytest.raises(UlyssesSPError):
        Qwen4QSASPLayout(topo2, dense_proxy=1)  # type: ignore[arg-type]
    require_qwen4_qsa_indexer_sp(1)
    for bad in (0, -1, True, "2"):
        with pytest.raises(UlyssesSPError):
            require_qwen4_qsa_indexer_sp(bad)  # type: ignore[arg-type]
    with pytest.raises(UlyssesSPError):
        Qwen4GDNSPLayout(topo2, channel_order="qkv")  # type: ignore[arg-type]
    with pytest.raises(UlyssesSPError):
        Qwen4GDNSPLayout(topo2, channel_order=b"qkv")  # type: ignore[arg-type]


def test_p1_wrappers_t1_and_boundary_validation():
    topo = UlyssesSPTopology.equal(1, 1)
    q = torch.randn(1, 16, 128, requires_grad=True)
    k = torch.randn(1, 16, 128, requires_grad=True)
    v = torch.randn(1, 32, 128, requires_grad=True)
    z = torch.randn(1, 32, 128, requires_grad=True)
    a = torch.randn(1, 32, requires_grad=True)
    b = torch.randn(1, 32, requires_grad=True)
    layout = Qwen4GDNSPLayout(topo)
    out = layout.to_head_sharded(q, k, v, z, a, b)
    assert [tuple(t.shape) for t in out] == [tuple(t.shape) for t in (q, k, v, z, a, b)]
    # P=1 identity preserves autograd through unsqueeze/squeeze and contiguous.
    loss = sum(t.sum() for t in out)
    loss.backward()
    assert torch.all(q.grad == 1.0) and torch.all(a.grad == 1.0)
    back = layout.to_sequence_sharded(out[2])
    assert tuple(back.shape) == (1, 32, 128)
    with pytest.raises(UlyssesSPError):
        layout.to_head_sharded(q[0], k, v, z, a, b)
    # Mixed dtype is rejected by the wrapper.
    with pytest.raises(UlyssesSPError):
        layout.to_head_sharded(q.bfloat16(), k, v, z, a, b)
    # QSA boundary rejection: unsupported dtype and non-3D tensor.
    qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
    with pytest.raises(UlyssesSPError):
        qsa.to_head_sharded(
            torch.zeros(1, 16, 256, dtype=torch.uint8),
            torch.zeros(1, 2, 256, dtype=torch.uint8),
            torch.zeros(1, 2, 256, dtype=torch.uint8),
        )
    with pytest.raises(UlyssesSPError):
        qsa.to_head_sharded(
            torch.zeros(1, 1, 16, 256),
            torch.zeros(1, 2, 256),
            torch.zeros(1, 2, 256),
        )
    # Simulate bad inputs.
    with pytest.raises(UlyssesSPError):
        layout.simulate_to_head_sharded([])
    with pytest.raises(UlyssesSPError):
        layout.simulate_to_sequence_sharded([])
    with pytest.raises(UlyssesSPError):
        layout.simulate_to_head_sharded(
            [(q.detach(), k.detach(), v.detach(), z.detach(), a.detach())]
        )
    with pytest.raises(UlyssesSPError):
        layout.simulate_to_sequence_sharded([torch.zeros(1, 32, 128, device="meta")])


def test_wrapper_unsupported_geometry_folds_into_preflight():
    topo = UlyssesSPTopology.equal(2, 4)
    qsa_default = Qwen4QSASPLayout(topo)
    transport = _FoldTransport()
    with pytest.raises(UlyssesSPPreflightError):
        qsa_default.to_head_sharded(
            torch.zeros(2, 16, 256),
            torch.zeros(2, 2, 256),
            torch.zeros(2, 2, 256),
            transport=transport,
        )
    assert transport.preflight_calls and transport.preflight_calls[0]["roles"]
    assert transport.preflight_calls[0]["general_errors"]
    # GDN SP3 output-only wrapper has no geometry property access before folding.
    gtop = UlyssesSPTopology.equal(4, 4)  # SP4 supported; SP3 not valid equal shards, use explicit
    # Build SP3 topology with 4 tokens to keep output shape divisible.
    gtop3 = UlyssesSPTopology(3, 0, (1, 1, 2))
    gdn = Qwen4GDNSPLayout(gtop3)
    transport3 = _FoldTransport(world_size=3)
    with pytest.raises(UlyssesSPPreflightError):
        gdn.to_sequence_sharded(torch.zeros(4, 32 // 3, 128), transport=transport3)
    del gtop


def test_simulation_mapping_works_for_sp4_and_sp16():
    for sp, total in ((4, 8), (16, 16)):
        topo = UlyssesSPTopology.equal(sp, total)
        layout = Qwen4GDNSPLayout(topo)
        shards = topo.shard_lengths
        inputs = []
        for r, length in enumerate(shards):
            q = torch.full((length, 16, 128), float(r + 1))
            k = torch.full((length, 16, 128), float(r + 2))
            v = torch.full((length, 32, 128), float(r + 3))
            z = torch.full((length, 32, 128), float(r + 4))
            a = torch.full((length, 32), float(r + 5))
            b = torch.full((length, 32), float(r + 6))
            inputs.append((q, k, v, z, a, b))
        out = layout.simulate_to_head_sharded(inputs)
        assert len(out) == sp
        local_v = 32 // sp
        assert out[0][0].shape == (total, 16 // sp, 128)
        assert out[0][4].shape == (total, local_v)
        # Each destination's local V-head output must be constant per source block.
        for dst in range(sp):
            expected_v = torch.cat(
                [inputs[src][2][:, dst * local_v : (dst + 1) * local_v, :] for src in range(sp)],
                dim=0,
            )
            assert torch.equal(out[dst][2], expected_v)
        seq = layout.simulate_to_sequence_sharded([item[2] for item in out])
        assert [tuple(t.shape) for t in seq] == [(s, 32, 128) for s in shards]
        for rank in range(sp):
            assert torch.equal(seq[rank], inputs[rank][2])
    # QSA simulation mapping.
    topo = UlyssesSPTopology.equal(2, 4)
    qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
    inputs_q = [
        (torch.full((2, 16, 256), 1.0), torch.full((2, 2, 256), 2.0), torch.full((2, 2, 256), 3.0)),
        (torch.full((2, 16, 256), 4.0), torch.full((2, 2, 256), 5.0), torch.full((2, 2, 256), 6.0)),
    ]
    out_q = qsa.simulate_to_head_sharded(inputs_q)
    assert out_q[0][0].shape == (4, 8, 256) and out_q[1][1].shape == (4, 1, 256)
    restored = qsa.simulate_to_sequence_sharded([out_q[0][0], out_q[1][0]])
    assert torch.equal(restored[0], inputs_q[0][0]) and torch.equal(restored[1], inputs_q[1][0])


def test_simulated_wrapper_contract_matches_real_wrapper_boundaries():
    topo = UlyssesSPTopology(2, 0, (2, 2))
    transport = _FoldTransport()
    qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
    gdn = Qwen4GDNSPLayout(topo)
    # Review-reproduced examples: int64 and wrong fixed head dims/head counts.
    bad_qsa_outputs = [
        torch.zeros(4, 8, 1, dtype=torch.int64),
        torch.zeros(4, 8, 1, dtype=torch.float32),
        torch.zeros(4, 4, 256, dtype=torch.float32),
        torch.zeros(4, 8, 256, dtype=torch.int64),
        torch.zeros(4, 8, 256).to_sparse(),
        torch.zeros(4, 8, 255, dtype=torch.float32),
    ]
    for bad in bad_qsa_outputs:
        with pytest.raises(UlyssesSPError):
            qsa.simulate_to_sequence_sharded([bad, torch.zeros(4, 8, 256)])
        with pytest.raises(UlyssesSPError):
            qsa.to_sequence_sharded(bad, transport=transport)
    with pytest.raises(UlyssesSPError):
        qsa.simulate_to_sequence_sharded(
            [torch.zeros(4, 8, 256), torch.zeros(4, 8, 256, dtype=torch.bfloat16)]
        )
    bad_gdn_outputs = [
        torch.zeros(4, 16, 1, dtype=torch.int64),
        torch.zeros(4, 16, 1, dtype=torch.float32),
        torch.zeros(4, 8, 128, dtype=torch.float32),
        torch.zeros(4, 16, 128, dtype=torch.int64),
        torch.zeros(4, 16, 128).to_sparse(),
        torch.zeros(4, 16, 127, dtype=torch.float32),
    ]
    for bad in bad_gdn_outputs:
        with pytest.raises(UlyssesSPError):
            gdn.simulate_to_sequence_sharded([bad, torch.zeros(4, 16, 128)])
        with pytest.raises(UlyssesSPError):
            gdn.to_sequence_sharded(bad, transport=transport)
    with pytest.raises(UlyssesSPError):
        gdn.simulate_to_sequence_sharded(
            [torch.zeros(4, 16, 128), torch.zeros(4, 16, 128, dtype=torch.bfloat16)]
        )

    gdn_valid = (
        torch.zeros(2, 16, 128, dtype=torch.bfloat16),
        torch.zeros(2, 16, 128, dtype=torch.bfloat16),
        torch.zeros(2, 32, 128, dtype=torch.bfloat16),
        torch.zeros(2, 32, 128, dtype=torch.bfloat16),
        torch.zeros(2, 32, dtype=torch.bfloat16),
        torch.zeros(2, 32, dtype=torch.bfloat16),
    )
    assert len(gdn.simulate_to_head_sharded([gdn_valid, gdn_valid])) == 2
    gdn_mutators = (
        lambda t: (t[0].to(torch.int64), t[1], t[2], t[3], t[4], t[5]),
        lambda t: (t[0], t[1], t[2], t[3], t[4].unsqueeze(-1), t[5]),
        lambda t: (t[0].to_sparse(), t[1], t[2], t[3], t[4], t[5]),
        lambda t: (t[0], t[1], t[2], t[3], t[4].to_sparse(), t[5]),
        lambda t: (t[0].to("meta"), t[1], t[2], t[3], t[4], t[5]),
        lambda t: (t[0].to(torch.float16), t[1], t[2], t[3], t[4], t[5]),
        lambda t: (t[0][:1], t[1][:1], t[2][:1], t[3][:1], t[4][:1], t[5][:1]),
    )
    for mutate in gdn_mutators:
        mutated = [mutate(t) for t in (gdn_valid, gdn_valid)]
        with pytest.raises(UlyssesSPError):
            gdn.simulate_to_head_sharded(mutated)
        with pytest.raises(UlyssesSPError):
            gdn.to_head_sharded(*mutated[0], transport=transport)

    qsa_valid = (
        torch.zeros(2, 16, 256),
        torch.zeros(2, 2, 256),
        torch.zeros(2, 2, 256),
    )
    assert len(qsa.simulate_to_head_sharded([qsa_valid, qsa_valid])) == 2
    qsa_mutators = (
        lambda t: (t[0].to(torch.int64), t[1], t[2]),
        lambda t: (t[0].to_sparse(), t[1], t[2]),
        lambda t: (t[0], t[1], t[2].to("meta")),
        lambda t: (t[0][:, :8], t[1], t[2]),
        lambda t: (t[0].to(torch.float16), t[1], t[2]),
    )
    for mutate in qsa_mutators:
        mutated = [mutate(t) for t in (qsa_valid, qsa_valid)]
        with pytest.raises(UlyssesSPError):
            qsa.simulate_to_head_sharded(mutated)
        with pytest.raises(UlyssesSPError):
            qsa.to_head_sharded(*mutated[0], transport=transport)
    # Cross-rank activation dtype mismatch is rejected by both paths.
    with pytest.raises(UlyssesSPError):
        qsa.simulate_to_head_sharded(
            [
                qsa_valid,
                (
                    qsa_valid[0].to(torch.bfloat16),
                    qsa_valid[1].to(torch.bfloat16),
                    qsa_valid[2].to(torch.bfloat16),
                ),
            ]
        )


def test_nested_tensors_rejected_by_layout_helpers_and_simulations():
    nt = torch.nested.nested_tensor([torch.zeros(1, 4), torch.zeros(1, 4)], layout=torch.strided)
    topo = UlyssesSPTopology(1, 0, (2,))
    gdn = Qwen4GDNSPLayout(topo)
    qsa = Qwen4QSASPLayout(topo)
    slicing = gdn_head_slicing(16, 32, 128, 128, 1, 0)
    calls = (
        lambda: slice_v_axis(nt, 0, slicing),
        lambda: slice_gdn_state_v_heads(nt, slicing),
        lambda: gdn.slice_a_log(nt),
        lambda: gdn.slice_dt_bias(nt),
        lambda: gdn.slice_conv_state(nt),
        lambda: gdn.slice_conv_parameters(nt, nt, nt),
        lambda: gdn.slice_norm_weight(nt),
        lambda: gdn.reorder_local_conv_channels(nt),
        lambda: gdn.to_head_sharded(
            nt,
            torch.zeros(2, 16, 128),
            torch.zeros(2, 32, 128),
            torch.zeros(2, 32, 128),
            torch.zeros(2, 32),
            torch.zeros(2, 32),
        ),
        lambda: gdn.to_sequence_sharded(nt),
        lambda: qsa.to_head_sharded(nt, torch.zeros(2, 2, 256), torch.zeros(2, 2, 256)),
        lambda: qsa.to_sequence_sharded(nt),
        lambda: gdn.simulate_to_head_sharded([(nt,) * 6]),
        lambda: gdn.simulate_to_sequence_sharded([nt]),
        lambda: qsa.simulate_to_head_sharded([(nt,) * 3]),
        lambda: qsa.simulate_to_sequence_sharded([nt]),
    )
    for call in calls:
        with pytest.raises(UlyssesSPError):
            call()

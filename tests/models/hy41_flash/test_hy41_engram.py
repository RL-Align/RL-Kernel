# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash Engram hash lookup (18a) & 4-stream injection (18b) (RFC #1408 #18)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.shared.triton.hy41_flash.engram import (
    _TRITON_AVAILABLE,
    INJECT_BWD_REDUCE_KERNEL_ID,
    INJECT_BWD_STREAM_KERNEL_ID,
    INJECT_BWD_VAL_KERNEL_ID,
)
from rl_engine.models.hy41_flash.engram import (
    HY41_ENGRAM_LAYER_IDS_1BASED,
    HY41_ENGRAM_LAYER_INDICES_0BASED,
    HY41_HC_MULT,
    HY41_HIDDEN_SIZE,
    Hy41EngramConfig,
    Hy41EngramEmbedding,
    Hy41EngramHashState,
    Hy41EngramLayer,
    compute_hy41_engram_hashes,
    draw_hy41_hash_multipliers,
    hy41_engram_4stream_inject,
    hy41_engram_4stream_inject_reference_fp64,
    map_engram_layer_id_1based_to_0based,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)

# 16 distinct prime moduli (8 bigram + 8 trigram) for reduced synthetic Engram tables.
_TEST_PRIMES = (
    1009,
    1013,
    1019,
    1021,
    1031,
    1033,
    1039,
    1049,
    1051,
    1061,
    1063,
    1069,
    1087,
    1091,
    1093,
    1097,
)


def _requires_cuda_triton():
    return pytest.mark.skipif(
        not (torch.cuda.is_available() and _TRITON_AVAILABLE),
        reason="requires CUDA + Triton",
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t.contiguous()


def _assert_bytes(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(_bits(a), _bits(b))


def test_hy41_engram_18a_layer_mapping_primes_and_chunk_lookback_cpu():
    # 1-based [2, 12, 22, 32] maps once to 0-based [1, 11, 21, 31].
    mapped = tuple(
        map_engram_layer_id_1based_to_0based(lid) for lid in HY41_ENGRAM_LAYER_IDS_1BASED
    )
    assert mapped == HY41_ENGRAM_LAYER_INDICES_0BASED

    # Negative controls: double-decremented 0-based IDs & composite (non-prime) moduli rejected.
    with pytest.raises(ValueError, match="double decrement"):
        map_engram_layer_id_1based_to_0based(1)
    with pytest.raises(ValueError, match="double decrement"):
        map_engram_layer_id_1based_to_0based(11)
    with pytest.raises(ValueError, match="not prime"):
        Hy41EngramConfig(layer_id_1based=2, head_vocab_sizes=(1000, *_TEST_PRIMES[1:]))

    # Distinct 1-based layer IDs produce distinct odd int64 multipliers.
    m2 = draw_hy41_hash_multipliers(2, 5000)
    m12 = draw_hy41_hash_multipliers(12, 5000)
    assert m2.dtype == torch.int64 and bool(((m2 % 2) == 1).all())
    assert not torch.equal(m2, m12)

    # Chunk lookback preservation & sample-boundary reset:
    # Full sequence vs chunked prefill vs single-token decode MUST produce identical hashes!
    lt = torch.arange(2048, dtype=torch.int32)
    pad = 2000
    toks = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88, 99, 101], dtype=torch.int64)
    st_full = Hy41EngramHashState(1, pad_token_id=pad)
    win_full = st_full.build_windows(toks)

    st_chunk = Hy41EngramHashState(1, pad_token_id=pad)
    win_chunks = torch.cat(
        [
            st_chunk.build_windows(toks[:3]),
            st_chunk.build_windows(toks[3:7]),
            st_chunk.build_windows(toks[7:]),
        ],
        dim=0,
    )
    assert torch.equal(win_full, win_chunks)

    # Negative control: stale chunk history across sample boundary MUST diverge if not reset,
    # whereas resetting at sample boundary matches fresh sample!
    st_stale = Hy41EngramHashState(1, pad_token_id=pad)
    st_stale.build_windows(toks[:5])
    win_stale = st_stale.build_windows(toks[:4])  # forgot reset -> leaks toks[4], toks[3]!
    st_stale.reset()
    win_fresh = st_stale.build_windows(toks[:4])
    assert not torch.equal(win_stale[:2], win_fresh[:2])
    assert torch.equal(win_fresh, win_full[:4])

    # Packed multi-sample isolation via cu_seqlens.
    st_packed = Hy41EngramHashState(2, pad_token_id=pad)
    win_packed = st_packed.build_windows(torch.cat([toks[:5], toks[:4]]), cu_seqlens=[0, 5, 9])
    assert torch.equal(win_packed[:5], win_full[:5])
    assert torch.equal(win_packed[5:], win_fresh)

    # Verify hashes match between full & chunked windows.
    h_full = compute_hy41_engram_hashes(
        win_full,
        lookup_table=lt,
        multipliers=m2,
        head_vocab_sizes=torch.tensor(_TEST_PRIMES, dtype=torch.int64),
        pad_token_id=pad,
    )
    h_chunk = compute_hy41_engram_hashes(
        win_chunks,
        lookup_table=lt,
        multipliers=m2,
        head_vocab_sizes=torch.tensor(_TEST_PRIMES, dtype=torch.int64),
        pad_token_id=pad,
    )
    assert torch.equal(h_full, h_chunk)

    # Non-integer token_ids, ngram_windows, and hash_ids fail closed.
    with pytest.raises(TypeError, match="integer dtype"):
        st_full.build_windows(toks.float())
    with pytest.raises(TypeError, match="integer dtype"):
        st_full.build_windows(torch.ones(4, dtype=torch.bool))
    with pytest.raises(TypeError, match="integer dtype"):
        compute_hy41_engram_hashes(
            win_full.float(),
            lookup_table=lt,
            multipliers=m2,
            head_vocab_sizes=torch.tensor(_TEST_PRIMES, dtype=torch.int64),
            pad_token_id=pad,
        )
    emb_cpu = Hy41EngramEmbedding(_TEST_PRIMES, 8, host_offload=False, device="cpu")
    with pytest.raises(TypeError, match="integer dtype"):
        emb_cpu(h_full.float())


@_requires_cuda_triton()
def test_hy41_engram_18a_host_offload_vs_gpu_lookup_bitwise_parity():
    """Frozen CPU pinned host-offload table MUST produce 0-bit identical features to GPU table."""
    torch.manual_seed(1801)
    lt = torch.arange(4096, dtype=torch.int32)
    cfg = Hy41EngramConfig(layer_id_1based=12, head_vocab_sizes=_TEST_PRIMES, pad_token_id=4000)

    layer_gpu = Hy41EngramLayer(cfg, lt, host_offload=False, device="cuda")
    layer_cpu_offload = Hy41EngramLayer(cfg, lt, host_offload=True, device="cuda")
    assert layer_gpu.multi_head_embedding.weight.is_cuda
    assert layer_cpu_offload.multi_head_embedding.weight.device.type == "cpu"
    assert not layer_cpu_offload.multi_head_embedding.weight.requires_grad

    # Copy identical weights to both layers.
    with torch.no_grad():
        layer_gpu.multi_head_embedding.weight.normal_(0.0, 0.5)
        layer_cpu_offload.multi_head_embedding.weight.copy_(
            layer_gpu.multi_head_embedding.weight.cpu()
        )
        layer_cpu_offload.lookup_per_head_norm_weights.copy_(layer_gpu.lookup_per_head_norm_weights)
        layer_cpu_offload.value_proj_weight.copy_(layer_gpu.value_proj_weight)
        layer_cpu_offload.key_proj_weights.copy_(layer_gpu.key_proj_weights)
        layer_cpu_offload.norm_key_weight.copy_(layer_gpu.norm_key_weight)
        layer_cpu_offload.norm_query_weight.copy_(layer_gpu.norm_query_weight)
        layer_cpu_offload.unified_pre_gamma.copy_(layer_gpu.unified_pre_gamma)
        layer_cpu_offload.unified_per_hc_scales.copy_(layer_gpu.unified_per_hc_scales)

    toks = torch.randint(0, 3999, (64,), device="cuda", dtype=torch.int64)
    st = Hy41EngramHashState(1, pad_token_id=4000)
    win = st.build_windows(toks)

    feat_gpu = layer_gpu.lookup_features(win)
    feat_offload = layer_cpu_offload.lookup_features(win)
    _assert_bytes(feat_gpu, feat_offload)

    # Full 18a + 18b forward parity between GPU table & CPU pinned host-offload table!
    hidden = torch.randn(64, HY41_HC_MULT, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    ple_mask = torch.ones(64, device="cuda", dtype=torch.bool)
    ple_mask[::7] = False
    out_gpu = layer_gpu(hidden, win, ple_mask)
    out_offload = layer_cpu_offload(hidden, win, ple_mask)
    _assert_bytes(out_gpu, out_offload)
    # ~ple_mask rows MUST pass hidden_streams through bit-for-bit unchanged!
    _assert_bytes(out_offload[~ple_mask], hidden[~ple_mask])


@_requires_cuda_triton()
def test_hy41_engram_18b_4stream_inject_fwd_bwd_vs_fp64_and_ple_mask_negative_control():
    """Verify 4-stream gated injection fwd+bwd vs FP64 (O(1) RMS, negative controls, ~ple_mask)."""
    torch.manual_seed(1802)
    t_size = 48
    hidden = torch.randn(
        t_size, HY41_HC_MULT, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16
    )
    keys = torch.randn(t_size, HY41_HC_MULT, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(t_size, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    nkw = (
        torch.randn(HY41_HC_MULT, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    )
    nqw = (
        torch.randn(HY41_HC_MULT, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    )
    pg = torch.randn(HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    hcs = torch.randn(HY41_HC_MULT, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16) * 0.25
    ple_mask = torch.ones(t_size, device="cuda", dtype=torch.bool)
    ple_mask[[0, 5, 17, 47]] = False
    g_out = torch.randn_like(hidden) * 2.0

    h1, k1, v1, nkw1, nqw1, pg1, hcs1 = [
        t.detach().clone().requires_grad_(True) for t in (hidden, keys, value, nkw, nqw, pg, hcs)
    ]
    reset_backward_runtime()
    out1 = hy41_engram_4stream_inject(h1, k1, v1, nkw1, nqw1, pg1, hcs1, ple_mask)
    (out1 * g_out).sum().backward()
    events = snapshot_backward_runtime()
    kid = events["hy41_engram_injection"]["kernel_id"]
    assert INJECT_BWD_STREAM_KERNEL_ID in kid
    assert INJECT_BWD_VAL_KERNEL_ID in kid
    assert INJECT_BWD_REDUCE_KERNEL_ID in kid

    # Negative control: ~ple_mask tokens have 0 update, d_hidden == g_out, and 0 d_keys / d_value!
    _assert_bytes(out1[~ple_mask], hidden[~ple_mask])
    _assert_bytes(h1.grad[~ple_mask], g_out[~ple_mask])
    assert torch.equal(k1.grad[~ple_mask], torch.zeros_like(k1.grad[~ple_mask]))
    assert torch.equal(v1.grad[~ple_mask], torch.zeros_like(v1.grad[~ple_mask]))

    # Negative control: all-False ple_mask yields strictly zero parameter gradients!
    h_z, k_z, v_z, nkw_z, nqw_z, pg_z, hcs_z = [
        t.detach().clone().requires_grad_(True) for t in (hidden, keys, value, nkw, nqw, pg, hcs)
    ]
    out_z = hy41_engram_4stream_inject(
        h_z, k_z, v_z, nkw_z, nqw_z, pg_z, hcs_z, torch.zeros_like(ple_mask)
    )
    (out_z * g_out).sum().backward()
    _assert_bytes(out_z, hidden)
    for pg_zero in (k_z.grad, v_z.grad, nkw_z.grad, nqw_z.grad, pg_z.grad, hcs_z.grad):
        assert torch.equal(pg_zero, torch.zeros_like(pg_zero))

    # Independent FP64 golden forward + backward.
    h2, k2, v2, nkw2, nqw2, pg2, hcs2 = [
        t.detach().double().requires_grad_(True) for t in (hidden, keys, value, nkw, nqw, pg, hcs)
    ]
    out2 = hy41_engram_4stream_inject_reference_fp64(h2, k2, v2, nkw2, nqw2, pg2, hcs2, ple_mask)
    (out2 * g_out.double()).sum().backward()

    torch.testing.assert_close(out1.double(), out2, atol=4e-2, rtol=2e-2)
    for name, got, ref, lim in (
        ("dhidden", h1.grad.double(), h2.grad, (5e-2, 2e-2)),
        ("dkeys", k1.grad.double(), k2.grad, (5e-2, 3e-2)),
        ("dvalue", v1.grad.double(), v2.grad, (5e-2, 2e-2)),
        ("dnkw", nkw1.grad.double(), nkw2.grad, (8e-2, 3e-2)),
        ("dnqw", nqw1.grad.double(), nqw2.grad, (8e-2, 3e-2)),
        ("dpg", pg1.grad.double(), pg2.grad, (1.5e-1, 2e-2)),
        ("dhcs", hcs1.grad.double(), hcs2.grad, (1.5e-1, 2e-2)),
    ):
        rms = float(ref.pow(2).mean().sqrt().item())
        assert rms >= 0.01, f"{name} RMS too small: {rms:.4f}"
        torch.testing.assert_close(got, ref, atol=lim[0], rtol=lim[1])
        for bad in (torch.zeros_like(got), -got):
            with pytest.raises(AssertionError):
                torch.testing.assert_close(bad, ref, atol=lim[0], rtol=lim[1])

    # Batch & permutation invariance (0-bit parity on forward, dhidden, dkeys, dvalue).
    perm = torch.randperm(t_size, device="cuda")
    hp, kp, vp = [t[perm].detach().clone().requires_grad_(True) for t in (hidden, keys, value)]
    out_p = hy41_engram_4stream_inject(hp, kp, vp, nkw, nqw, pg, hcs, ple_mask[perm])
    (out_p * g_out[perm]).sum().backward()
    _assert_bytes(out1[perm], out_p)
    _assert_bytes(h1.grad[perm], hp.grad)
    _assert_bytes(k1.grad[perm], kp.grad)
    _assert_bytes(v1.grad[perm], vp.grad)


@_requires_cuda_triton()
def test_hy41_engram_partial_backward_empty_telemetry_and_grid_y_guard():
    """Partial backward skips unlaunched kernels & telemetry; T=0 emits 0 events; hc_mult guard."""
    from rl_engine.backends.shared.triton.hy41_flash.engram import (
        engram_inject_backward_triton,
        engram_inject_forward_triton,
    )

    torch.manual_seed(1809)
    t_size = 16
    hidden = torch.randn(t_size, HY41_HC_MULT, 128, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn_like(hidden)
    value = torch.randn(t_size, 128, device="cuda", dtype=torch.bfloat16)
    nkw = torch.ones(HY41_HC_MULT, 128, device="cuda", dtype=torch.bfloat16)
    nqw = torch.ones(HY41_HC_MULT, 128, device="cuda", dtype=torch.bfloat16)
    pg = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    hcs = torch.zeros(HY41_HC_MULT, 128, device="cuda", dtype=torch.bfloat16)
    ple_mask = torch.ones(t_size, device="cuda", dtype=torch.bool)
    g_out = torch.randn_like(hidden)

    # Full backward reference for bit-exact comparison.
    h_all = hidden.detach().clone().requires_grad_(True)
    v_all = value.detach().clone().requires_grad_(True)
    o_all = hy41_engram_4stream_inject(h_all, keys, v_all, nkw, nqw, pg, hcs, ple_mask)
    (o_all * g_out).sum().backward()

    # 1. Only hidden requires_grad -> ONLY stream kernel launches/records (no val, no reduce).
    h_only = hidden.detach().clone().requires_grad_(True)
    reset_backward_runtime()
    o_h = hy41_engram_4stream_inject(h_only, keys, value, nkw, nqw, pg, hcs, ple_mask)
    (o_h * g_out).sum().backward()
    ev_h = snapshot_backward_runtime()
    assert ev_h["hy41_engram_injection"]["kernel_id"] == INJECT_BWD_STREAM_KERNEL_ID
    _assert_bytes(h_only.grad, h_all.grad)

    # 2. Only value requires_grad -> ONLY value kernel launches/records (no stream, no reduce).
    v_only = value.detach().clone().requires_grad_(True)
    reset_backward_runtime()
    o_v = hy41_engram_4stream_inject(hidden, keys, v_only, nkw, nqw, pg, hcs, ple_mask)
    (o_v * g_out).sum().backward()
    ev_v = snapshot_backward_runtime()
    assert ev_v["hy41_engram_injection"]["kernel_id"] == INJECT_BWD_VAL_KERNEL_ID
    _assert_bytes(v_only.grad, v_all.grad)

    # 3. Empty batch T=0 emits zero backward telemetry.
    h_e = torch.empty(
        (0, HY41_HC_MULT, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    k_e = torch.empty_like(h_e)
    v_e = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    pm_e = torch.empty((0,), device="cuda", dtype=torch.bool)
    reset_backward_runtime()
    hy41_engram_4stream_inject(h_e, k_e, v_e, nkw, nqw, pg, hcs, pm_e).sum().backward()
    assert snapshot_backward_runtime() == {}

    # 4. Host gridDim.y guard (hc_mult > 65535) fails closed before kernel launch.
    hc_ov = 65536
    h_ov = torch.empty((0, hc_ov, 16), device="cuda", dtype=torch.bfloat16)
    v_ov = torch.empty((0, 16), device="cuda", dtype=torch.bfloat16)
    w_ov = torch.empty((hc_ov, 16), device="cuda", dtype=torch.bfloat16)
    pg_ov = torch.empty((16,), device="cuda", dtype=torch.bfloat16)
    pm_ov = torch.empty((0,), device="cuda", dtype=torch.bool)
    f_ov = torch.empty((0, hc_ov), device="cuda", dtype=torch.float32)
    rv_ov = torch.empty((0,), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="gridDim.y"):
        engram_inject_forward_triton(h_ov, h_ov, v_ov, w_ov, w_ov, pg_ov, w_ov, pm_ov)
    with pytest.raises(ValueError, match="gridDim.y"):
        engram_inject_backward_triton(
            h_ov, h_ov, v_ov, w_ov, w_ov, pg_ov, w_ov, pm_ov, h_ov, f_ov, rv_ov, f_ov, f_ov, f_ov
        )

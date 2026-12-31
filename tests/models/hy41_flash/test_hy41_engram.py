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
    HY41_RMSNORM_EPS,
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
    # Out-of-range hash IDs (<0 or >= head_vocab_sizes) MUST zero cleanly without cross-head reads!
    with torch.no_grad():
        emb_cpu.weight.fill_(1.5)
    oob_ids = torch.zeros((2, len(_TEST_PRIMES)), dtype=torch.int64)
    oob_ids[0, 0] = -1
    oob_ids[0, 1] = _TEST_PRIMES[1]  # exact upper bound (would read head 2 if unchecked!)
    oob_ids[1, -1] = _TEST_PRIMES[-1] + 99999  # way past table end (would OOB crash!)
    out_oob = emb_cpu(oob_ids)
    assert torch.equal(out_oob[0, 0], torch.zeros(8, dtype=out_oob.dtype))
    assert torch.equal(out_oob[0, 1], torch.zeros(8, dtype=out_oob.dtype))
    assert torch.equal(out_oob[1, -1], torch.zeros(8, dtype=out_oob.dtype))
    assert torch.equal(out_oob[0, 2], torch.full((8,), 1.5, dtype=out_oob.dtype))

    # Empty T=0 returns (0, ngram_size) and feeds cleanly into compute_hy41_engram_hashes.
    win_empty = st_full.build_windows(torch.empty((0,), dtype=torch.int64))
    assert win_empty.shape == (0, 3) and win_empty.dtype == torch.int64
    h_empty = compute_hy41_engram_hashes(
        win_empty,
        lookup_table=lt,
        multipliers=m2,
        head_vocab_sizes=torch.tensor(_TEST_PRIMES, dtype=torch.int64),
        pad_token_id=pad,
    )
    assert h_empty.shape == (0, len(_TEST_PRIMES)) and h_empty.dtype == torch.int64

    # Upstream vLLM / Transformers FP32 eps alignment.
    assert HY41_RMSNORM_EPS == float(torch.finfo(torch.float32).eps)
    assert Hy41EngramConfig(layer_id_1based=2, head_vocab_sizes=_TEST_PRIMES).rms_norm_eps == float(
        torch.finfo(torch.float32).eps
    )


def test_hy41_engram_18a_build_windows_matches_transformers_pad_and_image_span_cpu():
    """Verify build_windows keeps raw IDs across interior pad/image spans (Transformers #50903).

    ``pad_token_id`` is only used before sequence start (sample boundary / reset) and for
    negative IDs; interior padding and skipped multimodal tokens stay intact in lookback
    history while masking skipped tokens themselves remains the responsibility of ``ple_mask``.
    """
    pad = 2000
    img_start, img, img_end, vid = 2001, 2002, 2003, 2004

    # Sequence containing both an interior padding token AND a multimodal image span.
    seq = torch.tensor(
        [3, 7, pad, 512, img_start, img, img, img_end, 512, 513],
        dtype=torch.int64,
    )
    # Fixed reference windows from Transformers #50903 ``build_ngram_tokens``:
    expected = torch.tensor(
        [
            [3, pad, pad],
            [7, 3, pad],
            [pad, 7, 3],
            [512, pad, 7],  # interior pad keeps real token 7 in trigram slot
            [img_start, 512, pad],
            [img, img_start, 512],
            [img, img, img_start],
            [img_end, img, img],  # image end sees [end, img, img]
            [512, img_end, img],  # first text token after image sees [512, end, img]
            [513, 512, img_end],
        ],
        dtype=torch.int64,
    )

    st_full = Hy41EngramHashState(1, pad_token_id=pad, skip_token_ids=(img, vid))
    win_full = st_full.build_windows(seq)
    assert torch.equal(win_full, expected)

    # Chunked execution splitting right across pad & image boundaries must match bit-for-bit.
    st_chunk = Hy41EngramHashState(1, pad_token_id=pad, skip_token_ids=(img, vid))
    win_chunk = torch.cat(
        [
            st_chunk.build_windows(seq[:3]),  # ends on <pad>
            st_chunk.build_windows(seq[3:6]),  # starts on 512, ends inside image span
            st_chunk.build_windows(seq[6:8]),  # ends on img_end
            st_chunk.build_windows(seq[8:]),  # starts on first text token after image
        ],
        dim=0,
    )
    assert torch.equal(win_chunk, expected)

    # Distinct compressed IDs for pad vs img (as in released checkpoint: 91804 vs 91922) confirm
    # all 16 hash buckets match build_ngram_tokens and catch the old pad-blocking regression.
    lt = torch.arange(2048, dtype=torch.int32)
    lt[pad] = 1804
    lt[img] = 1922
    m2 = draw_hy41_hash_multipliers(2, 2048)
    primes = torch.tensor(_TEST_PRIMES, dtype=torch.int64)
    h_actual = compute_hy41_engram_hashes(
        win_full, lookup_table=lt, multipliers=m2, head_vocab_sizes=primes, pad_token_id=pad
    )
    h_expected = compute_hy41_engram_hashes(
        expected, lookup_table=lt, multipliers=m2, head_vocab_sizes=primes, pad_token_id=pad
    )
    assert torch.equal(h_actual, h_expected)

    # Negative control: replacing history after pad/img with pad diverges on 8/16 (trigram)
    # for token 512 after pad, 16/16 for img_end, and 8/16 (trigram) for 512 after img_end.
    buggy_windows = expected.clone()
    buggy_windows[3] = torch.tensor([512, pad, pad], dtype=torch.int64)
    buggy_windows[7] = torch.tensor([img_end, pad, pad], dtype=torch.int64)
    buggy_windows[8] = torch.tensor([512, img_end, pad], dtype=torch.int64)
    h_buggy = compute_hy41_engram_hashes(
        buggy_windows, lookup_table=lt, multipliers=m2, head_vocab_sizes=primes, pad_token_id=pad
    )
    assert int((h_actual[3] != h_buggy[3]).sum().item()) == 8
    assert int((h_actual[7] != h_buggy[7]).sum().item()) == 16
    assert int((h_actual[8] != h_buggy[8]).sum().item()) == 8

    # Negative token IDs use pad_token_id without wiping earlier non-negative tokens in history.
    neg_seq = torch.tensor([5, 7, -1, 512], dtype=torch.int64)
    expected_neg = torch.tensor(
        [
            [5, pad, pad],
            [7, 5, pad],
            [pad, 7, 5],
            [512, pad, 7],
        ],
        dtype=torch.int64,
    )
    st_neg = Hy41EngramHashState(1, pad_token_id=pad, skip_token_ids=(img, vid))
    assert torch.equal(st_neg.build_windows(neg_seq), expected_neg)

    # Sample boundaries still strictly reset lookback to pad_token_id.
    st_packed = Hy41EngramHashState(2, pad_token_id=pad, skip_token_ids=(img, vid))
    win_packed = st_packed.build_windows(torch.cat([seq, neg_seq]), cu_seqlens=[0, 10, 14])
    assert torch.equal(win_packed[:10], expected)
    assert torch.equal(win_packed[10:], expected_neg)


def test_hy41_engram_det_linear_does_not_touch_c_ext_under_cublaslt_cpu(monkeypatch):
    """_DetLinearFn must not eagerly dereference _C when cublaslt_nosplitk is active."""
    from rl_engine.models.hy41_flash import engram as eng_mod

    monkeypatch.setattr(eng_mod, "_C", None)
    monkeypatch.setattr(
        eng_mod, "det_gemm_linear", lambda x, w: (x.float() @ w.float().t()).to(x.dtype)
    )
    monkeypatch.setattr(
        eng_mod,
        "det_gemm_linear_input_gradient",
        lambda dy, w: (dy.float() @ w.float()).to(dy.dtype),
    )
    monkeypatch.setattr(
        eng_mod,
        "det_gemm_linear_weight_gradient",
        lambda x, dy: (dy.float().t() @ x.float()).to(x.dtype),
    )
    x = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(8, 16, dtype=torch.bfloat16, requires_grad=True)
    out = eng_mod._DetLinearFn.apply(x, w, None, True)
    out.sum().backward()
    assert x.grad is not None and w.grad is not None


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
        layer_gpu.value_proj_bias.normal_(0.0, 0.2)
        layer_gpu.key_proj_biases.normal_(0.0, 0.2)
        layer_cpu_offload.value_proj_weight.copy_(layer_gpu.value_proj_weight)
        layer_cpu_offload.value_proj_bias.copy_(layer_gpu.value_proj_bias)
        layer_cpu_offload.key_proj_weights.copy_(layer_gpu.key_proj_weights)
        layer_cpu_offload.key_proj_biases.copy_(layer_gpu.key_proj_biases)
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

    # Out-of-range hash IDs (< 0 or >= head_vocab_sizes) MUST map to exact zeros on BOTH
    # GPU-resident and CPU pinned host-offload tables with 0-bit parity (matching vLLM contract).
    oob_ids = torch.zeros((4, len(_TEST_PRIMES)), device="cuda", dtype=torch.int64)
    oob_ids[0, 0] = -1
    oob_ids[0, 1] = _TEST_PRIMES[1]  # exact upper bound (must not cross into head 2)
    oob_ids[1, -1] = _TEST_PRIMES[-1] + 50_000  # well past table end
    oob_ids[2, :] = torch.tensor(_TEST_PRIMES, device="cuda", dtype=torch.int64)  # all OOB
    oob_ids[3, 0] = 5  # valid entry for non-vacuous check
    emb_oob_gpu = layer_gpu.multi_head_embedding(oob_ids)
    emb_oob_offload = layer_cpu_offload.multi_head_embedding(oob_ids)
    _assert_bytes(emb_oob_gpu, emb_oob_offload)
    zero_vec = torch.zeros(cfg.head_dim, device="cuda", dtype=emb_oob_gpu.dtype)
    assert torch.equal(emb_oob_gpu[0, 0], zero_vec)
    assert torch.equal(emb_oob_gpu[0, 1], zero_vec)
    assert torch.equal(emb_oob_gpu[1, -1], zero_vec)
    assert torch.equal(emb_oob_gpu[2], torch.zeros_like(emb_oob_gpu[2]))
    assert float(emb_oob_gpu[3, 0].float().abs().max().item()) > 0.0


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


@_requires_cuda_triton()
def test_hy41_engram_mixed_dtype_fp32_hidden_bf16_keys_under_autocast():
    """Mixed FP32 hidden_streams + BF16 keys/value fwd & bwd under autocast must match FP64."""
    torch.manual_seed(1815)
    t_size, h_dim = 24, 256
    hidden = torch.randn(t_size, HY41_HC_MULT, h_dim, device="cuda", dtype=torch.float32)
    keys = torch.randn(t_size, HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(t_size, h_dim, device="cuda", dtype=torch.bfloat16)
    nkw = torch.randn(HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16) * 0.4 + 1.0
    nqw = torch.randn(HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16) * 0.4 + 1.0
    pg = torch.randn(h_dim, device="cuda", dtype=torch.bfloat16) * 0.4 + 1.0
    hcs = torch.randn(HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    ple_mask = torch.ones(t_size, device="cuda", dtype=torch.bool)
    ple_mask[[0, 7, 23]] = False
    g_out = torch.randn(t_size, HY41_HC_MULT, h_dim, device="cuda", dtype=torch.float32) * 2.0

    h1, k1, v1, nkw1, nqw1, pg1, hcs1 = [
        t.detach().clone().requires_grad_(True) for t in (hidden, keys, value, nkw, nqw, pg, hcs)
    ]
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out1 = hy41_engram_4stream_inject(h1, k1, v1, nkw1, nqw1, pg1, hcs1, ple_mask)
        (out1 * g_out).sum().backward()

    assert out1.dtype == torch.float32
    assert h1.grad.dtype == torch.float32
    assert k1.grad.dtype == torch.bfloat16
    assert v1.grad.dtype == torch.bfloat16
    # ~ple_mask mixed-dtype passthrough: FP32 copy for dhidden, BF16 zeros for dkeys.
    _assert_bytes(out1[~ple_mask], hidden[~ple_mask])
    _assert_bytes(h1.grad[~ple_mask], g_out[~ple_mask])
    assert torch.equal(k1.grad[~ple_mask], torch.zeros_like(k1.grad[~ple_mask]))

    h2, k2, v2, nkw2, nqw2, pg2, hcs2 = [
        t.detach().double().requires_grad_(True) for t in (hidden, keys, value, nkw, nqw, pg, hcs)
    ]
    out2 = hy41_engram_4stream_inject_reference_fp64(h2, k2, v2, nkw2, nqw2, pg2, hcs2, ple_mask)
    (out2 * g_out.double()).sum().backward()

    torch.testing.assert_close(out1.double(), out2, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(h1.grad.double(), h2.grad, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(k1.grad.double(), k2.grad, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(v1.grad.double(), v2.grad, atol=5e-2, rtol=2e-2)


@_requires_cuda_triton()
def test_hy41_engram_layer_nonzero_biases_and_lookup_norm_grad_parity():
    """Verify value_proj/key_projs biases & lookup_per_head_norm_weights grad vs upstream FP64."""
    # Draw all test weights/inputs from a CPU Generator so SM90/SM100/SM120 run on bit-identical
    # tensors (CUDA Philox draw layout varies by SM count, and sign(dot)*sqrt(|dot|) has an
    # infinite derivative at dot == 0 where BF16 projection rounding can flip a near-zero sign).
    cpu_gen = torch.Generator(device="cpu").manual_seed(1820)
    lt = torch.arange(4096, dtype=torch.int32)
    cfg = Hy41EngramConfig(
        layer_id_1based=2,
        head_vocab_sizes=_TEST_PRIMES,
        hidden_size=256,
        pad_token_id=4000,
    )
    layer = Hy41EngramLayer(cfg, lt, host_offload=False, device="cuda")
    with torch.no_grad():
        layer.multi_head_embedding.weight.copy_(
            torch.randn(
                layer.multi_head_embedding.weight.shape, generator=cpu_gen, dtype=torch.float32
            ).to(torch.bfloat16)
            * 0.5
        )
        layer.lookup_per_head_norm_weights.copy_(
            (
                torch.rand(
                    layer.lookup_per_head_norm_weights.shape,
                    generator=cpu_gen,
                    dtype=torch.float32,
                )
                * 0.6
                + 0.7
            ).to(torch.bfloat16)
        )
        layer.value_proj_weight.copy_(
            (
                torch.randn(layer.value_proj_weight.shape, generator=cpu_gen, dtype=torch.float32)
                / (cfg.engram_width**0.5)
            ).to(torch.bfloat16)
        )
        layer.value_proj_bias.copy_(
            (
                torch.randn(layer.value_proj_bias.shape, generator=cpu_gen, dtype=torch.float32)
                * 0.35
            ).to(torch.bfloat16)
        )
        layer.key_proj_weights.copy_(
            (
                torch.randn(layer.key_proj_weights.shape, generator=cpu_gen, dtype=torch.float32)
                / (cfg.engram_width**0.5)
            ).to(torch.bfloat16)
        )
        layer.key_proj_biases.copy_(
            (
                torch.randn(layer.key_proj_biases.shape, generator=cpu_gen, dtype=torch.float32)
                * 0.35
            ).to(torch.bfloat16)
        )
        layer.unified_per_hc_scales.copy_(
            (
                torch.randn(
                    layer.unified_per_hc_scales.shape, generator=cpu_gen, dtype=torch.float32
                )
                * 0.05
            ).to(torch.bfloat16)
        )

    t_size = 32
    toks = torch.randint(0, 3999, (t_size,), generator=cpu_gen, dtype=torch.int64).cuda()
    win = Hy41EngramHashState(1, pad_token_id=4000).build_windows(toks)
    hidden = (
        torch.randn((t_size, HY41_HC_MULT, cfg.hidden_size), generator=cpu_gen, dtype=torch.float32)
        .to(torch.bfloat16)
        .cuda()
    )
    ple_mask = torch.ones(t_size, device="cuda", dtype=torch.bool)
    ple_mask[[0, 15]] = False
    # Bound all active (t, c) pairs away from the non-Lipschitz dot == 0 singularity of
    # sigmoid(sign(dot) * sqrt(|dot|)) (whose derivative 0.5/sqrt(|dot|) -> inf at dot == 0),
    # while keeping both positive and negative dot signs so both gate branches are exercised.
    with torch.no_grad():
        from rl_engine.models.hy41_flash.engram import _det_linear

        init_feats = layer.lookup_features(win)
        init_keys = torch.stack(
            [
                _det_linear(init_feats, layer.key_proj_weights[c], layer.key_proj_biases[c])
                for c in range(HY41_HC_MULT)
            ],
            dim=1,
        )
        sign_grid = (
            (
                torch.arange(t_size, device="cuda")[:, None]
                + torch.arange(HY41_HC_MULT, device="cuda")[None, :]
            )
            % 2
        ) == 0
        sign_pattern = torch.where(sign_grid, 1.0, -1.0)
        hidden = (hidden.float() + 0.2 * sign_pattern[:, :, None] * init_keys.float()).to(
            torch.bfloat16
        )
    g_out = (
        torch.randn((t_size, HY41_HC_MULT, cfg.hidden_size), generator=cpu_gen, dtype=torch.float32)
        .to(torch.bfloat16)
        .cuda()
        * 0.25
    )

    # Non-vacuous check: nonzero biases must visibly shift output compared to zero biases.
    with torch.no_grad():
        vb_saved = layer.value_proj_bias.clone()
        kb_saved = layer.key_proj_biases.clone()
        out_with_bias = layer(hidden, win, ple_mask)
        layer.value_proj_bias.zero_()
        layer.key_proj_biases.zero_()
        out_no_bias = layer(hidden, win, ple_mask)
        layer.value_proj_bias.copy_(vb_saved)
        layer.key_proj_biases.copy_(kb_saved)
        assert float((out_with_bias - out_no_bias).float().abs().max().item()) > 0.05

    # Forward + backward through full Hy41EngramLayer (incl. lookup_per_head_norm_weights & biases).
    layer.zero_grad()
    h_req = hidden.detach().clone().requires_grad_(True)
    out = layer(h_req, win, ple_mask)
    (out * g_out).sum().backward()

    assert layer.lookup_per_head_norm_weights.grad is not None
    assert layer.value_proj_bias.grad is not None
    assert layer.key_proj_biases.grad is not None

    # Independent upstream FP64 reference matching vLLM/Transformers (FP32 eps + linear biases).
    eps = float(torch.finfo(torch.float32).eps)
    hash_ids = compute_hy41_engram_hashes(
        win,
        lookup_table=layer.lookup_table,
        multipliers=layer.hash_multipliers,
        head_vocab_sizes=layer.head_vocab_sizes,
        heads_per_ngram=cfg.heads_per_ngram,
        pad_token_id=cfg.pad_token_id,
    )
    raw_emb = layer.multi_head_embedding(hash_ids).double()
    ln_w = layer.lookup_per_head_norm_weights.detach().double().requires_grad_(True)
    raw_norm = (
        raw_emb * torch.rsqrt(raw_emb.pow(2).mean(dim=-1, keepdim=True) + eps) * ln_w.unsqueeze(0)
    ).reshape(t_size, cfg.engram_width)

    vw = layer.value_proj_weight.detach().double().requires_grad_(True)
    vb = layer.value_proj_bias.detach().double().requires_grad_(True)
    kw = layer.key_proj_weights.detach().double().requires_grad_(True)
    kb = layer.key_proj_biases.detach().double().requires_grad_(True)
    h_ref = hidden.detach().double().requires_grad_(True)

    val_ref = torch.nn.functional.linear(raw_norm, vw, vb)
    keys_ref = torch.stack(
        [torch.nn.functional.linear(raw_norm, kw[c], kb[c]) for c in range(HY41_HC_MULT)], dim=1
    )
    out_ref = hy41_engram_4stream_inject_reference_fp64(
        h_ref,
        keys_ref,
        val_ref,
        layer.norm_key_weight.detach(),
        layer.norm_query_weight.detach(),
        layer.unified_pre_gamma.detach(),
        layer.unified_per_hc_scales.detach(),
        ple_mask,
        eps=eps,
    )
    (out_ref * g_out.double()).sum().backward()

    torch.testing.assert_close(out.double(), out_ref, atol=5e-2, rtol=3e-2)
    fwd_rel_l2 = float((out.double() - out_ref).norm().item() / max(out_ref.norm().item(), 1e-12))
    assert fwd_rel_l2 < 5e-3, f"Engram end-to-end forward rel_l2={fwd_rel_l2:.3e}"
    # Also verify staged injection parity (exact BF16 keys/value vs FP64) to isolate injection
    # accuracy from BF16 projection rounding near dot == 0.
    with torch.no_grad():
        from rl_engine.models.hy41_flash.engram import _det_linear

        feats_bf16 = layer.lookup_features(win)
        val_bf16 = _det_linear(feats_bf16, layer.value_proj_weight, layer.value_proj_bias)
        keys_bf16 = torch.stack(
            [
                _det_linear(feats_bf16, layer.key_proj_weights[c], layer.key_proj_biases[c])
                for c in range(HY41_HC_MULT)
            ],
            dim=1,
        )
        out_ref_staged = hy41_engram_4stream_inject_reference_fp64(
            hidden.detach(),
            keys_bf16.detach(),
            val_bf16.detach(),
            layer.norm_key_weight.detach(),
            layer.norm_query_weight.detach(),
            layer.unified_pre_gamma.detach(),
            layer.unified_per_hc_scales.detach(),
            ple_mask,
            eps=eps,
        )
        torch.testing.assert_close(out.double(), out_ref_staged, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(
        layer.lookup_per_head_norm_weights.grad.double(), ln_w.grad, atol=1.5e-1, rtol=5e-2
    )
    torch.testing.assert_close(layer.value_proj_bias.grad.double(), vb.grad, atol=1e-1, rtol=3e-2)
    torch.testing.assert_close(layer.key_proj_biases.grad.double(), kb.grad, atol=1e-1, rtol=3e-2)
    assert float(ln_w.grad.abs().max().item()) > 0.1
    assert float(vb.grad.abs().max().item()) > 0.1
    assert float(kb.grad.abs().max().item()) > 0.1

    # Also verify _Hy41EngramPerHeadRMSNormFn standalone in FP32 to 1e-5 against FP64.
    from rl_engine.models.hy41_flash.engram import _Hy41EngramPerHeadRMSNormFn

    x_n = torch.randn(16, 16, 96, device="cuda", dtype=torch.float32)
    g_n = torch.randn(16, 96, device="cuda", dtype=torch.float32)
    dy_n = torch.randn_like(x_n)
    x_n1, g_n1 = x_n.clone().requires_grad_(True), g_n.clone().requires_grad_(True)
    (_Hy41EngramPerHeadRMSNormFn.apply(x_n1, g_n1, eps) * dy_n).sum().backward()
    x_n2, g_n2 = x_n.double().requires_grad_(True), g_n.double().requires_grad_(True)
    y_n2 = x_n2 * torch.rsqrt(x_n2.pow(2).mean(dim=-1, keepdim=True) + eps) * g_n2.unsqueeze(0)
    (y_n2 * dy_n.double()).sum().backward()
    torch.testing.assert_close(x_n1.grad.double(), x_n2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_n1.grad.double(), g_n2.grad, atol=1e-5, rtol=1e-5)


@_requires_cuda_triton()
def test_hy41_engram_weight_shape_device_and_launcher_validation():
    """Verify weight shape & CUDA/multi-GPU device guards on Engram injection and launchers."""
    from rl_engine.backends.shared.triton.hy41_flash.engram import (
        engram_inject_forward_triton,
        engram_per_head_rmsnorm_triton,
        engram_reduce_rows_triton,
    )

    t_size, h_dim = 8, 64
    h = torch.randn(t_size, HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(h)
    v = torch.randn(t_size, h_dim, device="cuda", dtype=torch.bfloat16)
    nkw = torch.ones(HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16)
    nqw = torch.ones(HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16)
    pg = torch.ones(h_dim, device="cuda", dtype=torch.bfloat16)
    hcs = torch.zeros(HY41_HC_MULT, h_dim, device="cuda", dtype=torch.bfloat16)
    pm = torch.ones(t_size, device="cuda", dtype=torch.bool)

    with pytest.raises(ValueError, match="norm_key_weight shape"):
        hy41_engram_4stream_inject(h, k, v, nkw[:, :32], nqw, pg, hcs, pm)
    with pytest.raises(ValueError, match="norm_query_weight shape"):
        hy41_engram_4stream_inject(h, k, v, nkw, nqw[:2], pg, hcs, pm)
    with pytest.raises(ValueError, match="unified_pre_gamma shape"):
        hy41_engram_4stream_inject(h, k, v, nkw, nqw, pg[:32], hcs, pm)
    with pytest.raises(ValueError, match="unified_per_hc_scales shape"):
        hy41_engram_4stream_inject(h, k, v, nkw, nqw, pg, hcs[:2], pm)
    with pytest.raises(ValueError, match="must be on"):
        hy41_engram_4stream_inject(h, k, v, nkw.cpu(), nqw, pg, hcs, pm)
    with pytest.raises(ValueError, match="CUDA"):
        engram_per_head_rmsnorm_triton(torch.randn(4, 2, 16), torch.ones(2, 16))
    with pytest.raises(ValueError, match="CUDA"):
        engram_reduce_rows_triton(torch.randn(4, 16), torch.bfloat16)
    with pytest.raises(ValueError, match="pre_gamma shape"):
        engram_inject_forward_triton(h, k, v, nkw, nqw, pg[:32], hcs, pm)

    if torch.cuda.device_count() >= 2:
        with pytest.raises(ValueError, match="must be on"):
            hy41_engram_4stream_inject(h, k.to("cuda:1"), v, nkw, nqw, pg, hcs, pm)


@_requires_cuda_triton()
def test_hy41_engram_embedding_cuda_graph_safe_and_zero_init_reset():
    """GPU-resident Engram embedding must be CUDA-graph-capturable (no host sync) & zero-init."""
    from rl_engine.models.hy41_flash.engram import Hy41EngramEmbedding

    emb = Hy41EngramEmbedding((17, 19), head_dim=32, host_offload=False, device="cuda")
    assert torch.equal(emb.weight, torch.zeros_like(emb.weight))
    with torch.no_grad():
        emb.weight.normal_(0.0, 0.25)

    # Capture GPU-resident forward inside a CUDA graph (would fail if bool(valid.all()) synced).
    static_ids = torch.tensor([[0, 1], [-1, 19], [5, 18]], device="cuda", dtype=torch.int64)
    # Warmup on a side stream before capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = emb(static_ids)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = emb(static_ids)
    g.replay()
    torch.cuda.synchronize()
    expected = emb(static_ids)
    _assert_bytes(static_out, expected)
    # OOB row 1 (-1, 19) must be exact zero.
    assert torch.equal(static_out[1], torch.zeros_like(static_out[1]))

    # Verify reset_parameters restores all norm/gamma weights cleanly.
    cfg = Hy41EngramConfig(
        layer_id_1based=1,
        declared_1based_ids=(1,),
        hidden_size=64,
        hc_mult=HY41_HC_MULT,
        embed_dim_per_ngram=32,
        head_vocab_sizes=(17, 19),
        ngram_size=2,
        heads_per_ngram=2,
        pad_token_id=0,
    )
    layer = Hy41EngramLayer(cfg, torch.arange(64, dtype=torch.int32), device="cuda")
    with torch.no_grad():
        layer.lookup_per_head_norm_weights.fill_(3.0)
        layer.norm_key_weight.fill_(2.0)
        layer.norm_query_weight.fill_(4.0)
        layer.unified_pre_gamma.fill_(5.0)
    layer.reset_parameters()
    assert torch.equal(
        layer.lookup_per_head_norm_weights, torch.ones_like(layer.lookup_per_head_norm_weights)
    )
    assert torch.equal(layer.norm_key_weight, torch.ones_like(layer.norm_key_weight))
    assert torch.equal(layer.norm_query_weight, torch.ones_like(layer.norm_query_weight))
    assert torch.equal(layer.unified_pre_gamma, torch.ones_like(layer.unified_pre_gamma))
